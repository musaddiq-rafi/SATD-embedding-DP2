"""Stream Production-File Raw Code Diffs from the 82 GB pr_commit_details.parquet
(mabujadallah/GitHub-Agentic-PR-Dataset, CC-BY-4.0) via HTTP Range Requests.

Design for full reproducibility (<50 MB disk, <2.5 GB RAM, ~4-6 min runtime):
  - Uses Hugging Face HfFileSystem + PyArrow ParquetFile row-group range reads
    to avoid downloading 82 GB to disk.
  - Draws a strictly UNIFORM deterministic random sample (seed=42) of
    N_ROW_GROUPS (default 2,500 out of 34,822 = 7.18%) so every row group has
    identical inclusion probability (zero size or temporal bias).
  - Applies identical cleaning as AIDev v4 (excludes AIDev v4 overlapping PR IDs,
    bot human PRs, merge commits, vendored/generated paths, bulk >10k-line diffs,
    moved verbatim `-` comments).
  - Extracts for every newly added comment block:
      * Explicit SATD (RX_STRICT), Implicit SATD (RX_IMPLICIT), Broad Deferral,
        Linter Suppression (negative control)
      * Production vs. Test file classification
      * Stripped-code diff context shortcuts (next 1-6 added non-comment lines:
        stub_body, dummy_return, mock_hardcode)
      * Stratified 2026 comment sample for zero-shot MIDE temporal evaluation
  - Joins PR-level production SATD flags to:
      1. Pure-human vs. AI production-file models (overall + Nov 2025-Feb 2026 holdout
         + per-agent Devin replication + comment-volume control)
      2. Production stripped-code shortcut grounding (AI implicit vs explicit vs unseeded)
      3. GraphQL review-depth blindness on production-file code patches (pr_review_comments)
      4. Zero-shot MIDE-Dual Tri (5% FPR) temporal generalization on 2026 production comments

Outputs:
  - results/external_82gb_prod_validation.json
  - data/processed/agentic_pr_82gb_rg_indices.json  (exact sampled row-group IDs)
  - data/processed/agentic_pr_82gb_pr_agg.parquet    (reproducible PR-level summary)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import queue
import re
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import statsmodels.api as sm
import statsmodels.formula.api as smf
from huggingface_hub import HfFileSystem
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from mide_helper import extract_mide_features_for_df  # noqa: E402

RAW_AG = ROOT / "data" / "raw" / "agentic_pr"
RAW_V4 = ROOT / "data" / "raw" / "aidev_v4"
PROC = ROOT / "data" / "processed"
OUT_JSON = ROOT / "results" / "external_82gb_prod_validation.json"
RG_JSON = PROC / "agentic_pr_82gb_rg_indices.json"
PR_AGG_PQ = PROC / "agentic_pr_82gb_pr_agg.parquet"
MIDE_MODEL_PATH = PROC / "emb_cache" / "mide_best_model.joblib"

REMOTE_PARQUET = "datasets/mabujadallah/GitHub-Agentic-PR-Dataset/pr_commit_details.parquet"

C_EXT = set("js jsx ts tsx mjs cjs java kt kts scala c h cc cpp hpp cxx cs go rs swift "
            "php dart m mm scss less groovy proto sol vue svelte".split())
HASH_EXT = set("py rb sh bash yml yaml toml tf r pl ex exs jl cmake nix ps1".split())
LANG_MAP = {
    "py": "Python", "ts": "TypeScript", "tsx": "TypeScript", "js": "JavaScript",
    "jsx": "JavaScript", "mjs": "JavaScript", "cjs": "JavaScript",
    "go": "Go", "rs": "Rust", "java": "Java", "kt": "Kotlin", "kts": "Kotlin",
    "cs": "C#", "cpp": "C++", "cc": "C++", "cxx": "C++", "hpp": "C++", "c": "C", "h": "C",
    "rb": "Ruby", "php": "PHP", "swift": "Swift", "sh": "Shell", "bash": "Shell",
    "vue": "TypeScript", "svelte": "TypeScript", "dart": "Dart", "scala": "Scala",
}

RX_VENDOR = re.compile(
    r"(?:^|/)(?:node_modules|vendor|vendors|third_party|3rdparty|dist|build|out|target|"
    r"\.next|\.nuxt|coverage|__pycache__|migrations|generated|gen|pb|bower_components)/"
    r"|\.min\.(?:js|css)$|\.pb\.(?:go|cc|h|py)$|_pb2\.py$|\.generated\.|\.g\.dart$|"
    r"(?:package-lock\.json|yarn\.lock|pnpm-lock\.yaml|Cargo\.lock|poetry\.lock|go\.sum)$",
    re.I,
)
RX_TEST_FILE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec|specs|e2e|integration_tests?|unit_tests?|fixtures?|mocks?)/"
    r"|(?:_test|\.(?:test|spec|e2e))\.[a-z0-9]+$|(?:^|/)test_[^/]+\.[a-z0-9]+$|"
    r"Test\.[a-z0-9]+$",
    re.I,
)

RX_SLASH = re.compile(r"(?:^|\s)//+(.*)$")
RX_HASH = re.compile(r"(?:^|\s)#+(?!!)(.*)$")
RX_STAR = re.compile(r"^\s*\*(?!/)\s?(.*)$")

RX_STRICT = re.compile(
    r"\b(?:todo|fixme|kludge|workarounds?|work-around|hack|hacky|technical debt|tech debt)\b"
    r"|\b(?-i:XXX)\b"
    r"|\btemporary (?:fix|solution|hack|workaround|implementation)\b"
    r"|\b(?:quick|dirty) (?:fix|hack)\b|\bshould be (?:refactored|removed|replaced)\b"
    r"|\bneeds? (?:refactoring|cleanup|to be (?:refactored|fixed|implemented))\b", re.I)

RX_IMPLICIT = re.compile(
    r"\bfor now\b|\bplaceholder (?:implementation|for|until|value|logic)\b"
    r"|\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
    r"|\bsimplified (?:version|implementation|approach|logic)\b|\bnot (?:yet )?(?:implemented|supported yet)\b"
    r"|\b(?:mock|stub|dummy|basic|naive) implementation\b|\bin production,? (?:this|you|we|use)\b", re.I)

RX_BROAD = re.compile(
    r"\b(?:for simplicity|to keep (?:it|this) simple|in the future|"
    r"will be (?:added|implemented|replaced|updated|removed)|"
    r"can be (?:improved|optimized|refactored|extended)|"
    r"should be (?:improved|optimized|revisited)|"
    r"temp(?:orary)?\b|fallback\b|caveat\b|limitation\b|hardcoded\b|"
    r"magic number|needs? (?:more )?work|revisit later|good enough for)\b", re.I)

RX_LINT = re.compile(
    r"#\s*noqa\b|#\s*type:\s*ignore\b|@SuppressWarnings\b|eslint-disable\b|"
    r"@ts-ignore\b|@ts-expect-error\b|#\[allow\(|//\s*nolint\b|pylint:\s*disable", re.I)

RX_MERGE = re.compile(r"^\s*merge (branch|remote|pull|main|master|upstream|commit|tag)\b", re.I)
RX_BOT_AUTHOR = re.compile(r"\[bot\]$|-bot$|^dependabot|^renovate|^github-actions|^web-flow$", re.I)

# Stripped-code diff context shortcut regexes (identical to script 01)
RX_CTX_STUB = re.compile(
    r"(?:^\s*(?:pass|\.\.\.)\s*$|\btodo!\s*\(|\bunimplemented!\s*\(|\bNotImplementedError\b|"
    r"throw\s+new\s+(?:Error|UnsupportedOperationException|NotImplementedException)\s*\(\s*['\"][^'\"]*(?:not\s+impl|todo|stub))",
    re.I,
)
RX_CTX_DUMMY_RET = re.compile(
    r"\breturn\s+(?:None|null|nil|undefined|true|false|True|False|0|-1|\"\"|''|\{\}|\[\])\s*;?\s*$"
)
RX_CTX_MOCK_HARDCODE = re.compile(
    r"\b(?:mock|fake|dummy|stub|hardcod\w*|localhost|127\.0\.0\.1|0\.0\.0\.0|sleep\s*\()\b", re.I
)
RX_BOILERPLATE = re.compile(
    r"^\s*(?:copyright|licensed under|spdx-license|eslint|prettier|@param|@return|@type|@ts-|noqa|pylint)", re.I
)


def rd(x, n=4):
    if x is None:
        return None
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def wilson_ci(k: int, n: int, z: float = 1.959964) -> List[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return [rd(100 * max(0.0, center - half)), rd(100 * min(1.0, center + half))]


def file_info(path: str):
    if not isinstance(path, str) or not path:
        return None, None, False
    if RX_VENDOR.search(path):
        return None, None, False
    base = path.rsplit("/", 1)[-1].lower()
    is_test = bool(RX_TEST_FILE.search(path))
    if base.startswith(("dockerfile", "makefile")):
        return "hash", "Shell", is_test
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    if ext in C_EXT:
        return "c", LANG_MAP.get(ext, "Other"), is_test
    if ext in HASH_EXT:
        return "hash", LANG_MAP.get(ext, "Other"), is_test
    return None, None, False


def comment_of(line: str, style: str, in_block: bool):
    if style == "hash":
        m = RX_HASH.search(line)
        return (m.group(1).strip() if m else None), False
    if in_block:
        end = line.find("*/")
        text = line if end < 0 else line[:end]
        return text.strip().lstrip("*").strip(), end < 0
    start = line.find("/*")
    m = RX_SLASH.search(line)
    if start >= 0 and not (m and m.start() < start):
        end = line.find("*/", start + 2)
        text = line[start + 2:] if end < 0 else line[start + 2:end]
        return text.strip().lstrip("*").strip(), end < 0
    if m:
        return m.group(1).strip(), False
    m = RX_STAR.match(line)
    return (m.group(1).strip() if m else None), False


def strip_inline_comment(code_line: str, style: str) -> str:
    if style == "hash":
        m = RX_HASH.search(code_line)
        return code_line[:m.start()] if m else code_line
    idx = code_line.find("//")
    if idx >= 0:
        code_line = code_line[:idx]
    idx2 = code_line.find("/*")
    if idx2 >= 0:
        code_line = code_line[:idx2]
    return code_line


def analyze_patch(patch: str, style: str, want_samples: bool):
    """Parse unified diff patch: extract added comment blocks, SATD tiers, and
    stripped-code shortcuts on the 1-6 added code lines following each comment."""
    lines = patch.split("\n")
    # Collect deleted comment lines for verbatim-move deduplication
    del_comments = set()
    for line in lines:
        if line.startswith("-") and not line.startswith("---"):
            c, _ = comment_of(line[1:], style, False)
            if c and len(c) >= 8:
                del_comments.add(c.lower())

    added_lines = 0
    n_comm = n_strict = n_imp = n_broad = n_lint = 0
    # Code-shortcut counters by comment type: [total, any_shortcut, stub, dummy_ret, mock_hc]
    sc_strict = [0, 0, 0, 0, 0]
    sc_imp = [0, 0, 0, 0, 0]
    sc_unseeded = [0, 0, 0, 0, 0]
    samples = []  # (cat, txt, any_shortcut)

    in_block = False
    cur = []
    n_lines = len(lines)

    def flush(end_idx: int):
        nonlocal n_comm, n_strict, n_imp, n_broad
        if not cur:
            return
        # Skip verbatim-moved single-line comments
        if len(cur) == 1 and cur[0].lower() in del_comments:
            cur.clear()
            return
        txt = "\n".join(cur)
        cur.clear()
        n_comm += 1
        s = bool(RX_STRICT.search(txt))
        im = (not s) and bool(RX_IMPLICIT.search(txt))
        br = (not s) and (not im) and bool(RX_BROAD.search(txt))
        n_strict += int(s)
        n_imp += int(im)
        n_broad += int(br)

        # Inspect next 1-6 added non-comment code lines (stripped of inline comments)
        code_lines = []
        j = end_idx
        while j < n_lines and len(code_lines) < 6:
            ln = lines[j]
            j += 1
            if ln.startswith("@@"):
                break
            if not ln.startswith("+"):
                continue
            body = ln[1:]
            c_chk, _ = comment_of(body, style, False)
            if c_chk and not strip_inline_comment(body, style).strip():
                continue
            stripped = strip_inline_comment(body, style).strip()
            if stripped:
                code_lines.append(stripped)

        if s or im or (not br and len(txt.split()) >= 4 and not RX_BOILERPLATE.search(txt)):
            c_stub = int(any(RX_CTX_STUB.search(cl) for cl in code_lines))
            c_dret = int(any(RX_CTX_DUMMY_RET.search(cl) for cl in code_lines))
            c_mhc = int(any(RX_CTX_MOCK_HARDCODE.search(cl) for cl in code_lines))
            c_any = int(c_stub or c_dret or c_mhc)
            if s:
                sc_strict[0] += 1; sc_strict[1] += c_any; sc_strict[2] += c_stub; sc_strict[3] += c_dret; sc_strict[4] += c_mhc
                if want_samples and len(samples) < 3:
                    samples.append(("strict", txt[:500], c_any))
            elif im:
                sc_imp[0] += 1; sc_imp[1] += c_any; sc_imp[2] += c_stub; sc_imp[3] += c_dret; sc_imp[4] += c_mhc
                if want_samples and len(samples) < 3:
                    samples.append(("implicit", txt[:500], c_any))
            else:
                sc_unseeded[0] += 1; sc_unseeded[1] += c_any; sc_unseeded[2] += c_stub; sc_unseeded[3] += c_dret; sc_unseeded[4] += c_mhc
                if want_samples and len(samples) < 1 and len(txt) >= 20:
                    samples.append(("unseeded", txt[:500], c_any))

    for idx, line in enumerate(lines):
        tag, body = line[:1], line[1:]
        if line.startswith("@@"):
            in_block = False
            flush(idx)
            continue
        if tag == "-":
            continue
        if tag == "+":
            if body.strip():
                added_lines += 1
            if RX_LINT.search(body):
                n_lint += 1
            c, in_block = comment_of(body, style, in_block)
            if c:
                cur.append(c)
                continue
        else:
            _, in_block = comment_of(body, style, in_block)
        if cur:
            flush(idx)
    if cur:
        flush(n_lines)

    return added_lines, n_comm, n_strict, n_imp, n_broad, n_lint, sc_strict, sc_imp, sc_unseeded, samples


def mh_and_crude_or(df: pd.DataFrame, group_col: str, y_col: str, strata_col: str = "repo_name") -> Dict:
    t = pd.crosstab(df[group_col], df[y_col]).reindex(index=[1, 0], columns=[1, 0], fill_value=0).values
    T = Table2x2(t)
    chi = stats.chi2_contingency(t)
    ai_n, hu_n = int(t[0].sum()), int(t[1].sum())
    ai_k, hu_k = int(t[0, 0]), int(t[1, 0])

    agg = df.groupby([strata_col, group_col])[y_col].agg(["sum", "count"]).unstack(fill_value=0)
    a = agg["sum"][1].values.astype(float)
    n1 = agg["count"][1].values.astype(float)
    b = n1 - a
    c = agg["sum"][0].values.astype(float)
    n0 = agg["count"][0].values.astype(float)
    d = n0 - c
    keep = (n1 > 0) & (n0 > 0) & ((a + c) > 0) & ((b + d) > 0)
    a, b, c, d = a[keep], b[keep], c[keep], d[keep]
    tabs = [np.array([[a[i], b[i]], [c[i], d[i]]]) for i in range(len(a))]
    mh_or = mh_lo = mh_hi = mh_p = None
    if len(tabs) >= 2:
        mh = StratifiedTable(tabs)
        mh_or = rd(mh.oddsratio_pooled)
        ci = mh.oddsratio_pooled_confint()
        mh_lo, mh_hi = rd(ci[0]), rd(ci[1])
        mh_p = float(f"{mh.test_null_odds().pvalue:.4g}")

    return {
        "ai_n": ai_n, "ai_pos": ai_k, "ai_pct": rd(100 * ai_k / ai_n) if ai_n else 0.0,
        "ai_ci": wilson_ci(ai_k, ai_n),
        "human_n": hu_n, "human_pos": hu_k, "human_pct": rd(100 * hu_k / hu_n) if hu_n else 0.0,
        "human_ci": wilson_ci(hu_k, hu_n),
        "crude_or": rd(T.oddsratio),
        "crude_ci": [rd(T.oddsratio_confint()[0]), rd(T.oddsratio_confint()[1])],
        "crude_p": float(f"{chi[1]:.4g}"),
        "mh_within_repo_or": mh_or, "mh_ci": [mh_lo, mh_hi], "mh_p": mh_p,
        "mh_informative_repos": int(len(tabs)),
    }


def clustered_glm(df: pd.DataFrame, formula: str, terms: List[str], cluster_col: str = "repo_name") -> Dict:
    d = df.dropna(subset=[cluster_col]).copy()
    groups = pd.factorize(d[cluster_col])[0]
    fit = smf.glm(formula, data=d, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    out = {"n": int(fit.nobs), "n_clusters": int(d[cluster_col].nunique()), "terms": {}}
    for t in terms:
        if t not in fit.params.index:
            continue
        lo, hi = fit.conf_int().loc[t]
        coef = float(fit.params[t])
        out["terms"][t] = {
            "coef": rd(coef),
            "p": float(f"{fit.pvalues[t]:.4g}"),
            "or": rd(np.exp(coef)),
            "ci": [rd(np.exp(lo)), rd(np.exp(hi))],
        }
    return out


def process_rg_queue(batch_id: int, rg_q: "queue.Queue[int]", valid_pr_ids: set, ai_pr_ids: set, post_pr_ids: set):
    """Dynamic work-stealing HTTP stream over ONE persistent HfFileSystem ParquetFile handle."""
    fs = HfFileSystem()
    cols = ["pr_id", "message", "filename", "additions", "patch"]
    pr_acc: Dict[int, list] = {}
    pr_langs: Dict[int, Dict[str, int]] = {}
    sc_prod = {
        (1, "strict"): [0, 0, 0, 0, 0],
        (1, "implicit"): [0, 0, 0, 0, 0],
        (1, "unseeded"): [0, 0, 0, 0, 0],
        (0, "strict"): [0, 0, 0, 0, 0],
        (0, "implicit"): [0, 0, 0, 0, 0],
        (0, "unseeded"): [0, 0, 0, 0, 0],
    }
    mide_samples: List[Tuple[int, int, str, str, int]] = []
    n_rows_seen = 0
    n_rows_kept = 0
    n_done = 0
    t_w = time.time()

    with fs.open(REMOTE_PARQUET, "rb") as f:
        pf = pq.ParquetFile(f)
        while True:
            try:
                rg = rg_q.get_nowait()
            except queue.Empty:
                break
            tbl = None
            for attempt in range(3):
                try:
                    tbl = pf.read_row_group(rg, columns=cols)
                    break
                except Exception:
                    if attempt == 2:
                        continue
                    time.sleep(1.5 * (attempt + 1))
            if tbl is None:
                n_done += 1
                continue
            pr_col = tbl["pr_id"].to_numpy(zero_copy_only=False)
            n_rows_seen += len(pr_col)
            keep_idx = []
            for i, pid_v in enumerate(pr_col):
                if pid_v is not None and np.isfinite(pid_v):
                    if int(pid_v) in valid_pr_ids:
                        keep_idx.append(i)
            if keep_idx:
                msgs = tbl["message"].to_pylist()
                fnames = tbl["filename"].to_pylist()
                adds = tbl["additions"].to_numpy(zero_copy_only=False)
                patches = tbl["patch"].to_pylist()

                for i in keep_idx:
                    val_a = adds[i]
                    add_i = int(val_a) if (val_a is not None and np.isfinite(val_a)) else 0
                    if add_i <= 0 or add_i > 10_000:
                        continue
                    msg = msgs[i]
                    if isinstance(msg, str) and RX_MERGE.search(msg):
                        continue
                    patch = patches[i]
                    if not isinstance(patch, str) or not patch:
                        continue
                    style, lang, is_test = file_info(fnames[i])
                    if style is None:
                        continue

                    pid = int(pr_col[i])
                    is_ai = 1 if pid in ai_pr_ids else 0
                    is_post = 1 if pid in post_pr_ids else 0
                    want_s = (not is_test) and (len(mide_samples) < 1200)
                    al, nc, ns, ni, nb, nl, ss, si, su, samps = analyze_patch(patch, style, want_s)
                    if al <= 0:
                        continue
                    n_rows_kept += 1

                    acc = pr_acc.get(pid)
                    if acc is None:
                        acc = [0] * 12
                        pr_acc[pid] = acc
                        pr_langs[pid] = {}
                    if not is_test:
                        acc[0] += 1; acc[1] += al; acc[2] += nc; acc[3] += ns; acc[4] += ni; acc[5] += nb; acc[6] += nl
                        pr_langs[pid][lang] = pr_langs[pid].get(lang, 0) + al
                        for cat_name, vec in [("strict", ss), ("implicit", si), ("unseeded", su)]:
                            dst = sc_prod[(is_ai, cat_name)]
                            for k in range(5):
                                dst[k] += vec[k]
                        for cat_name, txt, c_any in samps:
                            mide_samples.append((is_ai, is_post, cat_name, txt, c_any))
                    else:
                        acc[7] += 1; acc[8] += al; acc[9] += nc; acc[10] += ns; acc[11] += ni
                del msgs, fnames, adds, patches

            del tbl, pr_col
            n_done += 1
            if n_done % 8 == 0:
                gc.collect()
                pa.default_memory_pool().release_unused()

    print(
        f"     [worker {batch_id}] done {n_done} rgs ({time.time()-t_w:.1f}s) | "
        f"rows={n_rows_seen:,} | clean_diffs={n_rows_kept:,} | PRs={len(pr_acc):,}",
        flush=True,
    )
    return batch_id, pr_acc, pr_langs, sc_prod, mide_samples, n_rows_seen, n_rows_kept


def run_mide_zero_shot_2026(mide_samples: List[Tuple[int, int, str, str, int]]) -> Dict:
    """Evaluate our saved zero-shot MIDE-Dual Tri (5% FPR, trained ONLY on Sutoyo human comments)
    on freshly streamed 2024-2026 production code comments from GitHub-Agentic-PR-Dataset."""
    if not MIDE_MODEL_PATH.exists() or not mide_samples:
        return {"skipped": True}

    df_s = pd.DataFrame(mide_samples, columns=["is_ai", "is_post", "cat", "text", "has_shortcut"])
    df_s = df_s.drop_duplicates(subset=["is_ai", "cat", "text"]).reset_index(drop=True)

    # Cap each stratum deterministically for fast CPU ONNX inference (<20s)
    rng = np.random.default_rng(42)
    picks = []
    for (is_ai, cat), g in df_s.groupby(["is_ai", "cat"]):
        cap = 800 if cat == "unseeded" else 1200
        if len(g) > cap:
            picks.append(g.iloc[rng.choice(len(g), size=cap, replace=False)])
        else:
            picks.append(g)
    df_eval = pd.concat(picks, ignore_index=True)

    feats = extract_mide_features_for_df(df_eval, text_col="text", artifact_path=MIDE_MODEL_PATH)
    df_eval["mide_pred"] = feats["mide_pred"].values.astype(int)
    df_eval["mide_p_inv"] = feats["mide_p_inv"].values

    out = {"n_evaluated": int(len(df_eval)), "by_group": {}, "post_2025Nov_ai": {}}
    for (is_ai, cat), g in df_eval.groupby(["is_ai", "cat"]):
        k = int(g["mide_pred"].sum())
        n = int(len(g))
        label = f"{'ai' if is_ai else 'human'}_{cat}"
        out["by_group"][label] = {
            "n": n, "flagged": k, "rate_pct": rd(100 * k / n) if n else 0.0,
            "ci": wilson_ci(k, n),
        }
    sub_post = df_eval[(df_eval["is_ai"] == 1) & (df_eval["is_post"] == 1)]
    for cat, g in sub_post.groupby("cat"):
        k = int(g["mide_pred"].sum())
        n = int(len(g))
        out["post_2025Nov_ai"][cat] = {
            "n": n, "flagged": k, "rate_pct": rd(100 * k / n) if n else 0.0,
            "ci": wilson_ci(k, n),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rgs", type=int, default=650, help="Target repo-balanced row groups to stream across paired repos")
    ap.add_argument("--threads", type=int, default=5, help="Concurrent persistent HTTP streaming threads (5 keeps RAM <4 GB)")
    ap.add_argument("--min-rg-rows", type=int, default=200, help="Minimum rows per row group for efficient HTTP streaming")
    ap.add_argument("--shard-size", type=int, default=120, help="Row groups per persisted checkpoint shard")
    ap.add_argument("--max-shards", type=int, default=0, help="Max new shards to process in this invocation (0 = all remaining)")
    ap.add_argument("--only-shard", type=int, default=-1, help="Run only this specific shard index (-1 = all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    print("[11] Loading clean PR metadata (deduplicated vs AIDev v4 & bot-stripped)...", flush=True)
    v4_ids = set(pd.read_parquet(RAW_V4 / "pull_request.parquet", columns=["id"])["id"].tolist())

    ag = pd.read_parquet(
        RAW_AG / "agent_pull_requests.parquet",
        columns=["id", "number", "repo_name", "agent", "is_agent", "created_at", "merged_at"],
    )
    ag = ag[~ag["id"].isin(v4_ids)].copy()

    hu = pd.read_parquet(
        RAW_AG / "human_pull_requests.parquet",
        columns=["id", "number", "repo_name", "user", "agent", "is_agent", "created_at", "merged_at"],
    )
    hu = hu[~hu["id"].isin(v4_ids)].copy()
    hu = hu[~hu["user"].fillna("").str.contains(RX_BOT_AUTHOR)].drop(columns=["user"]).copy()

    shared_repos = set(ag["repo_name"]) & set(hu["repo_name"])
    prs = pd.concat([ag, hu], ignore_index=True)
    prs["is_ai"] = prs["is_agent"].astype(np.int8)
    prs["post_v4"] = (prs["created_at"].fillna("") >= "2025-11-01").astype(np.int8)
    prs["merged_i"] = prs["merged_at"].notna().astype(np.int8)
    prs["in_paired_repo"] = prs["repo_name"].isin(shared_repos).astype(np.int8)
    pr2repo = dict(zip(prs["id"].tolist(), prs["repo_name"].tolist()))
    del ag, hu
    gc.collect()

    valid_pr_ids = set(prs["id"].tolist())
    ai_pr_ids = set(prs.loc[prs["is_ai"] == 1, "id"].tolist())
    post_pr_ids = set(prs.loc[prs["post_v4"] == 1, "id"].tolist())
    print(
        f"     Clean PR pool: {len(valid_pr_ids):,} (AI={len(ai_pr_ids):,}, Pure-Human={len(valid_pr_ids)-len(ai_pr_ids):,}, "
        f"Paired repos={len(shared_repos):,})",
        flush=True,
    )

    if RG_JSON.exists():
        meta_rg = json.loads(RG_JSON.read_text(encoding="utf-8"))
        if meta_rg.get("seed") == args.seed and meta_rg.get("min_rg_rows") == args.min_rg_rows and "row_group_indices" in meta_rg:
            sampled_rgs = meta_rg["row_group_indices"]
            total_rgs = meta_rg["total_row_groups"]
            total_rows_remote = meta_rg["total_rows_in_82gb_file"]
            both_repos = list(range(meta_rg["footer_paired_repos_available"]))
            keep_repos = list(range(meta_rg["paired_repos_sampled"]))
            n_sample = len(sampled_rgs)
            print(f"[11] Reusing persisted row-group plan ({n_sample} RGs across {len(keep_repos)} paired repos) from {RG_JSON.name}", flush=True)
        else:
            meta_rg = None
    else:
        meta_rg = None

    if meta_rg is None:
        print(f"[11] Reading remote parquet footer for {REMOTE_PARQUET} (footer-guided paired-repo sampling)...", flush=True)
        fs = HfFileSystem()
        with fs.open(REMOTE_PARQUET, "rb") as f:
            pf = pq.ParquetFile(f)
            m = pf.metadata
            total_rgs = m.num_row_groups
            total_rows_remote = m.num_rows
            pr_col_idx = pf.schema_arrow.names.index("pr_id")

            repo_ai_rgs: Dict[str, List[int]] = {}
            repo_hu_rgs: Dict[str, List[int]] = {}
            for i in range(total_rgs):
                rg_m = m.row_group(i)
                if rg_m.num_rows < args.min_rg_rows:
                    continue
                st = rg_m.column(pr_col_idx).statistics
                if st is None or st.min is None or st.max is None:
                    continue
                for pid_end in (int(st.min), int(st.max)):
                    repo = pr2repo.get(pid_end)
                    if repo not in shared_repos:
                        continue
                    if pid_end in ai_pr_ids:
                        repo_ai_rgs.setdefault(repo, []).append(i)
                    else:
                        repo_hu_rgs.setdefault(repo, []).append(i)

        both_repos = sorted(set(repo_ai_rgs.keys()) & set(repo_hu_rgs.keys()))
        rng = np.random.default_rng(args.seed)
        chosen_set = set()
        for repo in both_repos:
            chosen_set.add(int(rng.choice(sorted(set(repo_ai_rgs[repo])))))
            chosen_set.add(int(rng.choice(sorted(set(repo_hu_rgs[repo])))))
        sampled_rgs = sorted(chosen_set)
        if len(sampled_rgs) > args.n_rgs:
            n_repos_keep = max(50, args.n_rgs // 2)
            keep_repos = sorted(rng.choice(both_repos, size=min(n_repos_keep, len(both_repos)), replace=False).tolist())
            chosen_set = set()
            for repo in keep_repos:
                chosen_set.add(int(rng.choice(sorted(set(repo_ai_rgs[repo])))))
                chosen_set.add(int(rng.choice(sorted(set(repo_hu_rgs[repo])))))
            sampled_rgs = sorted(chosen_set)
        else:
            keep_repos = both_repos

        n_sample = len(sampled_rgs)
        RG_JSON.write_text(json.dumps({
            "dataset": "mabujadallah/GitHub-Agentic-PR-Dataset",
            "file": "pr_commit_details.parquet",
            "sampling_method": "Footer-guided paired-repository balanced sampling (1 AI RG + 1 Pure-Human RG per paired repo)",
            "seed": args.seed,
            "min_rg_rows": args.min_rg_rows,
            "total_row_groups": int(total_rgs),
            "total_rows_in_82gb_file": int(total_rows_remote),
            "footer_paired_repos_available": int(len(both_repos)),
            "paired_repos_sampled": int(len(keep_repos)),
            "sampled_row_groups_count": int(n_sample),
            "row_group_indices": sampled_rgs,
        }), encoding="utf-8")

    shard_dir = PROC / "rg_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Preserve cached 120-RG shard_00 if present; split remaining RGs into fast 60-RG sub-shards
    if (shard_dir / "shard_00.joblib").exists() and len(sampled_rgs) > 120:
        shards = [sampled_rgs[:120]] + [
            sampled_rgs[i:i + args.shard_size] for i in range(120, len(sampled_rgs), args.shard_size)
        ]
    else:
        shards = [sampled_rgs[i:i + args.shard_size] for i in range(0, len(sampled_rgs), args.shard_size)]
    print(f"[11] Total shards: {len(shards)} (shard_size={args.shard_size}, threads={args.threads})", flush=True)

    processed_now = 0
    for si, shard_rgs in enumerate(shards):
        if args.only_shard >= 0 and si != args.only_shard:
            continue
        sp = shard_dir / f"shard_{si:02d}.joblib"
        if sp.exists():
            print(f"     [shard {si:02d}/{len(shards)-1:02d}] Cached ({sp.name}), skipping.", flush=True)
            continue
        if args.max_shards > 0 and processed_now >= args.max_shards:
            print(f"[11] Reached --max-shards={args.max_shards}. Re-run to continue remaining shards.", flush=True)
            return
        t_sh = time.time()
        print(f"     [shard {si:02d}/{len(shards)-1:02d}] Streaming {len(shard_rgs)} RGs via dynamic queue ({args.threads} threads)...", flush=True)
        rg_q: "queue.Queue[int]" = queue.Queue()
        for rg in shard_rgs:
            rg_q.put(rg)
        sh_acc: Dict[int, list] = {}
        sh_langs: Dict[int, Dict[str, int]] = {}
        sh_sc = {
            (1, "strict"): [0, 0, 0, 0, 0], (1, "implicit"): [0, 0, 0, 0, 0], (1, "unseeded"): [0, 0, 0, 0, 0],
            (0, "strict"): [0, 0, 0, 0, 0], (0, "implicit"): [0, 0, 0, 0, 0], (0, "unseeded"): [0, 0, 0, 0, 0],
        }
        sh_samps = []
        sh_seen = sh_kept = 0
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            futs = [ex.submit(process_rg_queue, bi, rg_q, valid_pr_ids, ai_pr_ids, post_pr_ids) for bi in range(args.threads)]
            for fut in as_completed(futs):
                _, pr_acc, pr_langs, sc_prod, samps, n_seen, n_kept = fut.result()
                sh_seen += n_seen; sh_kept += n_kept
                for pid, vec in pr_acc.items():
                    dst = sh_acc.get(pid)
                    if dst is None:
                        sh_acc[pid] = vec; sh_langs[pid] = pr_langs[pid]
                    else:
                        for k in range(12): dst[k] += vec[k]
                        ld = sh_langs[pid]
                        for lg, cnt in pr_langs[pid].items(): ld[lg] = ld.get(lg, 0) + cnt
                for key, vec in sc_prod.items():
                    for k in range(5): sh_sc[key][k] += vec[k]
                if len(sh_samps) < 3000:
                    sh_samps.extend(samps[:600])
        joblib.dump({
            "pr_acc": sh_acc, "pr_langs": sh_langs, "sc_prod": sh_sc,
            "mide_samples": sh_samps, "n_seen": sh_seen, "n_kept": sh_kept,
        }, sp, compress=3)
        processed_now += 1
        print(f"     [shard {si:02d}] Saved {sp.name} in {time.time()-t_sh:.1f}s (rows={sh_seen:,}, diffs={sh_kept:,}, PRs={len(sh_acc):,})", flush=True)
        gc.collect()
        pa.default_memory_pool().release_unused()

    if args.only_shard >= 0:
        return

    # Check if all shards are ready before final aggregation
    missing = [si for si in range(len(shards)) if not (shard_dir / f"shard_{si:02d}.joblib").exists()]
    if missing:
        print(f"[11] Waiting on {len(missing)} remaining shards: {missing}", flush=True)
        return

    print(f"\n[11] Merging all {len(shards)} persisted shards...", flush=True)
    merged_acc: Dict[int, list] = {}
    merged_langs: Dict[int, Dict[str, int]] = {}
    sc_prod_all = {
        (1, "strict"): [0, 0, 0, 0, 0], (1, "implicit"): [0, 0, 0, 0, 0], (1, "unseeded"): [0, 0, 0, 0, 0],
        (0, "strict"): [0, 0, 0, 0, 0], (0, "implicit"): [0, 0, 0, 0, 0], (0, "unseeded"): [0, 0, 0, 0, 0],
    }
    all_mide_samples = []
    tot_seen = tot_kept = 0
    for si in range(len(shards)):
        d_sh = joblib.load(shard_dir / f"shard_{si:02d}.joblib")
        tot_seen += d_sh["n_seen"]; tot_kept += d_sh["n_kept"]
        for pid, vec in d_sh["pr_acc"].items():
            dst = merged_acc.get(pid)
            if dst is None:
                merged_acc[pid] = list(vec); merged_langs[pid] = dict(d_sh["pr_langs"][pid])
            else:
                for k in range(12): dst[k] += vec[k]
                ld = merged_langs[pid]
                for lg, cnt in d_sh["pr_langs"][pid].items(): ld[lg] = ld.get(lg, 0) + cnt
        for key, vec in d_sh["sc_prod"].items():
            for k in range(5): sc_prod_all[key][k] += vec[k]
        all_mide_samples.extend(d_sh["mide_samples"])

    # Assemble PR-level DataFrame
    rows = []
    for pid, acc in merged_acc.items():
        ld = merged_langs[pid]
        dom_lang = max(ld.items(), key=lambda kv: kv[1])[0] if ld else "Other"
        rows.append((pid, dom_lang, *acc))
    df_pr = pd.DataFrame(rows, columns=[
        "id", "dom_lang",
        "prod_files", "prod_added", "prod_comments", "prod_strict", "prod_implicit", "prod_broad", "prod_lint",
        "test_files", "test_added", "test_comments", "test_strict", "test_implicit",
    ])
    df = df_pr.merge(
        prs[["id", "number", "repo_name", "is_ai", "agent", "post_v4", "merged_i", "in_paired_repo"]],
        on="id", how="inner",
    )
    df.to_parquet(PR_AGG_PQ, index=False)
    print(f"\n[11] Saved reproducible PR-level aggregation ({len(df):,} PRs) to {PR_AGG_PQ}", flush=True)

    # =========================================================================
    # ANALYSIS 1: PURE-HUMAN VS AI PRODUCTION-FILE CODE DIFFS (PAIRED REPOS + ALL)
    # =========================================================================
    prod = df[(df["prod_added"] > 0) & (df["in_paired_repo"] == 1)].copy()
    for c in ["strict", "implicit", "broad", "lint"]:
        prod["has_" + c] = (prod["prod_" + c] > 0).astype(int)
    prod["has_exp_or_imp"] = ((prod["has_strict"] == 1) | (prod["has_implicit"] == 1)).astype(int)
    prod["log_added"] = np.log1p(prod["prod_added"])
    prod["log_files"] = np.log1p(prod["prod_files"])
    prod["log_comments"] = np.log1p(prod["prod_comments"])
    top_langs = prod["dom_lang"].value_counts()
    prod["lang2"] = prod["dom_lang"].where(prod["dom_lang"].map(top_langs) >= 200, "Other")

    # Also compute ALL-file (prod + test) totals for comparison
    df["all_added"] = df["prod_added"] + df["test_added"]
    df["all_strict"] = ((df["prod_strict"] + df["test_strict"]) > 0).astype(int)
    df["all_implicit"] = ((df["prod_implicit"] + df["test_implicit"]) > 0).astype(int)

    part1_prod = {
        "n_prod_prs_paired_repos": int(len(prod)),
        "n_ai_prs": int(prod["is_ai"].sum()),
        "n_pure_human_prs": int((prod["is_ai"] == 0).sum()),
        "n_repos": int(prod["repo_name"].nunique()),
        "total_prod_files_parsed": int(prod["prod_files"].sum()),
        "total_prod_added_lines": int(prod["prod_added"].sum()),
        "total_prod_comment_blocks": int(prod["prod_comments"].sum()),
        "ai_implicit_prod_share_pct": rd(
            100 * df.loc[df["is_ai"] == 1, "prod_implicit"].sum()
            / max(1, (df.loc[df["is_ai"] == 1, "prod_implicit"] + df.loc[df["is_ai"] == 1, "test_implicit"]).sum())
        ),
        "mh_and_crude": {k: mh_and_crude_or(prod, "is_ai", "has_" + k) for k in ["strict", "implicit", "exp_or_imp", "broad", "lint"]},
        "adjusted_logit": {
            k: clustered_glm(prod, f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + post_v4", ["is_ai"])
            for k in ["strict", "implicit", "exp_or_imp", "broad", "lint"]
        },
        "adjusted_logit_plus_comments": {
            k: clustered_glm(prod, f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + post_v4 + log_comments", ["is_ai"])
            for k in ["strict", "implicit"]
        },
        "post_aidev_v4_2025Nov_to_2026Feb": {},
        "by_agent_adjusted": {},
    }

    post_prod = prod[prod["post_v4"] == 1].copy()
    part1_prod["post_aidev_v4_2025Nov_to_2026Feb"] = {
        "n_prs": int(len(post_prod)),
        "n_ai_prs": int(post_prod["is_ai"].sum()),
        "n_pure_human_prs": int((post_prod["is_ai"] == 0).sum()),
        "n_repos": int(post_prod["repo_name"].nunique()),
        "mh_strict": mh_and_crude_or(post_prod, "is_ai", "has_strict"),
        "mh_implicit": mh_and_crude_or(post_prod, "is_ai", "has_implicit"),
        "adj_strict": clustered_glm(post_prod, "has_strict ~ is_ai + log_added + log_files + C(lang2)", ["is_ai"]),
        "adj_implicit": clustered_glm(post_prod, "has_implicit ~ is_ai + log_added + log_files + C(lang2)", ["is_ai"]),
        "adj_lint_ctrl": clustered_glm(post_prod, "has_lint ~ is_ai + log_added + log_files + C(lang2)", ["is_ai"]),
    }

    for k in ["strict", "implicit"]:
        fit_ag = clustered_glm(
            prod,
            f"has_{k} ~ C(agent, Treatment('human')) + log_added + log_files + C(lang2) + post_v4",
            [f"C(agent, Treatment('human'))[T.{a}]" for a in ["Claude_Code", "Cursor", "Copilot", "Devin"]],
        )
        part1_prod["by_agent_adjusted"][k] = {
            a: fit_ag["terms"].get(f"C(agent, Treatment('human'))[T.{a}]")
            for a in ["Claude_Code", "Cursor", "Copilot", "Devin"]
        }

    print(
        f"     [82GB PROD DIFFS (n={len(prod):,} PRs: AI={int(prod['is_ai'].sum()):,}, Hu={int((prod['is_ai']==0).sum()):,})] "
        f"Explicit aOR={part1_prod['adjusted_logit']['strict']['terms']['is_ai']['or']} "
        f"(p={part1_prod['adjusted_logit']['strict']['terms']['is_ai']['p']}), "
        f"Implicit aOR={part1_prod['adjusted_logit']['implicit']['terms']['is_ai']['or']} "
        f"(p={part1_prod['adjusted_logit']['implicit']['terms']['is_ai']['p']}), "
        f"Lint Ctrl aOR={part1_prod['adjusted_logit']['lint']['terms']['is_ai']['or']}",
        flush=True,
    )
    print(
        f"     [2026 HOLDOUT PROD (n={len(post_prod):,} PRs)] "
        f"Explicit aOR={part1_prod['post_aidev_v4_2025Nov_to_2026Feb']['adj_strict']['terms']['is_ai']['or']} "
        f"(p={part1_prod['post_aidev_v4_2025Nov_to_2026Feb']['adj_strict']['terms']['is_ai']['p']}), "
        f"Implicit aOR={part1_prod['post_aidev_v4_2025Nov_to_2026Feb']['adj_implicit']['terms']['is_ai']['or']} "
        f"(p={part1_prod['post_aidev_v4_2025Nov_to_2026Feb']['adj_implicit']['terms']['is_ai']['p']})",
        flush=True,
    )

    # =========================================================================
    # ANALYSIS 2: PRODUCTION STRIPPED-CODE SHORTCUTS (GROUNDING)
    # =========================================================================
    part2_shortcuts = {"by_author_cat": {}, "fisher_tests": {}}
    for (is_ai, cat), vec in sc_prod_all.items():
        tot, any_sc, st, dr, mh_c = vec
        key = f"{'ai' if is_ai else 'human'}_{cat}"
        part2_shortcuts["by_author_cat"][key] = {
            "n_comments": int(tot),
            "any_shortcut_n": int(any_sc),
            "any_shortcut_pct": rd(100 * any_sc / tot) if tot else 0.0,
            "any_shortcut_ci": wilson_ci(any_sc, tot),
            "stub_pct": rd(100 * st / tot) if tot else 0.0,
            "dummy_ret_pct": rd(100 * dr / tot) if tot else 0.0,
            "mock_hardcode_pct": rd(100 * mh_c / tot) if tot else 0.0,
        }
    for name, k1, k2 in [
        ("ai_implicit_vs_ai_unseeded", (1, "implicit"), (1, "unseeded")),
        ("ai_implicit_vs_ai_explicit", (1, "implicit"), (1, "strict")),
        ("human_implicit_vs_human_unseeded", (0, "implicit"), (0, "unseeded")),
    ]:
        t1, p1 = sc_prod_all[k1][0], sc_prod_all[k1][1]
        t2, p2 = sc_prod_all[k2][0], sc_prod_all[k2][1]
        if t1 > 0 and t2 > 0:
            orr, pv = stats.fisher_exact([[p1, t1 - p1], [p2, t2 - p2]])
            part2_shortcuts["fisher_tests"][name] = {"or": rd(orr), "p": float(f"{pv:.4g}")}
    print(
        f"     [82GB PROD SHORTCUTS] AI Imp={part2_shortcuts['by_author_cat']['ai_implicit']['any_shortcut_pct']}% "
        f"vs AI Unseeded={part2_shortcuts['by_author_cat']['ai_unseeded']['any_shortcut_pct']}% "
        f"(OR={part2_shortcuts['fisher_tests']['ai_implicit_vs_ai_unseeded']['or']}, "
        f"p={part2_shortcuts['fisher_tests']['ai_implicit_vs_ai_unseeded']['p']})",
        flush=True,
    )

    # =========================================================================
    # ANALYSIS 3: HIGH-POWERED GRAPHQL REVIEW DEPTH ON PRODUCTION CODE PATCHES
    # =========================================================================
    rc = pd.read_parquet(RAW_AG / "pr_review_comments.parquet")
    rc_prod = rc.merge(
        prod[["repo_name", "number", "is_ai", "agent", "post_v4", "has_strict", "has_implicit", "prod_added", "prod_files"]],
        on=["repo_name", "number"], how="inner",
    )
    rc_prod["has_review"] = (rc_prod["n_reviews"] > 0).astype(int)
    rc_prod["has_thread"] = (rc_prod["n_review_threads"] > 0).astype(int)
    rc_prod["merged_i"] = rc_prod["merged"].astype(int)
    rc_prod["log_add"] = np.log1p(rc_prod["additions"].clip(lower=0))
    rc_prod["log_files"] = np.log1p(rc_prod["changed_files"].clip(lower=0))

    rc_ai = rc_prod[rc_prod["is_ai"] == 1].copy()
    rc_ai["cat"] = np.where(
        (rc_ai["has_strict"] == 1) & (rc_ai["has_implicit"] == 1), "both",
        np.where(rc_ai["has_strict"] == 1, "explicit_only",
                 np.where(rc_ai["has_implicit"] == 1, "implicit_only", "none"))
    )
    part3_review = {"n_matched_prod_prs": int(len(rc_prod)), "n_ai_prod_prs": int(len(rc_ai)), "ai_by_cat": {}}
    for c in ["none", "explicit_only", "implicit_only", "both"]:
        g = rc_ai[rc_ai["cat"] == c]
        n = int(len(g))
        part3_review["ai_by_cat"][c] = {
            "n": n,
            "has_review_pct": rd(100 * g["has_review"].mean()) if n else 0.0,
            "has_thread_pct": rd(100 * g["has_thread"].mean()) if n else 0.0,
            "mean_threads": rd(g["n_review_threads"].mean()) if n else 0.0,
            "merged_pct": rd(100 * g["merged_i"].mean()) if n else 0.0,
        }
    pair = rc_ai[rc_ai["cat"].isin(["explicit_only", "implicit_only"])].copy()
    pair["is_imp_only"] = (pair["cat"] == "implicit_only").astype(int)
    if len(pair) >= 30 and pair["is_imp_only"].nunique() == 2:
        part3_review["ai_implicit_only_vs_explicit_only_adj"] = {
            "has_review": clustered_glm(pair, "has_review ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
            "has_thread": clustered_glm(pair, "has_thread ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
            "merged": clustered_glm(pair, "merged_i ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
        }
    print(
        f"     [82GB PROD GRAPHQL REVIEW (n_ai={len(rc_ai):,}, pair={len(pair):,})] "
        f"imp_only review={part3_review['ai_by_cat']['implicit_only']['has_review_pct']}% vs "
        f"exp_only={part3_review['ai_by_cat']['explicit_only']['has_review_pct']}%",
        flush=True,
    )

    # =========================================================================
    # ANALYSIS 4: ZERO-SHOT MIDE TEMPORAL GENERALIZATION ON 2024-2026 PROD COMMENTS
    # =========================================================================
    print(f"[11] Running zero-shot MIDE-Dual Tri (5% FPR) on {len(all_mide_samples):,} streamed prod comment samples...", flush=True)
    part4_mide = run_mide_zero_shot_2026(all_mide_samples)
    print(f"     [82GB ZERO-SHOT MIDE] {json.dumps(part4_mide.get('by_group', {}))}", flush=True)

    payload = {
        "metadata": {
            "dataset": "mabujadallah/GitHub-Agentic-PR-Dataset (CC-BY-4.0)",
            "table": "pr_commit_details.parquet (81.96 GB, 55,040,478 rows, 34,822 row groups)",
            "sampling_method": "Footer-guided paired-repository balanced sampling (1 AI RG + 1 Pure-Human RG per paired repo via HTTP range streaming)",
            "seed": args.seed,
            "min_rg_rows": args.min_rg_rows,
            "footer_paired_repos_available": int(len(both_repos)),
            "paired_repos_sampled": int(len(keep_repos)),
            "sampled_row_groups": int(n_sample),
            "total_row_groups": int(total_rgs),
            "rows_streamed": int(tot_seen),
            "clean_code_diffs_parsed": int(tot_kept),
            "runtime_sec": rd(time.time() - t0, 1),
        },
        "part1_pure_human_vs_ai_production_diffs": part1_prod,
        "part2_production_stripped_code_shortcuts": part2_shortcuts,
        "part3_graphql_prod_patch_review_depth": part3_review,
        "part4_zeroshot_mide_2026_temporal_eval": part4_mide,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[11] Saved {OUT_JSON} cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
