"""External Validation & Multi-Artifact Replication on GitHub-Agentic-PR-Dataset (CC-BY-4.0).

Memory-safe streaming implementation (<1.5 GB RAM, ~90s total on 4 cores):
Never loads full PR body strings or 6.7M commit messages into RAM at once;
streams them via PyArrow ParquetFile.iter_batches().

Parts:
  A. Pure-Human vs AI Code Comments in Raw Diffs (pr_test_patches, 222k diffs / 44.5k PRs)
     + post-AIDev-v4 temporal split (>= 2025-11-01)
  B1. Multi-Artifact PR Descriptions (~1.35M PRs across 1,636 paired repos)
  B2. Multi-Artifact Commit Messages (~6.7M commits across 1,636 paired repos)
  C. GraphQL Review-Depth Blindness (334k matched bug-fix PRs)
  D. Static Test-Quality Grounding (pr_test_patches + pr_test_quality)

Outputs:
  - results/external_validation.json
"""
from __future__ import annotations

import gc
import json
import os
import re
import time
import warnings
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW_AG = ROOT / "data" / "raw" / "agentic_pr"
RAW_V4 = ROOT / "data" / "raw" / "aidev_v4"
OUT_JSON = ROOT / "results" / "external_validation.json"
WORKERS = int(os.environ.get("WORKERS", 4))

C_EXT = set("js jsx ts tsx mjs cjs java kt kts scala c h cc cpp hpp cxx cs go rs swift "
            "php dart m mm scss less groovy proto sol vue svelte".split())
HASH_EXT = set("py rb sh bash yml yaml toml tf r pl ex exs jl cmake nix ps1".split())
RX_SLASH = re.compile(r"(?:^|\s)//+(.*)$")
RX_HASH = re.compile(r"(?:^|\s)#+(?!!)(.*)$")
RX_STAR = re.compile(r"^\s*\*(?!/)\s?(.*)$")

PAT_STRICT_CI = (
    r"\b(?:todo|fixme|kludge|workarounds?|work-around|hack|hacky|technical debt|tech debt)\b"
    r"|\btemporary (?:fix|solution|hack|workaround|implementation)\b"
    r"|\b(?:quick|dirty) (?:fix|hack)\b|\bshould be (?:refactored|removed|replaced)\b"
    r"|\bneeds? (?:refactoring|cleanup|to be (?:refactored|fixed|implemented))\b"
)
PAT_STRICT_XXX = r"\bXXX\b"
PAT_IMPLICIT = (
    r"\bfor now\b|\bplaceholder (?:implementation|for|until|value|logic)\b"
    r"|\bin a (?:real|production|full)[ -](?:implementation|app|application|world|scenario|system|environment)\b"
    r"|\bsimplified (?:version|implementation|approach|logic)\b|\bnot (?:yet )?(?:implemented|supported yet)\b"
    r"|\b(?:mock|stub|dummy|basic|naive) implementation\b|\bin production,? (?:this|you|we|use)\b"
)
PAT_BROAD = (
    r"\b(?:for simplicity|to keep (?:it|this) simple|in the future|"
    r"will be (?:added|implemented|replaced|updated|removed)|"
    r"can be (?:improved|optimized|refactored|extended)|"
    r"should be (?:improved|optimized|revisited)|"
    r"temp(?:orary)?\b|fallback\b|caveat\b|limitation\b|hardcoded\b|"
    r"magic number|needs? (?:more )?work|revisit later|good enough for)\b"
)
PAT_MERGE = r"^\s*merge (branch|remote|pull|main|master|upstream|commit|tag)\b"
PAT_BOT = r"\[bot\]$|-bot$|^dependabot|^renovate|^github-actions|^web-flow$"

RX_STRICT = re.compile(PAT_STRICT_CI + r"|\b(?-i:XXX)\b", re.I)
RX_IMPLICIT = re.compile(PAT_IMPLICIT, re.I)
RX_BROAD = re.compile(PAT_BROAD, re.I)
RX_LINT = re.compile(
    r"#\s*noqa\b|#\s*type:\s*ignore\b|@SuppressWarnings\b|eslint-disable\b|"
    r"@ts-ignore\b|@ts-expect-error\b|#\[allow\(|//\s*nolint\b|pylint:\s*disable", re.I)
RX_MERGE = re.compile(PAT_MERGE, re.I)
RX_BOT_AUTHOR = re.compile(PAT_BOT, re.I)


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


def file_style(path: str):
    if not isinstance(path, str):
        return None
    base = path.rsplit("/", 1)[-1].lower()
    if base.startswith(("dockerfile", "makefile")):
        return "hash"
    ext = base.rsplit(".", 1)[-1] if "." in base else ""
    if ext in C_EXT:
        return "c"
    if ext in HASH_EXT:
        return "hash"
    return None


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


def scan_patch_chunk(args):
    out = []
    for repo, num, path, patch in args:
        if not isinstance(patch, str) or not patch:
            continue
        style = file_style(path)
        if style is None:
            continue
        added = n_comm = n_strict = n_imp = n_broad = n_lint = 0
        in_block = False
        cur = []
        for line in patch.split("\n"):
            tag, body = line[:1], line[1:]
            if line.startswith("@@"):
                in_block = False
                if cur:
                    txt = "\n".join(cur)
                    n_comm += 1
                    s = bool(RX_STRICT.search(txt))
                    im = (not s) and bool(RX_IMPLICIT.search(txt))
                    br = (not s) and (not im) and bool(RX_BROAD.search(txt))
                    n_strict += int(s); n_imp += int(im); n_broad += int(br)
                    cur = []
                continue
            if tag == "-":
                continue
            if tag == "+":
                if body.strip():
                    added += 1
                if RX_LINT.search(body):
                    n_lint += 1
                c, in_block = comment_of(body, style, in_block)
                if c:
                    cur.append(c)
                    continue
            else:
                _, in_block = comment_of(body, style, in_block)
            if cur:
                txt = "\n".join(cur)
                n_comm += 1
                s = bool(RX_STRICT.search(txt))
                im = (not s) and bool(RX_IMPLICIT.search(txt))
                br = (not s) and (not im) and bool(RX_BROAD.search(txt))
                n_strict += int(s); n_imp += int(im); n_broad += int(br)
                cur = []
        if cur:
            txt = "\n".join(cur)
            n_comm += 1
            s = bool(RX_STRICT.search(txt))
            im = (not s) and bool(RX_IMPLICIT.search(txt))
            br = (not s) and (not im) and bool(RX_BROAD.search(txt))
            n_strict += int(s); n_imp += int(im); n_broad += int(br)
        out.append((repo, num, added, n_comm, n_strict, n_imp, n_broad, n_lint))
    return out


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
        "ai_n": ai_n,
        "ai_pos": ai_k,
        "ai_pct": rd(100 * ai_k / ai_n) if ai_n else 0.0,
        "ai_ci": wilson_ci(ai_k, ai_n),
        "human_n": hu_n,
        "human_pos": hu_k,
        "human_pct": rd(100 * hu_k / hu_n) if hu_n else 0.0,
        "human_ci": wilson_ci(hu_k, hu_n),
        "crude_or": rd(T.oddsratio),
        "crude_ci": [rd(T.oddsratio_confint()[0]), rd(T.oddsratio_confint()[1])],
        "crude_p": float(f"{chi[1]:.4g}"),
        "mh_within_repo_or": mh_or,
        "mh_ci": [mh_lo, mh_hi],
        "mh_p": mh_p,
        "mh_informative_repos": int(len(tabs)),
    }


def clustered_glm(df: pd.DataFrame, formula: str, terms: List[str], family=None, cluster_col: str = "repo_name") -> Dict:
    if family is None:
        family = sm.families.Binomial()
    d = df.dropna(subset=[cluster_col]).copy()
    groups = pd.factorize(d[cluster_col])[0]
    fit = smf.glm(formula, data=d, family=family).fit(
        cov_type="cluster", cov_kwds={"groups": groups}
    )
    out = {"n": int(fit.nobs), "n_clusters": int(d[cluster_col].nunique()), "terms": {}}
    is_bin = isinstance(family, sm.families.Binomial)
    for t in terms:
        if t not in fit.params.index:
            continue
        lo, hi = fit.conf_int().loc[t]
        coef = float(fit.params[t])
        entry = {"coef": rd(coef), "p": float(f"{fit.pvalues[t]:.4g}")}
        if is_bin:
            entry["or"] = rd(np.exp(coef))
            entry["ci"] = [rd(np.exp(lo)), rd(np.exp(hi))]
        else:
            entry["pct_change"] = rd(100 * (np.exp(coef) - 1.0))
            entry["ci_coef"] = [rd(lo), rd(hi)]
        out["terms"][t] = entry
    return out


def arrow_scan_text(txt: pa.Array) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast C++ RE2 scan over Arrow string/large_string array (mutually exclusive tiers)."""
    s1 = pc.match_substring_regex(txt, PAT_STRICT_CI, ignore_case=True)
    s2 = pc.match_substring_regex(txt, PAT_STRICT_XXX, ignore_case=False)
    s_arr = pc.or_(s1, s2).to_numpy(zero_copy_only=False).astype(bool)
    im_raw = pc.match_substring_regex(txt, PAT_IMPLICIT, ignore_case=True).to_numpy(zero_copy_only=False).astype(bool)
    br_raw = pc.match_substring_regex(txt, PAT_BROAD, ignore_case=True).to_numpy(zero_copy_only=False).astype(bool)
    im_arr = im_raw & (~s_arr)
    br_arr = br_raw & (~s_arr) & (~im_arr)
    w_arr = pc.count_substring_regex(txt, r"\S+").to_numpy(zero_copy_only=False).astype(np.int32)
    return w_arr, s_arr.astype(np.int8), im_arr.astype(np.int8), br_arr.astype(np.int8)


def stream_pr_file(path: Path, v4_ids: set, filter_bots: bool) -> Tuple[pd.DataFrame, int, int]:
    """Stream PR parquet in 100k-row batches using C++ RE2; discard text immediately!"""
    pf = pq.ParquetFile(path)
    cols = ["id", "number", "title", "body", "user", "created_at", "merged_at", "repo_name", "is_agent", "agent"]
    v4_pa = pa.array(list(v4_ids), type=pa.int64())
    dfs = []
    n_ov = 0
    n_bots = 0
    t_start = time.time()
    for bi, batch in enumerate(pf.iter_batches(batch_size=100_000, columns=cols)):
        id_col = pc.cast(batch["id"], pa.int64())
        ov_mask = pc.is_in(id_col, value_set=v4_pa)
        n_ov += int(pc.sum(ov_mask).as_py() or 0)
        keep_mask = pc.invert(ov_mask)
        if filter_bots:
            user_str = pc.fill_null(pc.cast(batch["user"], pa.large_string()), "")
            bot_mask = pc.match_substring_regex(user_str, PAT_BOT, ignore_case=True)
            bot_unseen = pc.and_(keep_mask, bot_mask)
            n_bots += int(pc.sum(bot_unseen).as_py() or 0)
            keep_mask = pc.and_(keep_mask, pc.invert(bot_mask))
        batch = batch.filter(keep_mask)
        if len(batch) == 0:
            continue
        title = pc.fill_null(pc.cast(batch["title"], pa.large_string()), "")
        body = pc.utf8_slice_codeunits(pc.fill_null(pc.cast(batch["body"], pa.large_string()), ""), 0, 4000)
        txt = pc.binary_join_element_wise(title, body, pa.scalar("\n", type=pa.large_string()))
        w, s, im, br = arrow_scan_text(txt)
        dfs.append(pd.DataFrame({
            "id": batch["id"].to_numpy(zero_copy_only=False),
            "number": batch["number"].to_numpy(zero_copy_only=False),
            "repo_name": batch["repo_name"].to_pandas().values,
            "is_ai": batch["is_agent"].to_numpy(zero_copy_only=False).astype(np.int8),
            "agent": batch["agent"].to_pandas().values,
            "created_at": pc.fill_null(pc.cast(batch["created_at"], pa.string()), "").to_pandas().values,
            "merged": pc.is_valid(batch["merged_at"]).to_numpy(zero_copy_only=False).astype(np.int8),
            "n_words": w,
            "pr_strict": s,
            "pr_implicit": im,
            "pr_broad": br,
        }))
        if (bi + 1) % 4 == 0:
            print(f"       {path.name}: batch {bi+1} done ({time.time()-t_start:.1f}s)", flush=True)
    return pd.concat(dfs, ignore_index=True), n_ov, n_bots


def main():
    t0 = time.time()
    print("[10] Loading AIDev v4 PR IDs...", flush=True)
    v4_ids = set(pd.read_parquet(RAW_V4 / "pull_request.parquet", columns=["id"])["id"].tolist())

    # =========================================================================
    # STREAM ALL PR METADATA + PR DESCRIPTION FLAGS (<400 MB RAM!)
    # =========================================================================
    print("[10] Streaming agent_pull_requests & human_pull_requests (Part B1)...", flush=True)
    ag, n_ov_ag, _ = stream_pr_file(RAW_AG / "agent_pull_requests.parquet", v4_ids, filter_bots=False)
    hu, n_ov_hu, n_hu_bots = stream_pr_file(RAW_AG / "human_pull_requests.parquet", v4_ids, filter_bots=True)
    prs = pd.concat([ag, hu], ignore_index=True)
    prs["post_v4"] = (prs["created_at"] >= "2025-11-01").astype(np.int8)
    prs["log_words"] = np.log1p(prs["n_words"])
    shared_repos = set(ag["repo_name"]) & set(hu["repo_name"])
    date_min, date_max = str(prs["created_at"].min()), str(prs["created_at"].max())
    del ag, hu
    gc.collect()
    print(
        f"     Streamed {len(prs):,} clean PRs in {time.time()-t0:.1f}s "
        f"(AI={int(prs['is_ai'].sum()):,}, Pure-Human={int((prs['is_ai']==0).sum()):,}, "
        f"Shared repos={len(shared_repos):,}, excl. {n_ov_ag}+{n_ov_hu} v4 overlaps & {n_hu_bots:,} bots)",
        flush=True,
    )

    prs_paired = prs[prs["repo_name"].isin(shared_repos)].reset_index(drop=True)
    rng = np.random.default_rng(42)
    idx_ai_pr = np.where(prs_paired["is_ai"].values == 1)[0]
    idx_hu_pr = np.where(prs_paired["is_ai"].values == 0)[0]
    pick_pr = np.concatenate([
        rng.choice(idx_ai_pr, size=min(150_000, len(idx_ai_pr)), replace=False),
        rng.choice(idx_hu_pr, size=min(150_000, len(idx_hu_pr)), replace=False),
    ])
    prs_sub = prs_paired.iloc[pick_pr].copy()

    part_b1 = {
        "n_total_prs": int(len(prs_paired)),
        "n_ai_prs": int(prs_paired["is_ai"].sum()),
        "n_pure_human_prs": int((prs_paired["is_ai"] == 0).sum()),
        "n_paired_repos": int(len(shared_repos)),
        "median_words": {
            "ai": rd(prs_paired[prs_paired["is_ai"] == 1]["n_words"].median()),
            "human": rd(prs_paired[prs_paired["is_ai"] == 0]["n_words"].median()),
        },
        "mh_and_crude": {k: mh_and_crude_or(prs_paired, "is_ai", "pr_" + k) for k in ["strict", "implicit", "broad"]},
        "adjusted_logit_len_time": {k: clustered_glm(prs_sub, f"pr_{k} ~ is_ai + log_words + post_v4", ["is_ai"]) for k in ["strict", "implicit", "broad"]},
        "post_aidev_v4_mh": {k: mh_and_crude_or(prs_paired[prs_paired["post_v4"] == 1], "is_ai", "pr_" + k) for k in ["strict", "implicit", "broad"]},
        "by_agent_raw": {
            ag_name: {
                "n": int(len(g)),
                "strict_pct": rd(100 * g["pr_strict"].mean()),
                "implicit_pct": rd(100 * g["pr_implicit"].mean()),
                "broad_pct": rd(100 * g["pr_broad"].mean()),
            }
            for ag_name, g in prs_paired.groupby("agent")
        },
    }
    del prs_sub
    print(
        f"     [Part B1 PR Descriptions (n={len(prs_paired):,})] "
        f"Explicit MH={part_b1['mh_and_crude']['strict']['mh_within_repo_or']} (len-adj aOR={part_b1['adjusted_logit_len_time']['strict']['terms']['is_ai']['or']}), "
        f"Implicit MH={part_b1['mh_and_crude']['implicit']['mh_within_repo_or']} (len-adj aOR={part_b1['adjusted_logit_len_time']['implicit']['terms']['is_ai']['or']}), "
        f"Broad MH={part_b1['mh_and_crude']['broad']['mh_within_repo_or']} (len-adj aOR={part_b1['adjusted_logit_len_time']['broad']['terms']['is_ai']['or']})",
        flush=True,
    )

    # =========================================================================
    # PART A & D: PURE-HUMAN VS AI RAW CODE DIFFS + TEST QUALITY
    # =========================================================================
    print(f"\n[10] Part A & D: Mining raw test-file code diffs (t={time.time()-t0:.1f}s)...", flush=True)
    tp = pd.read_parquet(RAW_AG / "pr_test_patches.parquet", columns=["repo_name", "number", "path", "patch"])
    tq = pd.read_parquet(RAW_AG / "pr_test_quality.parquet")
    pr_meta_small = prs[["id", "repo_name", "number", "agent", "is_ai", "post_v4"]].drop_duplicates(["repo_name", "number"])
    tq = tq.merge(pr_meta_small, on=["repo_name", "number"], how="inner")
    tq = tq[tq["is_agent"].astype(int) == tq["is_ai"]].copy()

    valid_keys = set(zip(tq["repo_name"], tq["number"]))
    tp_filt = tp[list(map(valid_keys.__contains__, zip(tp["repo_name"], tp["number"])))].copy()
    rows_iter = list(zip(tp_filt["repo_name"], tp_filt["number"], tp_filt["path"], tp_filt["patch"]))
    chunks = [rows_iter[i::WORKERS] for i in range(WORKERS)]
    del tp, tp_filt
    with Pool(WORKERS) as pool:
        res_chunks = pool.map(scan_patch_chunk, chunks)
    flat = [x for ch in res_chunks for x in ch]
    del rows_iter, chunks, res_chunks
    df_patch = pd.DataFrame(flat, columns=["repo_name", "number", "added_lines", "n_comments", "n_strict", "n_implicit", "n_broad", "n_lint"])
    pr_patch_agg = df_patch.groupby(["repo_name", "number"], as_index=False).sum()

    tq_m = tq.merge(pr_patch_agg, on=["repo_name", "number"], how="left")
    for c in ["added_lines", "n_comments", "n_strict", "n_implicit", "n_broad", "n_lint"]:
        tq_m[c] = tq_m[c].fillna(0).astype(int)
    tq_m = tq_m[tq_m["added_lines"] > 0].copy()
    for c in ["strict", "implicit", "broad", "lint"]:
        tq_m["has_" + c] = (tq_m["n_" + c] > 0).astype(int)
    tq_m["has_exp_or_imp"] = ((tq_m["has_strict"] == 1) | (tq_m["has_implicit"] == 1)).astype(int)
    tq_m["log_added"] = np.log1p(tq_m["added_lines"])
    tq_m["log_files"] = np.log1p(tq_m["n_test_files"])
    tq_m["log_comments"] = np.log1p(tq_m["n_comments"])
    top_langs = tq_m["language"].value_counts()
    tq_m["lang2"] = tq_m["language"].where(tq_m["language"].map(top_langs) >= 200, "Other")

    part_a = {
        "n_prs": int(len(tq_m)),
        "n_ai_prs": int(tq_m["is_ai"].sum()),
        "n_pure_human_prs": int((tq_m["is_ai"] == 0).sum()),
        "n_repos": int(tq_m["repo_name"].nunique()),
        "n_raw_diffs_parsed": int(len(df_patch)),
        "total_comment_blocks": int(tq_m["n_comments"].sum()),
        "mh_and_crude": {k: mh_and_crude_or(tq_m, "is_ai", "has_" + k) for k in ["strict", "implicit", "exp_or_imp", "broad", "lint"]},
        "adjusted_logit": {k: clustered_glm(tq_m, f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + post_v4", ["is_ai"]) for k in ["strict", "implicit", "exp_or_imp", "broad", "lint"]},
        "adjusted_logit_plus_comments": {k: clustered_glm(tq_m, f"has_{k} ~ is_ai + log_added + log_files + C(lang2) + post_v4 + log_comments", ["is_ai"]) for k in ["strict", "implicit"]},
        "post_aidev_v4_2025Nov_to_2026Feb": {
            "n_prs": int((tq_m["post_v4"] == 1).sum()),
            "strict": clustered_glm(tq_m[tq_m["post_v4"] == 1], "has_strict ~ is_ai + log_added + log_files + C(lang2)", ["is_ai"]),
            "implicit": clustered_glm(tq_m[tq_m["post_v4"] == 1], "has_implicit ~ is_ai + log_added + log_files + C(lang2)", ["is_ai"]),
        },
        "by_agent_adjusted": {},
    }
    for k in ["strict", "implicit"]:
        fit_ag = clustered_glm(
            tq_m,
            f"has_{k} ~ C(agent, Treatment('human')) + log_added + log_files + C(lang2) + post_v4",
            [f"C(agent, Treatment('human'))[T.{a}]" for a in ["Claude_Code", "Cursor", "Copilot", "Devin"]],
        )
        part_a["by_agent_adjusted"][k] = {
            a: fit_ag["terms"].get(f"C(agent, Treatment('human'))[T.{a}]")
            for a in ["Claude_Code", "Cursor", "Copilot", "Devin"]
        }
    print(
        f"     [Part A Pure-Human Diffs (n={len(tq_m):,})] Explicit aOR={part_a['adjusted_logit']['strict']['terms']['is_ai']['or']} "
        f"(2026 aOR={part_a['post_aidev_v4_2025Nov_to_2026Feb']['strict']['terms']['is_ai']['or']}), "
        f"Implicit aOR={part_a['adjusted_logit']['implicit']['terms']['is_ai']['or']} "
        f"(2026 aOR={part_a['post_aidev_v4_2025Nov_to_2026Feb']['implicit']['terms']['is_ai']['or']}), "
        f"Lint Ctrl aOR={part_a['adjusted_logit']['lint']['terms']['is_ai']['or']}",
        flush=True,
    )

    tq_m["zero_assert"] = (tq_m["assertion_count"] == 0).astype(int)
    tq_m["trivial_i"] = tq_m["trivial"].astype(int)
    tq_m["specific_i"] = tq_m["specific"].astype(int)
    tq_m["relevant_i"] = tq_m["relevant"].astype(int)
    tq_m["rejected_i"] = tq_m["rejected"].astype(int)
    tq_m["satd_cat"] = np.where(
        (tq_m["has_strict"] == 1) & (tq_m["has_implicit"] == 1), "both",
        np.where(tq_m["has_strict"] == 1, "explicit_only",
                 np.where(tq_m["has_implicit"] == 1, "implicit_only", "none"))
    )

    def summarize_tq(sub_df: pd.DataFrame) -> Dict:
        res = {"n": int(len(sub_df)), "by_satd_cat": {}, "adjusted_models": {}}
        for cat in ["none", "explicit_only", "implicit_only", "both"]:
            g = sub_df[sub_df["satd_cat"] == cat]
            n = int(len(g))
            res["by_satd_cat"][cat] = {
                "n": n,
                "trivial_pct": rd(100 * g["trivial_i"].mean()) if n else 0.0,
                "zero_assert_pct": rd(100 * g["zero_assert"].mean()) if n else 0.0,
                "median_assertions": rd(g["assertion_count"].median()) if n else 0.0,
                "specific_pct": rd(100 * g["specific_i"].mean()) if n else 0.0,
                "relevant_pct": rd(100 * g["relevant_i"].mean()) if n else 0.0,
                "rejected_pct": rd(100 * g["rejected_i"].mean()) if n else 0.0,
            }
        for outcome in ["trivial_i", "zero_assert", "specific_i", "rejected_i"]:
            res["adjusted_models"][outcome] = clustered_glm(
                sub_df,
                f"{outcome} ~ has_strict + has_implicit + log_added + log_files + C(lang2) + C(parser_tier)",
                ["has_strict", "has_implicit"],
            )
        return res

    part_d = {
        "ai_prs_only": summarize_tq(tq_m[tq_m["is_ai"] == 1]),
        "all_prs_with_is_ai_ctrl": {
            outcome: clustered_glm(
                tq_m,
                f"{outcome} ~ is_ai + has_strict + has_implicit + log_added + log_files + C(lang2) + C(parser_tier)",
                ["is_ai", "has_strict", "has_implicit"],
            )
            for outcome in ["trivial_i", "zero_assert", "specific_i", "rejected_i"]
        },
        "ast_tier_only_n": int((tq_m["parser_tier"] == "ast").sum()),
    }

    # =========================================================================
    # PART C: GRAPHQL HUMAN REVIEW-DEPTH BLINDNESS (334,039 PRs)
    # =========================================================================
    print(f"\n[10] Part C: Analyzing GraphQL review-depth records (t={time.time()-t0:.1f}s)...", flush=True)
    rc = pd.read_parquet(RAW_AG / "pr_review_comments.parquet")
    rc_m = rc.merge(
        prs_paired[["repo_name", "number", "is_ai", "agent", "post_v4", "pr_strict", "pr_implicit", "pr_broad", "log_words"]],
        on=["repo_name", "number"],
        how="inner",
    )
    rc_m = rc_m.merge(
        tq_m[["repo_name", "number", "has_strict", "has_implicit"]].rename(
            columns={"has_strict": "code_strict", "has_implicit": "code_implicit"}
        ),
        on=["repo_name", "number"],
        how="left",
    )
    rc_m["log_add"] = np.log1p(rc_m["additions"].clip(lower=0))
    rc_m["log_files"] = np.log1p(rc_m["changed_files"].clip(lower=0))
    rc_m["has_review"] = (rc_m["n_reviews"] > 0).astype(int)
    rc_m["has_thread"] = (rc_m["n_review_threads"] > 0).astype(int)
    rc_m["merged_i"] = rc_m["merged"].astype(int)

    rc_ai = rc_m[rc_m["is_ai"] == 1].copy()
    rc_ai["pr_cat"] = np.where(
        (rc_ai["pr_strict"] == 1) & (rc_ai["pr_implicit"] == 1), "both",
        np.where(rc_ai["pr_strict"] == 1, "explicit_only",
                 np.where(rc_ai["pr_implicit"] == 1, "implicit_only", "none"))
    )
    rc_ai_code = rc_ai[rc_ai["code_strict"].notna()].copy()
    rc_ai_code["code_cat"] = np.where(
        (rc_ai_code["code_strict"] == 1) & (rc_ai_code["code_implicit"] == 1), "both",
        np.where(rc_ai_code["code_strict"] == 1, "explicit_only",
                 np.where(rc_ai_code["code_implicit"] == 1, "implicit_only", "none"))
    )

    def summarize_review_cat(df_sub: pd.DataFrame, cat_col: str) -> Dict:
        out = {"n": int(len(df_sub)), "by_cat": {}}
        for c in ["none", "explicit_only", "implicit_only", "both"]:
            g = df_sub[df_sub[cat_col] == c]
            n = int(len(g))
            out["by_cat"][c] = {
                "n": n,
                "has_review_pct": rd(100 * g["has_review"].mean()) if n else 0.0,
                "has_thread_pct": rd(100 * g["has_thread"].mean()) if n else 0.0,
                "mean_threads": rd(g["n_review_threads"].mean()) if n else 0.0,
                "mean_participants": rd(g["n_participants"].mean()) if n else 0.0,
                "merged_pct": rd(100 * g["merged_i"].mean()) if n else 0.0,
            }
        pair = df_sub[df_sub[cat_col].isin(["explicit_only", "implicit_only"])].copy()
        pair["is_imp_only"] = (pair[cat_col] == "implicit_only").astype(int)
        if len(pair) >= 30 and pair["is_imp_only"].nunique() == 2:
            out["implicit_only_vs_explicit_only_adj"] = {
                "has_review": clustered_glm(pair, "has_review ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
                "has_thread": clustered_glm(pair, "has_thread ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
                "merged": clustered_glm(pair, "merged_i ~ is_imp_only + log_add + log_files + C(agent)", ["is_imp_only"]),
            }
        return out

    part_c = {
        "n_matched_prs": int(len(rc_m)),
        "n_ai_prs": int(rc_m["is_ai"].sum()),
        "n_pure_human_prs": int((rc_m["is_ai"] == 0).sum()),
        "ai_vs_pure_human_review_depth": {
            "has_review": clustered_glm(rc_m, "has_review ~ is_ai + log_add + log_files + post_v4", ["is_ai"]),
            "has_thread": clustered_glm(rc_m, "has_thread ~ is_ai + log_add + log_files + post_v4", ["is_ai"]),
            "merged": clustered_glm(rc_m, "merged_i ~ is_ai + log_add + log_files + post_v4", ["is_ai"]),
        },
        "ai_pr_description_satd_review_depth": summarize_review_cat(rc_ai, "pr_cat"),
        "ai_code_patch_satd_review_depth": summarize_review_cat(rc_ai_code, "code_cat"),
    }
    print(
        f"     [Part C GraphQL Review Depth (n={len(rc_m):,})] "
        f"AI vs Human has_review aOR={part_c['ai_vs_pure_human_review_depth']['has_review']['terms']['is_ai']['or']}, "
        f"PR-body imp vs exp has_review aOR={part_c['ai_pr_description_satd_review_depth'].get('implicit_only_vs_explicit_only_adj',{}).get('has_review',{}).get('terms',{}).get('is_imp_only',{}).get('or')}, "
        f"has_thread aOR={part_c['ai_pr_description_satd_review_depth'].get('implicit_only_vs_explicit_only_adj',{}).get('has_thread',{}).get('terms',{}).get('is_imp_only',{}).get('or')}",
        flush=True,
    )

    # =========================================================================
    # PART B2: STREAM COMMIT MESSAGES (6.74M commits in 200k batches, <400 MB RAM!)
    # =========================================================================
    print(f"\n[10] Part B2: Streaming 6.74M commit messages (t={time.time()-t0:.1f}s)...", flush=True)
    pr_map_df = prs_paired[["id", "repo_name", "is_ai", "agent", "post_v4"]].drop_duplicates("id")
    # Build fast lookup dicts keyed by pr_id
    repo_cat, repo_uniques = pd.factorize(pr_map_df["repo_name"])
    agent_cat, agent_uniques = pd.factorize(pr_map_df["agent"])
    pr_lookup = pd.DataFrame({
        "pr_id": pr_map_df["id"].values,
        "repo_code": repo_cat.astype(np.int32),
        "is_ai": pr_map_df["is_ai"].values.astype(np.int8),
        "agent_code": agent_cat.astype(np.int8),
        "post_v4": pr_map_df["post_v4"].values.astype(np.int8),
    }).set_index("pr_id")
    valid_pr_pa = pa.array(pr_lookup.index.values, type=pa.int64())

    pf_cm = pq.ParquetFile(RAW_AG / "pr_commits.parquet")
    cm_parts = []
    t_cm = time.time()
    for bi, batch in enumerate(pf_cm.iter_batches(batch_size=300_000, columns=["pr_id", "message"])):
        pr_id_col = pc.cast(batch["pr_id"], pa.int64())
        in_pr = pc.is_in(pr_id_col, value_set=valid_pr_pa)
        batch = batch.filter(in_pr)
        if len(batch) == 0:
            continue
        msg_raw = pc.fill_null(pc.cast(batch["message"], pa.large_string()), "")
        long_ok = pc.greater_equal(pc.utf8_length(msg_raw), 10)
        not_merge = pc.invert(pc.match_substring_regex(msg_raw, PAT_MERGE, ignore_case=True))
        keep = pc.and_(long_ok, not_merge)
        batch = batch.filter(keep)
        if len(batch) == 0:
            continue
        msg_short = pc.utf8_slice_codeunits(pc.fill_null(pc.cast(batch["message"], pa.large_string()), ""), 0, 2000)
        wa, sa, ia, ba = arrow_scan_text(msg_short)
        cm_parts.append(pd.DataFrame({
            "pr_id": batch["pr_id"].to_numpy(zero_copy_only=False),
            "n_words": wa,
            "cm_strict": sa,
            "cm_implicit": ia,
            "cm_broad": ba,
        }))
        if (bi + 1) % 5 == 0:
            print(f"       pr_commits.parquet: batch {bi+1} done ({time.time()-t_cm:.1f}s)", flush=True)
    cm = pd.concat(cm_parts, ignore_index=True)
    del cm_parts
    cm = cm.join(pr_lookup, on="pr_id", how="inner")
    cm["repo_name"] = repo_uniques[cm["repo_code"].values]
    cm["agent"] = agent_uniques[cm["agent_code"].values]
    cm["log_words"] = np.log1p(cm["n_words"])

    part_b2 = {
        "n_clean_commits": int(len(cm)),
        "n_ai_commits": int(cm["is_ai"].sum()),
        "n_pure_human_commits": int((cm["is_ai"] == 0).sum()),
        "n_repos": int(cm["repo_code"].nunique()),
        "median_words": {
            "ai": rd(cm[cm["is_ai"] == 1]["n_words"].median()),
            "human": rd(cm[cm["is_ai"] == 0]["n_words"].median()),
        },
        "mh_and_crude": {k: mh_and_crude_or(cm, "is_ai", "cm_" + k, strata_col="repo_code") for k in ["strict", "implicit", "broad"]},
        "post_aidev_v4_mh": {k: mh_and_crude_or(cm[cm["post_v4"] == 1], "is_ai", "cm_" + k, strata_col="repo_code") for k in ["strict", "implicit", "broad"]},
        "by_agent_raw": {
            ag_name: {
                "n": int(len(g)),
                "strict_pct": rd(100 * g["cm_strict"].mean()),
                "implicit_pct": rd(100 * g["cm_implicit"].mean()),
                "broad_pct": rd(100 * g["cm_broad"].mean()),
            }
            for ag_name, g in cm.groupby("agent")
        },
    }
    idx_ai = np.where(cm["is_ai"].values == 1)[0]
    idx_hu = np.where(cm["is_ai"].values == 0)[0]
    pick = np.concatenate([
        rng.choice(idx_ai, size=min(150_000, len(idx_ai)), replace=False),
        rng.choice(idx_hu, size=min(150_000, len(idx_hu)), replace=False),
    ])
    cm_sub = cm.iloc[pick].copy()
    part_b2["adjusted_logit_len_time"] = {
        k: clustered_glm(cm_sub, f"cm_{k} ~ is_ai + log_words + post_v4", ["is_ai"], cluster_col="repo_code")
        for k in ["strict", "implicit", "broad"]
    }
    print(
        f"     [Part B2 Commit Messages (n={len(cm):,})] "
        f"Explicit MH={part_b2['mh_and_crude']['strict']['mh_within_repo_or']} (len-adj aOR={part_b2['adjusted_logit_len_time']['strict']['terms']['is_ai']['or']}), "
        f"Implicit MH={part_b2['mh_and_crude']['implicit']['mh_within_repo_or']} (len-adj aOR={part_b2['adjusted_logit_len_time']['implicit']['terms']['is_ai']['or']}), "
        f"Broad MH={part_b2['mh_and_crude']['broad']['mh_within_repo_or']} (len-adj aOR={part_b2['adjusted_logit_len_time']['broad']['terms']['is_ai']['or']})",
        flush=True,
    )

    payload = {
        "metadata": {
            "dataset": "mabujadallah/GitHub-Agentic-PR-Dataset (CC-BY-4.0)",
            "aidev_v4_overlaps_removed": {"agent_prs": n_ov_ag, "human_prs": n_ov_hu},
            "human_bot_prs_removed": n_hu_bots,
            "date_range": {"min": date_min, "max": date_max},
            "runtime_sec": rd(time.time() - t0, 1),
        },
        "part_a_pure_human_vs_ai_code_diffs": part_a,
        "part_b1_pr_descriptions": part_b1,
        "part_b2_commit_messages": part_b2,
        "part_c_graphql_review_depth": part_c,
        "part_d_test_quality_grounding": part_d,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[10] Saved {OUT_JSON} cleanly in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
