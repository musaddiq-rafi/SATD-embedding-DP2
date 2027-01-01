# Hidden in Plain Sight: Implicit Self-Admitted Technical Debt in AI-Agent Code

Complete empirical study, leakage audit, Marker-Invariant Debt Extraction (**MIDE**) pipeline, blind two-rater human validation package, Kaggle GPU companion notebook, and compiled IEEEtran conference manuscript (`paper/main.pdf`).

> **Reproducibility Ledger:** See [`RESEARCH_LOG.md`](RESEARCH_LOG.md) for the full chronological record of environment setup, data provenance, every script executed, snags encountered and resolved, and verified quantitative findings.

---

## Directory Map

```
research/implicit_ai_satd/
├── README.md                              # This guide
├── RESEARCH_LOG.md                        # Chronological lab log & reproducibility ledger
├── requirements_lock.txt                  # Exact pinned Python packages (59 packages)
├── reproduce_all.sh                       # End-to-end reproduction pipeline (steps 01–11 + PDF)
├── data/
│   ├── raw/aidev_v4/                      # 7 AIDev v4 parquet tables (1.5 GB, gitignored)
│   ├── raw/agentic_pr/                    # 6 GitHub-Agentic-PR-Dataset parquets (1.7 GB, CC-BY-4.0, gitignored)
│   ├── external/sutoyo/                   # 4 Sutoyo SATDAUG artifact CSVs (15 MB)
│   ├── external/brahmi/                   # 4 Brahmi et al. (MSR 2026) Excel files (760 KB, gitignored)
│   ├── external/keywords_list.txt         # Xiao et al. 64-keyword reference list
│   └── processed/                         # Mined parquets & rg_shards (gitignored), unseeded_sample.csv, postmerge_survival.csv, agentic_pr_82gb_rg_indices.json
├── scripts/
│   ├── satd_common.py                     # Shared cleaning, grouping, embedding cache & metrics
│   ├── mide_helper.py                     # Reusable MIDE dual-branch model & feature extractor
│   ├── 01_mine_aidev_extended.py          # AIDev v4 patch mining + stripped-code context + 4k unseeded sample
│   ├── 02_statistical_models.py           # Clustered M1–M6 regressions, prod-only sensitivity & code shortcuts
│   ├── 03_reviewer_blindness.py           # Bot-filtered human review blindness & removal-lift study
│   ├── 04_postmerge_survival.py           # Live GitHub HEAD ~16-month post-merge survival audit (n=300)
│   ├── 05_leakage_audit.py                # 4-artifact Sutoyo paraphrase-sibling leakage audit
│   ├── 06_marker_invariant_pipeline.py    # 41-variant MIDE ablation, McNemar tests & 4-class Brahmi transfer
│   ├── 07_taxonomy_and_lexical.py         # Monroe Fightin' Words, 6 implicit archetypes & Brahmi out-of-taxonomy
│   ├── 08_diff_context_and_unseeded.py    # Zero-shot unseeded discovery (n=4,000) & MIDE+DiffCtx fusion
│   ├── 09_make_figures.py                 # Publication vector PDF + 300-DPI PNG figure generator
│   ├── 10_external_validation_agentic_pr.py # Pure-human external validation on 6 lightweight tables (PyArrow C++ RE2)
│   └── 11_stream_82gb_prod_diffs.py       # Footer-guided HTTP streaming of 82 GB pr_commit_details.parquet (374 paired repos)
├── results/
│   ├── empirical_results.json             # RQ1 & RQ3 (M1–M6, prod-only, shortcuts, in-PR survival)
│   ├── reviewer_blindness.json            # RQ2 (56,079 AI PRs, 88,310 human review records)
│   ├── postmerge_survival.json            # RQ3 (~16-month live GitHub HEAD audit, n=300)
│   ├── leakage_audit.json                 # RQ4 (4 artifacts × 5 models × 4 split regimes)
│   ├── pipeline_results.json              # RQ5 (41 MIDE ablations, McNemar tests, 4-class transfer)
│   ├── ablation_table.csv                 # Flat CSV of all 41 identification/MIDE variants
│   ├── diff_context_unseeded.json         # RQ1/RQ5 (4k unseeded OOD FPR check + DiffCtx fusion)
│   ├── external_validation.json           # Out-of-sample pure-human validation (40.8k test diffs, 1.35M PRs, 3.9M commits)
│   ├── external_82gb_prod_validation.json # 82 GB HTTP-streamed prod diffs (86.8k PRs / 375 repos, shortcuts, GraphQL, MIDE 2026)
│   ├── taxonomy_audit.json                # RQ1 (Monroe log-odds, archetypes, governance collapse, Brahmi 525)
│   ├── qualitative_examples.json          # 76 verbatim real comment examples with GitHub URLs
│   ├── literature_matrix.md               # Structured synthesis of verified references
│   └── figures/                           # Graphical abstract + Fig 1 overview + 5 data figures (PDF + 300-DPI PNG)
├── human_validation/
│   ├── rater_sheet_blind_v2.xlsx          # 240 stratified blinded comments + rubric + dropdowns (SHARE THIS)
│   ├── _ANSWER_KEY_DO_NOT_SHARE.csv       # Secret mapping key + SHA-256 integrity hashes (gitignored)
│   ├── build_rater_kit.py                 # Deterministic generator (seed=42)
│   ├── score_human_labels.py              # 1-command Cohen's κ, Gwet's AC1, Wilson CIs & LaTeX table generator
│   └── README.md                          # Rater instructions & scoring commands
├── notebooks/
│   └── kaggle_gpu_benchmark.ipynb         # Ready-to-run Kaggle T4 GPU companion (Qwen3-0.6B, BGE-M3, CodeBERT)
└── paper/
    ├── main.tex                           # Full IEEEtran conference manuscript (zero em/en-dashes)
    ├── references.bib                     # 37 independently web-verified BibTeX entries (0 warnings)
    ├── figures/                           # Fig 1 graphical overview (PNG) + 5 vector PDF data figures
    └── main.pdf                           # Compiled 13-page IEEEtran PDF (0 LaTeX/BibTeX errors)
```

---

## What Remains for the Authors Before Conference Submission

1. **Human Validation (Required, ~1–2 hours):**
   Give copies of `human_validation/rater_sheet_blind_v2.xlsx` to two independent raters (do **not** share `_ANSWER_KEY_DO_NOT_SHARE.csv`), then run:
   ```bash
   python human_validation/score_human_labels.py \
     --rater1 rater1_filled.xlsx --rater2 rater2_filled.xlsx \
     --key human_validation/_ANSWER_KEY_DO_NOT_SHARE.csv \
     --out human_validation/human_validation_results.json
   ```
   Paste the resulting Cohen's $\kappa$ and stratum precision Wilson 95% CIs into Section VI of `paper/main.tex`.
2. **Optional GPU Extension (~30 min on Kaggle T4 Free Tier):**
   Upload `notebooks/kaggle_gpu_benchmark.ipynb` to Kaggle (Accelerator: GPU T4, Internet: ON), click **Run All**, and merge the output `gpu_results.json` into Tables III and IV for `Qwen3-Embedding-0.6B`, `BGE-M3`, and fine-tuned `CodeBERT`.
3. **Review & Commit:**
   Review `paper/main.pdf` with your co-authors/supervisor; once approved, commit and push branch `rafi-research`.
