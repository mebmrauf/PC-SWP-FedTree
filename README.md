# RC-FedTree: Conformal-Certified Symbolic One-Shot Federated Tree Ensembles for IoT Intrusion Warning Systems

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for **RC-FedTree** (submission in preparation for *Elsevier Knowledge-Based Systems*): **19,221 logged evaluations** in **28 JSONL files** over **84,904,249 audited raw rows** from **10 public IDS benchmarks**: `Edge-IIoTset`, Engelen-2021 `CICIDS2017`, `ToN-IoT Network`, `CICIoT2023`, `UNSW-NB15`, `BoT-IoT (5%)`, `X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, and `CSE-CIC-IDS2018`.

The paper's main comparison, Byzantine, rule-list, sketch-attack, DP, and natural-day results come from one corrected rerun (`KB15a`, `KB15b`, `KB15c`; 4,548 records). It supersedes the matching older records, which are kept for reference.

## Code and Artifacts
- **`src/rc_fedtree_core.py`**: all methods in one module, with a single deployed configuration (`lambda = 0.5`, `delta = 0.01`).
- **`notebooks/KB15a..c`**: the rerun notebooks, built by `src/build_kb15.py`.
- **`src/generate_kb15_artifacts.py`**: builds the tables in `results/paper_tables_v4/` and figures A2 to A5. It stops if any dataset, seed, or cell is missing.
- **`src/per_alpha_significance.py`**: exact Wilcoxon tests with Hodges-Lehmann intervals and Holm correction, separately for each skew level (`--defended` for the defended variant).
- **`src/generate_10ds_novelty_artifacts.py`**: architecture diagram and graphical abstract. Its other outputs are the superseded `paper_tables_v3/` tables and older versions of figures A2 to A5, so run `generate_kb15_artifacts.py` after it.
- **`paper/`**: compiled manuscript and Supplementary Material.

## Main Results (10 Benchmarks, 3 Seeds, Mean 8-Class Macro-F1)

| Method | alpha = 0.5 | alpha = 0.1 |
|---|---|---|
| **RC-FedTree (1 round)** | 0.6812 | 0.6682 |
| RC-FedTree, defences on | 0.6717 | 0.6598 |
| FedTree-Hist (50 rounds) | 0.6803 | 0.6803 |
| Cyclic XGBoost | 0.6509 | 0.1776 |
| Equal averaging | 0.6428 | 0.5412 |
| Best neural baseline (Menon-LA) | 0.6615 | 0.4920 |

- **Severe skew (`alpha = 0.1`):** RC-FedTree beats all nine one-shot, cyclic, and neural baselines on every benchmark (Holm `p = 0.0195`).
- **Moderate skew (`alpha = 0.5`):** only the gains over `Equal`, `Coord. Median`, and `Trimmed-Mean` are significant.
- **50-round FedTree-Hist:** not significantly different from undefended RC-FedTree; significantly better than the defended version at `alpha = 0.1`.
- **Capture days as clients (`CSE-CIC-IDS2018`, `K = 10`):** 0.578, against 0.110 for naive pooling, which equals always predicting Benign.
- **Certified rule lists (Theorem 5), grown on client-held data:** 0.01% / 0.11% / 0.33% / 2.89% mean benign FPR at 0.1% / 0.5% / 1.0% / 5.0% targets, with 41% of flows escalated at the 1.0% target.
- **Byzantine clients:** the defences help under blunt spoofing (0.545 vs. 0.351 without them at `f = 3`) but not under stealth spoofing.
- **Sketch poisoning:** tail surgery cuts Auto-Block TPR from 79.1% to 5.0% despite L1 screening. The earlier Theorem 4B is withdrawn.
- **Drift:** online ACI holds 1.06% post-shift FPR, against 36.13% for a static threshold.
- **Differential privacy (negative result):** with no statistic fitted on private data, the DP forest reaches only 0.20 present-class F1 at `eps = 10`. The better scores in earlier versions were not private end to end and are withdrawn.

## License
MIT License. See [`LICENSE`](LICENSE).
