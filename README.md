# RC-FedTree: Conformal-Certified Symbolic One-Shot Federated Tree Ensembles for IoT Intrusion Warning Systems

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for **RC-FedTree** (submission in preparation for *Elsevier Knowledge-Based Systems*): **27,201 logged evaluations** in **32 JSONL files** over **84,904,249 audited raw rows** from **10 public IDS benchmarks**: `Edge-IIoTset`, Engelen-2021 `CICIDS2017`, `ToN-IoT Network`, `CICIoT2023`, `UNSW-NB15`, `BoT-IoT (5%)`, `X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, and `CSE-CIC-IDS2018`.

All results of the paper except pruning, the 4-benchmark sketch comparison, prior shift, LightGBM, and latency come from one final run (`KB16a` to `KB16d`; 7,980 records). It supersedes the matching older records, which are kept for reference.

## Code and Artifacts
- **`src/rc_fedtree_core.py`**: all methods in one module, with a single deployed configuration (`lambda = 0.5`, `delta = 0.01`).
- **`notebooks/KB16a..d`**: the final run, built by `src/build_kb16.py` (trees on 6 and 4 datasets, neural baselines on 6 and 4 datasets).
- **`src/generate_kb16_artifacts.py`**: builds the tables in `results/paper_tables_v5/` and figures A2 to A5. It stops if any dataset, seed, or cell is missing.
- **`src/per_alpha_significance.py`**: exact Wilcoxon tests with Hodges-Lehmann intervals and Holm correction, separately for each skew level (`--defended` for the defended variant).
- **`src/generate_10ds_novelty_artifacts.py`**: architecture diagram and graphical abstract. Its other outputs are the superseded `paper_tables_v3/` tables and older versions of figures A2 to A5, so run `generate_kb16_artifacts.py` after it.
- **`paper/`**: compiled manuscript and Supplementary Material.

## Main Results (10 Benchmarks, 3 Seeds, Mean 8-Class Macro-F1)

| Method | alpha = 0.5 | alpha = 0.1 |
|---|---|---|
| **RC-FedTree (1 round)** | 0.6815 | 0.6685 |
| RC-FedTree, defences on | 0.6718 | 0.6604 |
| FedTree-Hist (50 rounds, pooled rows) | 0.6799 | 0.6799 |
| Cyclic XGBoost | 0.6496 | 0.1700 |
| Equal averaging | 0.6447 | 0.5453 |
| Best neural baseline (Menon-LA) | 0.6625 | 0.4885 |

- **Severe skew (`alpha = 0.1`):** RC-FedTree beats all nine one-shot, cyclic, and neural baselines on every benchmark (Holm `p = 0.0195`).
- **Moderate skew (`alpha = 0.5`):** only the gains over uncalibrated pooling, FedLC, and MOON are significant.
- **50-round FedTree-Hist:** not significantly different from undefended RC-FedTree; significantly better than the defended version at `alpha = 0.1`.
- **Capture days as clients (`CSE-CIC-IDS2018`, `K = 10`):** 0.555, against 0.110 for naive pooling, 0.488 for the best neural baseline, and 0.683 for FedTree-Hist.
- **Certified rule lists (Theorem 5), grown on client-held data:** 0.03% / 0.13% / 0.37% / 3.06% mean benign FPR at 0.1% / 0.5% / 1.0% / 5.0% targets, with 41% of flows escalated at the 1.0% target. The cost-aware variant is cheaper than escalating everything on 9 of 10 benchmarks.
- **Byzantine clients:** the defences help under blunt spoofing (0.548 vs. 0.349 without them at `f = 3`) and change little under stealth spoofing.
- **Sketch poisoning:** an adaptive attack cuts Auto-Block TPR from 78.8% to 11.0% with L1 screening and from 70.2% to 16.3% with the published Rob-FCP.
- **Drift (synthetic score shift):** online ACI holds 1.09% post-shift FPR against 35.0% for a static threshold, but mean Auto-Block TPR falls to 58.9%.
- **Differential privacy (negative result):** the DP forest reaches 0.19 present-class F1 at `eps = 10` and 0.20 without any noise.

## License
MIT License. See [`LICENSE`](LICENSE).
