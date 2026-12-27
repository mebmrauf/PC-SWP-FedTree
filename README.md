# RC-FedTree: Knowledge-Distilled, Risk-Controlled, and Byte-Budgeted One-Shot Federated Tree Ensembles for IoT Intrusion Warning Systems

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for **RC-FedTree** (*Elsevier Knowledge-Based Systems* submission), comprising **11,709 clean logged evaluations** (`7,449` deduplicated legacy 4-benchmark records + `4,260` unified 6-benchmark records) across **75,603,636 audited raw rows** from **Edge-IIoTset**, **Engelen-2021 Improved CICIDS2017**, **ToN-IoT Network**, **CICIoT2023**, **UNSW-NB15**, and **BoT-IoT (5%)**.

## Core Code & Artifacts
- **`src/rc_fedtree_core.py`**: Unified single-source-of-truth core module (Eq. 1, column-normalized Eq. 2, `SoleHolderGuard`, incremental $O(K^2(C+K+d))$ `C2-Knapsack`, `DeDES`, tail-refined 1.0 KiB `CRC-SOC`, `count_cap_only` / `mad_and_cap` / `rob_fcp_l1` sketch guards, online `ACI`, simplified `KR-Distill` with exact `kept_rules` evaluation, and strict add/remove-adjacent `TrueDP-RF`).
- **`src/generate_path_a_artifacts.py`**: Deterministically generates all **18 CSV tables** (`results/paper_tables_v2/`), all vector PDF figures (`figures/figA1` to `figA4`), `graphical_abstract.png`/`.pdf`, and split audits (`results/audits/split_audit_v3_6ds.json`, `client_partition_audit.csv`).
- **`paper/RC-FedTree_v2_KBS.pdf`** & **`paper/Supplementary_Material.pdf`**: Camera-ready manuscript and complete Supplementary Material (full proofs of Theorems 1 to 4, Algorithm S1, 6-DS taxonomy, hyperparameter notes, and Tables S1 to S9).
- **`results/metrics/`** (`7,449` rows) & **`results/metrics_v2/`** (`4,260` rows across `KB08`, `KB08b`, `KB08c`, `KB09`, `KB11`, `KB12`): Zero `pickle`, zero NaN/Inf.

## Key Verified Results (6 Benchmarks)
- **3-Seed Matched-`α` Comparison (`N_ds = 6`):** `RC-FedTree` (`0.6892` 8-class F1) wins **6/6 datasets** (raw `p = 0.0312`; Holm-adjusted `p = 0.2812` due to the exact `N_ds = 6` Wilcoxon floor) over `Equal`, `Coord. Median`, `Trimmed-Mean 20%`, 3-seed `True Cyclic XGB`, and 4 seed-42 single-backbone MLPs, matching 3-seed 50R `FedTree-Hist` (`0.7088`, `-1.96 pts`, `p = 0.4375` NS) at **`20.2x to 23.4x` less full-`d` communication** (`6.2x to 7.1x` sampled-16; `>143x` when pruned to `1.96 MiB` at `K=100`).
- **Rule Extraction (disjoint `Xva_half1`, 6 DS × 3 seeds):** `KR-Distill (<=25 rules)` hits **`0.6275` present-class F1** (`15.44%` FPR, `87.6%` fidelity) vs `Direct DT` (`0.5659 / 21.58%`) and `Unweighted Distill` (`0.5740 / 26.59%`). Cost-weighted `RIPPER`-style sequential covering over the same calibrated teacher reaches **`0.6805` F1 / `12.81%` FPR (`15.4` rules, avg len `2.50`)**.
- **`CRC-SOC`, Sketch Defense & Real-Drift `ACI`:** Tail-refined 1.0 KiB sketches lift 0.1%-SLA Auto-Block TPR from `73.15%` to `76.10%` (4 large-Benign DS). `rob_fcp_l1` keeps Benign FPR at **`0.77%` to `0.94%`** across `blunt_1.0`, `true_high_blind`, and `low_fpr_flood` poisoning (`f_s = 2/15`). Under `+0.25` abrupt drift, online `ACI` holds post-shift FPR at **`1.06%`** vs **`36.13%`** static `CRC-SOC`.
- **Non-Replacement 95%-Benign Prior Shift (5 DS excl. `BoT-IoT`):** Disjoint `U_0` MLLS-EM hits **`0.8268` F1 / `1.61%` FPR** vs `glob` (`0.7871 / 4.49%`) and `bal` (`0.7787 / 5.51%`).
- **Unified `RobustLogScaler` `TrueDP-RF` (strict add/remove `ε`-DP):** Reaches **`0.3141` present-class F1 at `37.05%` Benign FPR** (`B=1.0, ε=10.0`), quantifying the steep cost of zero-split-leakage DP.

## License
MIT License. See [`LICENSE`](LICENSE).
