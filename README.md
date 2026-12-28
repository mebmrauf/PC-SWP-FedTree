# RC-FedTree: Conformal-Certified Symbolic One-Shot Federated Tree Ensembles for IoT Intrusion Warning Systems

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for **RC-FedTree** (*Elsevier Knowledge-Based Systems* submission), comprising **14,673 clean logged evaluations** (`7,449` deduplicated legacy 4-benchmark records + `7,224` unified 6- and 10-benchmark records across **25 JSONL files**) over **84,904,249 audited raw rows** from **10 independent public IDS benchmarks**: `Edge-IIoTset`, Engelen-2021 `CICIDS2017`, `ToN-IoT Network`, `CICIoT2023`, `UNSW-NB15`, `BoT-IoT (5%)`, `X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, and `CSE-CIC-IDS2018`.

## Core Code & Artifacts
- **`src/rc_fedtree_core.py`**: Unified single-source-of-truth module (Eq. 1, column-normalized Eq. 2, `SoleHolderGuard`, incremental $O(K^2(C+K+d))$ `C2-Knapsack`, `DeDES`, tail-refined 1.0 KiB `CRC-SOC`, `count_cap_only` / `mad_and_cap` / `rob_fcp_l1` sketch guards, Theorem 4B adaptive `craft_tail_surgery_sketch`, Theorem 5 `CRC-RuleList` (`conformal_score` and `ltt_bonferroni`), online `ACI`, `KR-Distill` ablation, and strict add/remove-adjacent `TrueDP-RF` with zero-extra-epsilon DP prior recalibration).
- **`src/generate_10ds_novelty_artifacts.py`**: Deterministically generates all **12 CSV tables** (`results/paper_tables_v3/`), all 5 vector PDF figures (`figures/figA1` to `figA5`), and `graphical_abstract.png`/`.pdf`.
- **`paper/RC-FedTree_v2_KBS.pdf`** & **`paper/Supplementary_Material.pdf`**: Camera-ready manuscript and complete Supplementary Material (full proofs of Theorems 1 to 5 incl. Theorem 4B, Algorithm S1, 10-DS taxonomy, host `arm64` latency audit, and Tables S1 to S12).
- **`results/metrics/`** (`7,449` rows) & **`results/metrics_v2/`** (`7,224` rows across `KB08` to `KB14b`): Zero `pickle`, zero Inf.

## Key Verified Highlights (10 Independent Benchmarks, 3 Seeds)
- **Statistically Significant 10/10 Clean Wins (`Holm p_H = 0.0195 < 0.05`):** With unified `RobustLogScaler` and uniform `batch=1024` across all 3 seeds, `RC-FedTree` (`0.6619` 10-DS mean 8-class F1) wins **10/10 benchmarks** (raw Wilcoxon `p = 0.00195`, Holm `p_H = 0.0195`) against `Equal`, `Coord. Median`, `Trimmed-Mean 20%`, `True Cyclic XGB`, and all 5 neural FL baselines (`FedAvg`, `FedProx`, `Menon-LA`, true Zhang et al. `FedLC`, `MOON`). Honest trade-off vs. 50-round `FedTree-Hist` (`0.6842`): `-2.23 pts` (`1/10`, `p_H = 0.0273`).
- **Natural Per-Capture-Day Non-IID (`CSE-CIC-IDS2018`, `K=10` real capture days):** `Equal`, `Median`, and `Trimmed-Mean` collapse to **`0.1095`** 8-class F1 (`0.1460` pres.); `RC-FedTree` reaches **`0.5032` (`0.6709` pres., `+39.37 pts`, `3.27%` FPR)**.
- **Theorem 5 Symbolic `CRC-RuleList` (zero trees at runtime):** Across 10 benchmarks, pure IF-THEN rules (`17.8` rules, avg len `2.48`, `4.2 KiB` JSON, `150.4 B/client` federated certification sketch, **`1.04 us` median single-flow latency on host Apple M3 `arm64`**) hold **`0.03% / 0.18% / 0.52% / 2.44%` Benign FPR** at `0.1% / 0.5% / 1.0% / 5.0%` SLAs (vs. `12.40%` uncertified `RIPPER`, `12.60%` `KR-Distill`, `16.73%` direct DT).
- **Theorem 4B Adaptive Tail-Surgery & Real-Drift `ACI`:** Under `L1`-bounded tail-surgery (`f_s=2/15`), `low_fpr_flood` stays at `1.03%` FPR while `high_blind` (`L1=0.32`) drops `rob_fcp_l1` AB TPR from `76.0%` to `10.2%` (`0.0%` under `count_cap_only`). Under abrupt `+0.25` drift, online `ACI` holds **`1.06%`** post-shift FPR (vs. `36.13%` static).
- **3-Seed Byzantine & Zero-Extra-Epsilon DP Recalibration:** Across 3 seeds (`alpha=0.1, f=0..3` stealth `1.9x`), `RC-FedTree` leads (`0.6786 / 0.6680 / 0.6343 / 0.5840` vs. `Equal` `0.5692 / 0.5530 / 0.5231 / 0.4845`). Strictly post-processing `TrueDP-RF` noisy counts (`lam=0.5`, zero extra `eps`) lifts `eps=10, T=20` present-class F1 from `0.2302` to **`0.4049` (`+17.47 pts`)** and drops FPR from `37.99%` to **`29.81%`**.

## License
MIT License. See [`LICENSE`](LICENSE).
