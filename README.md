# RC-FedTree: Drift-Adaptive, Byte-Budgeted, and Conformal Risk-Controlled One-Shot Federated Tree Ensembles for IoT Intrusion Warning Systems

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for **RC-FedTree** (*Elsevier Knowledge-Based Systems* submission), comprising **7,449 verified evaluation records** across **71,677,441 audited raw network flows** from four pseudo-ID-purged benchmarks (**Edge-IIoTset**, **Engelen-2021 Improved CICIDS2017**, **ToN-IoT Network**, and **CICIoT2023**).

---

## Four-Pillar Architecture & Formal Guarantees

1. **Pillar 1 — Common-Target-Prior Calibration & Unlabeled MLLS-EM (`Theorem 1`):**
   - Aligns heterogeneous non-IID clients to a shared target prior $\pi^{\mathrm{tgt}}$ (`RC-FedTree-Bal`, `RC-FedTree-Glob`, and unlabeled MAP-shrunk MLLS-EM `RC-FedTree-DA`), proving exact cross-client likelihood-ratio invariance, an exact total-variation missing-support distortion bound ($\mathrm{TV} = m_k(x)$), and strict concavity / global convergence of unlabeled EM.
   - Replaces degenerate constant sole-holder voting with a calibrated one-class `IsolationForest` guard (unit-test Macro-F1: `0.0769 → 0.9736`).
2. **Pillar 2 — Data-Free Diversity-Aware Knapsack Submodular Pruning (`Theorem 2`):**
   - Optimizes sum-normalized class coverage plus data-free Jensen–Shannon feature-gain/prior facility-location diversity over **exact measured XGBoost UBJ byte costs** (zero `pickle`) with a provable $\frac{1}{2}(1-e^{-1})$ guarantee.
   - Achieves **99.27% mean optimality** (100% median) vs. exact branch-and-bound on $K=15$ and compresses $K=100$ ensembles by **92.1%** (`32.02 → 1.96 MiB` in `37.9 ms`) with **100% class coverage**.
3. **Pillar 3 — Federated Conformal SOC Risk Control (`FCP-SOC`, `Theorem 3`):**
   - Aggregates `<1 KiB` 256-bin upper-edge 1D score histograms per class into a three-way **Auto-Clear / Auto-Block / Analyst-Escalation** warning rule with finite-sample Benign $\mathrm{FPR} \le \alpha_{\mathrm{SOC}}$ and rare-attack coverage $\ge 1-\alpha_{\mathrm{att}}$.
   - At $\alpha_{\mathrm{SOC}}=1\%$: **0.80% Benign FPR** (`0.77%` natural-prevalence, **6× fewer false alarms** than raw argmax), **95.75% Auto-Block recall** (`+5.50 pts` over `FedCP-QQ` with `-6.61 pts` lower analyst escalation), and **99.92% total attacks caught**.
4. **Pillar 4 — Safe UBJ Serialization & Byzantine Metadata Defense (`D2-lite`):**
   - Zero `pickle` deserialization; Winsorized counts ($2\times$ median), MAD-capped reliabilities, and unlabeled JSD divergence trust down-weighting sustain **0.793 vs. 0.294 Macro-F1** under $f=3/15$ metadata spoofers claiming $(n_k=10^9, r_k=1.0)$.

---

## Headline Verified Results (7,449 Audited Evaluations)

| Method | Runs | Macro-F1 [95% CI] | Acc. | PR-AUC | Ben. FPR | Total kWh | Bidir. MiB | CPU ms/1k |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **XGB `RC-FedTree-Bal` (Ours)** | 60 | **0.8337** [0.830, 0.837] | 0.9500 | 0.8695 | 4.73% | 0.000426 | 13.92 | 65.3 |
| **XGB `RC-FedTree-Glob` (Ours)** | 60 | 0.8204 [0.817, 0.824] | **0.9513** | 0.8689 | **4.35%** | 0.000426 | 13.92 | — |
| **XGB `RC-FedTree-DA` (Ours)** | 60 | 0.8187 [0.813, 0.824] | 0.9485 | 0.8688 | 4.58% | 0.000426 | 13.92 | 65.3 |
| **XGB `C2-Knapsack` (1.0 MiB, $\alpha=0.1$)** | 12 | **0.7791** (100% cov.) | — | — | **0.79%** (FCP) | 0.000426 | **~1.8** | **14.9** |
| DT `RC-FedTree` | 60 | 0.8137 [0.809, 0.818] | 0.9466 | 0.8434 | 5.36% | 0.000201 | 2.21 | 8.5 |
| One-Shot RF `C1-Rel` | 60 | 0.7925 [0.789, 0.797] | 0.9478 | 0.8542 | 4.95% | 0.000244 | 36.31 | 114.7 |
| XGB `Equal Avg` | 60 | 0.7797 [0.772, 0.789] | 0.9463 | 0.8694 | 4.22% | 0.000217 | 13.92 | 59.8 |
| LightGBM `C1-Rel` | 60 | 0.7422 [0.730, 0.755] | 0.9409 | 0.8211 | 5.32% | 0.000727 | 24.87 | 195.9 |
| XGB `Cyclic FL (10 rounds)` | 36 | 0.6084 [0.579, 0.645] | 0.7568 | 0.6792 | 28.76% | 0.000033 | 5.42 | — |
| ANN `One-Shot C1-Rel (CE)` | 60 | 0.5934 [0.584, 0.602] | 0.8830 | 0.7433 | 11.48% | 0.000937 | 6.95 | 38.4 |
| ANN `FedLC (CE, 50r)` | 60 | 0.5607 [0.553, 0.569] | 0.8535 | 0.6917 | 12.84% | 0.000766 | 43.45 | 2.53 |
| ANN `FedAvg (CE, 50r)` | 60 | 0.5554 [0.549, 0.563] | 0.8531 | 0.6888 | 12.71% | 0.000743 | 43.45 | 2.67 |
| ANN `FedProx (CE, 50r)` | 60 | 0.5509 [0.544, 0.558] | 0.8526 | 0.6927 | 12.97% | 0.000757 | 43.45 | 2.66 |
| ANN `FedRS (CE, 50r)` | 60 | 0.5502 [0.543, 0.558] | 0.8476 | 0.6842 | 13.51% | 0.000749 | 43.45 | 2.66 |

### External SOTA Suite (`KB06` + `KB07`, Matched 36-Block Design: `IID, α=0.5, α=0.1`)

| External Method | Macro-F1 (All) | IID | α=0.5 | α=0.1 | Δ vs `RC-FedTree-Bal` (0.8329) | Ben. FPR | Holm `p_H` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`FedRand`-style (Equal, `KB07`)** | 0.7552 | 0.7847 | 0.7800 | 0.7010 | +7.77 pts | 4.87% | `5.01e-07` |
| **`FedTree-Hist` GBDT (15R, `KB07`)** | 0.7353 | 0.7153 | 0.7681 | 0.7224 | +9.77 pts | 7.57% | `3.05e-05` |
| **`MOON` (CE, 100 ep, `KB06`)** | 0.6406 | 0.7518 | 0.6744 | 0.4955 | +19.23 pts | 7.26% | `5.24e-10` |
| **`FedNova` (CE, 100 ep, `KB06`)** | 0.6323 | 0.7394 | 0.6476 | 0.5099 | +20.06 pts | 12.39% | `1.02e-09` |
| **`SCAFFOLD` (CE, 100 ep, `KB06`)** | 0.6233 | 0.6702 | 0.6676 | 0.5321 | +20.96 pts | 11.55% | `5.24e-10` |
| **`CNN-GRU-LSTM` (`FedAvg`, `KB06`)** | 0.5290 | 0.5882 | 0.5575 | 0.4412 | +30.40 pts | 10.50% | `5.24e-10` |
| **`FedDF`-style (1R Distill, `KB06`)** | 0.4822 | 0.5477 | 0.5227 | 0.3761 | +35.08 pts | 17.10% | `5.24e-10` |
| **`FT-Transformer` (`FedAvg`, `KB06`)** | 0.4208 | 0.4940 | 0.4608 | 0.3077 | +41.21 pts | 28.16% | `5.24e-10` |
| **`DENSE`-style (Data-Free, `KB06`)** | 0.3202 | 0.3049 | 0.3622 | 0.2935 | +51.27 pts | 38.55% | `5.24e-10` |
| **`TabNet`-style (`FedAvg`, `KB06`)* ** | 0.1951 | 0.1633 | 0.2187 | 0.2032 | +63.79 pts | 48.41% | `5.24e-10` |
| **`FedLPA`-style (Diag. Fisher, `KB06`)** | 0.0875 | 0.0858 | 0.0861 | 0.0907 | +74.54 pts | 52.78% | `5.24e-10` |

*\*Note: `TabNet`-style entmax collapsed without unsupervised pretraining/tuned mask annealing (centralized `0.1717`). On **$\varepsilon$-DP (`α=0.5`)**, `RC-FedTree+DP` beats `DP-RF` at every $\varepsilon$: `0.6195 vs 0.5753` (`ε=0.5`), `0.6718 vs 0.6173` (`ε=1.0`), `0.7282 vs 0.6900` (`ε=2.0`), `0.7523 vs 0.7452` (`ε=5.0`), while `FedXHDP`-style DP histograms collapse to `0.3228–0.3726`. On **Byzantine spoofing (`f=3`)**, `KB02` column-normalized `RC-FedTree Robust` (`0.7934`; clean `f=0: 0.8279`) matches `Trimmed-Mean` (`0.7935`), `Multi-Krum` (`0.7871`, `2.04%` FPR), and `Median` (`0.7841`) while uniquely retaining `+3.3 to +4.9 pts` higher clean `f=0` Macro-F1.*

---

## Reproducible Pipeline (`notebooks/`)

1. [`KB01_forensic_splits_and_audits.ipynb`](notebooks/KB01_forensic_splits_and_audits.ipynb) — 71.7M-row raw audit, 16 Edge-IIoT ID/pseudo-ID purge (`99.74%` duplicate/conflict collapse discovery), Engelen-2021 Improved CICIDS2017 cleaning + legacy diff, zero-hash-overlap stratified/temporal/natural-prevalence splits, and zero-duplication Dirichlet partition audits (`K ∈ {15, 50, 100}`).
2. [`KB02_trees_dapc_conformal_byzantine.ipynb`](notebooks/KB02_trees_dapc_conformal_byzantine.ipynb) — 3-seed tree benchmark (`XGB`, `XGB-Reg`, `DT`, `RF/FedRand`, `LightGBM`, `CatBoost`, `Cyclic FL-XGB`), `IsolationForest` sole-holder unit test, hyperparameter sweeps, `y_alt` label-mapping sensitivity, Byzantine spoofing ($f=0..3$), temporal drift, and 4-dataset TreeSHAP.
3. [`KB02b_conformal_exact_verification.ipynb`](notebooks/KB02b_conformal_exact_verification.ipynb) — Exact exchangeable Theorem 3 verification of `FCP-SOC` vs. `FedCP-QQ`, Temperature Scaling, and Raw Argmax across capped and natural-prevalence uncapped tests plus unaligned-EM exchangeability ablation.
4. [`KB03_knapsack_pruning_and_k100.ipynb`](notebooks/KB03_knapsack_pruning_and_k100.ipynb) — Exact UBJ-byte `C2-Knapsack` Pareto evaluation vs. `DivFL`, `Top-n_k`, and byte-matched `Random (5×)`, branch-and-bound exact optimality (`99.27%`), and $K \in \{50, 100\}$ scalability.
5. [`KB04_neural_fair_sota_fl.ipynb`](notebooks/KB04_neural_fair_sota_fl.ipynb) — Strict 100-epoch parity unweighted-CE `FedAvg`, `FedProx`, `FedRS`, `FedLC`, matched One-Shot CE ANNs, Centralized Single & Bagged-15 ANNs, plus FocalLoss FPR confound proof (`18.45%` vs `12.71%`).
6. [`KB05_stats_theorems_and_figures.ipynb`](notebooks/KB05_stats_theorems_and_figures.ipynb) — Deduplicated 37-variant `MixedLM` ($N=2{,}220$), `(dataset, alpha)`-stratified cluster bootstrap ($B=5{,}000$), committed exact/approx Wilcoxon + Holm–Bonferroni + Demšar ($N_{\mathrm{ds}}=4$) tables, and vector PDF figures (`figures/fig1`–`fig8`).
7. [`KB06_external_sota_neural_tabular.ipynb`](notebooks/KB06_external_sota_neural_tabular.ipynb) — 360-record dual-GPU external SOTA suite: `MOON`, `FedNova`, `SCAFFOLD`, one-shot `FedDF`/`DENSE`/`FedLPA`, and deep tabular/hybrid IDS (`FT-Transformer`, `CNN-GRU-LSTM`, `TabNet`).
8. [`KB07_external_sota_trees_byz_dp.ipynb`](notebooks/KB07_external_sota_trees_byz_dp.ipynb) — 528-record external tree, DP, and Byzantine suite: horizontal histogram `FedTree-Hist` GBDT, `FedXHDP`-style DP histograms, `DP-RF` vs `RC-FedTree + Laplace DP`, `FedRand`-style 70%-subspace RF, and external Byzantine aggregators (`Coord. Median`, `Trimmed-Mean 20%`, `Multi-Krum`). *(Note: `KB07` `equal` matches `KB02` to `≤0.0003` across all 4 datasets; for `rc_fedtree_robust`, the manuscript reports `KB02`'s exact column-normalized `W` implementation, as `KB07` evaluated raw un-normalized `W`.)*

---

## Directory Layout

- `notebooks/`: Complete verified `KB01`–`KB07` + `KB02b` pipeline (zero `pickle`).
- `results/metrics/`: All raw JSONL evaluation records (`7,449` deduped audited records) & 4-dataset TreeSHAP CSVs.
- `results/paper_tables/`: All 16 publication CSV tables (`table_external_sota_unified.csv`, `table_dp_privacy_utility.csv`, `table_byzantine_all_aggregators.csv`, etc.) + `mixedlm_summary.txt`.
- `figures/`: All 8 publication vector PDFs (`fig1`–`fig8`) + `graphical_abstract.pdf` / `.png`.
- `web/`: Static zero-`px` responsive interactive research hub deployed on Cloudflare Pages (`https://pc-swp-fedtree.pages.dev/`).

## License

MIT License — see [`LICENSE`](LICENSE).
