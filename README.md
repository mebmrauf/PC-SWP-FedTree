# PC-SWP-FedTree: Prior-Calibrated, Submodular-Pruned One-Shot Federated Tree Ensembles for IoT Intrusion Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Live Interactive Hub](https://img.shields.io/badge/Live_Demo-Cloudflare_Pages-0d9488.svg)](https://pc-swp-fedtree.pages.dev/)

**Interactive Web Tool:** [pc-swp-fedtree.pages.dev](https://pc-swp-fedtree.pages.dev/) — Edge-Gateway Sizing Advisor, Live `PC-C1` & `C2` Simulator, Client-Side Zero-Leakage IDS CSV Auditor (with clean CSV export), and TreeSHAP/SNN Diagnostics.

Official code, zero-leakage preprocessing pipeline, verified evaluation logs (**2,984 evaluation records**: 1,256 core multi-seed model/aggregation evaluations + 1,728 post-hoc C2 pruning evaluations), statistical tables (`MixedLM`, $N=864$; paired Holm–Bonferroni Wilcoxon tests), and camera-ready vector figures for:

> **PC-SWP-FedTree: Prior-Calibrated, Submodular-Pruned One-Shot Federated Tree Ensembles versus Neural and Spiking Networks for IoT Intrusion Detection under Extreme Label Skew**  
> B M Rauf, Azmari Sultana, Sayeba Nasir, Raiyan Rahman, and Jannatun Noor Mukta

---

## Key Highlights

- **PC-SWP-FedTree (C1 + C2):** Data-free local Bayes prior-shift calibration + support–reliability weighting (`PC-C1`) paired with greedy monotone submodular client selection and XGBoost booster truncation (`C2`) — requiring **zero central server data** and **1 communication round**.
- **Clean Multi-Seed Benchmark (`MixedLM`, $N=864$):** `XGB (PC-C1)` achieves **0.8702 Macro-F1** (95% CI `[0.844, 0.894]`, Macro-AUC `0.9928`), significantly outperforming FedProx ANN (`0.7924`), FedProx SNN (`0.7367`), and matched One-Shot ANN/SNN ensembles (`0.7500` / `0.6873`, all $p < 0.001$) while reducing true federation loss vs. matched centralized **Bagged-15** controls to **`+0.27` points**.
- **Extreme Pathological Skew ($\alpha = 0.1$, 33–42% missing client–class pairs):** `XGB (PC-C1)` achieves **0.8373 Macro-F1** (**+8.84 pts** over equal averaging, **+26.90 pts** over sample-size weighting), while `C2` (`M=10, B=25`, `1.66 MiB`, `–80.4%` size) reaches **0.8443** — surpassing even the full unpruned 15-client ensemble.
- **Data-Free Edge Compression ($\alpha = 0.5$):** `C2` compresses federated XGBoost from `16.15 MiB` down to **`1.47–2.93 MiB` (`–81.7%` to `–90.9%`)** with `100%` class coverage while still beating the matched $\alpha=0.5$ full unpruned `XGB (equal)` baseline (`0.8498`).
- **Forensic Leakage & Neuromorphic SNN Diagnostics:** Removing testbed identifiers (`ts`, ports, IPs) exposes **`+10.3` to `+16.8` pts** of leakage inflation on ToN-IoT (verified via TreeSHAP). Excluding LIF parameters from federated averaging collapses SNN Macro-F1 by **`–24.9` to `–41.8` pts**, and federation drives a **`+74.2%` surge in SNN synaptic operations** (`72.0k -> 125.5k` SOPs/flow).

---

## Repository Structure

```text
PC-SWP-FedTree/
├── notebooks/
│   ├── 01_eda_audit.ipynb                      # 72.4M-row forensic audit (duplicates, conflicts, label mapping)
│   ├── 02_zero_leakage_splits.ipynb            # Clean stratified (3 seeds) + temporal/file-grouped splits
│   ├── 03_trees_and_pc_swp_fedtree.ipynb       # DT/XGB, Bagged-15, PC-C1, C2 Pareto, leakage/temporal, TreeSHAP
│   ├── 04a_neural_ann_fl_and_ensembles.ipynb   # FedProx ANN, Matched One-Shot ANN, 19 targeted ablations
│   ├── 04b_neural_snn_fl_and_ablations.ipynb   # FastLIF SNN, FedProx/One-Shot SNN, 15 ablations + SOPs audit
│   ├── 05a_extreme_skew_alpha01_trees.ipynb    # Extreme skew (alpha=0.1) trees + C2 vs random pruning
│   ├── 05b_extreme_skew_alpha01_neural.ipynb   # Extreme skew (alpha=0.1) FedProx & One-Shot ANN/SNN
│   └── 06_stats_mixedlm_and_figures.ipynb      # Dataset-blocked MixedLM, effect sizes, all 9 tables & figures
├── scripts/
│   └── export_camera_ready_figures.py          # Exports all 9 figures in Vector PDF, EPS, and 1200 DPI PNG
├── web/                                        # Zero-dependency Cloudflare Pages interactive web app (Edge Advisor, Sandbox, CSV Auditor, SHAP/SNN)
├── results/
│   ├── audits/                                 # Phase 1 & 2 JSON audit manifests (zero-overlap verification)
│   ├── metrics/                                # All verified JSONL/CSV outputs (2,984 records, TreeSHAP, sparsity)
│   └── paper_tables/                           # All 9 CSV tables, latex_tables.tex, and mixedlm_summary.txt
├── figures/                                    # Camera-ready vector PDF figures (Figure_1.pdf .. Figure_9.pdf)
├── requirements.txt
└── LICENSE
```

---

## Local Setup & Quick Reproduction

### 1. Environment Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Instant Table & Figure Reproduction (No Raw Datasets Required)
All verified evaluation outputs (`results/metrics/*.jsonl`, `results/audits/*.json`) are included in this repository so you can immediately regenerate every statistical test, LaTeX table, and vector figure locally in under 15 seconds:

```bash
# Regenerate all 9 figures (Vector PDF, EPS, and 1200 DPI PNG)
python3 scripts/export_camera_ready_figures.py

# Or run the full MixedLM + table + figure notebook
jupyter lab notebooks/06_stats_mixedlm_and_figures.ipynb
```

### 3. Full End-to-End Local Pipeline Reproduction (From Raw CSVs)
Download the four public benchmark datasets and place them under `./Datasets/` (or set `IOT_IDS_DATA_DIR=/path/to/datasets`):
- `Datasets/Edge-IIoTset/` — [Edge-IIoTset (IEEE Dataport)](https://doi.org/10.21227/mbc1-1h68) (`DNN-EdgeIIoT-dataset.csv`)
- `Datasets/CICIDS2017/` — [CICIDS2017 (UNB CIC)](https://www.unb.ca/cic/datasets/ids-2017.html) (`*.csv`)
- `Datasets/TON-IoT/` — [ToN-IoT Network (UNSW)](https://research.unsw.edu.au/projects/toniot-datasets) (`*.csv`)
- `Datasets/CICIoT2023/` — [CICIoT2023 (UNB CIC)](https://www.unb.ca/cic/datasets/iotdataset-2023.html) (`*.csv`)

Then run the notebooks sequentially from `notebooks/`:
1. `01_eda_audit.ipynb` → writes JSON forensic audits to `results/audits/`
2. `02_zero_leakage_splits.ipynb` → writes deduplicated zero-overlap Parquet splits to `artifacts/splits/`
3. `03_trees_and_pc_swp_fedtree.ipynb` → runs centralized, Bagged-15, `PC-SWP-FedTree` (C1+C2), leakage/temporal ablations, and TreeSHAP (CPU)
4. `04a_neural_ann_fl_and_ensembles.ipynb` → runs 3-seed ANN FedProx, matched one-shot ANN ensembles, and 19 ablations (auto-detects multi-GPU CUDA / single-GPU / CPU)
5. `04b_neural_snn_fl_and_ablations.ipynb` → runs 3-seed `FastLIF` SNN FedProx, matched one-shot SNN ensembles, and 15 ablations (auto-detects CUDA / CPU)
6. `05a_extreme_skew_alpha01_trees.ipynb` → runs $\alpha=0.1$ trees and C2 submodular vs. 5-draw random pruning
7. `05b_extreme_skew_alpha01_neural.ipynb` → runs $\alpha=0.1$ ANN & SNN FedProx vs. One-Shot ensembles
8. `06_stats_mixedlm_and_figures.ipynb` → computes dataset-blocked `MixedLM` ($N=864$), bootstrap CIs, effect sizes, LaTeX tables, and figures

---

## License

This repository is released under the [MIT License](LICENSE).
