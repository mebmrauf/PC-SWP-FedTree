# One-Shot Federated Tree Ensembles with Conformally Certified Rule Lists for Network Intrusion Warning

[![Live Interactive Hub](https://img.shields.io/badge/Live%20Explorer-pc--swp--fedtree.pages.dev-0d9488?style=flat-square)](https://pc-swp-fedtree.pages.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](LICENSE)

Official reproducibility repository for the **RC-FedTree** method (submission in preparation for *Elsevier Knowledge-Based Systems*): **63,617 logged evaluations** in **53 JSONL files** on **10 public IDS benchmarks** (84,904,249 raw rows, 15,892,765 after cleaning; in `ToN-IoT` and `CICIoT2023` about 60.6M rows of large classes were dropped at random before duplicate removal): `Edge-IIoTset`, Engelen-2021 `CICIDS2017`, `ToN-IoT Network`, `CICIoT2023`, `UNSW-NB15`, `BoT-IoT (5%)`, `X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, and `CSE-CIC-IDS2018`.

All results of the paper use one deployed configuration. The six original benchmarks come from `KB16a`, `KB16c`, `KB17a`, and `KB17c`. The four added benchmarks (`X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, `CSE-CIC-IDS2018`) come from `KB18a` to `KB18d`, which repeat `KB16b`, `KB17b`, `KB16d`, and `KB17d` with a fixed row order. Together they hold 7,980 records of the main comparison, Byzantine clients, rule lists, sketch poisoning, DP forest, and capture-day clients, and 3,597 records of pruning, sketch comparison, prior shift, real capture-day drift, traffic, latency, LightGBM, and the FedLC margin search. `KB19a` and `KB19b` add 1,512 records of the FedRand comparison, and `KB21a` to `KB21d` 378 records of the FedKT comparison. `KB20a` and `KB20b` add 12,264 records of the step-by-step ablation, each gateway's own model, and the rule experiments at both skew levels; the 300 scores they repeat are identical to the earlier runs. `KB22a` to `KB22c` add 13,334 records of the tree methods and rule lists without the common feature scaler, and `KB23a` and `KB23b` 378 records of the ICDTA comparison, each gateway's own depth-5 tree, and the liar-tolerant threshold (with the capture days of CSE-CIC-IDS2018 as gateways as a further case). Superseded records are kept for reference.

## Code and Artifacts
- **`src/rc_fedtree_core.py`**: all methods in one module, with a single deployed configuration (`lambda = 0.5`, `delta = 0.01`).
- **`notebooks/KB16a..d`**: main run, built by `src/build_kb16.py` (trees on 6 and 4 datasets, neural baselines on 6 and 4 datasets).
- **`notebooks/KB17a..d`**: second run, built by `src/build_kb17.py`.
- **`notebooks/KB18a..d`**: repeated run of the four added benchmarks with reproducible splits, built by `src/build_kb18.py`.
- **`notebooks/KB19a..b`**: FedRand (Babalola et al., TrustCom 2025) on the same splits, built by `src/build_kb19.py` from `src/fedrand.py`. They stop if a client partition differs from the logged one.
- **`notebooks/KB20a..b`**: step-by-step ablation from plain averaging to the full method, each gateway's own model alone, and the rule-list, threshold, sketch-attack and ACI experiments at both skew levels. Built by `src/build_kb20.py`; the rule code is that of KB16.
- **`notebooks/KB21a..d`**: FedKT (Li et al., IJCAI 2021) with XGBoost on the same splits, built by `src/build_kb21.py` from `src/fedkt.py`. FedKT needs unlabelled public rows; it gets our hold-out rows without labels.
- **`notebooks/KB22a..c`**: the tree methods, rule lists and local models on unscaled features, with a count of the features and rows that the common scaler changes. Built by `src/build_kb22.py`; `src/unscaled_comparison.py`, written before the run, compares them with the scaled logs (`table_unscaled_*.csv`, Table S26).
- **`notebooks/KB23a..b`**: calibration scores for the liar-tolerant threshold (`src/liar_tolerant_threshold.py`) and our reimplementation of ICDTA (Argente-Garrido et al., arXiv:2404.02510, `src/icdta_baseline.py`). Built by `src/build_kb23.py`; `src/liar_threshold_comparison.py` evaluates them: with `--scores` it turns the score archives `results/metrics_v2/kb23*_scores.zip` into `results/metrics_v2/kb23*_thresholds.csv`, without arguments it builds `table_liar_threshold_*.csv` and `table_icdta.csv` (Tables S27 and S28). This is the second run. The first used a rule that is valid only for liars chosen before the scores are seen; its code and results are in commit `9d4c113`. The repaired rule was committed in `9080306`, before this run. Tests are in `tests/`.
- **Saved outputs**: the KB16 to KB23 notebooks contain the printed outputs of their Kaggle runs, except `KB17d`, `KB19a`, and `KB22a`, whose displayed output was incomplete. Their logs are complete in `results/metrics_v2/`.
- **`src/run_logs.py`**: selects the logs used by the paper and checks that all KB18 files share identical rows and splits.
- **`src/generate_kb16_artifacts.py`**: builds the tables in `results/paper_tables_v5/` and figures A2 to A5, with the validation-tuned FedLC scores of KB17c and KB18d. It stops if any dataset, seed, or cell is missing. Figure A3 also needs the KB23 threshold files.
- **`src/draw_architecture.py`**: draws the workflow diagram (figure A1).
- **`src/fedrand_comparison.py`**: builds the FedRand tables (`results/paper_tables_v5/table_fedrand_*.csv`, Table S19) from the KB19 logs and checks that all client partitions match the main run.
- **`src/missing_experiments_comparison.py`**: tables and tests for KB20 and KB21, written before those runs. It builds the FedKT tables (`table_fedkt_*.csv`, Table S21) from the KB21 logs, and the ablation, own-model, and severe-skew tables (`table_ablation_*.csv`, `table_local_only*.csv`, `table_skew_*.csv`, Tables S23 to S25) from the KB20 logs.
- **`src/build_supplement_kb20_tables.py`**: prints the LaTeX of Tables S23 to S25 from the KB20 logs and these tables.
- **`src/generate_cost_scope_checks.py`**: cost sensitivity, LTT list by attack share, benign escalation, precision on matched runs, capped clients in the Theorem 4 check, joint Holm correction, and forest sizes (Table S20 and parts of Section 5).
- **`src/generate_kb17_artifacts.py`**: builds the tables in `results/paper_tables_v6/`, with the same completeness checks.
- **`requirements.txt`**: the package versions of the Kaggle image used for KB17.
- **`src/per_alpha_significance.py`**: exact Wilcoxon tests with Hodges-Lehmann intervals and Holm correction, separately for each skew level (`--defended` for the defended variant).
- **`src/generate_10ds_novelty_artifacts.py`**: graphical abstract. Its other outputs are the superseded `paper_tables_v3/` tables and older versions of figures A1 to A5, so run `draw_architecture.py` and `generate_kb16_artifacts.py` after it.
- **`paper/`**: compiled manuscript and Supplementary Material.

## Data Preparation Notes
- `src/build_kb01b.py` scales `UNSW-NB15` and `BoT-IoT` by the median and interquartile range of the training rows and clips at 50 in absolute value. No validation or test row enters these statistics.
- Every method except the DP forest then uses `TrainOnlyRobustLogScaler`: clipping at the 0.5th and 99.5th percentile of the pooled training rows, signed log for wide ranges, standardization, clipping at 10. A feature that is non-zero in under 0.5% of the rows becomes constant. Without it RC-FedTree changes by at most 0.005 on any benchmark (Table S26). Trees do not need it; a deployment that uses it needs an extra round to fit it.
- All models clip feature values at 1,000,000 in absolute value, after duplicate removal.
- Some classes have almost no test rows (1 to 35 for five classes of `Edge-IIoTset`); Table S22 lists them.

## Reproducible Splits
Up to KB17, duplicate removal for the four added benchmarks did not fix the row order, so every session drew its own random splits from the same cleaned rows. KB18 fixes the order (`maintain_order` in polars) and logs a hash of the rows and of every split; the hashes are identical in all four KB18 files. Compared with the earlier runs, the 3-seed mean of RC-FedTree moved by at most 0.009 on these benchmarks, and one of the 48 corrected tests that can reach significance changed its decision (the other 60, on pruning, cannot with 10 benchmarks): at `alpha = 0.1`, choosing lambda on validation data no longer beats the fixed value significantly (`p = 0.0547`, before `0.0078`). `src/compare_reruns.py` rebuilds both versions and writes the differences to `results/paper_tables_v5/table_rerun_*.csv`. The six original benchmarks use the same logs in both cases.

The tree experiments on the four added benchmarks were run four times (KB14, KB15b, KB16b, KB18a). The first run deployed `lambda = 1` and scored below cyclic XGBoost there at `alpha = 0.5` (0.6365 against 0.6396); all later runs deploy `lambda = 0.5`. At `alpha = 0.1`, `lambda = 1` also beats all nine federated baselines on 10 of 10 benchmarks.

## Main Results (10 Benchmarks, 3 Seeds, Mean 8-Class Macro-F1)

| Method | alpha = 0.5 | alpha = 0.1 |
|---|---|---|
| **RC-FedTree (1 round)** | 0.6818 | 0.6704 |
| RC-FedTree, defences on | 0.6720 | 0.6625 |
| XGBoost trained on pooled rows (100 rounds, not federated) | 0.7003 | 0.7003 |
| FedTree-Hist (50 rounds, pooled rows) | 0.6806 | 0.6806 |
| Cyclic XGBoost | 0.6495 | 0.1679 |
| Equal averaging | 0.6432 | 0.5431 |
| FedRand, adapted to one round | 0.6410 | 0.5071 |
| FedRand, tuned on validation rows | 0.6577 | 0.5894 |
| FedKT (one-shot, needs unlabelled public rows) | 0.5391 | 0.4342 |
| XGBoost on the labelled validation rows alone (not federated) | 0.6878 | 0.6878 |
| Random forests with our pooling | 0.6829 | 0.6733 |
| Neural: Menon-LA | 0.6627 | 0.4902 |
| Neural: FedLC, margin tuned on validation rows | 0.6446 | 0.5078 |

- **Severe skew (`alpha = 0.1`):** RC-FedTree beats three simple pooling rules, cyclic XGBoost, and five neural baselines on every benchmark (Holm `p = 0.0195`).
- **Moderate skew (`alpha = 0.5`):** in the main family only the gains over uncalibrated pooling and MOON are significant; FedRand is tested separately (next point).
- **FedRand (secondary comparison):** RC-FedTree beats our one-round version of FedRand on all 10 benchmarks at both skew levels (Holm `p = 0.0098`), and the version tuned on validation rows on 8 of 10 (`alpha = 0.5`) and all 10 (`alpha = 0.1`). One joint correction over all 15 tests changes nothing at `alpha = 0.1`; at `alpha = 0.5` MOON (0.053) and tuned FedRand (0.078) lose significance.
- **Lying gateways (Theorem 6):** each gateway sends one number, and the expected benign false-block rate stays below the target for any `f` liars. At a 1% target and `alpha = 0.5` the worst two of 15 gateways leave 65.3% of attacks blocked (70.9% without an attack); poisoning leaves four sketch-based schemes at most 16.4%. FedCP-QQ keeps 70.1%, but its worst-case false-block rate exceeds the target in every run. At `alpha = 0.1` our threshold keeps only 26.9% (45.1% without an attack).
- **ICDTA (our implementation):** present-class F1 0.375 and 0.227, against 0.577 and 0.560 for our rules without certification (better on 8 and 9 of 10 benchmarks) and 0.860 and 0.844 for the ensemble.
- **FedKT (secondary comparison):** RC-FedTree beats our implementation of the published one-shot method on all 10 benchmarks at both skew levels (Holm `p = 0.0039`; `p = 0.0332` if all 17 tests per level are corrected together). FedKT got all validation rows without labels as public data. XGBoost trained on the same rows with their true labels scores higher than RC-FedTree on 7 (`alpha = 0.5`) and 10 (`alpha = 0.1`) benchmarks (uncorrected `p = 0.625` and `0.0020`). The method is therefore meant for settings in which no single place may see labelled rows of all clients.
- **At the Dirichlet splits the pooling matters more than the learner:** random forests with our pooling are not significantly different from RC-FedTree. On real capture days they score lower (0.497 against 0.547).
- **Pooled XGBoost is better:** it beats RC-FedTree on 8 of 10 benchmarks at `alpha = 0.5` and on all 10 at `alpha = 0.1`, by 2 to 3 points of the mean.
- **50-round FedTree-Hist:** not significantly different from undefended RC-FedTree; significantly better than the defended version at `alpha = 0.1`.
- **Capture days as clients (`CSE-CIC-IDS2018`, `K = 10`):** 0.547, against 0.110 for naive pooling, 0.490 for the best neural baseline (FedProx; 0.566 after a post-hoc prior adjustment, though that order was reversed in the previous run), and 0.687 for FedTree-Hist.
- **Step-by-step ablation (Table S23):** from plain averaging to the full method, prior calibration (which also masks unsupported classes) gives 47% of the gain at `alpha = 0.5` and 19% at `alpha = 0.1`, column normalization 12% and 55%, the size and reliability weights 41% and 25%. The shares depend on the order; added last, calibration gives 22% and 4%. Single-class masking adds nothing significant.
- **Each gateway's own model (Table S24):** on the common test set the own models reach 0.5424 (`alpha = 0.5`) and 0.2477 (`alpha = 0.1`) on average, against 0.6818 and 0.6704 for RC-FedTree. On traffic with a gateway's own class mix the deployed model raises mean present-class F1 (0.812 to 0.839 and 0.808 to 0.838) and lowers mean false alarms, but also lowers accuracy (96.5% to 94.5% and 97.9% to 92.7%); at `alpha = 0.1` 52% of the gateways do worse. With the gateway's own class shares as prior the gain is 3.9 and 6.5 points (`table_local_only_own_mix.csv`); on real capture days the own model is better there (0.893 against 0.748).
- **Certified rule lists under severe skew (`alpha = 0.1`, Table S25):** 0.01% / 0.16% / 0.34% / 2.54% mean benign FPR at the four targets; 18, 9, 5, and 2 of 30 lists block nothing. The cost-aware variant then clears almost no benign flow.
- **Certified rule lists (Theorem 5), grown on client-held data, at `alpha = 0.5`:** 0.03% / 0.10% / 0.37% / 2.86% mean benign FPR at 0.1% / 0.5% / 1.0% / 5.0% targets, with 43% of all flows and 20% of benign flows escalated at the 1.0% target. Part of the low rates comes from lists that block nothing (15, 9, 5, and 0 of 30 at the four targets). At the 1.0% target and 5% attacks the list costs 0.28 per flow, against 0.98 for escalating every flow; on the test sets (55% attacks on average) it saves nothing (0.759 against 0.727). On average it is cheaper than both clearing and escalating every flow when about 1% to 61% of flows are attacks (1.3% to 62% at `alpha = 0.1`). This range rests on costs we assumed (`table_cost_sensitivity.csv`, Table S20). The stricter per-rule (LTT) list is cheaper up to about 23% attacks but misses more of them. The cost-aware variant is cheaper than the plain list only when attacks exceed about 46% of traffic.
- **Byzantine clients:** the defences help under blunt spoofing (0.549 vs. 0.349 without them at `f = 3`) and change little under stealth spoofing.
- **Sketch poisoning:** an adaptive attack cuts Auto-Block TPR from 79.5% to 7.7% with L1 screening and from 70.2% to 19.4% with the published Rob-FCP. Without any guard it falls from 82.4% to 10.8%, so at this budget our screen is worse than none.
- **Drift (synthetic shift of benign scores only):** online ACI holds 1.10% post-shift FPR against 34.9% for a static threshold, but mean Auto-Block TPR falls to 59.7%.
- **Drift (real capture days, 1% target):** a static threshold false-blocks 1.27% on average and 4.5% on the worst day; online ACI holds 0.99% and 1.97%. Both miss nearly all attacks of the two drifted days.
- **Certificates and unseen days (negative result):** when the tested capture day is left out of calibration, the certified rule list at a 1% target rises from 0.29% to 6.4% mean FPR; on 21 February two of three lists block 76% and 99% of the benign flows.
- **Pruning (negative result):** the C2-Knapsack selector has no advantage over ranking clients by reliability: over 12 settings it averages 0.6 points less, and 0.5 less than a greedy diversity rule. At 4 MiB, ranking clients by reliability costs 1.0 to 3.5 points of Macro-F1.
- **Latency (one 2.2 GHz Xeon thread):** 1.9 microseconds per flow for the rule list, 11.2 ms for the 15-model teacher.
- **Differential privacy (negative result):** the DP forest reaches 0.20 present-class F1 at `eps = 10` and 0.20 without noise at the deployed `lambda = 0.5`; at `lambda = 1` it reaches 0.37 without noise and 0.03 with it, at 56% benign FPR or worse.

## License
MIT License. See [`LICENSE`](LICENSE).
