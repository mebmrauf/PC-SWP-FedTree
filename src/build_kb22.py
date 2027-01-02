"""
Build the KB22 notebooks: the tree experiments of the paper without the common feature scaler.

  KB22a_unscaled_trees_rules_6_original_datasets_part1.ipynb   Edge-IIoTset, CICIDS2017, ToN-IoT; pairs with KB16a and KB20a
  KB22c_unscaled_trees_rules_6_original_datasets_part2.ipynb   CICIoT2023, UNSW-NB15, BoT-IoT; the same pairs
  KB22b_unscaled_trees_rules_4_added_datasets.ipynb            pairs with KB18a and KB20b, and adds the capture-day clients

Everywhere else in the paper, every method except the DP forest uses features transformed by
TrainOnlyRobustLogScaler, which is fitted on the pooled training rows. Here the same code, rows, client
partitions and seeds get the unscaled features. Fixed before the run:
  "main_tree", "lam_sweep"  RC-FedTree, its ablations and the tree baselines (KB16 code)
  "centralized"             XGBoost on the pooled rows (KB17 code)
  "ablation", "local_only", rule lists, thresholds, sketch attacks, ACI, capture-day clients (KB20 code)
  "scaled_repeat"           one scaled cell per benchmark (seed 42, alpha = 0.5), to check that the session
                            reproduces the logged scores, so that a difference comes from the scaler
  "scaler_effect"           what the scaler does to the rows: features it makes constant, clipped entries,
                            and rows that become equal, also across the training and test split
"Unscaled" still includes the clip at 1e6 that every model uses. The prepared files of UNSW-NB15 and BoT-IoT
are themselves scaled and clipped at 50 (src/build_kb01b.py); that step cannot be undone here, so these two
benchmarks lose only the second scaling (prepared_file_scaled = true in the logs).
Not repeated: neural baselines, which need scaled inputs, Byzantine clients, FedRand, FedKT and pruning.
The results are evaluated by src/unscaled_comparison.py, which was also written before the run.
"""
import json

import build_kb16 as k16
import build_kb20 as k20
from build_kb15 import SRC, sub, write_nb
from build_kb18 import cell_fingerprint, cell_ordered
from build_kb19 import LOGS, cell_check_rows, expected_partitions, expected_rows


def scaled_scores(log_name):
    """Logged 8-class macro-F1 with the scaler: 'dataset|seed|alpha|method' -> value."""
    out = {}
    for line in (LOGS / log_name).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["part"] in ("main_tree", "natural_day"):
            out[f"{r['ds']}|{r['seed']}|{r.get('alpha', 'natural_day')}|{r['method']}"] = round(r["macro_f1_8cls"], 6)
    return out


cell_unscaled = r'''
PREPARED_SCALED = {"unswnb15", "botiot"}   # files already scaled by src/build_kb01b.py

class NoScaler:
    """Raw features with the clip at 1e6 that every model uses. Fits no statistic."""
    def fit(self, X):
        d = X.shape[1]
        self.mean, self.std, self.heavy = np.zeros(d), np.ones(d), np.zeros(d, dtype=bool)   # read by raw_unit_conditions
        return self

    def transform(self, X):
        return np.clip(np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6).astype(np.float32)

def row_ids(X):
    X = np.ascontiguousarray(X) + 0.0   # -0.0 and 0.0 are the same value
    return np.fromiter((hash(r.tobytes()) for r in X), dtype=np.int64, count=len(X))

def log_scaler_effect(ds, seed, scaler, fnames, raw, scaled, ytr, yte):
    """What the scaler does to the rows. raw and scaled hold (training, hold-out, test) features."""
    Rtr, Str = raw[0], scaled[0]
    varies = Rtr.min(axis=0) != Rtr.max(axis=0)
    flat = np.where(varies & (Str.min(axis=0) == Str.max(axis=0)))[0]
    lost = []
    for j in flat:
        off = Rtr[:, j] != np.float32(scaler.lo[j])   # rows whose value differs from the constant that replaces it
        share = {CANONICAL_CLASSES[c]: float(off[ytr == c].mean()) for c in np.unique(ytr)}
        top = max(share, key=share.get)
        lost.append({"feature": fnames[j], "share_of_rows": float(off.mean()), "top_class": top, "share_in_top_class": share[top]})
    out = {}
    for name, (tr, va, te) in (("raw", raw), ("scaled", scaled)):
        htr, hva, hte = row_ids(tr), row_ids(va), row_ids(te)
        labels = pd.Series(ytr).groupby(htr).nunique()
        seen = np.isin(hte, htr)
        out |= {f"{name}_distinct_train_rows": int(len(labels)),
                f"{name}_train_rows_with_conflicting_label": int(np.isin(htr, labels.index[labels > 1]).sum()),
                f"{name}_test_rows_equal_to_a_train_row": int(seen.sum()),
                f"{name}_attack_test_rows_equal_to_a_train_row": int((seen & (yte > 0)).sum()),
                f"{name}_holdout_rows_equal_to_a_train_row": int(np.isin(hva, htr).sum())}
    append_jsonl({"part": "scaler_effect", "ds": ds, "seed": seed, "prepared_file_scaled": ds in PREPARED_SCALED,
                  "n_train": len(ytr), "n_test": len(yte), "n_attack_test": int((yte > 0).sum()), "n_features": len(fnames),
                  "n_features_varying": int(varies.sum()), "n_features_made_constant": len(flat), "features_made_constant": lost,
                  "clipped_entry_share": float(np.mean((Rtr < scaler.lo) | (Rtr > scaler.hi))),
                  "rows_with_clipped_entry_share": float(np.mean(((Rtr < scaler.lo) | (Rtr > scaler.hi)).any(axis=1))), **out})

def log_main(p_te, p_va, yte, yva, counts, rel, tgt, shards, grow_sh, Xs, ytr, Xe, part_id, **key):
    """Main comparison as in KB16: pooling variants, lambda sweep, cyclic XGBoost and FedTree-Hist."""
    seed, common = key["seed"], dict(**key, partition=part_id)
    for meth, p in {**baseline_pools(p_te), **ablation_pools(p_te, counts, rel, tgt)}.items():
        log_scores("main_tree", yte, p, **common, method=meth)
    p_cyc = cyclic_xgb(shards, Xs, ytr, Xe, seed)
    if p_cyc is not None:
        log_scores("main_tree", yte, p_cyc, **common, method="true_cyclic_xgb")
    f8, fp, fpr, _, _ = run_fedtree_hist_dual_comm(shards, Xs, ytr, Xe, yte, seed=seed, n_rounds=N_HIST_ROUNDS)
    append_jsonl({"part": "main_tree", **common, "method": "fedtree_hist_50r", "macro_f1_8cls": f8, "macro_f1_present": fp, "benign_fpr": fpr})
    if grow_sh is None:
        return
    g, sweep = np.concatenate(grow_sh), []
    for lam in LAM_GRID:
        p = pool_calibrated_ensemble(list(p_te), counts, rel, tgt, lam=lam)
        val = eval_macro(yva[g], pool_calibrated_ensemble(list(p_va[:, g]), counts, rel, tgt, lam=lam), True)[0]
        sweep.append((val, lam, p))
        log_scores("lam_sweep", yte, p, **key, lam=lam, val_f1_present=val)
    val, lam, p = max(sweep, key=lambda s: s[0])
    log_scores("main_tree", yte, p, **common, method="rc_fedtree_lam_val", lam=lam)
'''

_body, _tail = k20.cell_run.split("# How closely this session repeats the logged runs.\n")
cell_run = sub(_body, [
    ("kb20_scores", "kb22_scores"),
    ("t_all, n_cells = time.time(), 0\n", cell_unscaled + "\nt_all, n_cells = time.time(), 0\n"),
    ("""        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
""", """        fitted, scaler = TrainOnlyRobustLogScaler().fit(Xtr), NoScaler().fit(Xtr)
        # From here on the "_s" arrays of the KB16 and KB20 code hold UNSCALED features.
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        with_scaler = [fitted.transform(X) for X in (Xtr, Xva, Xte)]
        log_scaler_effect(ds, seed, fitted, fnames, (Xtr_s, Xva_s, Xte_s), with_scaler, ytr, yte)
        m, ck, _, sole = fit_client_xgb(Xtr_s, ytr, seed=seed, n_estimators=N_XGB_ROUNDS)
        log_scores("centralized", yte, model_predict_full(m, ck, sole, Xte_s), ds=ds, seed=seed, method="xgboost_100")
"""),
    ("            rc_te = log_ablations(yte, p_te, counts, rel, tgt, **key)\n", """            log_main(p_te, p_va, yte, yva, counts, rel, tgt, shards, grow_sh, Xtr_s, ytr, Xte_s, part_id, **key)
            if seed == 42 and alpha == 0.5:
                c0, r0, t0_, (p0,) = train_clients(shards, with_scaler[0], ytr, (with_scaler[2],), seed)
                for meth, p in (("equal", p0.mean(axis=0)), ("rc_fedtree", pool_calibrated_ensemble(list(p0), c0, r0, t0_))):
                    log_scores("scaled_repeat", yte, p, **key, method=meth)
            rc_te = log_ablations(yte, p_te, counts, rel, tgt, **key)
"""),
    ("            days = sorted(np.unique(day_tr).tolist())\n", "            days = sorted(np.unique(day_tr).tolist())\n            d_sh = [np.where(day_tr == d)[0] for d in days]\n"),
    ("train_clients([np.where(day_tr == d)[0] for d in days], Xtr_s", "train_clients(d_sh, Xtr_s"),
    ("            rc_te = log_ablations(yte, pd_te, cd, rd, td, **key)\n", """            log_main(pd_te, pd_va, yte, yva, cd, rd, td, d_sh, None, Xtr_s, ytr, Xte_s, None, **key)
            rc_te = log_ablations(yte, pd_te, cd, rd, td, **key)
"""),
]) + r'''
assert (res[(res.part == "main_tree") & (res.alpha != "natural_day")].groupby(["ds", "seed", "alpha"]).size() == 11).all()
assert len(res[res.part == "scaler_effect"]) == len(DATASETS) * len(SEEDS) == len(res[res.part == "centralized"])

def against_logged(d):
    k = d.ds + "|" + d.seed.astype(str) + "|" + d.alpha + "|" + d.method
    return (d.macro_f1_8cls - k.map(SCALED_SCORES)).astype(float)

# 1. The scaled cells must repeat the logged scores; otherwise the software differs and the comparison is not clean.
rep = against_logged(res[res.part == "scaled_repeat"])
if rep.notna().any():
    print(f"Scaled cells repeated: {rep.notna().sum()}, largest difference from the logged scores {rep.abs().max():.5f}")
    if rep.abs().max() > 0.005:
        print("WARNING: this session does not reproduce the logged scores; rerun the scaled arm in the same session before comparing.")
# 2. Unscaled minus scaled, same rows, partitions and seeds.
mt = res[res.part == "main_tree"].copy()
mt["change"] = against_logged(mt)
print("8-class macro-F1 without the scaler, and change against the logged run with it:")
print(mt.pivot_table(index="method", columns="alpha", values=["macro_f1_8cls", "change"]).round(4).to_string())
print(mt[mt.method == "rc_fedtree"].pivot_table(index="ds", columns="alpha", values=["macro_f1_8cls", "change"]).round(4).to_string())
se = res[res.part == "scaler_effect"]
print(se.groupby("ds")[["n_features_varying", "n_features_made_constant", "rows_with_clipped_entry_share", "raw_distinct_train_rows", "scaled_distinct_train_rows",
                        "raw_test_rows_equal_to_a_train_row", "scaled_test_rows_equal_to_a_train_row", "n_test"]].mean().round(3).to_string())
print(res[res.part == "local_only"].pivot_table(index=["view", "method"], columns="alpha", values=["macro_f1_8cls", "macro_f1_present"]).round(4).to_string())
print(res[res.part == "rules"].pivot_table(index=["method", "alpha_soc"], columns="alpha", values=["benign_fpr", "soc_cost"]).round(4).to_string())
print(f"=== KB22 COMPLETE: {len(res)} rows in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''


PARTS = {"a": ["edgeiiot", "cicids2017", "toniot_network"], "c": ["ciciot2023", "unswnb15", "botiot"]}


def notebook_cells(tag):
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    if tag in PARTS:
        stem, log = f"kb22{tag}_unscaled_trees_rules_6_original_datasets_part{1 if tag == 'a' else 2}", "kb16a_trees_6_original_datasets.jsonl"
        base = k16.renamed(k16.cell_legacy, [(a, b.replace("KB16", "KB22")) for a, b in k16.NAMES], stem)
        helpers, n = k16.cell_helpers, 6
        check = 'assert len(DATASETS) == 6, f"expected 6 datasets, got {DATASETS}"\n' + f"assert set({PARTS[tag]}) <= set(DATASETS)\nDATASETS = {PARTS[tag]}\n"
    else:
        stem, log = "kb22b_unscaled_trees_rules_4_added_datasets", "kb18a_trees_4_added_datasets.jsonl"
        base = k16.renamed(cell_ordered, k16.NAMES4, stem)
        helpers, n = k16.cell_helpers + cell_fingerprint, 4
        check = f"EXPECTED_ROWS = {json.dumps(expected_rows('kb18a_trees_4_added_datasets_split_audits.json'), indent=1)}\n" + cell_check_rows
    parts, scores = expected_partitions(log), scaled_scores(log)
    assert len(parts) == 6 * n and len(scores) == 6 * n * 11 + (33 if tag == "b" else 0), (len(parts), len(scores))
    check += f"EXPECTED_PARTITIONS = {json.dumps(parts, indent=1)}\nSCALED_SCORES = {json.dumps(scores, indent=1)}\n"
    return stem, [core, base, helpers, check, cell_run]


if __name__ == "__main__":
    for tag, desc in (("a", "Tree methods, rule lists and local models on unscaled features, first three original benchmarks. CPU."),
                      ("c", "Tree methods, rule lists and local models on unscaled features, last three original benchmarks. CPU."),
                      ("b", "The same on the four added benchmarks and the capture-day clients. CPU.")):
        stem, cells = notebook_cells(tag)
        write_nb("KB22" + stem[4:] + ".ipynb", f"# RC-FedTree KB22{tag}: {stem[6:].replace('_', ' ')}\n\n{desc}", cells)
