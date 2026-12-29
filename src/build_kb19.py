"""
Build the KB19 notebooks: FedRand (Babalola et al., TrustCom 2025) on the splits of the main comparison.

  KB19a_fedrand_6_original_datasets.ipynb   pairs with KB16a
  KB19b_fedrand_4_added_datasets.ipynb      pairs with KB18a, and adds the capture-day clients

The method is in src/fedrand.py. Rows, scaler, client partitions and seeds are those of the paper; the
notebooks stop if a partition differs from the logged one. Fixed before the run:
  * headline row: one round, all clients, 100 trees per client (we use 100 boosting rounds), purity
    sorting and the strategy its authors recommend ("fedrand");
  * "fedrand_val": the best of all 18 one-round settings on validation rows, scored once on test rows;
  * every other setting is logged under its own name, including the published 20-round protocol.
"rf_equal_soft" and "rf_rc_pooling" use the same forests with plain averaging and with our pooling, so
that the effect of the learner can be told apart from the effect of the pooling.
"""
import json

import build_kb16 as k16
from build_kb15 import REPO, SRC, write_nb
from build_kb18 import cell_fingerprint, cell_ordered

LOGS = REPO / "results" / "metrics_v2"


def expected_partitions(log_name):
    """Client partition hashes of the main comparison: 'dataset|seed|alpha' -> hash."""
    out = {}
    for line in (LOGS / log_name).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["part"] == "main_tree":
            key = f"{r['ds']}|{r['seed']}|{r['alpha']}"
            assert out.setdefault(key, r["partition"]) == r["partition"], key
    return out


def expected_rows(audit_name):
    a = json.loads((LOGS / audit_name).read_text(encoding="utf-8"))
    return {d: [v["rows_sha"], v["split_sha"]] for d, v in a.items()}


cell_check_rows = r'''
for _ds, (_rows, _split) in EXPECTED_ROWS.items():
    assert [AUDITS[_ds]["rows_sha"], AUDITS[_ds]["split_sha"]] == [_rows, _split], f"{_ds}: rows or splits differ from KB18"
print("Rows and splits are identical to KB18.")
'''

cell_run = r'''
import hashlib

TREE_GRID = globals().get("TREE_GRID", (3, 10, 100))   # 3 and 10 are published settings
T_MAX = max(TREE_GRID)
MAIN = ("weighted_best_and_random_weak", T_MAX)

def score_row(yte, p, **kw):
    f8, fpr = eval_macro(yte, p, False)
    fp, _ = eval_macro(yte, p, True)
    append_jsonl({"part": "fedrand", **kw, "macro_f1_8cls": f8, "macro_f1_present": fp, "benign_fpr": fpr})
    return f8

def forest_probe(yk, Xk, seed):
    def fit_pred(Xa, ya, Xb):
        f = fit_client_forest(Xa, ya, min(40, T_MAX), seed)
        out = np.zeros((len(Xb), N_CLASSES)); out[:, f.classes_] = f.predict_proba(Xb)
        return out
    return compute_probe_reliability(yk, fit_pred, Xk, N_CLASSES, seed=seed)[1]

def run_cell(ds, seed, alpha, shards, Xtr_s, ytr, Xva_s, yva, Xte_s, yte):
    t0 = time.time()
    key = dict(ds=ds, seed=seed, alpha=alpha, n_clients=len(shards),
               partition=hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12])
    if alpha != "natural_day" and EXPECTED_PARTITIONS is not None:
        assert EXPECTED_PARTITIONS[f"{ds}|{seed}|{alpha}"] == key["partition"], f"{key}: partition differs from the logged one"
    n_va, X_ev = len(yva), np.vstack([Xva_s, Xte_s])
    votes, imp, nodes, sizes = [], [], [], []
    counts = np.zeros((len(shards), N_CLASSES)); rel = np.zeros_like(counts)
    p_rf, p_rc = [], []
    for k, sk in enumerate(shards):
        rf_seed = seed * 100 + k
        f = fit_client_forest(Xtr_s[sk], ytr[sk], T_MAX, rf_seed)
        v, p = forest_votes(f, X_ev, N_CLASSES)
        votes.append(v); sizes.append(len(sk)); p_rf.append(p[n_va:])
        imp.append(np.array([tree_impurity(t) for t in f.estimators_]))
        nodes.append(np.array([t.tree_.node_count for t in f.estimators_]))
        counts[k] = np.bincount(ytr[sk], minlength=N_CLASSES)
        rel[k] = forest_probe(ytr[sk], Xtr_s[sk], rf_seed)
        sole = np.unique(ytr[sk])
        p_rc.append(p[n_va:] if len(sole) > 1 else SoleHolderGuard(sole_class=int(sole[0]), n_classes=N_CLASSES, seed=rf_seed).fit(Xtr_s[sk]).predict_proba(Xte_s))
        del f

    def global_forest(sel, **kw):
        s = vote_shares(votes, sel, N_CLASSES)
        up = np.zeros(len(shards))
        for k, t in set(sel):
            up[k] += nodes[k][t]
        val = eval_macro(yva, s[:n_va], False)[0]
        info = dict(**kw, val_f1_8cls=val, global_trees=len(sel), distinct_trees=len(set(sel)),
                    clients_used=int((up > 0).sum()), nodes_total=int(up.sum()), nodes_max_client=int(up.max()))
        return val, info, s[n_va:]

    one_round = []
    for T in TREE_GRID:
        for strat in FEDRAND_STRATEGIES:
            sel = select_trees([i[:T] for i in imp], sizes, strat, np.random.default_rng([seed, T, 19]))
            val, info, p = global_forest(sel, protocol="one_round_all_clients", strategy=strat, trees_per_client=T)
            one_round.append((val, info, p))
            score_row(yte, p, **key, method="fedrand" if (strat, T) == MAIN else "fedrand_setting", **info)
        sel = multi_round_selection([i[:T] for i in imp], sizes, MAIN[0], np.random.default_rng([seed, T, 20]))
        _, info, p = global_forest(sel, protocol="20_rounds_10pct_clients", strategy=MAIN[0], trees_per_client=T)
        score_row(yte, p, **key, method="fedrand_published_protocol", **info)
    val, info, p = max(one_round, key=lambda o: o[0])
    best = score_row(yte, p, **key, method="fedrand_val", **info)

    tgt = (counts.sum(axis=0) > 0).astype(np.float64); tgt /= tgt.sum()
    score_row(yte, np.mean(p_rf, axis=0), **key, method="rf_equal_soft", trees_per_client=T_MAX)
    score_row(yte, pool_calibrated_ensemble(p_rc, counts, rel, tgt), **key, method="rf_rc_pooling", trees_per_client=T_MAX)
    print(f"  {ds} s{seed} alpha={alpha}: fedrand_val {best:.4f}, {time.time() - t0:.0f}s")

t_all, n_cells = time.time(), 0
for ds in DATASETS:
    for seed in SEEDS:
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        parts = {a: dirichlet_partition(ytr, K, a, seed) for a in (0.5, 0.1)}
        if day_tr is not None:
            parts["natural_day"] = [np.where(day_tr == d)[0] for d in sorted(np.unique(day_tr).tolist())]
        for alpha, shards in parts.items():
            run_cell(ds, seed, alpha, shards, Xtr_s, ytr, Xva_s, yva, Xte_s, yte)
            n_cells += 1

res = pd.read_json(OUT_JSONL, lines=True)
assert len(res) == n_cells * (len(TREE_GRID) * (len(FEDRAND_STRATEGIES) + 1) + 3), f"{len(res)} rows for {n_cells} cells"
assert np.isfinite(res[["macro_f1_8cls", "macro_f1_present", "benign_fpr"]].to_numpy()).all()
res["alpha"] = res["alpha"].astype(str)
print(res[res.method != "fedrand_setting"].groupby(["alpha", "method", "trees_per_client"])[["macro_f1_8cls", "macro_f1_present", "benign_fpr"]].mean().round(4).to_string())
print(res[res.protocol == "one_round_all_clients"].query("method != 'fedrand_val'").pivot_table(index=["strategy", "trees_per_client"], columns="alpha", values="macro_f1_8cls").round(4).to_string())
print(f"=== KB19 COMPLETE: {len(res)} rows in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''


def notebook_cells(tag):
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    method = (SRC / "fedrand.py").read_text(encoding="utf-8")
    if tag == "a":
        stem, names = "kb19a_fedrand_6_original_datasets", [(a, b.replace("KB16", "KB19")) for a, b in k16.NAMES]
        logged = expected_partitions("kb16a_trees_6_original_datasets.jsonl")
        base, helpers = k16.renamed(k16.cell_legacy, names, stem), k16.cell_helpers
        check = 'assert len(DATASETS) == 6, f"expected 6 datasets, got {DATASETS}"\n'
        assert len(logged) == 36
    else:
        stem = "kb19b_fedrand_4_added_datasets"
        logged = expected_partitions("kb18a_trees_4_added_datasets.jsonl")
        rows = expected_rows("kb18a_trees_4_added_datasets_split_audits.json")
        base = k16.renamed(cell_ordered, k16.NAMES4, stem)
        helpers = k16.cell_helpers + cell_fingerprint
        check = f"EXPECTED_ROWS = {json.dumps(rows, indent=1)}\n" + cell_check_rows
        assert len(logged) == 24 and len(rows) == 4
    check += f"EXPECTED_PARTITIONS = {json.dumps(logged, indent=1)}\n"
    return stem, [core, method, base, helpers, check, cell_run]


if __name__ == "__main__":
    for tag, desc in (("a", "FedRand on the six original benchmarks, paired with KB16a. CPU."),
                      ("b", "FedRand on the four added benchmarks and the capture-day clients, paired with KB18a. CPU.")):
        stem, cells = notebook_cells(tag)
        write_nb("KB19" + stem[4:] + ".ipynb", f"# RC-FedTree KB19{tag}: {stem[6:].replace('_', ' ')}\n\n{desc}", cells)
