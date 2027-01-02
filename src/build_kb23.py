"""
Build the KB23 notebooks: inputs for the liar-tolerant threshold and a published federated tree aggregator.

  KB23a_liar_threshold_icdta_6_original_datasets.ipynb   pairs with KB16a and KB20a
  KB23b_liar_threshold_icdta_4_added_datasets.ipynb      pairs with KB18a and KB20b

Same rows, partitions, seeds, scaler and models as the main comparison. Fixed before the run:
  scores     For both skew levels, the calibration scores of every gateway and the test scores of three systems:
             the ensemble, CRC-RuleList (the score of the rule that a flow meets) and ICDTA. All thresholds and
             attacks are evaluated offline from these files by src/liar_threshold_comparison.py.
  "icdta"    ICDTA4FL-CART (src/icdta_baseline.py). Headline: at most 5000 rules, tighter bound on a shared feature.
             Also logged: 20000 rules, and the paper's literal looser bound.
  "local_cart"  Mean score of the clients' own CART trees of the same depth, as a reference for ICDTA.
  natural_day   CSE-CIC-IDS2018 with its ten capture days as gateways: scores with gateway-specific benign traffic.
  "repeat"   RC-FedTree again, to check that the session reproduces the logged scores.
"""
import json

import build_kb16 as k16
import build_kb20 as k20
from build_kb15 import SRC, sub, write_nb
from build_kb18 import cell_fingerprint, cell_ordered
from build_kb19 import LOGS, cell_check_rows, expected_partitions, expected_rows

cell_run = sub(k20.helpers16, [("kb16_scores", "kb23_scores")]) + r'''
ICDTA_VARIANTS = ((5000, False), (20000, False), (5000, True))

def list_scores(rules, default_score, X):
    """Score of the rule that each flow meets: the certified list blocks by comparing it with one threshold."""
    return np.array([r.teacher_attack_score for r in rules] + [default_score])[_route_rules(rules, X)]

t_all, n_cells = time.time(), 0
for ds in DATASETS:
    for seed in SEEDS:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        cells = [(alpha, *dirichlet_partition_paired(ytr, yva, K, alpha, seed)) for alpha in (0.5, 0.1)]
        if day_tr is not None:
            # The day labels of the hold-out and test rows come from the same split as the rows.
            day_va, day_te = (LOADED_DS[ds]["day"][i] for i in split_60_20_20(LOADED_DS[ds]["y"], seed)[1:])
            days = sorted(np.unique(day_tr).tolist())
            cells.append(("natural_day", [np.where(day_tr == v)[0] for v in days], [np.where(day_va == v)[0] for v in days]))
        for alpha, shards, va_shards in cells:
            if EXPECTED_PARTITIONS is not None and alpha != "natural_day":
                part_id = hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12]
                assert EXPECTED_PARTITIONS[f"{ds}|{seed}|{alpha}"] == part_id, f"{ds} {seed} {alpha}: partition differs from the logged one"
            key = dict(ds=ds, seed=seed, alpha=alpha)
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow_sh, cal_sh, u0_sh = ([s[role[s] == r] for s in va_shards] for r in range(3))
            counts, rel, tgt, (p_va, p_te) = train_clients(shards, Xtr_s, ytr, (Xva_s, Xte_s), seed)
            rc_va, rc_te = (pool_calibrated_ensemble(list(p), counts, rel, tgt) for p in (p_va, p_te))
            log_scores("repeat", yte, rc_te, **key, method="rc_fedtree")

            rules, dflt, _ = federated_grow_covering_rules([Xva_s[s] for s in grow_sh], [rc_va[s] for s in grow_sh], fnames, seed=seed)
            pred = np.array([r.predicted_class for r in rules] + [0])[_route_rules(rules, Xte_s)]
            append_jsonl({"part": "rule_list", **key, "n_rules": len(rules),
                          "macro_f1_present": float(f1_score(yte, pred, labels=np.unique(yte), average="macro", zero_division=0)),
                          "macro_f1_8cls": float(f1_score(yte, pred, labels=np.arange(N_CLASSES), average="macro", zero_division=0)),
                          **soc_row(yte, np.where(pred != 0, 2, 0))})

            t1 = time.time()
            trees, info = icdta_fit(Xtr_s, ytr, shards, N_CLASSES, seed, variants=ICDTA_VARIANTS)
            t_icdta = time.time() - t1
            for (cap, literal), tree in trees.items():
                p = predict_tree(tree, Xte_s, N_CLASSES)
                log_scores("icdta", yte, p, **key, max_rules=cap, literal=literal, seconds_all_variants=t_icdta, info=info,
                           **{f"soc_{a}": b for a, b in soc_row(yte, np.where(p.argmax(axis=1) != 0, 2, 0)).items()})
            head = trees[ICDTA_VARIANTS[0]]
            own_f1 = []
            for s in shards:
                p = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=seed).fit(Xtr_s[s], ytr[s]).predict(Xte_s)
                own_f1.append([f1_score(yte, p, labels=lab, average="macro", zero_division=0) for lab in (np.arange(N_CLASSES), np.unique(yte))]
                              + [float(np.mean(p[yte == 0] != 0))])
            append_jsonl({"part": "local_cart", **key, **dict(zip(("macro_f1_8cls", "macro_f1_present", "benign_fpr"), map(float, np.mean(own_f1, axis=0))))})

            cal = np.concatenate([s[yva[s] == 0] for s in cal_sh])
            own = np.repeat(np.arange(len(cal_sh)), [int((yva[s] == 0).sum()) for s in cal_sh])
            np.savez_compressed(SCORE_DIR / f"{ds}_a{alpha}_s{seed}.npz", y_test=yte.astype(np.int8), cal_client=own.astype(np.int8),
                                **({"day_test": np.searchsorted(days, day_te).astype(np.int8)} if alpha == "natural_day" else {}),
                                **{k: np.asarray(v, dtype=np.float32) for k, v in dict(
                                    ensemble_test=1.0 - rc_te[:, 0], ensemble_cal=1.0 - rc_va[cal, 0],
                                    rules_test=list_scores(rules, dflt, Xte_s), rules_cal=list_scores(rules, dflt, Xva_s[cal]),
                                    icdta_test=1.0 - predict_tree(head, Xte_s, N_CLASSES)[:, 0],
                                    icdta_cal=1.0 - predict_tree(head, Xva_s[cal], N_CLASSES)[:, 0]).items()})
            n_cells += 1
        print(f"  {ds} s{seed} done in {(time.time() - t0) / 60:.1f} min, {(time.time() - t_all) / 60:.0f} min so far", flush=True)

import shutil
shutil.make_archive(str(OUT_DIR / (OUT_JSONL.stem + "_scores")), "zip", SCORE_DIR)

res = pd.read_json(OUT_JSONL, lines=True, dtype={"alpha": object})
res["alpha"] = res.alpha.astype(str)
assert n_cells == (2 * len(DATASETS) + ("csecicids2018" in DATASETS)) * len(SEEDS) == len(res[res.part == "local_cart"]) == len(res[res.part == "repeat"]) == len(res[res.part == "rule_list"]) == len(list(SCORE_DIR.glob("*.npz")))
assert len(res[res.part == "icdta"]) == len(ICDTA_VARIANTS) * n_cells and np.isfinite(res.macro_f1_8cls).all()
rep = res[res.part == "repeat"]
dif = pd.Series({k: v - EXPECTED_SCORES[k] for k, v in zip(rep.ds + "|" + rep.seed.astype(str) + "|" + rep.alpha.astype(str) + "|rc_fedtree", rep.macro_f1_8cls) if k in EXPECTED_SCORES}, dtype=float)
if len(dif):
    print(f"Repeated scores: {len(dif)}, largest difference {dif.abs().max():.5f} at {dif.abs().idxmax()}")
print(res[res.part == "icdta"].pivot_table(index=["max_rules", "literal"], columns="alpha", values=["macro_f1_8cls", "macro_f1_present", "benign_fpr", "seconds_all_variants"]).round(4).to_string())
print(res[res.part.isin(["repeat", "rule_list", "local_cart"])].pivot_table(index="part", columns="alpha", values=["macro_f1_8cls", "macro_f1_present", "benign_fpr"]).round(4).to_string())
print(f"=== KB23 COMPLETE: {len(res)} rows in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''


def notebook_cells(tag):
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    icdta = (SRC / "icdta_baseline.py").read_text(encoding="utf-8")
    if tag == "a":
        stem, log = "kb23a_liar_threshold_icdta_6_original_datasets", "kb16a_trees_6_original_datasets.jsonl"
        base = k16.renamed(k16.cell_legacy, [(a, b.replace("KB16", "KB23")) for a, b in k16.NAMES], stem)
        helpers, n = k16.cell_helpers, 6
        check = 'assert len(DATASETS) == 6, f"expected 6 datasets, got {DATASETS}"\n'
    else:
        stem, log = "kb23b_liar_threshold_icdta_4_added_datasets", "kb18a_trees_4_added_datasets.jsonl"
        base = k16.renamed(cell_ordered, k16.NAMES4, stem)
        helpers, n = k16.cell_helpers + cell_fingerprint, 4
        check = f"EXPECTED_ROWS = {json.dumps(expected_rows('kb18a_trees_4_added_datasets_split_audits.json'), indent=1)}\n" + cell_check_rows
    parts = expected_partitions(log)
    scores = {k: v for k, v in k20.expected_scores(log).items() if k.endswith("|rc_fedtree")}
    assert len(parts) == 6 * n == len(scores), (len(parts), len(scores))
    check += f"EXPECTED_PARTITIONS = {json.dumps(parts, indent=1)}\nEXPECTED_SCORES = {json.dumps(scores, indent=1)}\n"
    return stem, [core, icdta, base, helpers, check, cell_run]


if __name__ == "__main__":
    for tag, desc in (("a", "Calibration scores for the liar-tolerant threshold and the ICDTA baseline on the six original benchmarks. CPU."),
                      ("b", "The same on the four added benchmarks. CPU.")):
        stem, cells = notebook_cells(tag)
        write_nb("KB23" + stem[4:] + ".ipynb", f"# RC-FedTree KB23{tag}: {stem[6:].replace('_', ' ')}\n\n{desc}", cells)
