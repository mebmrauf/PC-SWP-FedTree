"""
Build the KB20 notebooks: experiments that the Round 7 review found missing, on the splits of the main comparison.

  KB20a_ablations_local_rules_6_original_datasets.ipynb   pairs with KB16a
  KB20b_ablations_local_rules_4_added_datasets.ipynb      pairs with KB18a, and adds the capture-day clients

Fixed before the run:
  "ablation"   One step at a time from plain averaging to the full method, each step without (lam = 0) and with
               prior calibration (lam = 0.5):
                 mean              every client 1/K (lam = 0 is "Equal Avg"; lam = 0.5 is calibration alone)
                 holders           column normalization: each class is averaged over the clients that hold it
                 holders_guarded   single-class clients also leave classes that others hold
                 size, reliability only one of the two factors of the weight
                 size_reliability  the published weight; lam = 0.5 is the deployed method
  "local_only" Every gateway with its own model alone, next to the pooled model on the same rows:
                 global_test       all test rows
                 own_mix           its share of the hold-out rows, which have the class mix of its training rows
               "rc_fedtree_own_prior" is the pooled model with the gateway's own class shares as target prior. A
               gateway knows these shares, so this is the fair counterpart on its own mix.
  rule lists   The KB16 code for rules, conformal thresholds, poisoned sketches and ACI, unchanged, now at both
               alpha = 0.5 (a repeat, to check that the session reproduces KB16/KB18) and alpha = 0.1 (new).
The notebooks stop if a client partition differs from the logged one, and report how far repeated scores are
from the logged ones.
"""
import json

import build_kb16 as k16
from build_kb15 import SRC, sub, write_nb
from build_kb18 import cell_fingerprint, cell_ordered
from build_kb19 import LOGS, cell_check_rows, expected_partitions, expected_rows


def expected_scores(log_name):
    """Logged values that KB20 repeats: 'dataset|seed|alpha|method' -> value."""
    out = {}
    for line in (LOGS / log_name).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        k = f"{r['ds']}|{r['seed']}|{r.get('alpha')}|{r.get('method')}"
        if r["part"] == "main_tree" and r["method"] in ("equal", "rc_fedtree", "ablation_weights_only", "ablation_calibration_only"):
            out[k] = round(r["macro_f1_8cls"], 6)
        elif r["part"] == "rules" and r["alpha_soc"] == 0.01 and r["method"] in ("crc_rl_federated_conformal_score", "teacher_crc_soc"):
            out[k] = round(r["soc_cost"], 6)
    return out


# Helpers and the block from rule growing to ACI, taken from the KB16 notebook so that both skew levels run the same code.
helpers16, _rest = k16.cell_run.split("t_all = time.time()\n")
_start, _end = "            # ---- CRC-SOC and CRC-RuleList on client-held shards", "        # ---- Natural capture-day clients ----"
assert _rest.count(_start) == 1 and _rest.count(_end) == 1
rules_block = sub(_rest[_rest.index(_start):_rest.index(_end)], [
    ('SCORE_DIR / f"{ds}_s{seed}.npz"', 'SCORE_DIR / f"{ds}_a{alpha}_s{seed}.npz"'),
    ("SAVED_CRC_RULES[ds] = [{", 'SAVED_CRC_RULES[f"{ds}|{alpha}"] = [{'),
])

cell_run = sub(helpers16, [("kb16_scores", "kb20_scores")]) + r'''
def ablation_weights(counts, rel):
    """Weight matrix (client, class) of every ablation step."""
    has = (counts > 0).astype(np.float64)
    ones = np.ones_like(rel)
    flat = np.where(counts > 0, np.e - 1.0, 0.0)   # log1p(e - 1) = 1, so the size factor is constant
    W = lambda c, r, **kw: build_column_normalized_weights(c, r, **kw)
    return {
        "mean": np.full(counts.shape, 1.0 / len(counts)),
        "holders": has / np.maximum(has.sum(axis=0, keepdims=True), 1.0),
        "holders_guarded": W(counts, rel, uniform=True),
        "size": W(counts, ones),
        "reliability": W(flat, rel),
        "size_reliability": W(counts, rel),
    }

def ablation_grid(p, counts, rel, tgt):
    pri = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    cal = {lam: np.stack([calibrate_client_proba(p[k], pri[k], tgt, lam=lam) for k in range(len(p))]) for lam in (0.0, DEPLOYED_LAM)}
    out = {}
    for name, W in ablation_weights(counts, rel).items():
        for lam, q in cal.items():
            # Plain averaging uses the raw client outputs, as "Equal Avg" does everywhere in the paper.
            out[name, lam] = p.mean(axis=0) if (name, lam) == ("mean", 0.0) else norm_rows(np.einsum("knc,kc->nc", q, W))
    ref = ablation_pools(p, counts, rel, tgt)
    for key, old in ((("size_reliability", DEPLOYED_LAM), "rc_fedtree"), (("size_reliability", 0.0), "ablation_weights_only"),
                     (("holders_guarded", DEPLOYED_LAM), "ablation_calibration_only")):
        assert np.allclose(out[key], ref[old], atol=1e-9), f"{key} differs from {old}"
    return out

def log_ablations(yte, p, counts, rel, tgt, **key):
    grid = ablation_grid(p, counts, rel, tgt)
    for (name, lam), q in grid.items():
        log_scores("ablation", yte, q, **key, weights=name, lam=lam)
    return grid["size_reliability", DEPLOYED_LAM]

def log_local_only(p_te, yte, rc_te, p_va, yva, own_rows, counts, rel, tgt, **key):
    """Each gateway alone against the pooled model, on all test rows and on rows with its own class mix."""
    priors = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    for k in range(len(p_te)):
        seen = counts[k] > 0
        unseen_att = [c for c in range(1, N_CLASSES) if not seen[c]]
        for view, y, p, rc in (("global_test", yte, p_te, rc_te), ("own_mix", yva[own_rows[k]], p_va[:, own_rows[k]], None)):
            if len(y) == 0:
                continue
            if rc is None:
                rc = pool_calibrated_ensemble(list(p), counts, rel, tgt)
            # A gateway that has seen one class can only ever answer with it.
            local = p[k] if seen.sum() > 1 else np.tile(seen.astype(np.float64), (len(y), 1))
            new = np.isin(y, unseen_att)
            for meth, q in (("local_only", local), ("rc_fedtree", rc),
                            ("rc_fedtree_own_prior", pool_calibrated_ensemble(list(p), counts, rel, priors[k]))):
                log_scores("local_only", y, q, **key, view=view, method=meth, client=k, n_train=int(counts[k].sum()), n_classes_seen=int(seen.sum()),
                           n_rows=len(y), n_benign=int((y == 0).sum()), n_unseen_attack=int(new.sum()),
                           accuracy=float(np.mean(np.argmax(q, axis=1) == y)),
                           unseen_attack_flagged=float(np.mean(np.argmax(q[new], axis=1) > 0)) if new.any() else None)

t_all, n_cells = time.time(), 0
for ds in DATASETS:
    for seed in SEEDS:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        is_b, is_a = yte == 0, yte > 0
        for alpha in (0.5, 0.1):
            shards, va_shards = dirichlet_partition_paired(ytr, yva, K, alpha, seed)
            part_id = hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12]
            if EXPECTED_PARTITIONS is not None:
                assert EXPECTED_PARTITIONS[f"{ds}|{seed}|{alpha}"] == part_id, f"{ds} {seed} {alpha}: partition differs from the logged one"
            key = dict(ds=ds, seed=seed, alpha=alpha)
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow_sh, cal_sh, u0_sh = ([s[role[s] == r] for s in va_shards] for r in range(3))
            counts, rel, tgt, (p_va, p_te) = train_clients(shards, Xtr_s, ytr, (Xva_s, Xte_s), seed)

            def pool(p, cm=counts, rm=rel, **kw):
                return pool_calibrated_ensemble(list(p), cm, rm, tgt, **kw)

            rc_te = log_ablations(yte, p_te, counts, rel, tgt, **key)
            log_local_only(p_te, yte, rc_te, p_va, yva, va_shards, counts, rel, tgt, **key)
''' + "\n" + rules_block + r'''
            n_cells += 1
        if day_tr is not None:
            # The hold-out day labels come from the same split as the rows.
            day_va = LOADED_DS[ds]["day"][split_60_20_20(LOADED_DS[ds]["y"], seed)[1]]
            days = sorted(np.unique(day_tr).tolist())
            cd, rd, td, (pd_va, pd_te) = train_clients([np.where(day_tr == d)[0] for d in days], Xtr_s, ytr, (Xva_s, Xte_s), seed)
            key = dict(ds=ds, seed=seed, alpha="natural_day")
            rc_te = log_ablations(yte, pd_te, cd, rd, td, **key)
            log_local_only(pd_te, yte, rc_te, pd_va, yva, [np.where(day_va == d)[0] for d in days], cd, rd, td, **key)
        OUT_RULES.write_text(json.dumps(SAVED_CRC_RULES, indent=2))
        print(f"  {ds} s{seed} done in {(time.time() - t0) / 60:.1f} min, {(time.time() - t_all) / 60:.0f} min so far", flush=True)

import shutil
shutil.make_archive(str(OUT_DIR / (OUT_JSONL.stem + "_scores")), "zip", SCORE_DIR)

res = pd.read_json(OUT_JSONL, lines=True, dtype={"alpha": object})
res["alpha"] = res.alpha.astype(str)
assert n_cells == 2 * len(DATASETS) * len(SEEDS)
n_abl = res[res.part == "ablation"].groupby(["ds", "seed", "alpha"]).size()
assert (n_abl == 12).all() and np.isfinite(res[res.part == "ablation"].macro_f1_8cls).all()
for part in ("rules", "sketch_attack", "fed_threshold", "aci_synthetic"):
    n = res[res.part == part].groupby(["ds", "seed", "alpha"]).size()
    assert len(n) == n_cells and n.nunique() == 1, f"{part}: {n.to_dict()}"

# How closely this session repeats the logged runs.
names = {("mean", 0.0): "equal", ("size_reliability", 0.5): "rc_fedtree", ("size_reliability", 0.0): "ablation_weights_only", ("holders_guarded", 0.5): "ablation_calibration_only"}
got = {f"{r.ds}|{r.seed}|{r.alpha}|{names[r.weights, r.lam]}": r.macro_f1_8cls for r in res[res.part == "ablation"].itertuples() if (r.weights, r.lam) in names}
got.update({f"{r.ds}|{r.seed}|{r.alpha}|{r.method}": r.soc_cost for r in res[(res.part == "rules") & (res.alpha_soc == 0.01)].itertuples()})
dif = pd.Series({k: got[k] - v for k, v in EXPECTED_SCORES.items() if k in got}, dtype=float)
if len(dif):
    print(f"Repeated scores: {len(dif)} of {len(EXPECTED_SCORES)}, largest difference {dif.abs().max():.5f} at {dif.abs().idxmax()}, {(dif.abs() > 0.005).sum()} above 0.005")

print(res[res.part == "ablation"].pivot_table(index=["weights", "lam"], columns="alpha", values="macro_f1_8cls").round(4).to_string())
print(res[res.part == "local_only"].pivot_table(index=["view", "method"], columns="alpha", values=["macro_f1_8cls", "macro_f1_present"]).round(4).to_string())
print(res[res.part == "rules"].pivot_table(index=["method", "alpha_soc"], columns="alpha", values=["benign_fpr", "soc_cost"]).round(4).to_string())
print(f"=== KB20 COMPLETE: {len(res)} rows in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''


def notebook_cells(tag):
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    if tag == "a":
        stem, log = "kb20a_ablations_local_rules_6_original_datasets", "kb16a_trees_6_original_datasets.jsonl"
        base = k16.renamed(k16.cell_legacy, [(a, b.replace("KB16", "KB20")) for a, b in k16.NAMES], stem)
        helpers, n = k16.cell_helpers, 6
        check = 'assert len(DATASETS) == 6, f"expected 6 datasets, got {DATASETS}"\n'
    else:
        stem, log = "kb20b_ablations_local_rules_4_added_datasets", "kb18a_trees_4_added_datasets.jsonl"
        base = k16.renamed(cell_ordered, k16.NAMES4, stem)
        helpers, n = k16.cell_helpers + cell_fingerprint, 4
        check = f"EXPECTED_ROWS = {json.dumps(expected_rows('kb18a_trees_4_added_datasets_split_audits.json'), indent=1)}\n" + cell_check_rows
    parts, scores = expected_partitions(log), expected_scores(log)
    assert len(parts) == 6 * n and len(scores) == 6 * n * 4 + 3 * n * 2, (len(parts), len(scores))
    check += f"EXPECTED_PARTITIONS = {json.dumps(parts, indent=1)}\nEXPECTED_SCORES = {json.dumps(scores, indent=1)}\n"
    return stem, [core, base, helpers, check, cell_run]


if __name__ == "__main__":
    for tag, desc in (("a", "Ablation ladder, local-only gateways, and rule lists at both skew levels on the six original benchmarks. CPU."),
                      ("b", "The same on the four added benchmarks and the capture-day clients. CPU.")):
        stem, cells = notebook_cells(tag)
        write_nb("KB20" + stem[4:] + ".ipynb", f"# RC-FedTree KB20{tag}: {stem[6:].replace('_', ' ')}\n\n{desc}", cells)
