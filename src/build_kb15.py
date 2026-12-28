"""
Builds the corrected rerun notebooks for the Round 3 critical issues:
  KB15a_unified_rerun_6legacy.ipynb  (six original benchmarks, CPU is enough)
  KB15b_unified_rerun_4new.ipynb     (four added benchmarks, CPU)
  KB15c_neural_iotid20.ipynb         (neural baselines on relabelled IoTID20, GPU)

What changed relative to KB12 / KB13 / KB14:
  A-1  every "rc_fedtree" row uses DEPLOYED_LAM / DEPLOYED_DELTA; lam=1.0 is logged only as
       "ablation_lam1.0".
  A-2  the DP forests see a data-independent transform; client weights and class support come from
       noisy counts.
  B-1  Cyclic XGB and FedTree-Hist run on the same shards, scaler and seeds as RC-FedTree.
  C-4  the stealth attack is the one described in Section 3.2.
  C-10 the attack-side threshold has the +1 correction (in the core module).
  D-1  the tail-surgery experiment is logged against Theorem 4 only.
  D-2  rule growth, certification and L1 trust use client-held shards; the pooled
       variant is kept as a labelled reference.
  D-4  the IoTID20 "mirai-ackflooding" label is mapped.
KB13 / KB14 and their logs are left untouched; all output goes to new kb15*_*.json(l) files.
"""

import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"


def load_cells(builder: str) -> dict:
    """String cells of an earlier builder, read without executing it."""
    out = {}
    for node in ast.parse((SRC / builder).read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            out[node.targets[0].id] = node.value.value
    return out


def sub(text: str, pairs) -> str:
    for old, new in pairs:
        assert text.count(old) == 1, (text.count(old), old)
        text = text.replace(old, new)
    return text


KEEP_OLD = "p.rename(p.with_name(p.name + f\".{int(time.time())}.bak\"))"

kb13, kb14 = load_cells("build_kb13.py"), load_cells("build_kb14.py")

cell_legacy = sub(kb13["cell_setup"], [
    ("kb13_novelty_6ds.jsonl", "kb15a_unified_6legacy.jsonl"),
    ("kb13_crc_rule_tables_all6.json", "kb15a_crc_rule_tables.json"),
    ("p.unlink()", KEEP_OLD),
    ("KB13 discovered", "KB15a discovered"),
]) + r'''
DATASETS = AVAILABLE_DS

def get_data(ds, seed):
    Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed)
    return Xtr, ytr, Xva, yva, Xte, yte, fnames, None
'''

cell_new4 = sub(kb14["cell_audit_and_build"], [
    ("kb14_4new_datasets.jsonl", "kb15b_unified_4new.jsonl"),
    ("kb14_split_audits.json", "kb15b_split_audits.json"),
    ("kb14_crc_rule_tables_4new.json", "kb15b_crc_rule_tables.json"),
    ("p.unlink()", KEEP_OLD),
    ('"mirai-ack flooding": "DDoS",', '"mirai-ack flooding": "DDoS", "mirai-ackflooding": "DDoS",'),
]) + r'''
if "iotid20" in AUDITS:
    assert AUDITS["iotid20"]["unmapped_dropped"] == 0, "IoTID20 still has unmapped labels"
DATASETS = list(LOADED_DS)

def get_data(ds, seed):
    obj = LOADED_DS[ds]
    itr, iva, ite = split_60_20_20(obj["y"], seed)
    X, y, day = obj["X"], obj["y"], obj["day"]
    return X[itr], y[itr], X[iva], y[iva], X[ite], y[ite], obj["fnames"], None if day is None else day[itr]
'''

cell_helpers = kb14["cell_run_suite"].split("EDGES_TAIL = make_tail_refined_edges")[0]
assert "def run_fedtree_hist_dual_comm" in cell_helpers and "lam=" not in cell_helpers

cell_run = r'''
import hashlib

EDGES_TAIL = make_tail_refined_edges(256, 128, 0.90)
CID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
A_SOC = (0.001, 0.005, 0.01, 0.05)
F_SK = 2   # Byzantine sketch uploaders out of K
SAVED_CRC_RULES = {}
N_XGB_ROUNDS = globals().get("N_XGB_ROUNDS", 100)
N_HIST_ROUNDS = globals().get("N_HIST_ROUNDS", 50)
DP_GRID = globals().get("DP_GRID", ((20, 0.5), (20, 2.0), (20, 10.0), (50, 10.0), (100, 10.0)))

def norm_rows(p):
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)

def baseline_pools(p):
    lo = max(1, int(0.2 * len(p)))
    return {
        "equal": p.mean(axis=0),
        "coord_median": norm_rows(np.median(p, axis=0)),
        "trimmed_mean": norm_rows(np.sort(p, axis=0)[lo:len(p) - lo].mean(axis=0)),
    }

def log_scores(part, yte, probas, **kw):
    f8, fpr = eval_macro(yte, probas, False)
    fp, _ = eval_macro(yte, probas, True)
    append_jsonl({"part": part, **kw, "macro_f1_8cls": f8, "macro_f1_present": fp, "benign_fpr": fpr})

def soc_row(yte, act):
    b, a = yte == 0, yte > 0
    cost = 10.0 * np.sum(b & (act == 2)) + 25.0 * np.sum(a & (act == 0)) + np.sum(b & (act == 1)) + 0.5 * np.sum(a & (act == 1))
    return {
        "benign_fpr": float(np.mean(act[b] == 2)), "auto_block_tpr": float(np.mean(act[a] == 2)),
        "total_caught_tpr": float(np.mean(act[a] >= 1)), "total_esc_rate": float(np.mean(act == 1)),
        "soc_cost": float(cost / len(yte)),
    }

def corrupt_probas(p, attack):
    if attack == "blunt":
        return np.roll(p, 1, axis=1)
    q = p.copy()  # stealth, Section 3.2: DDoS and Malware mass is redirected to Benign
    for c in ("DDoS", "Malware"):
        q[:, 0] += q[:, CID[c]]
        q[:, CID[c]] = 0.0
    return q

def corrupt_metadata(counts, rel, f_adv, attack):
    cm, rm = counts.copy(), rel.copy()
    med_n = max(float(np.median(counts.sum(axis=1))), 1.0)
    for ak in range(f_adv):
        share = counts[ak] / max(counts[ak].sum(), 1.0)
        if attack == "blunt":
            cm[ak] = share * 1e9
            rm[ak] = 1.0
        else:
            cm[ak] = share * 1.9 * med_n
            for c in range(N_CLASSES):
                pos = counts[:, c] > 0
                if pos.any():
                    m = np.median(rel[pos, c])
                    rm[ak, c] = min(1.0, m + 1.4 * np.median(np.abs(rel[pos, c] - m)))
    return cm, rm

t_all = time.time()
for ds in DATASETS:
    for seed in SEEDS:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        is_b, is_a = yte == 0, yte > 0

        # ---- DP forests: public transform, noisy weights, noisy class support (A-2) ----
        dp_shards = dirichlet_partition(ytr, K, 0.5, seed)
        Ztr, Zte = public_signed_log_scale(Xtr), public_signed_log_scale(Xte)
        lo, hi = np.full(Ztr.shape[1], -1.0, dtype=np.float32), np.full(Ztr.shape[1], 1.0, dtype=np.float32)
        for T_trees, eps in DP_GRID:
            forests = [
                FormallyPrivateRandomForest(n_trees=T_trees, max_depth=5, n_classes=N_CLASSES, eps_total=eps,
                                            eps_counts_frac=0.15, seed=seed * 100 + k).fit(Ztr[sk], ytr[sk], lo, hi)
                for k, sk in enumerate(dp_shards)
            ]
            for tag, kw in (("raw", {"recalibrate": False}), ("recal_deployed", {}), ("ablation_lam1.0", {"lam": 1.0})):
                log_scores("dp_forest", yte, aggregate_private_forests(forests, Zte, **kw),
                           ds=ds, seed=seed, alpha=0.5, T_trees=T_trees, eps=eps, mode=tag, scaling="public_signed_log")

        for alpha in (0.5, 0.1):
            shards, va_shards = dirichlet_partition_paired(ytr, yva, K, alpha, seed)
            assert all(np.array_equal(a, b) for a, b in zip(shards, dirichlet_partition(ytr, K, alpha, seed)))
            part_id = hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12]
            key = dict(ds=ds, seed=seed, alpha=alpha)
            # Each client splits its own hold-out rows 35/35/30: growth, certification, burn-in.
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow_sh, cal_sh, u0_sh = ([s[role[s] == r] for s in va_shards] for r in range(3))

            counts = np.zeros((K, N_CLASSES)); rel = np.zeros((K, N_CLASSES))
            p_va = np.zeros((K, len(yva), N_CLASSES)); p_te = np.zeros((K, len(yte), N_CLASSES))
            for k, sk in enumerate(shards):
                counts[k] = np.bincount(ytr[sk], minlength=N_CLASSES)
                m, ck, rel[k], sole = fit_client_xgb(Xtr_s[sk], ytr[sk], seed=seed * 100 + k, n_estimators=N_XGB_ROUNDS)
                p_va[k] = model_predict_full(m, ck, sole, Xva_s)
                p_te[k] = model_predict_full(m, ck, sole, Xte_s)
            tgt = (counts.sum(axis=0) > 0).astype(np.float64)
            tgt /= tgt.sum()

            def pool(p, cm=counts, rm=rel, **kw):
                return pool_calibrated_ensemble(list(p), cm, rm, tgt, **kw)

            # ---- main comparison, one configuration, one partition (A-1, B-1) ----
            rc_te = pool(p_te)
            for meth, p in {**baseline_pools(p_te), "rc_fedtree": rc_te, "ablation_lam1.0": pool(p_te, lam=1.0)}.items():
                log_scores("main_tree", yte, p, **key, method=meth, partition=part_id,
                           lam=DEPLOYED_LAM if meth == "rc_fedtree" else None)

            cyc = None
            for cr in range(3):
                for k, sk in enumerate(shards):
                    if len(sk) < 2 or len(np.unique(ytr[sk])) < 2:
                        continue
                    cyc = xgb.train({"objective": "multi:softprob", "num_class": N_CLASSES, "max_depth": 6, "eta": 0.1,
                                     "tree_method": "hist", "nthread": 2, "seed": seed + cr * 100 + k},
                                    xgb.DMatrix(Xtr_s[sk], label=ytr[sk]), num_boost_round=2, xgb_model=cyc)
            if cyc is not None:
                log_scores("main_tree", yte, cyc.predict(xgb.DMatrix(Xte_s)), **key, method="true_cyclic_xgb", partition=part_id)

            f8, fp, fpr, mib_d, mib_16 = run_fedtree_hist_dual_comm(shards, Xtr_s, ytr, Xte_s, yte, seed=seed, n_rounds=N_HIST_ROUNDS)
            append_jsonl({"part": "main_tree", **key, "method": "fedtree_hist_50r", "partition": part_id, "macro_f1_8cls": f8,
                          "macro_f1_present": fp, "benign_fpr": fpr, "comm_mib_per_client_all_features": mib_d / K,
                          "comm_mib_per_client_16_features": mib_16 / K})

            # ---- Byzantine clients (C-4), L1 trust computed on client-held U0 (D-2) ----
            for attack, f_list in (("clean", (0,)), ("blunt", (1, 2, 3)), ("stealth", (1, 2, 3))):
                for f_adv in f_list:
                    pa, pv = p_te.copy(), p_va.copy()
                    cm, rm = corrupt_metadata(counts, rel, f_adv, attack) if f_adv else (counts, rel)
                    for ak in range(f_adv):
                        pa[ak], pv[ak] = corrupt_probas(pa[ak], attack), corrupt_probas(pv[ak], attack)
                    cw, rw = winsorize_and_mad_cap(cm, rm)
                    trust = federated_l1_trust([pv[:, s] for s in u0_sh], cw)
                    for meth, p in {**baseline_pools(pa), "rc_fedtree_robust": pool(pa, cw, rw, trust=trust),
                                    "rc_fedtree_no_defence": pool(pa, cm, rm)}.items():
                        log_scores("byzantine", yte, p, **key, attack=attack, f_adv=f_adv, agg=meth)

            if alpha != 0.5:
                continue

            # ---- CRC-SOC and CRC-RuleList on client-held shards (D-2, C-10) ----
            rc_va = pool(p_va)
            g_all, c_all = np.concatenate(grow_sh), np.concatenate(cal_sh)
            Xg, Pg, Xc, yc = Xva_s[g_all], rc_va[g_all], Xva_s[c_all], yva[c_all]
            f_rules, f_dflt, comm = federated_grow_covering_rules([Xva_s[s] for s in grow_sh], [rc_va[s] for s in grow_sh], fnames, seed=seed)
            c_rules, c_dflt = grow_teacher_covering_rules(Xg, Pg, fnames, max_rules=25, max_depth=3, min_cov=40, false_alarm_weight=2.0, seed=seed)

            s_te = 1.0 - rc_te[:, 0]
            sk_ben = np.zeros((K, 256), dtype=np.int64); sk_att = np.zeros(256, dtype=np.int64)
            for k, s in enumerate(cal_sh):
                b, a = s[yva[s] == 0], s[yva[s] > 0]
                if len(b):
                    sk_ben[k] = encode_score_sketch(1.0 - rc_va[b, 0], EDGES_TAIL)
                if len(a):
                    sk_att += encode_score_sketch(1.0 - rc_va[a, yva[a]], EDGES_TAIL).astype(np.int64)
            q1 = sketch_conformal_quantile(sk_att, 0.05, EDGES_TAIL)

            append_jsonl({"part": "rules", **key, "method": "escalate_all", "alpha_soc": 0.0, **soc_row(yte, np.ones(len(yte), int))})
            for name, rules, dflt in (("federated", f_rules, f_dflt), ("pooled_reference", c_rules, c_dflt)):
                base = {"part": "rules", **key, "n_rules": len(rules),
                        "avg_rule_len": float(np.mean([len(r.raw_conds) for r in rules])) if rules else 0.0,
                        **({f"growth_{a}": b for a, b in comm.items()} if name == "federated" else {})}
                raw = np.array([r.predicted_class for r in rules] + [0])[_route_rules(rules, Xte_s)]
                append_jsonl({**base, "method": f"uncertified_{name}", "alpha_soc": 0.0,
                              "macro_f1_present": float(f1_score(yte, raw, labels=np.unique(yte), average="macro", zero_division=0)),
                              **soc_row(yte, np.where(raw != 0, 2, 0))})
                for a_soc in A_SOC:
                    for mode in ("conformal_score", "ltt_bonferroni"):
                        cert = (federated_certify_rule_list(rules, dflt, [Xva_s[s] for s in cal_sh], [yva[s] for s in cal_sh], a_soc, 0.05, mode)
                                if name == "federated" else certify_crc_rule_list(rules, dflt, Xc, yc, a_soc, 0.05, mode))
                        ro = predict_crc_rule_list(rules, cert, Xte_s, yte)
                        append_jsonl({**base, "method": f"crc_rl_{name}_{mode}", "alpha_soc": a_soc,
                                      "macro_f1_present": ro["rule_pred_macro_f1"], "sketch_bytes": cert["sketch_bytes_per_client"],
                                      **soc_row(yte, np.asarray(ro["actions"]))})
                        if name == "federated" and mode == "conformal_score":
                            act = np.asarray(ro["actions"]).copy()
                            ac, ab, es = three_way_soc_decisions(rc_te, sketch_conformal_quantile(sk_ben.sum(axis=0), a_soc, EDGES_TAIL), q1)
                            teach = np.where(ab, 2, np.where(es, 1, 0))
                            append_jsonl({"part": "rules", **key, "method": "teacher_crc_soc", "alpha_soc": a_soc, **soc_row(yte, teach)})
                            esc = act == 1
                            act[esc] = teach[esc]
                            append_jsonl({**base, "method": "hybrid_rules_teacher", "alpha_soc": a_soc,
                                          "teacher_query_frac": float(esc.mean()), **soc_row(yte, act)})
                            if seed == 42 and a_soc == 0.01:
                                SAVED_CRC_RULES[ds] = [{
                                    "rule_id": r.rule_id, "conditions": r.conditions, "class_name": r.class_name,
                                    "mitre_technique": r.mitre_technique, "teacher_score": round(r.teacher_attack_score, 4),
                                    "cal_ben": r.cal_benign_count, "cal_att": r.cal_attack_count, "soc_action": r.soc_action,
                                } for r in rules]
            dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed).fit(Xg, yva[g_all]).predict(Xte_s)
            kr, _, _ = extract_cost_sensitive_rules(Xg, Pg, fnames, max_depth=5, min_samples_leaf=20, max_rules=25, false_alarm_weight=2.0, seed=seed)
            for meth, pred in (("direct_dt", dt), ("kr_distill_kept25", predict_from_rules(kr, Xte_s, default_class=0))):
                append_jsonl({"part": "rules", **key, "method": meth, "alpha_soc": 0.0,
                              "macro_f1_present": float(f1_score(yte, pred, labels=np.unique(yte), average="macro", zero_division=0)),
                              **soc_row(yte, np.where(pred != 0, 2, 0))})

            # ---- Poisoned calibration sketches, compared with Theorem 4 only (D-1) ----
            pos = sk_ben.sum(axis=1) > 0
            med_h = np.median(sk_ben[pos] / sk_ben[pos].sum(axis=1, keepdims=True), axis=0)
            cap_n = int(3 * np.median(sk_ben[pos].sum(axis=1)))
            attacks = [("clean", None, None)] + [(d, l1, None) for d in ("low_fpr_flood", "high_blind") for l1 in (0.04, 0.08, 0.16, 0.32, 0.64)]
            for direction, l1, _ in attacks:
                sk_a = sk_ben.copy()
                if l1 is not None:
                    for ak in range(F_SK):
                        sk_a[ak] = craft_tail_surgery_sketch(med_h, cap_n, 0.01, l1_budget=l1, direction=direction)
                for guard in ("count_cap_only", "rob_fcp_l1"):
                    agg, kept = robust_aggregate_conformal_sketches(sk_a, sk_a.sum(axis=1), mode=guard, edges=EDGES_TAIL)
                    tot = sk_a.sum(axis=1).astype(float)
                    capd = np.where(kept, np.minimum(tot, 3.0 * np.median(tot[kept & (tot > 0)])), 0.0)
                    m_adv = capd[:F_SK].sum() if l1 is not None else 0.0
                    q0 = sketch_conformal_quantile(agg, 0.01, EDGES_TAIL)
                    append_jsonl({"part": "sketch_attack", **key, "alpha_soc": 0.01, "attack": direction, "l1_budget": l1, "guard": guard,
                                  "emp_fpr": float(np.mean(s_te[is_b] > q0)), "ab_tpr": float(np.mean(s_te[is_a] > q0)),
                                  "kept": int(kept.sum()), "adv_kept": int(kept[:F_SK].sum()) if l1 is not None else 0,
                                  "thm4_bound": 0.01 * (1.0 + m_adv / (capd.sum() - m_adv + 1.0))})

        # ---- Natural capture-day clients ----
        if day_tr is not None:
            days = sorted(np.unique(day_tr).tolist())
            cd = np.zeros((len(days), N_CLASSES)); rd = np.zeros_like(cd); pd_te = np.zeros((len(days), len(yte), N_CLASSES))
            for k, dv in enumerate(days):
                sk = np.where(day_tr == dv)[0]
                cd[k] = np.bincount(ytr[sk], minlength=N_CLASSES)
                m, ck, rd[k], sole = fit_client_xgb(Xtr_s[sk], ytr[sk], seed=seed * 100 + k, n_estimators=N_XGB_ROUNDS)
                pd_te[k] = model_predict_full(m, ck, sole, Xte_s)
            td = (cd.sum(axis=0) > 0).astype(np.float64); td /= td.sum()
            rows = {**baseline_pools(pd_te), "rc_fedtree": pool_calibrated_ensemble(list(pd_te), cd, rd, td),
                    "ablation_lam1.0": pool_calibrated_ensemble(list(pd_te), cd, rd, td, lam=1.0),
                    "always_benign": np.eye(N_CLASSES)[np.zeros(len(yte), int)]}
            for meth, p in rows.items():
                log_scores("natural_day", yte, p, ds=ds, seed=seed, K_days=len(days), method=meth)
        OUT_RULES.write_text(json.dumps(SAVED_CRC_RULES, indent=2))
        print(f"  {ds} s{seed} done in {time.time() - t0:.1f}s")
print(f"=== KB15 trees complete in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''

# Neural partitions, scaler and seeds are unchanged by the fixes, so only IoTID20 (relabelled) is rerun.
cell_neural_iotid = sub(kb14["cell_neural_4new"], [
    ("for ds in LOADED_DS for alpha", "for ds in [d for d in LOADED_DS if d == 'iotid20'] for alpha"),
    ("KB14 COMPLETE", "KB15c COMPLETE"),
]) + r'''
assert n_rows == 30, f"expected 30 neural rows (5 methods x 2 alpha x 3 seeds), got {n_rows}: is the GPU on?"
'''


def write_nb(name: str, title: str, cells) -> None:
    for c in cells:
        ast.parse(c)
    lines = lambda t: [l + "\n" for l in t.rstrip("\n").splitlines()]
    nb = {
        "cells": [{"cell_type": "markdown", "metadata": {}, "source": lines(title)}]
        + [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines(c)} for c in cells],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python", "version": "3.10.12"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    out = REPO / "notebooks" / name
    out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {out.relative_to(REPO)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    write_nb("KB15a_unified_rerun_6legacy.ipynb",
             "# KB15a: corrected rerun, six original benchmarks\n\nOne configuration, one partition per (dataset, seed, alpha), client-held calibration data.",
             [core, cell_legacy, cell_helpers, cell_run])
    write_nb("KB15b_unified_rerun_4new.ipynb",
             "# KB15b: corrected rerun, four added benchmarks\n\nAs KB15a, with the IoTID20 label fix and the natural-day split.",
             [core, cell_new4, cell_helpers, cell_run])
    # Attach only the IoTID20 dataset: the loader skips benchmarks whose files are absent.
    write_nb("KB15c_neural_iotid20.ipynb",
             "# KB15c: neural baselines on relabelled IoTID20\n\nFive methods, two alphas, three seeds. Attach only the IoTID20 dataset and turn on GPU T4 x2.",
             [core, cell_new4.replace("kb15b_unified_4new.jsonl", "kb15c_neural_iotid20.jsonl")
              .replace("kb15b_split_audits.json", "kb15c_split_audits.json")
              .replace("kb15b_crc_rule_tables.json", "kb15c_unused_rules.json"),
              cell_helpers, cell_neural_iotid])
