"""
Builds the corrected rerun notebooks for the Round 4 review:
  KB16a_trees_6_original_datasets.ipynb   (CPU)
  KB16b_trees_4_added_datasets.ipynb      (CPU)
  KB16c_neural_6_original_datasets.ipynb  (GPU)
  KB16d_neural_4_added_datasets.ipynb     (GPU)

What changed relative to KB15 (IDs from the Round 4 issue register):
  D-1  capped conformal histograms are no longer rounded (core module); clean rows are logged for every guard.
  C-2  the SoleHolderGuard score reaches the pooled output; "ablation_guard_off" is the KB15 behaviour.
  C-6  defended runs keep uncapped client priors; "ablation_capped_priors" is the KB15 behaviour.
  B-1  weights-only (lam=0), calibration-only, and a lambda chosen on validation rows.
  C-1  FedLC gives absent classes the largest margin instead of zero; all neural methods are rerun together.
  A-3  FedCP-QQ with the published rank rule for unequal client sizes.
  C-3  the published Rob-FCP screen; our own screen is logged as "l1_median".
  B-3  noise-free (eps = inf) controls for the private forest.
  B-2  natural-day split: ablations, cyclic XGBoost, FedTree-Hist and the neural methods.
  B-6  Byzantine clients also lie as trust evaluators.
  C-4  shortcut-feature ablation on the four added datasets.
  A-1  cost-aware rule actions under the same certified block set; costs split by true class.
  C-7  hybrid tier with alpha split over its two gates.  C-12 rule scores follow the deployed order.
  A-6  rule thresholds in input-feature units.  A-2 drift test labelled synthetic, with blocking rates.
The definition of "rc_fedtree" (lam=0.5, delta=0.01, guard on, uniform target prior) was fixed before the run.
KB15 logs stay untouched; all output goes to new kb16*_* files.
"""

from build_kb15 import SRC, REPO, cell_helpers, cell_legacy, cell_new4, kb14, sub, write_nb

NAMES = [
    ("kb15a_unified_6legacy.jsonl", "{}.jsonl"), ("kb15a_crc_rule_tables.json", "{}_rule_tables.json"), ("KB15a discovered", "KB16 discovered"),
]
NAMES4 = [
    ("kb15b_unified_4new.jsonl", "{}.jsonl"), ("kb15b_split_audits.json", "{}_split_audits.json"), ("kb15b_crc_rule_tables.json", "{}_rule_tables.json"),
]


def renamed(cell: str, names, stem: str) -> str:
    return sub(cell, [(a, b.format(stem)) for a, b in names])


cell_run = r'''
import hashlib

EDGES_TAIL = make_tail_refined_edges(256, 128, 0.90)
CID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
A_SOC = (0.001, 0.005, 0.01, 0.05)
F_SK = 2   # Byzantine sketch uploaders out of K
SAVED_CRC_RULES = {}
N_XGB_ROUNDS = globals().get("N_XGB_ROUNDS", 100)
N_HIST_ROUNDS = globals().get("N_HIST_ROUNDS", 50)
DP_GRID = globals().get("DP_GRID", ((20, 0.5), (20, 2.0), (20, 10.0), (50, 10.0), (100, 10.0), (20, np.inf), (100, np.inf)))
LAM_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
SCORE_DIR = OUT_DIR / "kb16_scores"
SCORE_DIR.mkdir(exist_ok=True)

# Fields that can reveal the capture setup rather than the attack: OS-specific TCP windows, TTL,
# IP identifiers, and the alerts of another detector. The six original benchmarks were already
# filtered in KB01.
SHORTCUTS = {
    "xiiotid": ["OSSEC_alert", "OSSEC_alert_level"],
    "wustl_iiot_2021": ["sTtl", "dTtl", "sIpId", "dIpId"],
    "iotid20": ["Init_Bwd_Win_Byts"],
    "csecicids2018": ["Init Fwd Win Bytes", "Init Bwd Win Bytes", "Fwd Seg Size Min"],
}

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
        # Conditional costs, so that the mean cost can be recomputed for any attack prevalence.
        "cost_per_benign": float(10.0 * np.mean(act[b] == 2) + np.mean(act[b] == 1)),
        "cost_per_attack": float(25.0 * np.mean(act[a] == 0) + 0.5 * np.mean(act[a] == 1)),
    }

def train_clients(shards, Xs, ys, evals, seed):
    counts = np.zeros((len(shards), N_CLASSES)); rel = np.zeros_like(counts)
    out = [np.zeros((len(shards), len(E), N_CLASSES)) for E in evals]
    for k, sk in enumerate(shards):
        counts[k] = np.bincount(ys[sk], minlength=N_CLASSES)
        m, ck, rel[k], sole = fit_client_xgb(Xs[sk], ys[sk], seed=seed * 100 + k, n_estimators=N_XGB_ROUNDS)
        for o, E in zip(out, evals):
            o[k] = model_predict_full(m, ck, sole, E)
    # Target prior of every headline result: uniform over the classes seen in training.
    tgt = (counts.sum(axis=0) > 0).astype(np.float64)
    return counts, rel, tgt / tgt.sum(), out

def cyclic_xgb(shards, Xs, ys, Xe, seed):
    cyc = None
    for cr in range(3):
        for k, sk in enumerate(shards):
            if len(sk) < 2 or len(np.unique(ys[sk])) < 2:
                continue
            cyc = xgb.train({"objective": "multi:softprob", "num_class": N_CLASSES, "max_depth": 6, "eta": 0.1,
                             "tree_method": "hist", "nthread": 2, "seed": seed + cr * 100 + k},
                            xgb.DMatrix(Xs[sk], label=ys[sk]), num_boost_round=2, xgb_model=cyc)
    return None if cyc is None else cyc.predict(xgb.DMatrix(Xe))

def ablation_pools(p, counts, rel, tgt):
    f = lambda **kw: pool_calibrated_ensemble(list(p), counts, rel, tgt, **kw)
    return {
        "rc_fedtree": f(),
        "ablation_weights_only": f(lam=0.0),
        "ablation_calibration_only": f(uniform_weights=True),
        "ablation_guard_off": f(guard_abstain=False),
        "ablation_lam1.0": f(lam=1.0),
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

        # ---- DP forests: eps = inf is the same mechanism without noise (B-3).: public transform, noisy weights, noisy class support (A-2) ----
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
                           ds=ds, seed=seed, alpha=0.5, T_trees=T_trees, eps=str(eps), mode=tag, scaling="public_signed_log")
        # Non-private control: noise off and train-fitted scaling, which separates the cost of the public transform.
        lo3, hi3 = np.full(Xtr.shape[1], -3.0, dtype=np.float32), np.full(Xtr.shape[1], 3.0, dtype=np.float32)
        forests = [FormallyPrivateRandomForest(n_trees=100, max_depth=5, n_classes=N_CLASSES, eps_total=np.inf,
                                               seed=seed * 100 + k).fit(Xtr_s[sk], ytr[sk], lo3, hi3) for k, sk in enumerate(dp_shards)]
        for tag, kw in (("raw", {"recalibrate": False}), ("recal_deployed", {})):
            log_scores("dp_forest", yte, aggregate_private_forests(forests, Xte_s, **kw), ds=ds, seed=seed, alpha=0.5,
                       T_trees=100, eps="inf", mode=tag, scaling="train_fit_nonprivate")

        for alpha in (0.5, 0.1):
            shards, va_shards = dirichlet_partition_paired(ytr, yva, K, alpha, seed)
            assert all(np.array_equal(a, b) for a, b in zip(shards, dirichlet_partition(ytr, K, alpha, seed)))
            part_id = hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12]
            key = dict(ds=ds, seed=seed, alpha=alpha)
            # Each client splits its own hold-out rows 35/35/30: growth, certification, burn-in.
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow_sh, cal_sh, u0_sh = ([s[role[s] == r] for s in va_shards] for r in range(3))

            counts, rel, tgt, (p_va, p_te) = train_clients(shards, Xtr_s, ytr, (Xva_s, Xte_s), seed)

            def pool(p, cm=counts, rm=rel, **kw):
                return pool_calibrated_ensemble(list(p), cm, rm, tgt, **kw)

            # ---- main comparison, one configuration, one partition (A-1, B-1) ----
            abl = ablation_pools(p_te, counts, rel, tgt)
            rc_te = abl["rc_fedtree"]
            for meth, p in {**baseline_pools(p_te), **abl}.items():
                log_scores("main_tree", yte, p, **key, method=meth, partition=part_id)
            p_cyc = cyclic_xgb(shards, Xtr_s, ytr, Xte_s, seed)
            if p_cyc is not None:
                log_scores("main_tree", yte, p_cyc, **key, method="true_cyclic_xgb", partition=part_id)

            # Lambda chosen on validation rows (the growth split), then scored once on the test rows.
            g_rows = np.concatenate(grow_sh)
            sweep = []
            for lam in LAM_GRID:
                p = pool(p_te, lam=lam)
                val = eval_macro(yva[g_rows], pool(p_va[:, g_rows], lam=lam), True)[0]
                sweep.append((val, lam, p))
                log_scores("lam_sweep", yte, p, **key, lam=lam, val_f1_present=val)
            val, lam, p = max(sweep, key=lambda s: s[0])
            log_scores("main_tree", yte, p, **key, method="rc_fedtree_lam_val", partition=part_id, lam=lam)

            # ---- Shortcut ablation: every client retrained without the listed fields (C-4) ----
            drop = SHORTCUTS.get(ds, [])
            if drop:
                assert set(drop) <= set(fnames), set(drop) - set(fnames)
                kc = [i for i, f in enumerate(fnames) if f not in drop]
                c2, r2, t2, (p2,) = train_clients(shards, Xtr_s[:, kc], ytr, (Xte_s[:, kc],), seed)
                for meth, p in {"equal": p2.mean(axis=0), "rc_fedtree": pool_calibrated_ensemble(list(p2), c2, r2, t2),
                                "true_cyclic_xgb": cyclic_xgb(shards, Xtr_s[:, kc], ytr, Xte_s[:, kc], seed)}.items():
                    if p is not None:
                        log_scores("shortcut_ablation", yte, p, **key, method=meth, dropped=drop)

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
                    # Byzantine clients also lie as evaluators (B-6). Client priors keep the uncapped counts (C-6).
                    u0 = [pv[:, s] for s in u0_sh]
                    trust = federated_l1_trust(u0, cw, lying=range(f_adv))
                    for meth, p in {**baseline_pools(pa),
                                    "rc_fedtree_robust": pool(pa, cw, rw, trust=trust, prior_counts=cm),
                                    "ablation_capped_priors": pool(pa, cw, rw, trust=trust),
                                    "ablation_honest_evaluators": pool(pa, cw, rw, trust=federated_l1_trust(u0, cw), prior_counts=cm),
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
            ben_scores = [1.0 - rc_va[s[yva[s] == 0], 0] for s in cal_sh]
            np.savez_compressed(SCORE_DIR / f"{ds}_s{seed}.npz", s_test=s_te.astype(np.float32), y_test=yte.astype(np.int8),
                                cal_benign=np.concatenate(ben_scores).astype(np.float32),
                                cal_client=np.repeat(np.arange(K), [len(s) for s in ben_scores]).astype(np.int8))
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
                            # Two gates at a_soc / 2 each: benign blocks are at most a_soc in total (C-7).
                            h = federated_certify_rule_list(rules, dflt, [Xva_s[s] for s in cal_sh], [yva[s] for s in cal_sh], a_soc / 2, 0.05, mode)
                            act = np.asarray(predict_crc_rule_list(rules, h, Xte_s)["actions"]).copy()
                            ac, ab, es = three_way_soc_decisions(rc_te, sketch_conformal_quantile(sk_ben.sum(axis=0), a_soc / 2, EDGES_TAIL), q1)
                            esc = act == 1
                            act[esc] = np.where(ab, 2, np.where(es, 1, 0))[esc]
                            append_jsonl({**base, "method": "hybrid_split_alpha", "alpha_soc": a_soc,
                                          "teacher_query_frac": float(esc.mean()), **soc_row(yte, act)})
                            cert = federated_certify_rule_list(rules, dflt, [Xva_s[s] for s in cal_sh], [yva[s] for s in cal_sh], a_soc, 0.05, mode)
                            if seed == 42 and a_soc == 0.01:
                                SAVED_CRC_RULES[ds] = [{
                                    "rule_id": r.rule_id, "conditions_scaled": r.conditions,
                                    "conditions_input_units": raw_unit_conditions(r, fnames, scaler), "class_name": r.class_name,
                                    "mitre_technique": r.mitre_technique, "teacher_score": round(r.teacher_attack_score, 4),
                                    "cal_ben": r.cal_benign_count, "cal_att": r.cal_attack_count, "soc_action": r.soc_action,
                                } for r in rules]
                        if mode == "conformal_score":
                            ca = apply_cost_aware_actions(rules, cert)
                            append_jsonl({**base, "method": f"cost_aware_{name}", "alpha_soc": a_soc,
                                          **soc_row(yte, np.asarray(predict_crc_rule_list(rules, ca, Xte_s)["actions"]))})
            dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed).fit(Xg, yva[g_all]).predict(Xte_s)
            kr, _, _ = extract_cost_sensitive_rules(Xg, Pg, fnames, max_depth=5, min_samples_leaf=20, max_rules=25, false_alarm_weight=2.0, seed=seed)
            for meth, pred in (("direct_dt_pooled", dt), ("kr_distill_pooled", predict_from_rules(kr, Xte_s, default_class=0))):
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
                n_adv = F_SK if l1 is not None else 0
                # Rob-FCP is told the true number of benign clients, its most favourable setting.
                kb = max(1, int((sk_a.sum(axis=1) > 0).sum()) - n_adv)
                for guard in ("none", "count_cap_only", "l1_median", "rob_fcp"):
                    if guard == "none":
                        agg, kept = sk_a.sum(axis=0), sk_a.sum(axis=1) > 0
                    else:
                        agg, kept = robust_aggregate_conformal_sketches(sk_a, sk_a.sum(axis=1), mode=guard, edges=EDGES_TAIL, n_benign=kb)
                    tot = sk_a.sum(axis=1).astype(float)
                    capd = np.where(kept, tot, 0.0)
                    if guard in ("count_cap_only", "l1_median"):
                        capd = np.where(kept, np.minimum(tot, 3.0 * np.median(tot[kept & (tot > 0)])), 0.0)
                    m_adv = capd[:n_adv].sum()
                    q0 = sketch_conformal_quantile(agg, 0.01, EDGES_TAIL, n_extra=kb if guard == "rob_fcp" else 1.0)
                    append_jsonl({"part": "sketch_attack", **key, "alpha_soc": 0.01, "attack": direction, "l1_budget": l1, "guard": guard,
                                  "emp_fpr": float(np.mean(s_te[is_b] > q0)), "ab_tpr": float(np.mean(s_te[is_a] > q0)),
                                  "kept": int(kept.sum()), "adv_kept": int(kept[:n_adv].sum()),
                                  "thm4_bound": 0.01 * (1.0 + m_adv / (capd.sum() - m_adv + 1.0)) if guard == "count_cap_only" else None})

            # ---- One-shot federated thresholds on the same calibration scores (A-3) ----
            for a_soc in A_SOC:
                qa, ka, ca_ = fedcp_qq_threshold(ben_scores, a_soc)
                qs, ks, cs_ = fedcp_qq_threshold(ben_scores, a_soc, search_local=True)
                for meth, q, k_r, cov in (("fedcp_qq_published", qa, ka, ca_), ("fedcp_qq_joint_search", qs, ks, cs_),
                                          ("crc_soc_sketch", sketch_conformal_quantile(sk_ben.sum(axis=0), a_soc, EDGES_TAIL), None, None)):
                    append_jsonl({"part": "fed_threshold", **key, "alpha_soc": a_soc, "method": meth, "server_rank": k_r, "nominal_coverage": cov,
                                  "emp_fpr": float(np.mean(s_te[is_b] > q)), "ab_tpr": float(np.mean(s_te[is_a] > q)), "q": float(q)})

            # ---- Online ACI under a SYNTHETIC score shift (+0.25 from mid-stream); needs benign labels online (A-2) ----
            order = np.random.default_rng([seed, 3]).permutation(np.where(is_b)[0])[:20_000]
            half = len(order) // 2
            for shift in (0.0, 0.25):
                stream = s_te[order].copy()
                stream[half:] = np.clip(stream[half:] + shift, 0.0, 1.0)
                hist = sk_ben.sum(axis=0).astype(np.int64)
                q_static, a_t = sketch_conformal_quantile(hist, 0.01, EDGES_TAIL), 0.01
                errs, tpr = np.zeros(len(stream)), []
                bins = np.clip(np.searchsorted(EDGES_TAIL[1:], stream, side="left"), 0, 255)
                for t, s in enumerate(stream):
                    q_t = sketch_conformal_quantile(hist, float(np.clip(a_t, 1e-5, 0.5)), EDGES_TAIL)
                    errs[t] = s > q_t
                    a_t += 0.005 * (0.01 - errs[t])
                    hist[bins[t]] += 1
                    if t % 500 == 499 or t == len(stream) - 1:
                        tpr.append(float(np.mean(s_te[is_a] > q_t)))
                se = stream > q_static
                append_jsonl({"part": "aci_synthetic", **key, "shift": shift, "n_stream": len(stream),
                              "static_fpr_pre": float(se[:half].mean()), "static_fpr_post": float(se[half:].mean()),
                              "aci_fpr_pre": float(errs[:half].mean()), "aci_fpr_post": float(errs[half:].mean()),
                              "static_ab_tpr": float(np.mean(s_te[is_a] > q_static)), "aci_ab_tpr_mean": float(np.mean(tpr)), "aci_ab_tpr_end": tpr[-1]})

        # ---- Natural capture-day clients ----
        if day_tr is not None:
            days = sorted(np.unique(day_tr).tolist())
            d_sh = [np.where(day_tr == dv)[0] for dv in days]
            cd, rd, td, (pd_te,) = train_clients(d_sh, Xtr_s, ytr, (Xte_s,), seed)
            rows = {**baseline_pools(pd_te), **ablation_pools(pd_te, cd, rd, td),
                    "always_benign": np.eye(N_CLASSES)[np.zeros(len(yte), int)]}
            p_cyc = cyclic_xgb(d_sh, Xtr_s, ytr, Xte_s, seed)
            if p_cyc is not None:
                rows["true_cyclic_xgb"] = p_cyc
            for meth, p in rows.items():
                log_scores("natural_day", yte, p, ds=ds, seed=seed, K_days=len(days), method=meth)
            f8, fp, fpr, _, _ = run_fedtree_hist_dual_comm(d_sh, Xtr_s, ytr, Xte_s, yte, seed=seed, n_rounds=N_HIST_ROUNDS)
            append_jsonl({"part": "natural_day", "ds": ds, "seed": seed, "K_days": len(days), "method": "fedtree_hist_50r",
                          "macro_f1_8cls": f8, "macro_f1_present": fp, "benign_fpr": fpr})
        OUT_RULES.write_text(json.dumps(SAVED_CRC_RULES, indent=2))
        print(f"  {ds} s{seed} done in {time.time() - t0:.1f}s")
import shutil
shutil.make_archive(str(OUT_DIR / (OUT_JSONL.stem + "_scores")), "zip", SCORE_DIR)
print(f"=== KB16 trees complete in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''

# get_data() serves both dataset groups; the natural-day partition is one extra task per seed.
cell_neural = sub(kb14["cell_neural_4new"], [
    ("NEURAL FL ON 4 NEW DATASETS", "NEURAL FL"),
    ("""    torch.manual_seed(seed)
    glob = CanonicalMLP(d_in, N_CLASSES).to(device)
""", """    with _LOG_LOCK:  # CPU generator for the initial weights; seed only this thread's GPU
        torch.random.default_generator.manual_seed(seed)
        glob = CanonicalMLP(d_in, N_CLASSES).to(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)
"""),
    ("""    return f1_r, fpr_r, f1_m, fpr_m
""", """    return f1_r, fpr_r, f1_m, fpr_m, eval_macro(yte, pr_np, True)[0]
"""),
    ("loss = F.cross_entropy(logits - 1.0 * margin_k_t, yb)",
     "loss = F.cross_entropy(logits - 1.0 * margin_k_t, yb)  # Zhang et al. (ICML 2022) Eq. 7, tau = 1; the paper gives no tau value"),
    ("if N_GPUS >= 1 and len(LOADED_DS) > 0:", """DEVICES = [torch.device(f"cuda:{i}") for i in range(N_GPUS)] or globals().get("CPU_TEST_DEVICES", [])
N_ROUNDS_NN = globals().get("N_ROUNDS_NN", 50)
if DEVICES:"""),
    ("tasks = [(ds, alpha, seed) for ds in LOADED_DS for alpha in (0.5, 0.1) for seed in SEEDS]",
     """tasks = [(ds, alpha, seed) for ds in DATASETS for alpha in (0.5, 0.1) for seed in SEEDS]
    tasks += [(ds, "natural_day", seed) for ds in DATASETS if ds == "csecicids2018" for seed in SEEDS]"""),
    ("""        dev = torch.device(f"cuda:{idx % N_GPUS}")
        obj = LOADED_DS[ds_name]
        itr, iva, ite = split_60_20_20(obj["y"], seed)
        Xtr, ytr = obj["X"][itr], obj["y"][itr]
        Xte, yte = obj["X"][ite], obj["y"][ite]
""", """        dev = DEVICES[idx % len(DEVICES)]
        Xtr, ytr, _, _, Xte, yte, _, day_tr = get_data(ds_name, seed)
"""),
    ("sh = dirichlet_partition(ytr, K, alpha, seed)",
     "sh = [np.where(day_tr == d)[0] for d in sorted(np.unique(day_tr))] if alpha == \"natural_day\" else dirichlet_partition(ytr, K, alpha, seed)"),
    # n^(-1/4) grows without bound as n -> 0, so an absent class gets the largest margin (100), not 0.
    ("mg = np.where(cnt > 0, np.power(np.maximum(cnt, 1.0), -0.25), 0.0)", "mg = np.power(np.maximum(cnt, 1e-8), -0.25)"),
    ("f1_r, fpr_r, f1_m, fpr_m = run_mlp_fl(meth, sg, Xte_t, yte, pi_g, Xtr_s.shape[1], dev, seed=seed)",
     "f1_r, fpr_r, f1_m, fpr_m, f1_p = run_mlp_fl(meth, sg, Xte_t, yte, pi_g, Xtr_s.shape[1], dev, seed=seed, rounds=N_ROUNDS_NN)"),
    ('"part": "neural_4new"', '"part": "neural"'),
    ('"f1_8cls_raw": f1_r,', '"f1_8cls_raw": f1_r, "f1_present_raw": f1_p,'),
    ("[GPU{idx % N_GPUS}]", "[{dev}]"),
    ("with ThreadPoolExecutor(max_workers=N_GPUS) as ex:", "with ThreadPoolExecutor(max_workers=len(DEVICES)) as ex:"),
    ("KB14 COMPLETE", "KB16 NEURAL COMPLETE"),
]) + r'''
assert DEVICES and n_rows == 5 * len(tasks), f"expected {5 * len(tasks) if DEVICES else 0} rows, got {n_rows}: is the GPU on?"
'''

if __name__ == "__main__":
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    for tag, what, base, names, body, desc in (
        ("a", "trees_6_original_datasets", cell_legacy, NAMES, cell_run, "Tree ensembles, rules, conformal thresholds, attacks and private forests on the six original benchmarks. CPU."),
        ("b", "trees_4_added_datasets", cell_new4, NAMES4, cell_run, "As KB16a on the four added benchmarks, with the natural-day split and the shortcut ablation. CPU."),
        ("c", "neural_6_original_datasets", cell_legacy, NAMES, cell_neural, "Five neural FL methods with the corrected FedLC margin on the six original benchmarks. GPU T4 x2."),
        ("d", "neural_4_added_datasets", cell_new4, NAMES4, cell_neural, "Five neural FL methods with the corrected FedLC margin on the four added benchmarks and the natural-day split. GPU T4 x2."),
    ):
        stem = f"kb16{tag}_{what}"
        write_nb(f"KB16{tag}_{what}.ipynb", f"# RC-FedTree KB16{tag}: {what.replace('_', ' ')}\n\n{desc}",
                 [core, renamed(base, names, stem), cell_helpers, body])
