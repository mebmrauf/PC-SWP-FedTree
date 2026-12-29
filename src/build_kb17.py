"""
Builds the notebooks that move every remaining older result to the ten benchmarks:
  KB17a_pruning_drift_latency_6_original_datasets.ipynb  (CPU)
  KB17b_pruning_drift_latency_4_added_datasets.ipynb     (CPU)
  KB17c_fedlc_tau_6_original_datasets.ipynb              (GPU)
  KB17d_fedlc_tau_4_added_datasets.ipynb                 (GPU)

Trees (same models, partitions and rules as KB16):
  pruning       byte budgets at both skew levels, K = 15, plus K = 100 at alpha = 0.5
  traffic       measured UBJ bytes per client, up and down
  tail_sketch   tail-refined against uniform 256-bin sketches
  prior_shift   95% benign streams drawn without replacement, prior estimated on a disjoint half
  centralized   LightGBM and XGBoost trained on the pooled rows
  latency       deployed federated rule lists and the 15-model teacher, one thread
  day_shift     CSE-CIC-IDS2018 with capture days as clients: benign FPR on each day, with that
                day inside or outside the calibration data
  day_stream    static and online thresholds on benign flows in true day order
Neural: FedLC with tau chosen on validation rows.
All settings below were fixed before the run. KB16 logs stay untouched.
"""

from build_kb15 import SRC, sub, write_nb
from build_kb16 import NAMES, NAMES4, cell_helpers, cell_legacy, cell_neural, cell_new4, renamed

cell_run = r'''
import platform, re
import lightgbm as lgb

EDGES_TAIL = make_tail_refined_edges(256, 128, 0.90)
EDGES_UNI = np.linspace(0.0, 1.0, 257)
A_SOC = (0.001, 0.005, 0.01, 0.05)
BUDGETS = (0.5, 1.0, 2.0, 4.0)
GUARD_BYTES = 64_000.0   # nominal size of a single-class client's guard, as in the earlier pruning runs
N_XGB_ROUNDS = globals().get("N_XGB_ROUNDS", 100)
N_LGB_ROUNDS = globals().get("N_LGB_ROUNDS", 200)
K_LARGE = globals().get("K_LARGE", 100)

def cpu_name():
    try:
        return next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor()

def log_scores(part, yte, probas, **kw):
    f8, fpr = eval_macro(yte, probas, False)
    append_jsonl({"part": part, **kw, "macro_f1_8cls": f8, "macro_f1_present": eval_macro(yte, probas, True)[0], "benign_fpr": fpr})

def soc_row(yte, act):
    b, a = yte == 0, yte > 0
    cost = 10.0 * np.sum(b & (act == 2)) + 25.0 * np.sum(a & (act == 0)) + np.sum(b & (act == 1)) + 0.5 * np.sum(a & (act == 1))
    fpr, tpr = float(np.mean(act[b] == 2)), float(np.mean(act[a] == 2))
    den = 0.001 * tpr + 0.999 * fpr
    return {"benign_fpr": fpr, "auto_block_tpr": tpr, "total_caught_tpr": float(np.mean(act[a] >= 1)),
            "total_esc_rate": float(np.mean(act == 1)), "benign_esc_rate": float(np.mean(act[b] == 1)),
            "attack_esc_rate": float(np.mean(act[a] == 1)), "soc_cost": float(cost / len(yte)),
            "precision_at_0.1pct": 0.001 * tpr / den if den > 0 else None}

def train_clients(shards, Xs, ys, evals, seed):
    counts = np.zeros((len(shards), N_CLASSES)); rel = np.zeros_like(counts)
    out = [np.zeros((len(shards), len(E), N_CLASSES)) for E in evals]
    size, gains, models = np.zeros(len(shards)), np.zeros((len(shards), Xs.shape[1])), []
    for k, sk in enumerate(shards):
        counts[k] = np.bincount(ys[sk], minlength=N_CLASSES)
        m, ck, rel[k], sole = fit_client_xgb(Xs[sk], ys[sk], seed=seed * 100 + k, n_estimators=N_XGB_ROUNDS)
        size[k] = GUARD_BYTES if sole else len(m.get_booster().save_raw("ubj"))
        gains[k] = 1.0 / Xs.shape[1] if sole else m.feature_importances_
        models.append((m, ck, sole))
        for o, E in zip(out, evals):
            o[k] = model_predict_full(m, ck, sole, E)
    tgt = (counts.sum(axis=0) > 0).astype(np.float64)
    return counts, rel, tgt / tgt.sum(), out, size, gains, models

def run_pruning(p, counts, rel, tgt, size, gains, yte, key, seed):
    sim = build_similarity_matrix(gains, counts)
    rnd = np.random.default_rng([seed, 4]).random(len(size))
    def fill(score, budget):
        sel, used = [], 0.0
        for k in np.argsort(-score, kind="stable"):
            if used + size[k] <= budget:
                sel.append(int(k)); used += size[k]
        return sel
    log_scores("pruning", yte, pool_calibrated_ensemble(list(p), counts, rel, tgt), **key, method="full", budget_mb=None,
               n_sel=len(size), ubj_mb=float(size.sum() / 2**20))
    for mb in BUDGETS:
        B = mb * 2**20
        picks = {"c2_knapsack": select_c2_knapsack_incremental(counts, rel, size, B, sim, beta_div=0.25)[0],
                 "c2_cov_only": select_c2_knapsack_incremental(counts, rel, size, B, sim, beta_div=0.0)[0],
                 "dedes_style": select_dedes_style(rel, sim, size, B),
                 "byte_top_rel": fill(rel.mean(axis=1), B), "byte_top_nk": fill(counts.sum(axis=1), B), "byte_random": fill(rnd, B)}
        for meth, sel in picks.items():
            row = dict(**key, method=meth, budget_mb=mb, n_sel=len(sel), ubj_mb=float(size[sel].sum() / 2**20))
            if sel:
                log_scores("pruning", yte, pool_calibrated_ensemble(list(p), counts, rel, tgt, subset_idx=sel), **row)
            else:  # nothing fits: scored as always predicting Benign, never dropped
                log_scores("pruning", yte, np.eye(N_CLASSES)[np.zeros(len(yte), int)], **row)

def full_proba(m, X):
    out = np.zeros((len(X), N_CLASSES))
    out[:, np.asarray(m.classes_, dtype=int)] = m.predict_proba(X)
    return out

def pct(ts, scale):
    return {"p50": float(np.percentile(ts, 50) * scale), "p95": float(np.percentile(ts, 95) * scale)}

def time_calls(fn, args, warm=20):
    for a in args[:warm]:
        fn(a)
    ts = []
    for a in args:
        t = time.perf_counter(); fn(a); ts.append(time.perf_counter() - t)
    return ts

def make_scalar_matcher(rules, cert):
    """Plain-Python rule interpreter for one flow; checked against predict_crc_rule_list below."""
    prog = [([(int(j), op, float(t)) for j, op, t in r.raw_conds],
             {"Auto-Block": 2, "Analyst-Escalation": 1}.get(r.soc_action, 0)) for r in rules]
    dflt = {"Auto-Block": 2, "Analyst-Escalation": 1}.get(cert["default_action"], 0)
    def act(x):
        for conds, a in prog:
            for j, op, t in conds:
                if (x[j] <= t) if op == "<=" else (x[j] > t):
                    continue
                break
            else:
                return a
        return dflt
    return act

def day_key(name):
    m = re.search(r"(\d{2})-(\d{2})-(\d{4})", str(name))
    assert m, f"no date in {name}"
    return m.group(3) + m.group(2) + m.group(1)

def aci(stream, hist, a_soc, gamma=0.005):
    hist, a_t, err = hist.astype(np.int64).copy(), a_soc, np.zeros(len(stream))
    bins = np.clip(np.searchsorted(EDGES_TAIL[1:], stream, side="left"), 0, 255)
    q = np.zeros(len(stream))
    for t, s in enumerate(stream):
        q[t] = sketch_conformal_quantile(hist, float(np.clip(a_t, 1e-5, 0.5)), EDGES_TAIL)
        err[t] = s > q[t]
        a_t += gamma * (a_soc - err[t])
        hist[bins[t]] += 1
    return err, q

print("CPU:", cpu_name(), "| python", platform.python_version(), "| xgboost", xgb.__version__, "| lightgbm", lgb.__version__, "| numpy", np.__version__)
t_all = time.time()
for ds in DATASETS:
    for seed in SEEDS:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        is_b, is_a = yte == 0, yte > 0

        # ---- Pooled-row references ----
        for name, m in (
            ("lightgbm_b63", lgb.LGBMClassifier(n_estimators=N_LGB_ROUNDS, num_leaves=63, max_bin=63, learning_rate=0.05, min_child_samples=20,
                                                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1)),
            ("lightgbm_b255", lgb.LGBMClassifier(n_estimators=N_LGB_ROUNDS, num_leaves=63, max_bin=255, learning_rate=0.05, min_child_samples=20,
                                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1)),
        ):
            log_scores("centralized", yte, full_proba(m.fit(Xtr_s, ytr), Xte_s), ds=ds, seed=seed, method=name)
        m, ck, _, sole = fit_client_xgb(Xtr_s, ytr, seed=seed, n_estimators=N_XGB_ROUNDS)
        log_scores("centralized", yte, model_predict_full(m, ck, sole, Xte_s), ds=ds, seed=seed, method="xgboost_100")

        for alpha in (0.5, 0.1):
            key = dict(ds=ds, seed=seed, alpha=alpha)
            shards, va_shards = dirichlet_partition_paired(ytr, yva, K, alpha, seed)
            counts, rel, tgt, (p_va, p_te), size, gains, models = train_clients(shards, Xtr_s, ytr, (Xva_s, Xte_s), seed)
            run_pruning(p_te, counts, rel, tgt, size, gains, yte, dict(**key, K=K), seed)
            meta = N_CLASSES * (4 + 4) + 4 * Xtr_s.shape[1]   # counts, reliabilities, feature gains as 4-byte values
            append_jsonl({"part": "traffic", **key, "up_mib_per_client": float((size.mean() + meta) / 2**20),
                          "down_mib_per_client": float(size.sum() / 2**20), "n_single_class": int(sum(s for *_, s in models))})

            # ---- Deployment stream with 5% attacks, drawn without replacement ----
            rng = np.random.default_rng([seed, 5])
            ib, ia = np.where(is_b)[0], np.where(is_a)[0]
            nb = min(len(ib), 3000); na = int(round(nb * 5 / 95))
            if nb >= 380 and na <= len(ia):
                si = np.concatenate([rng.choice(ib, nb, replace=False), rng.choice(ia, na, replace=False)]); rng.shuffle(si)
                u0, ut = si[: len(si) // 2], si[len(si) // 2 :]
                pi_glob = counts.sum(axis=0) / counts.sum()
                pi_em = estimate_target_prior_mlls_em(pool_calibrated_ensemble(list(p_te[:, u0]), counts, rel, pi_glob), pi_glob)
                pools = {"equal": p_te[:, ut].mean(axis=0)}
                for meth, pi in (("rc_fedtree", tgt), ("rc_fedtree_train_prior", pi_glob), ("rc_fedtree_em", pi_em)):
                    pools[meth] = pool_calibrated_ensemble(list(p_te[:, ut]), counts, rel, pi)
                for meth, p in pools.items():
                    log_scores("prior_shift", yte[ut], p, **key, method=meth, n_benign=nb, n_attack=na)

            if alpha != 0.5:
                continue
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow_sh, cal_sh = ([s[role[s] == r] for s in va_shards] for r in (0, 1))
            c_all = np.concatenate(cal_sh)
            rc_va, rc_te = (pool_calibrated_ensemble(list(p), counts, rel, tgt) for p in (p_va, p_te))
            b, a = c_all[yva[c_all] == 0], c_all[yva[c_all] > 0]

            # ---- Tail-refined against uniform bins, same 1.0 KiB ----
            for sk_name, E in (("uniform_256", EDGES_UNI), ("tail_refined", EDGES_TAIL)):
                hb, ha = encode_score_sketch(1.0 - rc_va[b, 0], E), encode_score_sketch(1.0 - rc_va[a, yva[a]], E)
                q1 = sketch_conformal_quantile(ha, 0.05, E)
                for a_soc in A_SOC:
                    q0 = sketch_conformal_quantile(hb, a_soc, E)
                    _, ab, es = three_way_soc_decisions(rc_te, q0, q1)
                    append_jsonl({"part": "tail_sketch", **key, "sketch": sk_name, "alpha_soc": a_soc, "q0": float(q0), "n_cal_benign": int(len(b)),
                                  **soc_row(yte, np.where(ab, 2, np.where(es, 1, 0)))})

            # ---- Latency of what is deployed: federated rules, and the 15-model teacher ----
            rules, dflt, _ = federated_grow_covering_rules([Xva_s[s] for s in grow_sh], [rc_va[s] for s in grow_sh], fnames, seed=seed)
            cert = federated_certify_rule_list(rules, dflt, [Xva_s[s] for s in cal_sh], [yva[s] for s in cal_sh], 0.01)
            pick = np.random.default_rng([seed, 6]).choice(len(yte), min(2000, len(yte)), replace=False)
            act = make_scalar_matcher(rules, cert)
            flows = [Xte_s[i].tolist() for i in pick]
            assert [act(x) for x in flows] == np.asarray(predict_crc_rule_list(rules, cert, Xte_s[pick])["actions"]).tolist()
            Xb = Xte_s[np.random.default_rng([seed, 7]).choice(len(yte), 10_000, replace=len(yte) < 10_000)]
            for m, _, sole in models:
                if not sole:
                    m.set_params(n_jobs=1); m.get_booster().set_param({"nthread": 1})
            def teacher(X):
                return pool_calibrated_ensemble([model_predict_full(m, ck, sole, X) for m, ck, sole in models], counts, rel, tgt)
            t_rule1, t_teach1 = time_calls(act, flows), time_calls(teacher, [Xte_s[i:i + 1] for i in pick[:200]])
            t_ruleb = time_calls(lambda X: predict_crc_rule_list(rules, cert, X), [Xb] * 30, warm=2)
            t_teachb = time_calls(teacher, [Xb] * 5, warm=1)
            append_jsonl({"part": "latency", **key, "cpu": cpu_name(), "n_rules": len(rules),
                          "rules_json_bytes": len(json.dumps([{"if": r.raw_conds, "then": r.soc_action} for r in rules], default=float)),
                          "teacher_bytes": float(size.sum()),
                          **{f"rules_1flow_us_{k}": v for k, v in pct(t_rule1, 1e6).items()},
                          **{f"rules_10k_ms_{k}": v for k, v in pct(t_ruleb, 1e3).items()},
                          **{f"teacher_1flow_us_{k}": v for k, v in pct(t_teach1, 1e6).items()},
                          **{f"teacher_10k_ms_{k}": v for k, v in pct(t_teachb, 1e3).items()}})

        # ---- 100 clients ----
        sh = dirichlet_partition(ytr, K_LARGE, 0.5, seed)
        c2, r2, t2, (p2,), s2, g2, _ = train_clients(sh, Xtr_s, ytr, (Xte_s,), seed)
        run_pruning(p2, c2, r2, t2, s2, g2, yte, dict(ds=ds, seed=seed, alpha=0.5, K=K_LARGE), seed)
        del p2

        # ---- Real capture days as clients: calibration with and without the tested day ----
        if day_tr is not None:
            obj = LOADED_DS[ds]
            _, iva, ite = split_60_20_20(obj["y"], seed)
            day_va, day_te = obj["day"][iva], obj["day"][ite]
            days = sorted(np.unique(day_tr).tolist(), key=day_key)
            cd, rd, td, (pv, pt), *_ = train_clients([np.where(day_tr == d)[0] for d in days], Xtr_s, ytr, (Xva_s, Xte_s), seed)
            dv, dt = (pool_calibrated_ensemble(list(p), cd, rd, td) for p in (pv, pt))
            role = np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30))
            grow, cal = ([np.where((day_va == d) & (role == r))[0] for d in days] for r in (0, 1))
            sk = np.array([encode_score_sketch(1.0 - dv[c[yva[c] == 0], 0], EDGES_TAIL).astype(np.int64) for c in cal])
            rules, dflt, _ = federated_grow_covering_rules([Xva_s[g] for g in grow], [dv[g] for g in grow], fnames, seed=seed)
            for i, d in enumerate(days):
                tb, ta = (day_te == d) & is_b, (day_te == d) & is_a
                for scope in ("all_days", "other_days"):
                    use = [j for j in range(len(days)) if scope == "all_days" or j != i]
                    for a_soc in A_SOC:
                        q = sketch_conformal_quantile(sk[use].sum(axis=0), a_soc, EDGES_TAIL)
                        ce = federated_certify_rule_list(rules, dflt, [Xva_s[cal[j]] for j in use], [yva[cal[j]] for j in use], a_soc)
                        ract = np.asarray(predict_crc_rule_list(rules, ce, Xte_s)["actions"])
                        for meth, blk in (("teacher_crc_soc", 1.0 - dt[:, 0] > q), ("crc_rl_federated", ract == 2)):
                            append_jsonl({"part": "day_shift", "ds": ds, "seed": seed, "day_index": i, "day": day_key(d), "calibration": scope,
                                          "alpha_soc": a_soc, "method": meth, "n_benign": int(tb.sum()), "n_attack": int(ta.sum()),
                                          "benign_fpr": float(blk[tb].mean()) if tb.any() else None, "auto_block_tpr": float(blk[ta].mean()) if ta.any() else None})
            # Calibrate on the first three days, then stream the benign test flows of the later days in order.
            rng = np.random.default_rng([seed, 8])
            hist = sk[:3].sum(axis=0)
            parts = [rng.permutation(np.where((day_te == d) & is_b)[0])[:3000] for d in days[3:]]
            order, which = np.concatenate(parts), np.concatenate([np.full(len(p), i + 3) for i, p in enumerate(parts)])
            stream = 1.0 - dt[order, 0]
            s_att = {i: 1.0 - dt[(day_te == d) & is_a, 0] for i, d in enumerate(days)}
            q_s = sketch_conformal_quantile(hist, 0.01, EDGES_TAIL)
            err, q_t = aci(stream, hist, 0.01)
            for i in range(3, len(days)):
                w = which == i
                qs = q_t[w][:: max(1, int(w.sum()) // 50)]
                for meth, e, tpr in (("static", stream[w] > q_s, float(np.mean(s_att[i] > q_s)) if len(s_att[i]) else None),
                                     ("online_aci", err[w], float(np.mean([np.mean(s_att[i] > q) for q in qs])) if len(s_att[i]) and len(qs) else None)):
                    append_jsonl({"part": "day_stream", "ds": ds, "seed": seed, "day_index": i, "day": day_key(days[i]), "method": meth,
                                  "alpha_soc": 0.01, "n_benign": int(w.sum()), "benign_fpr": float(np.mean(e)) if w.any() else None, "auto_block_tpr": tpr})
        print(f"  {ds} s{seed} done in {time.time() - t0:.1f}s", flush=True)
print(f"=== KB17 trees complete in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''

TAUS = "(0.01, 0.1, 1.0)"
cell_tau = sub(cell_neural, [
    ("def run_mlp_fl(method, shards_gpu, Xte_t, yte, pi_glob, d_in, device, seed=42, rounds=50, local_ep=2, lr=1e-3, bs=1024):",
     f"TAUS = {TAUS}  # fixed before the run; tau is chosen per cell on validation rows\n\n"
     "def run_mlp_fl(method, shards_gpu, evals, pi_glob, d_in, device, seed=42, rounds=50, local_ep=2, lr=1e-3, bs=1024, tau=1.0):"),
    ("logits - 1.0 * margin_k_t", "logits - tau * margin_k_t"),
    ("tau = 1; the paper gives no tau value", "the paper gives no tau value"),
    ("""        pr = torch.cat([F.softmax(glob(Xte_t[s:s + 16384])[0], dim=-1) for s in range(0, Xte_t.shape[0], 16384)], dim=0)
        pr_m = F.softmax(torch.log(pr.clamp_min(1e-12)) - 0.5 * log_pi, dim=-1).cpu().numpy()
        pr_np = pr.cpu().numpy()
    f1_r, fpr_r = eval_macro(yte, pr_np, False)
    f1_m, fpr_m = eval_macro(yte, pr_m, False)
    return f1_r, fpr_r, f1_m, fpr_m, eval_macro(yte, pr_np, True)[0]
""", """        out = []
        for X_t, y in evals:
            pr = torch.cat([F.softmax(glob(X_t[s:s + 16384])[0], dim=-1) for s in range(0, X_t.shape[0], 16384)], dim=0).cpu().numpy()
            out.append((*eval_macro(y, pr, False), eval_macro(y, pr, True)[0]))
    return out
"""),
    ("Xtr, ytr, _, _, Xte, yte, _, day_tr = get_data(ds_name, seed)", "Xtr, ytr, Xva, yva, Xte, yte, _, day_tr = get_data(ds_name, seed)"),
    ("Xte_t = torch.tensor(Xte_s, dtype=torch.float32, device=dev)",
     "evals = [(torch.tensor(X, dtype=torch.float32, device=dev), y) for X, y in ((sc.transform(Xva), yva), (Xte_s, yte))]"),
    ('for meth in ("fedavg", "fedprox", "menon_la", "true_fedlc", "moon"):', "for tau in TAUS:"),
    ("f1_r, fpr_r, f1_m, fpr_m, f1_p = run_mlp_fl(meth, sg, Xte_t, yte, pi_g, Xtr_s.shape[1], dev, seed=seed, rounds=N_ROUNDS_NN)",
     '(_, _, val_p), (f1_r, fpr_r, f1_p) = run_mlp_fl("true_fedlc", sg, evals, pi_g, Xtr_s.shape[1], dev, seed=seed, rounds=N_ROUNDS_NN, tau=tau)'),
    ('"part": "neural"', '"part": "fedlc_tau", "tau": tau, "val_f1_present": val_p'),
    ('"method": meth,', '"method": "true_fedlc",'),
    ('"fpr_raw": fpr_r,\n                          "f1_8cls_menon05": f1_m, "fpr_menon05": fpr_m})', '"fpr_raw": fpr_r})'),
    ("del sg, Xte_t;", "del sg, evals;"),
    ("(5 MLPs)", "({len(TAUS)} tau values)"),
    ("5 methods x 3 seeds x 2 alpha", "FedLC, 3 tau values x 3 seeds x 2 alpha"),
    ("KB16 NEURAL COMPLETE", "KB17 FEDLC TAU COMPLETE"),
    ("assert DEVICES and n_rows == 5 * len(tasks), f\"expected {5 * len(tasks) if DEVICES else 0} rows",
     "assert DEVICES and n_rows == len(TAUS) * len(tasks), f\"expected {len(TAUS) * len(tasks) if DEVICES else 0} rows"),
])

if __name__ == "__main__":
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    for tag, what, base, names, body, desc in (
        ("a", "pruning_drift_latency_6_original_datasets", cell_legacy, NAMES, cell_run, "Pruning, traffic, tail sketch, prior shift, pooled-row references and rule-list latency on the six original benchmarks. CPU."),
        ("b", "pruning_drift_latency_4_added_datasets", cell_new4, NAMES4, cell_run, "As KB17a on the four added benchmarks, plus calibration across real capture days. CPU."),
        ("c", "fedlc_tau_6_original_datasets", cell_legacy, NAMES, cell_tau, "FedLC with tau chosen on validation rows, six original benchmarks. GPU T4 x2."),
        ("d", "fedlc_tau_4_added_datasets", cell_new4, NAMES4, cell_tau, "FedLC with tau chosen on validation rows, four added benchmarks and the natural-day split. GPU T4 x2."),
    ):
        stem = f"kb17{tag}_{what}"
        names = [(x, y.replace("KB16", "KB17")) for x, y in names]
        write_nb(f"KB17{tag}_{what}.ipynb", f"# RC-FedTree KB17{tag}: {what.replace('_', ' ')}\n\n{desc}",
                 [core, renamed(base, names, stem), cell_helpers, body])
