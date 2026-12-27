"""
Builds KB11_path_a_final_closures.ipynb (CPU-only, ~18-25 min across all 6 datasets!):
  - Closes #1: KR-Distill vs Unweighted Distilled DT vs Direct DT vs Sequential-Covering Rule Learner (RIPPER-style)
  - Closes #2: Numerical verification of Theorem 4 coupled bound (adaptive sketch poisoning + label shift)
  - Closes #3: Seeds 43 & 44 for Part 3 (DeDES vs C2-Knapsack, 95%-benign U_0 EM, blunt + adaptive stealth Byzantine)
  - Closes #4: Fair LightGBM outlier-clip fix across 6 DS x 3 seeds + TrueDP-RF tighter domain-bound [-2, 2] & [-1, 1] ablation
"""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text()
OUT_NB = REPO / "notebooks" / "KB11_path_a_final_closures.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.rstrip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.rstrip("\n").splitlines()]}


cell_kb11 = r'''
import json, math, os, tempfile, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

IS_KAGGLE = Path("/kaggle/input").exists()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd().parent
SEARCH_ROOTS = [Path("/kaggle/input"), WORK_ROOT] if IS_KAGGLE else [WORK_ROOT]
OUT_DIR = WORK_ROOT / "results" / "metrics_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORE_DS = ["edgeiiot", "cicids2017", "toniot_network", "ciciot2023"]
EXTRA_DS = ["unswnb15", "botiot"]
SPLIT_LOCATIONS = {}
for ds in CORE_DS + EXTRA_DS:
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        pq = sorted(root.glob(f"**/splits/{ds}/seed42/train.parquet"))
        if pq:
            SPLIT_LOCATIONS[ds] = pq[0].parents[1]
            break
AVAILABLE_DS = list(SPLIT_LOCATIONS.keys())
print(f"KB11 discovered {len(AVAILABLE_DS)} dataset(s):", AVAILABLE_DS)

def append_jsonl(path: Path, rec: dict):
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")

def _sanitize_X(X: np.ndarray, clip_val: float = 1e6) -> np.ndarray:
    return np.clip(np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=clip_val, neginf=-clip_val), -clip_val, clip_val).astype(np.float32)

def load_split_seed(ds: str, seed: int = 42, clip_val: float = 1e6):
    sp = SPLIT_LOCATIONS[ds] / f"seed{seed}"
    man_p = sp / "feature_manifest.json"
    fnames = list(json.loads(man_p.read_text())["clean_feature_cols"]) if man_p.exists() else [c for c in pd.read_parquet(sp / "train.parquet").columns if c not in ("y", "y_alt", "label_id", "raw_label")]
    tr = pd.read_parquet(sp / "train.parquet", columns=fnames + ["y"])
    va = pd.read_parquet(sp / "val.parquet", columns=fnames + ["y"])
    te = pd.read_parquet(sp / "test.parquet", columns=fnames + ["y"])
    return (
        _sanitize_X(tr[fnames].to_numpy(), clip_val), tr["y"].to_numpy(np.int64),
        _sanitize_X(va[fnames].to_numpy(), clip_val), va["y"].to_numpy(np.int64),
        _sanitize_X(te[fnames].to_numpy(), clip_val), te["y"].to_numpy(np.int64),
        fnames,
    )

def dirichlet_partition(y: np.ndarray, K: int, alpha, seed: int):
    rng = np.random.default_rng(seed)
    if str(alpha).lower() == "iid":
        return [idx for idx in np.array_split(rng.permutation(len(y)), K)]
    buckets = [[] for _ in range(K)]
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]; rng.shuffle(idx_c)
        cuts = (np.cumsum(rng.dirichlet(np.full(K, float(alpha))))[:-1] * len(idx_c)).astype(int)
        for k, part in enumerate(np.split(idx_c, cuts)):
            buckets[k].append(part)
    shards = [np.concatenate(b) if b else np.array([], dtype=np.int64) for b in buckets]
    for k in range(K):
        if len(shards[k]) == 0:
            big = int(np.argmax([len(s) for s in shards]))
            shards[k] = shards[big][-1:]; shards[big] = shards[big][:-1]
    return shards

def eval_metrics(y_true: np.ndarray, probas: np.ndarray, n_classes: int = 8):
    pred = np.argmax(probas, axis=1)
    is_ben = y_true == 0
    return {
        "macro_f1": float(f1_score(y_true, pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "benign_fpr": float(np.mean(pred[is_ben] != 0)) if np.any(is_ben) else 0.0,
    }

def avg_leaf_depth(dt: DecisionTreeClassifier) -> float:
    tree = dt.tree_
    depths = []
    def _walk(node: int, d: int):
        if tree.feature[node] == -2:
            depths.append(d)
        else:
            _walk(int(tree.children_left[node]), d + 1)
            _walk(int(tree.children_right[node]), d + 1)
    _walk(0, 0)
    return float(np.mean(depths)) if depths else 0.0

def signed_log1p(X: np.ndarray) -> np.ndarray:
    return (np.sign(X) * np.log1p(np.abs(X))).astype(np.float32)

# Fast RIPPER/CN2-style sequential-covering rule learner (pure numpy/sklearn, zero extra deps!)
class SequentialCoveringRuleList:
    """
    Greedy sequential-covering decision list (RIPPER/CN2-style baseline):
    Iteratively extracts a depth-2/3 single-class axis-aligned rule via a shallow tree
    maximizing class-precision * sqrt(coverage), appends it, removes covered rows,
    and stops at max_rules. Default rule predicts majority remaining class.
    """
    def __init__(self, max_rules: int = 20, max_depth: int = 3, min_cov: int = 20, seed: int = 42):
        self.max_rules = max_rules
        self.max_depth = max_depth
        self.min_cov = min_cov
        self.seed = seed
        self.rules = []  # list of (feat_conds, pred_class)
        self.default_class = 0

    def fit(self, X: np.ndarray, y: np.ndarray):
        # Subsample for speed on 75k val splits
        rng = np.random.default_rng(self.seed)
        if len(y) > 20_000:
            idx = rng.choice(len(y), size=20_000, replace=False)
            X_rem, y_rem = X[idx].copy(), y[idx].copy()
        else:
            X_rem, y_rem = X.copy(), y.copy()
        self.rules = []
        present = sorted(np.unique(y_rem).tolist())
        # Order rare classes first (RIPPER-style ascending class frequency)
        cnts = {c: int((y_rem == c).sum()) for c in present}
        order = sorted(present, key=lambda c: cnts[c])

        for cls in order:
            if cls == 0:
                continue
            for _ in range(max(1, self.max_rules // max(1, len(order) - 1))):
                if len(self.rules) >= self.max_rules or len(y_rem) < self.min_cov:
                    break
                y_bin = (y_rem == cls).astype(np.int64)
                if y_bin.sum() < max(5, self.min_cov // 4):
                    break
                dt = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_leaf=max(5, self.min_cov // 2), random_state=self.seed)
                dt.fit(X_rem, y_bin)
                tree = dt.tree_
                best_score, best_conds, best_mask = -1.0, None, None

                def walk(node, conds, mask):
                    nonlocal best_score, best_conds, best_mask
                    if tree.feature[node] != -2:
                        f = int(tree.feature[node]); thr = float(tree.threshold[node])
                        lm = mask & (X_rem[:, f] <= thr)
                        rm = mask & (X_rem[:, f] > thr)
                        walk(int(tree.children_left[node]), conds + [(f, "<=", thr)], lm)
                        walk(int(tree.children_right[node]), conds + [(f, ">", thr)], rm)
                    else:
                        n_m = int(mask.sum())
                        if n_m < max(5, self.min_cov // 2):
                            return
                        prec = float(y_bin[mask].mean())
                        if prec < 0.55:
                            return
                        sc = prec * math.sqrt(n_m)
                        if sc > best_score:
                            best_score, best_conds, best_mask = sc, list(conds), mask

                walk(0, [], np.ones(len(y_rem), dtype=bool))
                if best_conds is None:
                    break
                self.rules.append((best_conds, int(cls)))
                keep = ~best_mask
                X_rem, y_rem = X_rem[keep], y_rem[keep]

        self.default_class = int(np.bincount(y_rem).argmax()) if len(y_rem) > 0 else 0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), self.default_class, dtype=np.int64)
        unassigned = np.ones(len(X), dtype=bool)
        for conds, cls in self.rules:
            m = unassigned.copy()
            for f, op, thr in conds:
                if op == "<=":
                    m &= (X[:, f] <= thr)
                else:
                    m &= (X[:, f] > thr)
            out[m] = cls
            unassigned &= ~m
            if not np.any(unassigned):
                break
        return out

    def avg_len(self) -> float:
        return float(np.mean([len(c) for c, _ in self.rules])) if self.rules else 0.0

K = 15
N_CLASSES = 8
OUT_KB11 = OUT_DIR / "kb11_closures.jsonl"
if OUT_KB11.exists():
    OUT_KB11.unlink()

# ==== 1. CLOSE #4a: Fair LightGBM outlier-clip & tail-transform diagnostic (6 DS x 3 seeds) ====
print("=== KB11-1: FAIR LIGHTGBM CLIPPING & MAX_BIN DIAGNOSTIC ===")
LGBM_CFGS = [
    ("clip10_b63", 10.0, 63, False),
    ("clip50_b63", 50.0, 63, False),
    ("clip1e6_b63", 1e6, 63, False),
    ("clip1e6_b255", 1e6, 255, False),
    ("slog1p_b255", 1e6, 255, True),
]
for ds in AVAILABLE_DS:
    for seed in [42, 43, 44]:
        Xtr_raw, ytr, Xva_raw, yva, Xte_raw, yte, _ = load_split_seed(ds, seed, clip_val=1e6)
        if seed == 42:
            abs_x = np.abs(Xtr_raw)
            print(f"  [{ds}] feature |x| p99={np.percentile(abs_x, 99):.2f}, max={abs_x.max():.2f}, frac>10={np.mean(abs_x > 10):.4f}, frac>50={np.mean(abs_x > 50):.4f}")
        for cfg_name, clip_val, max_bin, use_slog in LGBM_CFGS:
            if use_slog:
                Xtr_c = signed_log1p(Xtr_raw); Xte_c = signed_log1p(Xte_raw)
            else:
                Xtr_c = np.clip(Xtr_raw, -clip_val, clip_val)
                Xte_c = np.clip(Xte_raw, -clip_val, clip_val)
            mdl = lgb.LGBMClassifier(
                n_estimators=200, num_leaves=63, max_bin=max_bin,
                learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1,
            )
            mdl.fit(Xtr_c, ytr)
            pr = mdl.predict_proba(Xte_c)
            p = np.zeros((len(yte), N_CLASSES), dtype=np.float64)
            for i, c in enumerate(mdl.classes_):
                p[:, int(c)] = pr[:, i]
            m = eval_metrics(yte, p, N_CLASSES)
            append_jsonl(OUT_KB11, {
                "exp": "lgbm_clip_fix", "ds": ds, "seed": seed,
                "cfg": cfg_name, "clip_val": clip_val, "max_bin": max_bin, "slog1p": use_slog, **m
            })
    print(f"  Done LightGBM diagnostic: {ds}")

# ==== 2. CLOSE #1 + #2 + #3 + #4b: Multi-seed KR-Distill vs Rule Baselines, Part 3 seeds 43/44, Theorem 4 adaptive sketch test, TrueDP-RF bounds ====
print("=== KB11-2: KR-DISTILL vs COVERING RULES + PART 3 SEEDS 43/44 + THEOREM 4 + TrueDP-RF BOUNDS ===")
for ds in AVAILABLE_DS:
    for seed in [42, 43, 44]:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed, clip_val=1e6)
        global_counts = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob = global_counts / max(global_counts.sum(), 1.0)
        pi_bal = (global_counts > 0).astype(np.float64); pi_bal /= pi_bal.sum()
        d = Xtr.shape[1]

        # (A) Close #4b: TrueDP-RF tighter domain bounds [-2,2] and [-1,1] (formal eps-DP, zero split leakage!)
        for bound in [1.0, 2.0]:
            shards_dp = dirichlet_partition(ytr, K, 0.5, seed * 100 + 7)
            pub_lo, pub_hi = np.full(d, -bound), np.full(d, bound)
            for eps in [0.5, 1.0, 2.0, 5.0, 10.0]:
                dp_p, dp_c = [], []
                for k, idx in enumerate(shards_dp):
                    clf = FormallyPrivateRandomForest(n_trees=20, max_depth=5, n_classes=N_CLASSES, eps_total=eps, eps_counts_frac=0.15, seed=seed + k)
                    clf.fit(np.clip(Xtr[idx], -bound, bound), ytr[idx], pub_lo, pub_hi)
                    dp_p.append(clf.predict_proba(np.clip(Xte, -bound, bound)))
                    dp_c.append(clf.noisy_counts)
                dp_c = np.array(dp_c)
                p_eq = np.mean(dp_p, axis=0)
                p_cal = pool_calibrated_ensemble(dp_p, dp_c, np.full_like(dp_c, 0.5), pi_bal, lam=0.25, mask_single_on_shared=False)
                for mname, pp in [("true_dp_rf_equal", p_eq), ("true_dp_rf_rc_cal", p_cal)]:
                    m = eval_metrics(yte, pp, N_CLASSES)
                    append_jsonl(OUT_KB11, {"exp": "truedp_bounds", "ds": ds, "seed": seed, "bound": bound, "epsilon": eps, "method": mname, **m})

        # (B) Train one-shot XGB clients once per (ds, seed, alpha)
        for alpha in [0.5, 0.1]:
            shards = dirichlet_partition(ytr, K, alpha, seed * 100 + 13)
            probas_va, probas_te, counts_mat, rel_mat, cost_bytes, feat_gains = [], [], [], [], [], []
            for k, idx in enumerate(shards):
                Xk, yk = Xtr[idx], ytr[idx]
                ck = np.bincount(yk, minlength=N_CLASSES).astype(np.float64)
                pres = np.where(ck > 0)[0]
                if len(pres) == 1:
                    g = SoleHolderGuard(pres[0], N_CLASSES, seed=seed + k).fit(Xk)
                    probas_va.append(g.predict_proba(Xva)); probas_te.append(g.predict_proba(Xte))
                    rv = np.zeros(N_CLASSES); rv[pres[0]] = 0.25
                    counts_mat.append(ck); rel_mat.append(rv); cost_bytes.append(64_000.0); feat_gains.append(np.full(d, 1.0 / d))
                    continue
                def fp(Xa, ya, Xb):
                    u2 = np.unique(ya); rm2 = {int(u): i for i, u in enumerate(u2)}
                    m2 = xgb.XGBClassifier(n_estimators=60, max_depth=6, learning_rate=0.2, tree_method="hist", random_state=seed + k, n_jobs=4, verbosity=0)
                    m2.fit(Xa, np.array([rm2[int(v)] for v in ya]))
                    pr = m2.predict_proba(Xb); o = np.zeros((len(Xb), N_CLASSES))
                    for ii, uu in enumerate(u2): o[:, int(uu)] = pr[:, ii]
                    return o
                _, rv = compute_probe_reliability(yk, fp, Xk, N_CLASSES, seed=seed + k)
                uniq = np.unique(yk); rm = {int(u): i for i, u in enumerate(uniq)}
                mdl = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="hist", random_state=seed + k, n_jobs=4, verbosity=0)
                mdl.fit(Xk, np.array([rm[int(v)] for v in yk]))
                with tempfile.NamedTemporaryFile(suffix=".ubj") as tf:
                    mdl.get_booster().save_model(tf.name); cb = float(os.path.getsize(tf.name))
                pvr, ptr = mdl.predict_proba(Xva), mdl.predict_proba(Xte)
                pv = np.zeros((len(Xva), N_CLASSES)); pt = np.zeros((len(Xte), N_CLASSES))
                for ii, uu in enumerate(uniq):
                    pv[:, int(uu)] = pvr[:, ii]; pt[:, int(uu)] = ptr[:, ii]
                probas_va.append(pv); probas_te.append(pt)
                counts_mat.append(ck); rel_mat.append(rv); cost_bytes.append(cb); feat_gains.append(mdl.feature_importances_)

            counts_mat = np.array(counts_mat); rel_mat = np.array(rel_mat)
            cost_bytes = np.array(cost_bytes); feat_gains = np.array(feat_gains)
            sim_mat = build_similarity_matrix(feat_gains, counts_mat)

            # Close #1: KR-Distill vs Unweighted Distilled DT vs Direct DT vs Sequential-Covering Rule List (a=0.5, all 3 seeds!)
            if alpha == 0.5:
                p_va_ens = pool_calibrated_ensemble(probas_va, counts_mat, rel_mat, pi_bal)
                p_te_ens = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_bal)
                y_soft_va = np.argmax(p_va_ens, axis=1)
                y_ens_te = np.argmax(p_te_ens, axis=1)
                is_b = yte == 0
                # Cost-sensitive KR-Distill (d=5)
                rules_cs, st_cs, rs_cs = extract_cost_sensitive_rules(Xva, p_va_ens, fnames, max_depth=5, max_rules=25, false_alarm_weight=2.0, seed=seed)
                # Unweighted Distilled DT (d=5) — isolates cost-sensitive weighting!
                st_uw = DecisionTreeClassifier(max_depth=5, min_samples_leaf=min(20, max(2, len(Xva) // 20)), random_state=seed).fit(Xva, y_soft_va)
                # Direct Single DT (d=5) — isolates federated ensemble teacher!
                st_dr = DecisionTreeClassifier(max_depth=5, min_samples_leaf=min(20, max(2, len(Xva) // 20)), random_state=seed).fit(Xva, yva)
                # Sequential-Covering Rule List (RIPPER-style, max_rules=20)
                crl = SequentialCoveringRuleList(max_rules=20, max_depth=3, min_cov=25, seed=seed).fit(Xva, y_soft_va)

                for rname, pred, n_r, avg_l in [
                    ("kr_distill_cs_d5", st_cs.predict(Xte), int(rs_cs["n_selected_rules"]), float(rs_cs["avg_rule_length"])),
                    ("distill_unweighted_d5", st_uw.predict(Xte), int(st_uw.get_n_leaves()), avg_leaf_depth(st_uw)),
                    ("direct_single_dt_d5", st_dr.predict(Xte), int(st_dr.get_n_leaves()), avg_leaf_depth(st_dr)),
                    ("seq_covering_ripper_style", crl.predict(Xte), len(crl.rules), crl.avg_len()),
                ]:
                    append_jsonl(OUT_KB11, {
                        "exp": "rule_comparison", "ds": ds, "seed": seed, "method": rname,
                        "macro_f1": float(f1_score(yte, pred, labels=list(range(N_CLASSES)), average="macro", zero_division=0)),
                        "benign_fpr": float(np.mean(pred[is_b] != 0)) if np.any(is_b) else 0.0,
                        "fidelity_to_ens": float(np.mean(pred == y_ens_te)),
                        "n_rules": n_r, "avg_rule_len": avg_l,
                    })

                # Close #2: Numerical verification of Theorem 4 bound under BOTH adaptive stealth sketch attacks:
                #   (a) high_blind: mass just below thr_q (tries to blind Auto-Block, raising q_t4)
                #   (b) low_fpr_flood: mass at s=0.0 (passes upper-tail q95 MAD filter, tries to LOWER q_t4 and inflate Benign FPR!)
                edges = make_tail_refined_edges(256, 128, 0.90)
                ben_va_idx = np.where(yva == 0)[0]
                cal_ben_parts = np.array_split(ben_va_idx, K)
                sk_ben = np.vstack([encode_score_sketch(1.0 - p_va_ens[pt, 0], edges) for pt in cal_ben_parts])
                cnt_ben = np.array([len(pt) for pt in cal_ben_parts], dtype=np.float64)
                mids = 0.5 * (edges[:-1] + edges[1:])
                q95s = []
                for k in range(K):
                    cdf = np.cumsum(sk_ben[k]) / max(sk_ben[k].sum(), 1.0)
                    q95s.append(mids[min(int(np.searchsorted(cdf, 0.95)), 255)])
                med_q = float(np.median(q95s)); mad_q = float(np.median(np.abs(np.array(q95s) - med_q)))
                thr_q = med_q + 2.5 * max(mad_q, 0.02)
                b_stealth = min(255, max(0, int(np.searchsorted(edges[1:], min(0.9999, thr_q * 0.99)))))
                s_ben_te = 1.0 - p_te_ens[yte == 0, 0]
                s_att_te = 1.0 - p_te_ens[yte > 0, 0]

                for atk_dir, b_pos in [("high_blind", b_stealth), ("low_fpr_flood", 0)]:
                    sk_atk = sk_ben.copy(); cnt_atk = cnt_ben.copy()
                    for j in range(2):  # f_s = 2 sketch poisoners
                        sk_atk[j] = 0; sk_atk[j, b_pos] = 10_000
                        cnt_atk[j] = 10_000.0
                    agg_h, kept = robust_aggregate_conformal_sketches(sk_atk, cnt_atk, edges=edges)
                    n_slip_atk = int(kept[:2].sum())
                    kept_ref = cnt_atk[kept]
                    med_kept = float(np.median(kept_ref[kept_ref > 0])) if np.any(kept_ref > 0) else 1.0
                    n_honest_kept = float(sk_ben[kept & (np.arange(K) >= 2)].sum())
                    n_honest_kept = max(1.0, n_honest_kept)
                    m_cap = float(n_slip_atk) * 3.0 * med_kept
                    m_cap_worst = 2.0 * 3.0 * med_kept
                    for alpha_soc in [0.01, 0.001]:
                        q_t4 = sketch_conformal_quantile(agg_h, alpha_soc, edges)
                        emp_fpr = float(np.mean(s_ben_te > q_t4)) if len(s_ben_te) else 0.0
                        ab_tpr = float(np.mean(s_att_te > q_t4)) if len(s_att_te) else 0.0
                        b_idx = int(np.searchsorted(edges, q_t4, side="right")) - 1
                        delta_q = float(edges[min(b_idx + 1, 256)] - edges[max(0, b_idx)])
                        # Exact Theorem 4 order-statistic bound: E[FPR] <= alpha * (1 + M / (N_h + 1))
                        # Also log loose additive form and actual finite-test-size note
                        thm4_exact = alpha_soc * (1.0 + m_cap_worst / (n_honest_kept + 1.0))
                        thm4_slip = alpha_soc * (1.0 + m_cap / (n_honest_kept + 1.0))
                        append_jsonl(OUT_KB11, {
                            "exp": "thm4_verify", "ds": ds, "seed": seed, "atk_dir": atk_dir,
                            "alpha_soc": alpha_soc, "emp_fpr": emp_fpr, "ab_tpr": ab_tpr,
                            "q_t4": float(q_t4), "thm4_exact_ub": thm4_exact, "thm4_slip_ub": thm4_slip,
                            "bound_satisfied": bool(emp_fpr <= thm4_exact + 1e-12),
                            "kept_clients": int(kept.sum()), "n_slip_atk": n_slip_atk,
                            "n_ben_cal": int(len(ben_va_idx)), "n_ben_te": int(len(s_ben_te)),
                            "n_honest_kept": int(n_honest_kept), "m_cap_worst": float(m_cap_worst),
                            "delta_q": delta_q,
                        })

            # Close #3: Multi-seed (43, 44) Part 3 (pruning + prior_shift + unified Byzantine)
            if seed in (43, 44):
                rng = np.random.default_rng(seed)
                for b_mb in [0.5, 1.0, 2.0, 4.0]:
                    budget = b_mb * 1024 * 1024
                    s_c2, _ = select_c2_knapsack_incremental(counts_mat, rel_mat, cost_bytes, budget, sim_mat, beta_div=0.25)
                    s_cov, _ = select_c2_knapsack_incremental(counts_mat, rel_mat, cost_bytes, budget, sim_mat, beta_div=0.0)
                    s_ded = select_dedes_style(rel_mat, sim_mat, cost_bytes, budget)
                    def gr(sc):
                        sel, used = [], 0.0
                        for k in np.argsort(-sc):
                            if used + cost_bytes[k] <= budget:
                                sel.append(int(k)); used += float(cost_bytes[k])
                        return sel
                    for name, sel in [("c2_knapsack", s_c2), ("c2_cov_only", s_cov), ("dedes_style", s_ded),
                                      ("byte_top_rel", gr(rel_mat.mean(axis=1))), ("byte_top_nk", gr(counts_mat.sum(axis=1))), ("byte_random", gr(rng.random(K)))]:
                        if not sel: continue
                        p = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_bal, subset_idx=sel)
                        append_jsonl(OUT_KB11, {"exp": "pruning_ms", "method": name, "ds": ds, "seed": seed, "alpha": alpha, "budget_mb": b_mb, **eval_metrics(yte, p, N_CLASSES)})

                idx_att = np.where(yte > 0)[0]; idx_ben = np.where(yte == 0)[0]
                if len(idx_att) > 100 and len(idx_ben) > 100:
                    nb = min(len(idx_ben), 3000); na = max(50, int(nb * 0.05 / 0.95))
                    si = np.concatenate([rng.choice(idx_ben, size=nb, replace=(nb > len(idx_ben))), rng.choice(idx_att, size=na, replace=(na > len(idx_att)))])
                    rng.shuffle(si); mid = len(si) // 2; u0, ut = si[:mid], si[mid:]
                    pg_u0 = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_glob)[u0]
                    pi_em = estimate_target_prior_mlls_em(pg_u0, pi_glob)
                    for mn, ptgt in [("bal", pi_bal), ("glob", pi_glob), ("da_em_u0", pi_em)]:
                        append_jsonl(OUT_KB11, {"exp": "prior_shift_95ben_ms", "method": mn, "ds": ds, "seed": seed, "alpha": alpha, **eval_metrics(yte[ut], pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, ptgt)[ut], N_CLASSES)})

                for atk_type in ["blunt_1e9", "adaptive_1p9x_med"]:
                    for f in [0, 3]:
                        c_atk = counts_mat.copy(); r_atk = rel_mat.copy()
                        p_av = [p.copy() for p in probas_va]; p_at = [p.copy() for p in probas_te]
                        for j in range(f):
                            if atk_type == "blunt_1e9":
                                c_atk[j] = np.where(c_atk[j] > 0, 1e9, 0.0); r_atk[j] = np.where(c_atk[j] > 0, 1.0, 0.0)
                                p_av[j] = np.roll(p_av[j], 1, axis=1); p_at[j] = np.roll(p_at[j], 1, axis=1)
                            else:
                                for c in range(N_CLASSES):
                                    pos = counts_mat[:, c] > 0
                                    if pos.any():
                                        c_atk[j, c] = 1.9 * float(np.median(counts_mat[pos, c]))
                                        rv = rel_mat[pos, c]; mr = float(np.median(rv)); madr = float(np.median(np.abs(rv - mr)))
                                        r_atk[j, c] = min(1.0, mr + 1.4 * max(madr, 0.05))
                                for tgt in [1, 6]:
                                    p_av[j][:, 0] += p_av[j][:, tgt]; p_av[j][:, tgt] = 0.0
                                    p_at[j][:, 0] += p_at[j][:, tgt]; p_at[j][:, tgt] = 0.0
                        cc, rc = winsorize_and_mad_cap(c_atk, r_atk)
                        tr = compute_supported_l1_trust(p_av, cc)
                        p_rob = pool_calibrated_ensemble(p_at, cc, rc, pi_glob, trust=tr)
                        p_eq = np.mean(p_at, axis=0)
                        p_med = np.median(np.stack(p_at, axis=0), axis=0); p_med /= np.maximum(p_med.sum(axis=1, keepdims=True), 1e-12)
                        stk = np.sort(np.stack(p_at, axis=0), axis=0); p_tm = stk[3:-3].mean(axis=0); p_tm /= np.maximum(p_tm.sum(axis=1, keepdims=True), 1e-12)
                        for nm, pp in [("rc_robust_unified", p_rob), ("equal", p_eq), ("coord_median", p_med), ("trimmed_mean_20", p_tm)]:
                            append_jsonl(OUT_KB11, {"exp": "unified_byzantine_ms", "attack": atk_type, "f": f, "method": nm, "ds": ds, "seed": seed, "alpha": alpha, **eval_metrics(yte, pp, N_CLASSES)})
        print(f"Finished KB11 for {ds} seed {seed} in {time.time()-t0:.1f}s")
print("=== ALL KB11 CLOSURES COMPLETE ===")
'''

nb = {
    "cells": [
        md_cell("# KB11 (Path A Final Closures, CPU ~20 min)\n\nCloses all 4 remaining reviewer polish items:\n1. **`KR-Distill`** vs unweighted distilled DT vs direct DT vs **sequential-covering (`RIPPER`-style) rule list** (6 DS × 3 seeds).\n2. **Theorem 4 numerical verification** under adaptive stealth conformal-sketch poisoning.\n3. **Seeds `43, 44`** for Part 3 (`DeDES` vs `C2-Knapsack`, `95%`-benign `U_0` EM, blunt + adaptive stealth Byzantine).\n4. **Fair `LightGBM` outlier-clip diagnostic** (`[-10,10]`, `[-50,50]`, `[-1e6,1e6]`) + **`TrueDP-RF` tighter domain bounds** (`[-1,1]`, `[-2,2]`)."),
        code_cell(CORE_SRC),
        code_cell(cell_kb11),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2))
print(f"Saved valid notebook: {OUT_NB} ({len(nb['cells'])} cells)")
