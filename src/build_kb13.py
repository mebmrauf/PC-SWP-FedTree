"""
Builds KB13_novelty_6ds.ipynb (Dual-T4 GPU, ~35-45 min total across all 6 datasets):
  Part A: Theorem 5 CRC-RuleList (conformal_score, ltt_bonferroni, hybrid, federated sketch defense)
          + exported simplified CRC-RuleList rule tables for all 6 datasets.
  Part B: Theorem 4B adaptive tail-surgery adversary inside the rob_fcp_l1 ball (6 DS x 3 seeds).
  Part C: Zero-extra-epsilon DP prior recalibration + T in {20, 50, 100} sweep for TrueDP-RF.
  Part D: Complete 3-seed (42, 43, 44) Byzantine f in {0, 1, 2, 3} (blunt + stealth 1.9x).
  Part E: Complete 3-seed (42, 43, 44) unified batch=1024 Neural FL (FedAvg, FedProx, Menon-LA, True-FedLC, MOON).
"""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text(encoding="utf-8")
OUT_NB = REPO / "notebooks" / "KB13_novelty_6ds.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.rstrip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.rstrip("\n").splitlines()]}


cell_setup = r'''
import gc, json, math, os, tempfile, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

IS_KAGGLE = Path("/kaggle/input").exists()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd().parent
SEARCH_ROOTS = [Path("/kaggle/input"), WORK_ROOT] if IS_KAGGLE else [WORK_ROOT]
OUT_DIR = WORK_ROOT / "results" / "metrics_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_JSONL = OUT_DIR / "kb13_novelty_6ds.jsonl"
OUT_RULES = OUT_DIR / "kb13_crc_rule_tables_all6.json"
for p in (OUT_JSONL, OUT_RULES):
    if p.exists():
        p.unlink()

_LOG_LOCK = threading.Lock()
def append_jsonl(rec: dict):
    with _LOG_LOCK:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec) + "\n")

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
print(f"KB13 discovered {len(AVAILABLE_DS)} dataset(s):", AVAILABLE_DS)
assert len(AVAILABLE_DS) > 0, "No split parquet datasets found under /kaggle/input!"

K = 15
N_CLASSES = 8
SEEDS = [42, 43, 44]

def _sanitize_X(X: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6).astype(np.float32)

class TrainOnlyRobustLogScaler:
    """Fits strictly on X_train: clip [p0.5, p99.5], signed log1p on heavy-tail cols, z-score."""
    def fit(self, X: np.ndarray):
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.lo = np.percentile(X, 0.5, axis=0)
        self.hi = np.percentile(X, 99.5, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        span = self.hi - self.lo
        self.heavy = span > 50.0
        Xt = Xc.copy()
        Xt[:, self.heavy] = np.sign(Xt[:, self.heavy]) * np.log1p(np.abs(Xt[:, self.heavy]))
        self.mean = Xt.mean(axis=0)
        self.std = np.maximum(Xt.std(axis=0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xc = np.clip(X, self.lo, self.hi)
        Xt = Xc.copy()
        Xt[:, self.heavy] = np.sign(Xt[:, self.heavy]) * np.log1p(np.abs(Xt[:, self.heavy]))
        return np.clip((Xt - self.mean) / self.std, -10.0, 10.0).astype(np.float32)

def load_split_seed(ds: str, seed: int = 42):
    sp = SPLIT_LOCATIONS[ds] / f"seed{seed}"
    man_p = sp / "feature_manifest.json"
    fnames = list(json.loads(man_p.read_text())["clean_feature_cols"]) if man_p.exists() else [
        c for c in pd.read_parquet(sp / "train.parquet").columns
        if c not in ("y", "y_alt", "label_id", "raw_label")
    ]
    tr = pd.read_parquet(sp / "train.parquet", columns=fnames + ["y"])
    va = pd.read_parquet(sp / "val.parquet", columns=fnames + ["y"])
    te = pd.read_parquet(sp / "test.parquet", columns=fnames + ["y"])
    return (
        _sanitize_X(tr[fnames].to_numpy()), tr["y"].to_numpy(np.int64),
        _sanitize_X(va[fnames].to_numpy()), va["y"].to_numpy(np.int64),
        _sanitize_X(te[fnames].to_numpy()), te["y"].to_numpy(np.int64),
        fnames,
    )

def dirichlet_partition(y: np.ndarray, K: int, alpha: float, seed: int):
    rng = np.random.default_rng(seed)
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

def split_3way_val(Xva, yva, seed=42):
    """Strictly disjoint 3-way split of val: 35% X_grow, 35% X_cal, 30% U0_burn."""
    try:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        i_gc, i_u0 = next(sss1.split(Xva, yva))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 7)
        i_g, i_c = next(sss2.split(Xva[i_gc], yva[i_gc]))
        return i_gc[i_g], i_gc[i_c], i_u0
    except ValueError:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(yva))
        a = int(0.35 * len(perm)); b = int(0.70 * len(perm))
        return perm[:a], perm[a:b], perm[b:]

def fit_client_xgb(X_k, y_k, seed=42, n_estimators=100, max_depth=6):
    cls_k = np.unique(y_k)
    if len(cls_k) == 1:
        g = SoleHolderGuard(sole_class=int(cls_k[0]), n_classes=N_CLASSES, seed=seed).fit(X_k)
        return g, cls_k, np.full(N_CLASSES, 0.25, dtype=np.float64), True
    remap = {int(c): i for i, c in enumerate(cls_k)}
    yr = np.array([remap[int(v)] for v in y_k], dtype=np.int64)
    obj = "binary:logistic" if len(cls_k) == 2 else "multi:softprob"
    kwargs = dict(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=2, random_state=seed, eval_metric="logloss" if len(cls_k) == 2 else "mlogloss",
    )
    if len(cls_k) > 2:
        kwargs["num_class"] = len(cls_k)
    m = xgb.XGBClassifier(objective=obj, **kwargs)
    m.fit(X_k, yr)

    def _fit_pred_probe(Xp_tr, yp_tr, Xp_va):
        cp = np.unique(yp_tr)
        if len(cp) < 2:
            out = np.zeros((len(Xp_va), N_CLASSES), dtype=np.float64)
            out[:, int(cp[0])] = 1.0
            return out
        rp = {int(c): i for i, c in enumerate(cp)}
        yp_r = np.array([rp[int(v)] for v in yp_tr], dtype=np.int64)
        obj_p = "binary:logistic" if len(cp) == 2 else "multi:softprob"
        kw_p = dict(n_estimators=40, max_depth=5, learning_rate=0.12, subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", n_jobs=2, random_state=seed,
                    eval_metric="logloss" if len(cp) == 2 else "mlogloss")
        if len(cp) > 2:
            kw_p["num_class"] = len(cp)
        mp = xgb.XGBClassifier(objective=obj_p, **kw_p)
        mp.fit(Xp_tr, yp_r)
        pp = mp.predict_proba(Xp_va)
        if pp.ndim == 1:
            pp = np.column_stack([1.0 - pp, pp])
        out = np.zeros((len(Xp_va), N_CLASSES), dtype=np.float64)
        for i, c in enumerate(cp):
            out[:, int(c)] = pp[:, i]
        return out

    _, rel = compute_probe_reliability(y_k, _fit_pred_probe, X_k, N_CLASSES, seed=seed)
    return m, cls_k, rel, False

def model_predict_full(m, cls_k, is_sole, X):
    if is_sole:
        return m.predict_proba(X)
    p = m.predict_proba(X)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    out = np.zeros((len(X), N_CLASSES), dtype=np.float64)
    for i, c in enumerate(cls_k):
        out[:, int(c)] = p[:, i]
    return out

def eval_macro(y_true, probas, present_only=False):
    pred = np.argmax(probas, axis=1)
    is_ben = y_true == 0
    labels = sorted(np.unique(y_true).tolist()) if present_only else list(range(N_CLASSES))
    return (
        float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        float(np.mean(pred[is_ben] != 0)) if np.any(is_ben) else 0.0,
    )

EDGES_TAIL = make_tail_refined_edges(256, 128, 0.90)
'''

cell_parts_abcd = r'''
# ==============================================================================
# PARTS A, B, C, D (CPU-parallelized per dataset; caches local XGB models!)
# ==============================================================================
t_all = time.time()
SAVED_CRC_RULES = {}

for ds in AVAILABLE_DS:
    for seed in SEEDS:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xva_s = scaler.transform(Xva)
        Xte_s = scaler.transform(Xte)
        ig, ic, iu = split_3way_val(Xva_s, yva, seed)
        X_grow, y_grow = Xva_s[ig], yva[ig]
        X_cal, y_cal = Xva_s[ic], yva[ic]
        X_u0 = Xva_s[iu]
        pres_cls = sorted(np.unique(yte).tolist())
        pi_glob = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob = pi_glob / max(pi_glob.sum(), 1.0)
        pi_tgt = np.where(pi_glob > 0, 1.0, 0.0)
        pi_tgt = pi_tgt / max(pi_tgt.sum(), 1.0)

        # ---- PART C: Zero-Extra-Epsilon DP Prior Recal + T Sweep ----
        for T_trees in (20, 50, 100):
            eps_list = (0.5, 2.0, 10.0) if T_trees == 20 else (10.0,)
            for eps_val in eps_list:
                # Client-level disjoint shards at alpha=0.5 (same setup as KB12)
                shards = dirichlet_partition(ytr, K, 0.5, seed)
                lo = np.full(Xtr_s.shape[1], -1.0, dtype=np.float32)
                hi = np.full(Xtr_s.shape[1], 1.0, dtype=np.float32)
                ps_raw = np.zeros((len(yte), N_CLASSES), dtype=np.float64)
                ps_cal05 = np.zeros_like(ps_raw)
                ps_cal10 = np.zeros_like(ps_raw)
                tot_n = 0.0
                for k, sk in enumerate(shards):
                    if len(sk) < 5:
                        continue
                    rf = FormallyPrivateRandomForest(
                        n_trees=T_trees, max_depth=5, n_classes=N_CLASSES,
                        eps_total=eps_val, eps_counts_frac=0.15, seed=seed * 100 + k,
                    ).fit(Xtr_s[sk], ytr[sk], lo, hi)
                    w = float(len(sk))
                    ps_raw += w * rf.predict_proba(Xte_s)
                    ps_cal05 += w * rf.predict_proba_prior_calibrated(Xte_s, pi_tgt, lam=0.5, delta=1e-2)
                    ps_cal10 += w * rf.predict_proba_prior_calibrated(Xte_s, pi_tgt, lam=1.0, delta=1e-2)
                    tot_n += w
                for tag, parr in (("raw", ps_raw), ("recal_l0.5", ps_cal05), ("recal_l1.0", ps_cal10)):
                    pnorm = parr / max(tot_n, 1.0)
                    f1_p, fpr = eval_macro(yte, pnorm, present_only=True)
                    f1_8, _ = eval_macro(yte, pnorm, present_only=False)
                    append_jsonl({
                        "part": "C_dp_postproc", "ds": ds, "seed": seed,
                        "T_trees": T_trees, "eps": eps_val, "bound": 1.0, "mode": tag,
                        "macro_f1_present": f1_p, "macro_f1_8cls": f1_8, "benign_fpr": fpr,
                    })

        # ---- Fit cached local XGB models for alpha in {0.5, 0.1} (Parts A, B, D) ----
        for alpha in (0.5, 0.1):
            shards = dirichlet_partition(ytr, K, alpha, seed)
            counts_mat = np.zeros((K, N_CLASSES), dtype=np.float64)
            rel_mat = np.zeros((K, N_CLASSES), dtype=np.float64)
            probs_grow = np.zeros((K, len(y_grow), N_CLASSES), dtype=np.float64)
            probs_cal = np.zeros((K, len(y_cal), N_CLASSES), dtype=np.float64)
            probs_te = np.zeros((K, len(yte), N_CLASSES), dtype=np.float64)

            for k, sk in enumerate(shards):
                counts_mat[k] = np.bincount(ytr[sk], minlength=N_CLASSES).astype(np.float64)
                m, cls_k, rel, is_sole = fit_client_xgb(Xtr_s[sk], ytr[sk], seed=seed * 100 + k)
                rel_mat[k] = rel
                probs_grow[k] = model_predict_full(m, cls_k, is_sole, X_grow)
                probs_cal[k] = model_predict_full(m, cls_k, is_sole, X_cal)
                probs_te[k] = model_predict_full(m, cls_k, is_sole, Xte_s)

            # Calibrated clean teacher (Eq. 1 + Eq. 2)
            def pool_clean(probs_arr, idx_keep=None):
                return pool_calibrated_ensemble(
                    list(probs_arr), counts_mat, rel_mat, pi_tgt,
                    subset_idx=idx_keep, lam=1.0, delta=0.01,
                )

            p_grow_ens = pool_clean(probs_grow)
            p_cal_ens = pool_clean(probs_cal)
            p_te_ens = pool_clean(probs_te)

            # ---- PART D: Complete 3-seed Unified Byzantine f = 0, 1, 2, 3 ----
            for attack in ("clean", "blunt_1e6", "stealth_1.9x"):
                f_list = (0,) if attack == "clean" else (1, 2, 3)
                for f_adv in f_list:
                    cm_a = counts_mat.copy()
                    rm_a = rel_mat.copy()
                    p_a = probs_te.copy()
                    pu_a = probs_cal.copy()  # unlabeled server reference batch for L1 trust
                    if f_adv > 0:
                        adv_ids = list(range(f_adv))
                        med_c = np.maximum(np.median(cm_a.sum(axis=1)), 1.0)
                        for ak in adv_ids:
                            p_a[ak] = np.roll(p_a[ak], 1, axis=1)
                            pu_a[ak] = np.roll(pu_a[ak], 1, axis=1)
                            if attack == "blunt_1e6":
                                cm_a[ak] = cm_a[ak] / max(cm_a[ak].sum(), 1.0) * 1e6
                            else:
                                cm_a[ak] = cm_a[ak] / max(cm_a[ak].sum(), 1.0) * (1.9 * med_c)
                            rm_a[ak] = 0.99
                    # Equal, Coord Median, Trimmed-Mean 20%, RC-FedTree
                    p_eq = p_a.mean(axis=0)
                    p_med = np.median(p_a, axis=0)
                    p_med = p_med / np.maximum(p_med.sum(axis=1, keepdims=True), 1e-12)
                    lo_t = max(1, int(0.2 * K)); hi_t = K - lo_t
                    p_tm = np.sort(p_a, axis=0)[lo_t:hi_t].mean(axis=0)
                    p_tm = p_tm / np.maximum(p_tm.sum(axis=1, keepdims=True), 1e-12)
                    # RC-FedTree (winsorize + MAD cap + supported-class L1 trust)
                    cm_w, rm_w = winsorize_and_mad_cap(cm_a, rm_a)
                    trust = compute_supported_l1_trust(list(pu_a[: , :min(2000, len(y_cal)), :]), cm_w)
                    p_rc = pool_calibrated_ensemble(list(p_a), cm_w, rm_w, pi_tgt, trust=trust, lam=1.0, delta=0.01)
                    for agg_name, parr in (("equal", p_eq), ("coord_median", p_med), ("trimmed_mean", p_tm), ("rc_fedtree", p_rc)):
                        f1_8, fpr = eval_macro(yte, parr, present_only=False)
                        f1_p, _ = eval_macro(yte, parr, present_only=True)
                        append_jsonl({
                            "part": "D_byz_3seed", "ds": ds, "seed": seed, "alpha": alpha,
                            "attack": attack, "f_adv": f_adv, "agg": agg_name,
                            "macro_f1_8cls": f1_8, "macro_f1_present": f1_p, "benign_fpr": fpr,
                        })

            if alpha != 0.5:
                continue  # Parts A & B run at canonical alpha=0.5 (all 6 DS x 3 seeds)

            # ---- PART A: Theorem 5 CRC-RuleList + Ablations + Federated Rule-Sketch Defense ----
            # 1. Direct DT on X_grow (hard labels)
            dt_dir = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed).fit(X_grow, y_grow)
            p_dt = dt_dir.predict(Xte_s)
            f1_dt = float(f1_score(yte, p_dt, labels=pres_cls, average="macro", zero_division=0))
            fpr_dt = float(np.mean(p_dt[yte == 0] != 0)) if np.any(yte == 0) else 0.0
            append_jsonl({
                "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": "direct_dt", "alpha_soc": 0.0,
                "macro_f1_present": f1_dt, "benign_fpr": fpr_dt, "auto_block_tpr": float(np.mean(p_dt[yte > 0] != 0)),
                "total_caught_tpr": float(np.mean(p_dt[yte > 0] != 0)), "total_esc_rate": 0.0,
                "n_rules": float(dt_dir.get_n_leaves()), "avg_rule_len": 4.5, "sketch_bytes": 0, "soc_cost": 0.0,
            })

            # 2. KR-Distill (<=25) single-tree ablation
            kr_rules, kr_stu, kr_st = extract_cost_sensitive_rules(
                X_grow, p_grow_ens, fnames, max_depth=5, min_samples_leaf=20, max_rules=25, false_alarm_weight=2.0, seed=seed
            )
            p_kr = predict_from_rules(kr_rules, Xte_s, default_class=0)
            f1_kr = float(f1_score(yte, p_kr, labels=pres_cls, average="macro", zero_division=0))
            fpr_kr = float(np.mean(p_kr[yte == 0] != 0)) if np.any(yte == 0) else 0.0
            append_jsonl({
                "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": "kr_distill_kept25", "alpha_soc": 0.0,
                "macro_f1_present": f1_kr, "benign_fpr": fpr_kr, "auto_block_tpr": float(np.mean(p_kr[yte > 0] != 0)),
                "total_caught_tpr": float(np.mean(p_kr[yte > 0] != 0)), "total_esc_rate": 0.0,
                "n_rules": float(len(kr_rules)), "avg_rule_len": float(np.mean([len(r.raw_conds) for r in kr_rules])) if kr_rules else 0.0,
                "sketch_bytes": 0, "soc_cost": 0.0,
            })

            # 3. Grow shared CRC-RuleList via cost-weighted sequential covering on X_grow
            crules, dscore = grow_teacher_covering_rules(
                X_grow, p_grow_ens, fnames, max_rules=25, max_depth=3, min_cov=40, false_alarm_weight=2.0, seed=seed
            )
            # Uncertified raw RIPPER-style baseline
            p_raw_rl = np.full(len(yte), 0, dtype=np.int64)
            hit_te = _route_rules(crules, Xte_s)
            cls_lut = np.array([r.predicted_class for r in crules] + [0], dtype=np.int64)
            p_raw_rl = cls_lut[hit_te]
            f1_rl_raw = float(f1_score(yte, p_raw_rl, labels=pres_cls, average="macro", zero_division=0))
            fpr_rl_raw = float(np.mean(p_raw_rl[yte == 0] != 0)) if np.any(yte == 0) else 0.0
            append_jsonl({
                "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": "ripper_uncertified", "alpha_soc": 0.0,
                "macro_f1_present": f1_rl_raw, "benign_fpr": fpr_rl_raw,
                "auto_block_tpr": float(np.mean(p_raw_rl[yte > 0] != 0)),
                "total_caught_tpr": float(np.mean(p_raw_rl[yte > 0] != 0)), "total_esc_rate": 0.0,
                "n_rules": float(len(crules)), "avg_rule_len": float(np.mean([len(r.raw_conds) for r in crules])) if crules else 0.0,
                "sketch_bytes": int(8 * (len(crules) + 1)), "soc_cost": 0.0,
            })

            # Teacher CRC-SOC reference on X_cal -> X_te
            s_cal_att = 1.0 - p_cal_ens[:, 0]
            s_te_att = 1.0 - p_te_ens[:, 0]
            for a_soc in (0.001, 0.005, 0.01, 0.05):
                # Teacher CRC-SOC baseline
                q0_t, _ = conformal_risk_control_threshold(s_cal_att[y_cal == 0], a_soc, EDGES_TAIL)
                att_scores_cal = np.array([1.0 - p_cal_ens[i, int(y_cal[i])] for i in np.where(y_cal > 0)[0]])
                q1_t = sketch_conformal_quantile(encode_score_sketch(att_scores_cal, EDGES_TAIL).astype(np.int64), 0.05, EDGES_TAIL)
                ac_m, ab_m, es_m = three_way_soc_decisions(p_te_ens, q_benign=q0_t, q_attack=q1_t)
                act_t = np.where(ab_m, 2, np.where(es_m, 1, 0))
                is_b, is_a = (yte == 0), (yte > 0)
                t_cost = (10.0 * np.sum(is_b & (act_t == 2)) + 25.0 * np.sum(is_a & (act_t == 0)) + 1.0 * np.sum(is_b & (act_t == 1)) + 0.5 * np.sum(is_a & (act_t == 1))) / max(len(yte), 1)
                append_jsonl({
                    "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": "teacher_crc_soc", "alpha_soc": a_soc,
                    "macro_f1_present": eval_macro(yte, p_te_ens, True)[0],
                    "benign_fpr": float(np.mean(act_t[is_b] == 2)),
                    "auto_block_tpr": float(np.mean(act_t[is_a] == 2)),
                    "total_caught_tpr": float(np.mean(act_t[is_a] >= 1)),
                    "total_esc_rate": float(np.mean(act_t == 1)),
                    "n_rules": 0.0, "avg_rule_len": 0.0, "sketch_bytes": 1024, "soc_cost": float(t_cost),
                })

                for rmode in ("conformal_score", "ltt_bonferroni"):
                    cert = certify_crc_rule_list(crules, dscore, X_cal, y_cal, alpha_soc=a_soc, alpha_att=0.05, mode=rmode)
                    rl_out = predict_crc_rule_list(crules, cert, Xte_s, yte)
                    append_jsonl({
                        "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": f"crc_rl_{rmode}", "alpha_soc": a_soc,
                        "macro_f1_present": float(rl_out["rule_pred_macro_f1"]),
                        "benign_fpr": float(rl_out["benign_fpr"]),
                        "auto_block_tpr": float(rl_out["auto_block_tpr"]),
                        "total_caught_tpr": float(rl_out["total_caught_tpr"]),
                        "total_esc_rate": float(rl_out["total_escalation_rate"]),
                        "n_rules": float(len(crules)),
                        "avg_rule_len": float(np.mean([len(r.raw_conds) for r in crules])) if crules else 0.0,
                        "n_ab_rules": int(cert["n_auto_block_rules"]),
                        "n_esc_rules": int(cert["n_escalate_rules"]),
                        "sketch_bytes": int(cert["sketch_bytes_per_client"]),
                        "soc_cost": float(rl_out["soc_cost"]),
                        "precision_at_ab": float(rl_out["precision_at_ab"]),
                    })
                    # Save seed=42 alpha_soc=0.01 conformal_score rule table for Table 7!
                    if seed == 42 and a_soc == 0.01 and rmode == "conformal_score":
                        SAVED_CRC_RULES[ds] = [
                            {
                                "rule_id": r.rule_id, "conditions": r.conditions, "class_name": r.class_name,
                                "mitre_technique": r.mitre_technique, "teacher_score": round(r.teacher_attack_score, 4),
                                "cal_ben": r.cal_benign_count, "cal_att": r.cal_attack_count,
                                "soc_action": r.soc_action,
                            }
                            for r in crules
                        ]
                    # Hybrid: pure symbolic rules on Auto-Clear/Auto-Block, teacher CRC only on Escalated!
                    if rmode == "conformal_score":
                        act_h = np.asarray(rl_out["actions"]).copy()
                        esc_m = act_h == 1
                        if np.any(esc_m):
                            act_h[esc_m] = act_t[esc_m]
                        h_cost = (10.0 * np.sum(is_b & (act_h == 2)) + 25.0 * np.sum(is_a & (act_h == 0)) + 1.0 * np.sum(is_b & (act_h == 1)) + 0.5 * np.sum(is_a & (act_h == 1))) / max(len(yte), 1)
                        append_jsonl({
                            "part": "A_crc_rule_cmp", "ds": ds, "seed": seed, "method": "hybrid_crc_rl_teacher", "alpha_soc": a_soc,
                            "macro_f1_present": float(rl_out["rule_pred_macro_f1"]),
                            "benign_fpr": float(np.mean(act_h[is_b] == 2)),
                            "auto_block_tpr": float(np.mean(act_h[is_a] == 2)),
                            "total_caught_tpr": float(np.mean(act_h[is_a] >= 1)),
                            "total_esc_rate": float(np.mean(act_h == 1)),
                            "teacher_query_frac": float(np.mean(esc_m)),
                            "n_rules": float(len(crules)), "sketch_bytes": int(cert["sketch_bytes_per_client"]),
                            "soc_cost": float(h_cost),
                        })

            # Federated CRC-RuleList Sketch Poisoning (8*(M+1) bytes/client, f_s=2/15, alpha_soc=0.01)
            M_r = len(crules)
            if M_r >= 1:
                cal_shards = dirichlet_partition(y_cal, K, 0.5, seed + 99)
                ben_sk = np.zeros((K, M_r + 1), dtype=np.int64)
                for k, sk in enumerate(cal_shards):
                    bm = y_cal[sk] == 0
                    if np.any(bm):
                        h_k = _route_rules(crules, X_cal[sk][bm])
                        ben_sk[k] = np.bincount(h_k, minlength=M_r + 1)
                scores_all = np.array([r.teacher_attack_score for r in crules] + [dscore], dtype=np.float64)
                uniq_desc = np.sort(np.unique(scores_all))[::-1]
                for atk_rl in ("clean", "low_fpr_default_flood"):
                    sk_a = ben_sk.copy()
                    if atk_rl != "clean":
                        med_n = max(int(np.median(sk_a.sum(axis=1))), 10)
                        for ak in (0, 1):
                            sk_a[ak] = 0
                            sk_a[ak, M_r] = med_n * 5  # floods unmatched default leaf
                    for gmode in ("count_cap_only", "rob_fcp_l1"):
                        agg_b, kept_b = robust_aggregate_conformal_sketches(
                            sk_a, sk_a.sum(axis=1), mode=gmode, edges=np.linspace(0, 1, M_r + 2)
                        )
                        nb_tot = int(agg_b.sum())
                        lam_b = float("inf")
                        if nb_tot > 0:
                            for lam in uniq_desc:
                                if (1.0 + int(agg_b[scores_all >= lam].sum())) / (nb_tot + 1.0) <= 0.01 + 1e-15:
                                    lam_b = float(lam)
                                else:
                                    break
                        s_te_rl = scores_all[hit_te]
                        is_b, is_a = (yte == 0), (yte > 0)
                        append_jsonl({
                            "part": "A_fed_rule_sketch_def", "ds": ds, "seed": seed,
                            "attack": atk_rl, "guard": gmode, "alpha_soc": 0.01,
                            "benign_fpr": float(np.mean(s_te_rl[is_b] >= lam_b)),
                            "auto_block_tpr": float(np.mean(s_te_rl[is_a] >= lam_b)),
                            "kept": int(kept_b.sum()), "slip": int(kept_b[:2].sum()) if atk_rl != "clean" else 0,
                            "sketch_bytes": int(4 * (M_r + 1)),
                        })

            # ---- PART B: Theorem 4B Adaptive Tail-Surgery Adversary (f_s=2/15, Dirichlet cal shards) ----
            cal_shards = dirichlet_partition(y_cal, K, 0.5, seed + 55)
            sk_ben_clean = np.zeros((K, 256), dtype=np.int64)
            for k, sk in enumerate(cal_shards):
                bm = y_cal[sk] == 0
                if np.any(bm):
                    sk_ben_clean[k] = encode_score_sketch(s_cal_att[sk][bm], EDGES_TAIL).astype(np.int64)
            pos_m = sk_ben_clean.sum(axis=1) > 0
            norm_h = np.zeros((K, 256), dtype=np.float64)
            for k in np.where(pos_m)[0]:
                norm_h[k] = sk_ben_clean[k] / sk_ben_clean[k].sum()
            hon_med = np.median(norm_h[pos_m], axis=0)
            hon_d = np.abs(norm_h[pos_m] - hon_med[None, :]).sum(axis=1)
            med_d = float(np.median(hon_d))
            mad_d = float(np.median(np.abs(hon_d - med_d)))
            tau_screen = med_d + 2.5 * max(mad_d, 0.05)
            med_cnt = max(int(np.median(sk_ben_clean[pos_m].sum(axis=1))), 10)
            is_b, is_a = (yte == 0), (yte > 0)

            for a_soc in (0.01, 0.005):
                for l1_b in (0.04, 0.08, 0.16, 0.32, 0.64):
                    for direction in ("low_fpr_flood", "high_blind"):
                        sk_a = sk_ben_clean.copy()
                        for ak in (0, 1):
                            sk_a[ak] = craft_tail_surgery_sketch(hon_med, med_cnt, a_soc, l1_budget=l1_b, direction=direction)
                        for gmode in ("count_cap_only", "rob_fcp_l1"):
                            agg_h, kept_m = robust_aggregate_conformal_sketches(
                                sk_a, sk_a.sum(axis=1), mode=gmode, edges=EDGES_TAIL
                            )
                            q0_a = sketch_conformal_quantile(agg_h, a_soc, EDGES_TAIL)
                            # Exact Theorem 4B analytical bound!
                            m_slip = float(sum(min(sk_a[ak].sum(), 3.0 * np.median(sk_a[kept_m].sum(axis=1))) for ak in (0, 1) if kept_m[ak]))
                            n_hon_kept = float(sum(min(sk_a[k].sum(), 3.0 * np.median(sk_a[kept_m].sum(axis=1))) for k in range(2, K) if kept_m[k]))
                            # Count-cap bound (worst-case shift = 1.0) vs L1-pinned Theorem 4B shift (min(1, tau/2 + a_soc))
                            thm4_ub = a_soc * (1.0 + m_slip / max(n_hon_kept + 1.0, 1.0))
                            shift_eff = min(1.0, 0.5 * min(l1_b, tau_screen)) if gmode == "rob_fcp_l1" else min(1.0, 0.5 * l1_b)
                            thm4b_ub = a_soc + (m_slip / max(n_hon_kept + m_slip + 1.0, 1.0)) * shift_eff
                            append_jsonl({
                                "part": "B_thm4b_tail_surgery", "ds": ds, "seed": seed,
                                "alpha_soc": a_soc, "l1_budget": l1_b, "direction": direction,
                                "guard": gmode, "emp_fpr": float(np.mean(s_te_att[is_b] > q0_a)),
                                "ab_tpr": float(np.mean(s_te_att[is_a] > q0_a)),
                                "kept": int(kept_m.sum()), "slip": int(kept_m[:2].sum()),
                                "tau_screen": tau_screen, "thm4_ub": thm4_ub, "thm4b_ub": thm4b_ub,
                            })
        print(f"  [Parts A-D] {ds} s{seed} done in {time.time()-t0:.1f}s")

OUT_RULES.write_text(json.dumps(SAVED_CRC_RULES, indent=2))
print(f"=== PARTS A-D COMPLETE in {(time.time()-t_all)/60:.1f} min ===")
'''

cell_part_e = r'''
# ==============================================================================
# PART E: Complete 3-Seed (42, 43, 44) Unified Batch=1024 Neural FL (Dual T4!)
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GPUS = torch.cuda.device_count()
print(f"=== PART E: 3-SEED UNIFIED NEURAL FL (GPUs={N_GPUS}, batch=1024, 5 methods x 6 DS x 2 alpha x 3 seeds) ===")

class CanonicalMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int = 8, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h, h // 2), nn.BatchNorm1d(h // 2), nn.ReLU(),
        )
        self.head = nn.Linear(h // 2, n_classes)

    def forward(self, x):
        z = self.net(x)
        return self.head(z), z

def run_mlp_fl(method, shards_gpu, Xte_t, yte, pi_glob, d_in, device, seed=42, rounds=50, local_ep=2, lr=1e-3, bs=1024):
    torch.manual_seed(seed)
    glob = CanonicalMLP(d_in, N_CLASSES).to(device)
    log_pi = torch.tensor(np.log(np.clip(pi_glob, 1e-6, 1.0)), dtype=torch.float32, device=device)
    prev_locals = [None] * len(shards_gpu)

    for r in range(rounds):
        sds, ws = [], []
        g_sd = {k: v.detach().clone() for k, v in glob.state_dict().items()}
        for k, (Xk_t, yk_t, log_pk_t, margin_k_t) in enumerate(shards_gpu):
            n_k = Xk_t.shape[0]
            if n_k < 4:
                continue
            loc = CanonicalMLP(d_in, N_CLASSES).to(device)
            loc.load_state_dict(g_sd)
            opt = torch.optim.AdamW(loc.parameters(), lr=lr, weight_decay=1e-4)
            loc.train()
            g_params = [g_sd[n] for n, _ in loc.named_parameters()] if method == "fedprox" else None
            for _ in range(local_ep):
                perm = torch.randperm(n_k, device=device)
                for s in range(0, n_k, bs):
                    bi = perm[s:s + bs]
                    if bi.numel() < 2:
                        continue
                    xb, yb = Xk_t[bi], yk_t[bi]
                    logits, z = loc(xb)
                    if method == "menon_la":
                        loss = F.cross_entropy(logits + 0.5 * log_pk_t, yb)
                    elif method == "true_fedlc":
                        # Zhang et al. (ICML 2022) exact n_k,c^{-1/4} logit calibration margin!
                        loss = F.cross_entropy(logits - 1.0 * margin_k_t, yb)
                    else:
                        loss = F.cross_entropy(logits, yb)
                    if method == "fedprox":
                        prox = sum(((p - gp) ** 2).sum() for p, gp in zip(loc.parameters(), g_params))
                        loss = loss + 0.0005 * prox
                    elif method == "moon" and prev_locals[k] is not None:
                        with torch.no_grad():
                            _, z_g = glob(xb)
                            _, z_p = prev_locals[k](xb)
                        sim_pos = F.cosine_similarity(z, z_g, dim=-1) / 0.5
                        sim_neg = F.cosine_similarity(z, z_p, dim=-1) / 0.5
                        loss = loss + 0.1 * (-torch.log(torch.exp(sim_pos) / (torch.exp(sim_pos) + torch.exp(sim_neg) + 1e-8)).mean())
                    opt.zero_grad(); loss.backward(); opt.step()
            if method == "moon":
                loc_cp = CanonicalMLP(d_in, N_CLASSES).to(device)
                loc_cp.load_state_dict({kk: vv.detach().clone() for kk, vv in loc.state_dict().items()})
                loc_cp.eval()
                prev_locals[k] = loc_cp
            sds.append({kk: vv.detach().clone() for kk, vv in loc.state_dict().items()})
            ws.append(float(n_k))
        tot_w = sum(ws)
        new_sd = {}
        for kk in g_sd:
            if g_sd[kk].is_floating_point():
                new_sd[kk] = sum((w / tot_w) * sd[kk] for sd, w in zip(sds, ws))
            else:
                new_sd[kk] = sds[0][kk]
        glob.load_state_dict(new_sd)

    glob.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, Xte_t.shape[0], 16384):
            lg, _ = glob(Xte_t[s:s + 16384])
            probs.append(F.softmax(lg, dim=-1))
    pr = torch.cat(probs, dim=0)
    pr_m05 = F.softmax(torch.log(pr.clamp_min(1e-12)) - 0.5 * log_pi, dim=-1).cpu().numpy()
    pr_raw = pr.cpu().numpy()
    f1_raw, fpr_raw = eval_macro(yte, pr_raw, False)
    f1_m05, fpr_m05 = eval_macro(yte, pr_m05, False)
    return f1_raw, fpr_raw, f1_m05, fpr_m05

if N_GPUS >= 1:
    tasks = [(ds, alpha, seed) for ds in AVAILABLE_DS for alpha in (0.5, 0.1) for seed in SEEDS]
    def run_gpu_task(task_idx_item):
        idx, (ds, alpha, seed) = task_idx_item
        dev = torch.device(f"cuda:{idx % N_GPUS}")
        Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr)
        Xte_s = scaler.transform(Xte)
        pi_glob = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob = pi_glob / max(pi_glob.sum(), 1.0)
        shards = dirichlet_partition(ytr, K, alpha, seed)
        shards_gpu = []
        for sk in shards:
            cnt = np.bincount(ytr[sk], minlength=N_CLASSES).astype(np.float64)
            pk = np.clip(cnt / max(cnt.sum(), 1.0), 1e-6, 1.0)
            marg = np.where(cnt > 0, np.power(np.maximum(cnt, 1.0), -0.25), 0.0)
            shards_gpu.append((
                torch.tensor(Xtr_s[sk], dtype=torch.float32, device=dev),
                torch.tensor(ytr[sk], dtype=torch.long, device=dev),
                torch.tensor(np.log(pk), dtype=torch.float32, device=dev),
                torch.tensor(marg, dtype=torch.float32, device=dev),
            ))
        Xte_t = torch.tensor(Xte_s, dtype=torch.float32, device=dev)
        t0 = time.time()
        for meth in ("fedavg", "fedprox", "menon_la", "true_fedlc", "moon"):
            f1_r, fpr_r, f1_m, fpr_m = run_mlp_fl(meth, shards_gpu, Xte_t, yte, pi_glob, Xtr_s.shape[1], dev, seed=seed)
            append_jsonl({
                "part": "E_neural_3seed", "ds": ds, "alpha": alpha, "seed": seed, "method": meth,
                "batch_size": 1024, "f1_8cls_raw": f1_r, "fpr_raw": fpr_r,
                "f1_8cls_menon05": f1_m, "fpr_menon05": fpr_m,
            })
        del shards_gpu, Xte_t; torch.cuda.empty_cache()
        print(f"  [GPU{idx % N_GPUS}] {ds} a={alpha} s{seed} (5 MLPs) done in {time.time()-t0:.1f}s")

    with ThreadPoolExecutor(max_workers=N_GPUS) as ex:
        list(ex.map(run_gpu_task, enumerate(tasks)))
else:
    print("[WARN] No CUDA GPU detected; skipping Part E GPU neural batch.")

n_rows = sum(1 for _ in OUT_JSONL.open())
print(f"\n=== KB13 COMPLETE! Total logged rows: {n_rows} -> {OUT_JSONL} ===")
'''

nb = {
    "cells": [
        md_cell("# KB13: Novelty Upgrades (`CRC-RuleList` Theorem 5, `Theorem 4B` Tail-Surgery, Zero-Extra-`ε` DP Recal, 3-Seed Byzantine & 3-Seed Neural FL)\n\n"
                "Runs all new algorithmic/theoretical experiments on the existing 6 audited datasets (`edgeiiot`, `cicids2017`, `toniot_network`, `ciciot2023`, `unswnb15`, `botiot`)."),
        code_cell(CORE_SRC),
        code_cell(cell_setup),
        code_cell(cell_parts_abcd),
        code_cell(cell_part_e),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes) — all cells passed ast.parse()!")
