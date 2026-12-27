"""
Builds KB12_final_surgical_fixes.ipynb (CPU-only, ~30-45 min across all 6 datasets!):
  Closes every single experimental/verification issue from the 10-agent Round 2 re-review:
  - KB12-0: Exact v3 split audit JSONs for all 6 DS x 3 seeds (replaces stale legacy audits!)
  - KB12-1: Unified train-fit RobustLogScaler for TrueDP-RF (B in {1,2,5}, eps in {0.5..10})
            with strict add/remove adjacency (rng.integers) + full Benign FPR logging!
  - KB12-2: Fair KR-Distill vs. RIPPER-style (Benign covered + cost-weighted + unweighted)
            using DISJOINT Xva_half1 (rules/trust) vs Xva_half2 (CRC-SOC), exact kept_rules<=25
            evaluation, simplified raw-unit rules for ALL 6 DS, & CICIoT2023 shortcut-dropped check!
  - KB12-3: Fixed Theorem 4 (Dirichlet cal shards, count_cap_only vs q95_mad vs Rob-FCP L1,
            true high_blind s=0.9999 + low_fpr_flood s=0.0 + blunt s=1.0) + 6-DS tail-refined FedCP-QQ!
  - KB12-4: Online ACI on a REAL drifting stream (feature-shift ordering + +0.25 abrupt midpoint shift)
            reporting overall/pre/post FPR, AB TPR, and Escalation vs static CRC-SOC!
  - KB12-5: FedTree-Hist seeds 43 & 44 (50R, d=6, 64 bins, logging BOTH all-d & sampled-16 comm!),
            non-replacement 95%-benign prior shift (5 DS excl. BoT-IoT), & scaled LightGBM!
  EVERY metric logs BOTH macro_f1_present AND macro_f1_8cls!
"""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text()
OUT_NB = REPO / "notebooks" / "KB12_final_surgical_fixes.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.rstrip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.rstrip("\n").splitlines()]}


cell_kb12 = r'''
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
OUT_KB12 = OUT_DIR / "kb12_surgical_fixes.jsonl"
OUT_AUDITS = OUT_DIR / "kb12_split_audits.json"
OUT_RULES = OUT_DIR / "kb12_kr_distill_rules_all6.json"
if OUT_KB12.exists():
    OUT_KB12.unlink()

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
print(f"KB12 discovered {len(AVAILABLE_DS)} dataset(s):", AVAILABLE_DS)

K = 15
N_CLASSES = 8

def append_jsonl(path: Path, rec: dict):
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")

def _sanitize_X(X: np.ndarray, clip_val: float = 1e6) -> np.ndarray:
    return np.clip(np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=clip_val, neginf=-clip_val), -clip_val, clip_val).astype(np.float32)

class TrainOnlyRobustLogScaler:
    """Fits signed_log1p + median/IQR strictly on Xtr; clips output to [-50, 50]."""
    def fit(self, X: np.ndarray):
        Xl = np.sign(X) * np.log1p(np.abs(X))
        self.med = np.median(Xl, axis=0)
        q75 = np.percentile(Xl, 75, axis=0)
        q25 = np.percentile(Xl, 25, axis=0)
        iqr = q75 - q25
        self.scale = np.where(iqr > 1e-6, iqr, np.maximum(np.std(Xl, axis=0), 1.0))
        return self
    def transform(self, X: np.ndarray) -> np.ndarray:
        Xl = np.sign(X) * np.log1p(np.abs(X))
        Z = (Xl - self.med) / self.scale
        return np.clip(np.nan_to_num(Z, nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0).astype(np.float32)

def load_split_seed(ds: str, seed: int = 42):
    sp = SPLIT_LOCATIONS[ds] / f"seed{seed}"
    man_p = sp / "feature_manifest.json"
    fnames = list(json.loads(man_p.read_text())["clean_feature_cols"]) if man_p.exists() else [c for c in pd.read_parquet(sp / "train.parquet").columns if c not in ("y", "y_alt", "label_id", "raw_label")]
    tr = pd.read_parquet(sp / "train.parquet", columns=fnames + ["y"])
    va = pd.read_parquet(sp / "val.parquet", columns=fnames + ["y"])
    te = pd.read_parquet(sp / "test.parquet", columns=fnames + ["y"])
    return (
        _sanitize_X(tr[fnames].to_numpy()), tr["y"].to_numpy(np.int64),
        _sanitize_X(va[fnames].to_numpy()), va["y"].to_numpy(np.int64),
        _sanitize_X(te[fnames].to_numpy()), te["y"].to_numpy(np.int64),
        fnames,
    )

def eval_both(y_true: np.ndarray, pred_or_proba: np.ndarray, n_classes: int = 8):
    pred = np.argmax(pred_or_proba, axis=1) if pred_or_proba.ndim == 2 else pred_or_proba
    present = sorted(np.unique(y_true).tolist())
    is_ben = y_true == 0
    return {
        "macro_f1_present": float(f1_score(y_true, pred, labels=present, average="macro", zero_division=0)),
        "macro_f1_8cls": float(f1_score(y_true, pred, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "benign_fpr": float(np.mean(pred[is_ben] != 0)) if np.any(is_ben) else 0.0,
    }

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

class FairSequentialCoveringRuleList:
    """
    Fair RIPPER/CN2-style sequential-covering decision list:
      - Covers ALL classes INCLUDING Benign (cls == 0)!
      - Supports optional cost-sensitive sample weighting (w_FA = false_alarm_weight).
      - Uses ascending class frequency ordering (classic RIPPER order) with default = majority remaining.
    """
    def __init__(self, max_rules: int = 20, max_depth: int = 3, min_cov: int = 20, cost_weighted: bool = False, false_alarm_weight: float = 2.0, seed: int = 42):
        self.max_rules = max_rules
        self.max_depth = max_depth
        self.min_cov = min_cov
        self.cost_weighted = cost_weighted
        self.false_alarm_weight = false_alarm_weight
        self.seed = seed
        self.rules = []
        self.default_class = 0

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None):
        rng = np.random.default_rng(self.seed)
        if len(y) > 40_000:
            idx = rng.choice(len(y), size=40_000, replace=False)
            X_rem, y_rem = X[idx].copy(), y[idx].copy()
            sw_rem = sample_weight[idx].copy() if sample_weight is not None else np.ones(len(idx))
        else:
            X_rem, y_rem = X.copy(), y.copy()
            sw_rem = sample_weight.copy() if sample_weight is not None else np.ones(len(y))
        if self.cost_weighted and sample_weight is None:
            cnts_all = np.bincount(y_rem, minlength=N_CLASSES).astype(np.float64)
            pres = np.where(cnts_all > 0)[0]
            for c in pres:
                bw = min(len(y_rem) / (len(pres) * cnts_all[c]), 10.0)
                if c == 0:
                    bw *= self.false_alarm_weight
                sw_rem[y_rem == c] *= bw

        self.rules = []
        present = sorted(np.unique(y_rem).tolist())
        cnts = {c: int((y_rem == c).sum()) for c in present}
        # Rare classes first; Benign evaluated last (or default) so high-confidence Benign rules also exist!
        order = sorted([c for c in present if c != 0], key=lambda c: cnts[c]) + ([0] if 0 in present else [])
        per_cls_cap = max(1, self.max_rules // max(1, len(order)))

        for cls in order:
            for _ in range(per_cls_cap + 1):
                if len(self.rules) >= self.max_rules or len(y_rem) < self.min_cov:
                    break
                y_bin = (y_rem == cls).astype(np.int64)
                if y_bin.sum() < max(5, self.min_cov // 4):
                    break
                dt = DecisionTreeClassifier(max_depth=self.max_depth, min_samples_leaf=max(5, self.min_cov // 2), random_state=self.seed)
                dt.fit(X_rem, y_bin, sample_weight=sw_rem)
                tree = dt.tree_
                best_score, best_conds, best_mask = -1.0, None, None

                def walk(node, conds, mask):
                    nonlocal best_score, best_conds, best_mask
                    if tree.feature[node] != -2:
                        f = int(tree.feature[node]); thr = float(tree.threshold[node])
                        walk(int(tree.children_left[node]), conds + [(f, "<=", thr)], mask & (X_rem[:, f] <= thr))
                        walk(int(tree.children_right[node]), conds + [(f, ">", thr)], mask & (X_rem[:, f] > thr))
                    else:
                        n_m = int(mask.sum())
                        if n_m < max(5, self.min_cov // 2):
                            return
                        w_tot = float(sw_rem[mask].sum())
                        w_pos = float(sw_rem[mask & (y_bin == 1)].sum())
                        prec = w_pos / max(w_tot, 1e-12)
                        if prec < 0.55:
                            return
                        sc = prec * math.sqrt(w_tot)
                        if sc > best_score:
                            best_score, best_conds, best_mask = sc, list(conds), mask

                walk(0, [], np.ones(len(y_rem), dtype=bool))
                if best_conds is None:
                    break
                self.rules.append((best_conds, int(cls)))
                keep = ~best_mask
                X_rem, y_rem, sw_rem = X_rem[keep], y_rem[keep], sw_rem[keep]

        self.default_class = int(np.bincount(y_rem).argmax()) if len(y_rem) > 0 else 0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.full(len(X), self.default_class, dtype=np.int64)
        unassigned = np.ones(len(X), dtype=bool)
        for conds, cls in self.rules:
            m = unassigned.copy()
            for f, op, thr in conds:
                m &= (X[:, f] <= thr) if op == "<=" else (X[:, f] > thr)
            out[m] = cls
            unassigned &= ~m
            if not np.any(unassigned):
                break
        return out

    def avg_len(self) -> float:
        return float(np.mean([len(c) for c, _ in self.rules])) if self.rules else 0.0

def run_fedtree_hist_dual_comm(shards, Xtr, ytr, Xte, yte, seed=42, n_rounds=50, max_depth=6, n_bins=64, lr=0.2):
    rng = np.random.default_rng(seed)
    sub = Xtr[rng.choice(len(Xtr), size=min(20_000, len(Xtr)), replace=False)]
    edges = [np.unique(np.quantile(sub[:, j], np.linspace(0, 1, n_bins + 1))) for j in range(Xtr.shape[1])]
    d = Xtr.shape[1]
    Xtr_b = np.column_stack([np.digitize(Xtr[:, j], edges[j][1:-1]) for j in range(d)]).astype(np.int32)
    Xte_b = np.column_stack([np.digitize(Xte[:, j], edges[j][1:-1]) for j in range(d)]).astype(np.int32)
    F_tr = np.zeros((len(Xtr), N_CLASSES), dtype=np.float32)
    F_te = np.zeros((len(Xte), N_CLASSES), dtype=np.float32)
    comm_all_d = 0; comm_sampled_d = 0
    max_b = max(len(e) for e in edges)
    client_of_row = np.zeros(len(Xtr), dtype=np.int32)
    for k_cid, s_idx in enumerate(shards):
        client_of_row[s_idx] = k_cid
    for r in range(n_rounds):
        P = np.exp(F_tr - F_tr.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        for c in range(N_CLASSES):
            y_c = (ytr == c).astype(np.float32)
            if y_c.sum() == 0: continue
            g = P[:, c] - y_c
            h = np.maximum(P[:, c] * (1.0 - P[:, c]), 1e-4)
            def fit_gh(tr_idx, te_idx, depth):
                nonlocal comm_all_d, comm_sampled_d
                if depth == 0 or len(tr_idx) < 20:
                    w = -float(g[tr_idx].sum() / (h[tr_idx].sum() + 1.0))
                    F_te[te_idx, c] += lr * w; F_tr[tr_idx, c] += lr * w; return
                ac = int(np.unique(client_of_row[tr_idx]).size)
                n_cand = min(16, d)
                comm_all_d += ac * 2 * d * max_b * 4
                comm_sampled_d += ac * 2 * n_cand * max_b * 4
                best_gain, best_j, best_b = 0.0, -1, -1
                G_tot, H_tot = float(g[tr_idx].sum()), float(h[tr_idx].sum()) + 1.0
                base_sc = (G_tot ** 2) / H_tot
                for j in rng.choice(d, size=n_cand, replace=False):
                    xb = Xtr_b[tr_idx, j]
                    gh = np.bincount(xb, weights=g[tr_idx], minlength=max_b)
                    hh = np.bincount(xb, weights=h[tr_idx], minlength=max_b)
                    GL, HL = np.cumsum(gh), np.cumsum(hh) + 1.0
                    GR, HR = G_tot - GL, H_tot - HL
                    valid = (HL >= 2.0) & (HR >= 2.0)
                    if not np.any(valid): continue
                    gains = (GL ** 2) / HL + (GR ** 2) / HR - base_sc
                    gains[~valid] = -1.0
                    bj = int(np.argmax(gains))
                    if gains[bj] > best_gain:
                        best_gain, best_j, best_b = float(gains[bj]), int(j), bj
                if best_j == -1:
                    w = -float(g[tr_idx].sum() / (h[tr_idx].sum() + 1.0))
                    F_te[te_idx, c] += lr * w; F_tr[tr_idx, c] += lr * w; return
                lm_tr = Xtr_b[tr_idx, best_j] <= best_b; lm_te = Xte_b[te_idx, best_j] <= best_b
                fit_gh(tr_idx[lm_tr], te_idx[lm_te], depth - 1)
                fit_gh(tr_idx[~lm_tr], te_idx[~lm_te], depth - 1)
            fit_gh(np.arange(len(ytr)), np.arange(len(yte)), max_depth)
    Pt = np.exp(F_te - F_te.max(axis=1, keepdims=True)); Pt /= Pt.sum(axis=1, keepdims=True)
    m = eval_both(yte, Pt, N_CLASSES)
    m["comm_all_d_mb"] = comm_all_d / (1024 * 1024 * len(shards))
    m["comm_sampled_16_mb"] = comm_sampled_d / (1024 * 1024 * len(shards))
    return m

def fedcp_qq_threshold(ben_client_scores, alpha: float, edges: np.ndarray) -> float:
    """Standard FedCP-QQ (Humbert et al., ICML 2023) quantile-of-quantiles on client calibration arrays."""
    qs = []
    for s_arr in ben_client_scores:
        if len(s_arr) == 0: continue
        n_k = len(s_arr)
        r_k = int(math.ceil((n_k + 1) * (1.0 - alpha)))
        qs.append(1.0 if r_k > n_k else float(np.sort(s_arr)[r_k - 1]))
    if not qs: return 1.0
    m = len(qs)
    r_q = int(math.ceil((m + 1) * (1.0 - alpha / 2.0)))
    return 1.0 if r_q > m else float(np.sort(qs)[r_q - 1])

# ==== MAIN LOOP ACROSS ALL 6 DATASETS x 3 SEEDS ====
audits = {}
rules_all6 = {}

for ds in AVAILABLE_DS:
    for seed in [42, 43, 44]:
        t0 = time.time()
        Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed)
        d = Xtr.shape[1]
        global_counts = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob = global_counts / max(global_counts.sum(), 1.0)
        pi_bal = (global_counts > 0).astype(np.float64); pi_bal /= pi_bal.sum()

        # KB12-0: Exact v3 split audit
        abs_x = np.abs(Xtr)
        audits[f"{ds}|seed{seed}"] = {
            "ds": ds, "seed": seed, "n_train": int(len(ytr)), "n_val": int(len(yva)), "n_test": int(len(yte)),
            "n_features": int(d), "feature_names": fnames,
            "class_counts_tr": [int(x) for x in np.bincount(ytr, minlength=N_CLASSES)],
            "class_counts_va": [int(x) for x in np.bincount(yva, minlength=N_CLASSES)],
            "class_counts_te": [int(x) for x in np.bincount(yte, minlength=N_CLASSES)],
            "abs_p99": float(np.percentile(abs_x, 99)), "abs_max": float(abs_x.max()),
            "is_prescaled": bool(abs_x.max() <= 55.0 and np.percentile(abs_x, 99) < 10.0),
        }

        # Unified train-fit RobustLogScaler for TrueDP-RF and scaled LightGBM!
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr); Xte_s = scaler.transform(Xte)

        # KB12-1: Unified scaled TrueDP-RF (add/remove strict adjacency via rng.integers!)
        shards_dp = dirichlet_partition(ytr, K, 0.5, seed * 100 + 7)
        for bound in [1.0, 2.0, 5.0]:
            pub_lo, pub_hi = np.full(d, -bound), np.full(d, bound)
            Xtr_c = np.clip(Xtr_s, -bound, bound); Xte_c = np.clip(Xte_s, -bound, bound)
            for eps in [0.5, 1.0, 2.0, 5.0, 10.0]:
                dp_p, dp_c = [], []
                for k, idx in enumerate(shards_dp):
                    clf = FormallyPrivateRandomForest(n_trees=20, max_depth=5, n_classes=N_CLASSES, eps_total=eps, eps_counts_frac=0.15, seed=seed + k)
                    clf.fit(Xtr_c[idx], ytr[idx], pub_lo, pub_hi)
                    dp_p.append(clf.predict_proba(Xte_c))
                    dp_c.append(clf.noisy_counts)
                dp_c = np.array(dp_c)
                p_eq = np.mean(dp_p, axis=0)
                p_cal = pool_calibrated_ensemble(dp_p, dp_c, np.full_like(dp_c, 0.5), pi_bal, lam=0.25, mask_single_on_shared=False)
                for mname, pp in [("truedp_scaled_equal", p_eq), ("truedp_scaled_rc_cal", p_cal)]:
                    append_jsonl(OUT_KB12, {"exp": "truedp_unified_scaled", "ds": ds, "seed": seed, "bound": bound, "epsilon": eps, "method": mname, **eval_both(yte, pp, N_CLASSES)})

        # KB12-5c: Scaled LightGBM (max_bin=63 vs 255)
        for mb in [63, 255]:
            mdl = lgb.LGBMClassifier(n_estimators=200, num_leaves=63, max_bin=mb, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1)
            mdl.fit(Xtr_s, ytr)
            pr = mdl.predict_proba(Xte_s); p = np.zeros((len(yte), N_CLASSES))
            for i, c in enumerate(mdl.classes_): p[:, int(c)] = pr[:, i]
            append_jsonl(OUT_KB12, {"exp": "lgbm_scaled", "ds": ds, "seed": seed, "max_bin": mb, **eval_both(yte, p, N_CLASSES)})

        # KB12-5a: FedTree-Hist seeds 43 & 44 (completing full 3-seed matched 50R d=6 64-bin FedTree-Hist!)
        if seed in (43, 44):
            for alpha in [0.5, 0.1]:
                sh_ft = dirichlet_partition(ytr, K, alpha, seed * 100 + hash(str(alpha)) % 97)
                m_ft = run_fedtree_hist_dual_comm(sh_ft, Xtr, ytr, Xte, yte, seed=seed, n_rounds=50, max_depth=6, n_bins=64, lr=0.2)
                append_jsonl(OUT_KB12, {"exp": "fedtree_hist_s43_44", "ds": ds, "seed": seed, "alpha": alpha, **m_ft})

        # Train one-shot XGB clients once per (ds, seed, alpha=0.5) for KB12-2/3/4/5b
        shards = dirichlet_partition(ytr, K, 0.5, seed * 100 + 13)
        probas_va, probas_te, counts_mat, rel_mat = [], [], [], []
        for k, idx in enumerate(shards):
            Xk, yk = Xtr[idx], ytr[idx]
            ck = np.bincount(yk, minlength=N_CLASSES).astype(np.float64)
            pres = np.where(ck > 0)[0]
            if len(pres) == 1:
                g = SoleHolderGuard(pres[0], N_CLASSES, seed=seed + k).fit(Xk)
                probas_va.append(g.predict_proba(Xva)); probas_te.append(g.predict_proba(Xte))
                rv = np.zeros(N_CLASSES); rv[pres[0]] = 0.25
                counts_mat.append(ck); rel_mat.append(rv); continue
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
            pvr, ptr = mdl.predict_proba(Xva), mdl.predict_proba(Xte)
            pv = np.zeros((len(Xva), N_CLASSES)); pt = np.zeros((len(Xte), N_CLASSES))
            for ii, uu in enumerate(uniq): pv[:, int(uu)] = pvr[:, ii]; pt[:, int(uu)] = ptr[:, ii]
            probas_va.append(pv); probas_te.append(pt); counts_mat.append(ck); rel_mat.append(rv)
        counts_mat = np.array(counts_mat); rel_mat = np.array(rel_mat)

        # Strictly DISJOINT split of Xva -> va_rule (half 1) and va_cal (half 2)!
        rng = np.random.default_rng(seed)
        perm_va = rng.permutation(len(yva))
        mid_va = len(perm_va) // 2
        idx_r, idx_c = perm_va[:mid_va], perm_va[mid_va:]
        p_va_ens = pool_calibrated_ensemble(probas_va, counts_mat, rel_mat, pi_bal)
        p_te_ens = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_bal)
        y_ens_te = np.argmax(p_te_ens, axis=1)
        Xva_r, yva_r, pva_r = Xva[idx_r], yva[idx_r], p_va_ens[idx_r]
        y_soft_r = np.argmax(pva_r, axis=1)

        # KB12-2: Fair Rule Comparison on DISJOINT Xva_r (evaluating exact kept_rules<=25 too!)
        rules_cs, st_cs, rs_cs = extract_cost_sensitive_rules(Xva_r, pva_r, fnames, max_depth=5, max_rules=25, false_alarm_weight=2.0, seed=seed)
        if seed == 42:
            rules_all6[ds] = [
                {"rule_id": r.rule_id, "conditions": r.conditions, "class": r.class_name, "mitre": r.mitre_technique, "conf": round(r.confidence, 4), "cov": r.coverage_count, "soc": r.soc_decision}
                for r in rules_cs[:8]
            ]
        st_uw = DecisionTreeClassifier(max_depth=5, min_samples_leaf=min(20, max(2, len(Xva_r) // 20)), random_state=seed).fit(Xva_r, y_soft_r)
        st_dr = DecisionTreeClassifier(max_depth=5, min_samples_leaf=min(20, max(2, len(Xva_r) // 20)), random_state=seed).fit(Xva_r, yva_r)
        rl_uw = FairSequentialCoveringRuleList(max_rules=20, max_depth=3, min_cov=25, cost_weighted=False, seed=seed).fit(Xva_r, y_soft_r)
        rl_cs = FairSequentialCoveringRuleList(max_rules=20, max_depth=3, min_cov=25, cost_weighted=True, false_alarm_weight=2.0, seed=seed).fit(Xva_r, y_soft_r)
        maj_def = int(np.bincount(y_soft_r).argmax()) if len(y_soft_r) else 0
        for rname, prd, n_r, avg_l in [
            ("direct_single_dt_d5", st_dr.predict(Xte), int(st_dr.get_n_leaves()), 4.5),
            ("distill_unweighted_d5", st_uw.predict(Xte), int(st_uw.get_n_leaves()), 4.5),
            ("kr_distill_full_tree_d5", st_cs.predict(Xte), int(rs_cs["n_total_rules"]), float(rs_cs["avg_rule_length"])),
            ("kr_distill_kept25_d5", predict_from_rules(rules_cs, Xte, default_class=maj_def), int(len(rules_cs)), float(np.mean([len(r.conditions) for r in rules_cs])) if rules_cs else 0.0),
            ("ripper_unweighted_allcls", rl_uw.predict(Xte), len(rl_uw.rules), rl_uw.avg_len()),
            ("ripper_cost_weighted_allcls", rl_cs.predict(Xte), len(rl_cs.rules), rl_cs.avg_len()),
        ]:
            m = eval_both(yte, prd, N_CLASSES)
            append_jsonl(OUT_KB12, {"exp": "rule_fair_cmp", "ds": ds, "seed": seed, "method": rname, **m, "fidelity_to_ens": float(np.mean(prd == y_ens_te)), "n_rules": n_r, "avg_rule_len": avg_l})

        # CICIoT2023 shortcut-dropped KR-Distill check!
        if ds == "ciciot2023":
            drop_cols = [f for f in fnames if any(k in f.lower() for k in ["number", "iat", "tot sum", "tot_sum", "time_to_live", "ttl"])]
            keep_i = [i for i, f in enumerate(fnames) if f not in drop_cols]
            m_ns = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="hist", random_state=seed, n_jobs=4, verbosity=0)
            m_ns.fit(Xtr[:, keep_i], ytr)
            p_ns_v = m_ns.predict_proba(Xva_r[:, keep_i]); p_ns_t = m_ns.predict_proba(Xte[:, keep_i])
            pva_ns = np.zeros((len(Xva_r), N_CLASSES)); pte_ns = np.zeros((len(Xte), N_CLASSES))
            for ii, uu in enumerate(m_ns.classes_): pva_ns[:, int(uu)] = p_ns_v[:, ii]; pte_ns[:, int(uu)] = p_ns_t[:, ii]
            fn_ns = [fnames[i] for i in keep_i]
            rk_ns, st_ns, _ = extract_cost_sensitive_rules(Xva_r[:, keep_i], pva_ns, fn_ns, max_depth=5, max_rules=25, false_alarm_weight=2.0, seed=seed)
            m_kns = eval_both(yte, st_ns.predict(Xte[:, keep_i]), N_CLASSES)
            append_jsonl(OUT_KB12, {"exp": "ciciot_noshortcut_rules", "ds": ds, "seed": seed, "dropped": drop_cols, **m_kns, "teacher_f1_present": eval_both(yte, pte_ns, N_CLASSES)["macro_f1_present"], "fidelity_to_ens": float(np.mean(st_ns.predict(Xte[:, keep_i]) == np.argmax(pte_ns, axis=1)))})

        # KB12-3: Fixed Theorem 4 (Dirichlet cal shards on DISJOINT idx_c!) + 3 Sketch Guards + Tail-Refined FedCP-QQ!
        edges = make_tail_refined_edges(256, 128, 0.90)
        yva_c = yva[idx_c]; pva_c = p_va_ens[idx_c]
        ben_c_idx = np.where(yva_c == 0)[0]
        ben_shards = dirichlet_partition(np.zeros(len(ben_c_idx), dtype=np.int64), K, 0.5, seed * 313)
        # Note: Dirichlet over a single class yields unequal honest counts (stressing Theorem 4!)
        p_ben_parts = [1.0 - pva_c[ben_c_idx[bs], 0] for bs in ben_shards]
        sk_ben = np.vstack([encode_score_sketch(arr, edges) for arr in p_ben_parts])
        cnt_ben = np.array([len(arr) for arr in p_ben_parts], dtype=np.float64)
        s_ben_te = 1.0 - p_te_ens[yte == 0, 0]
        s_att_te = 1.0 - p_te_ens[yte > 0, 0]

        # 6-DS tail-refined FedCP-QQ (apples-to-apples!)
        for alpha_soc in [0.001, 0.005, 0.01, 0.05]:
            q_qq = fedcp_qq_threshold(p_ben_parts, alpha_soc, edges)
            agg_cl, _ = robust_aggregate_conformal_sketches(sk_ben, cnt_ben, edges=edges, mode="count_cap_only")
            q_crc = sketch_conformal_quantile(agg_cl, alpha_soc, edges)
            for mn, qv in [("fedcp_qq_v2", q_qq), ("crc_tail_clean_cap", q_crc)]:
                append_jsonl(OUT_KB12, {
                    "exp": "fedcp_qq_tail_v2", "ds": ds, "seed": seed, "alpha_soc": alpha_soc, "method": mn,
                    "benign_fpr": float(np.mean(s_ben_te > qv)) if len(s_ben_te) else 0.0,
                    "ab_tpr": float(np.mean(s_att_te > qv)) if len(s_att_te) else 0.0,
                    "q_val": float(qv),
                })

        # Sketch Poisoning Suite: 4 attacks x 3 defenses x {0.001, 0.01}
        for atk_dir, b_pos in [("clean", None), ("blunt_1.0", 255), ("true_high_blind", 254), ("low_fpr_flood", 0)]:
            sk_atk = sk_ben.copy(); cnt_atk = cnt_ben.copy()
            f_s = 0 if atk_dir == "clean" else 2
            for j in range(f_s):
                sk_atk[j] = 0; sk_atk[j, b_pos] = 10_000; cnt_atk[j] = 10_000.0
            for mode in ["count_cap_only", "mad_and_cap", "rob_fcp_l1"]:
                agg_h, kept = robust_aggregate_conformal_sketches(sk_atk, cnt_atk, edges=edges, mode=mode)
                n_slip = int(kept[:f_s].sum()) if f_s > 0 else 0
                n_hon_kept = max(1.0, float(sk_ben[kept & (np.arange(K) >= f_s)].sum()))
                tots_kept = sk_atk.sum(axis=1)[kept]
                med_k = float(np.median(tots_kept[tots_kept > 0])) if np.any(tots_kept > 0) else 1.0
                m_cap = float(n_slip) * 3.0 * med_k
                m_cap_worst = float(f_s) * 3.0 * med_k
                for alpha_soc in [0.001, 0.01]:
                    qt = sketch_conformal_quantile(agg_h, alpha_soc, edges)
                    ef = float(np.mean(s_ben_te > qt)) if len(s_ben_te) else 0.0
                    ab = float(np.mean(s_att_te > qt)) if len(s_att_te) else 0.0
                    ub = alpha_soc * (1.0 + m_cap_worst / (n_hon_kept + 1.0))
                    append_jsonl(OUT_KB12, {
                        "exp": "sketch_defense_v2", "ds": ds, "seed": seed, "attack": atk_dir, "mode": mode,
                        "alpha_soc": alpha_soc, "emp_fpr": ef, "ab_tpr": ab, "thm4_ub": ub,
                        "bound_ok": bool(ef <= ub + 1e-12), "kept": int(kept.sum()), "n_slip": n_slip,
                        "n_hon_kept": int(n_hon_kept), "q_val": float(qt),
                    })

        # KB12-4: Online ACI on a REAL drifting stream (top-variance feature ordering + +0.25 abrupt midpoint shift!)
        if len(s_ben_te) >= 200:
            ben_te_idx = np.where(yte == 0)[0]
            top_feat = int(np.argmax(np.var(Xte[ben_te_idx], axis=0)))
            order_b = np.argsort(Xte[ben_te_idx, top_feat])
            s_drift = s_ben_te[order_b].copy()
            half = len(s_drift) // 2
            s_drift[half:] = np.clip(s_drift[half:] + 0.25, 0.0, 1.0)
            init_h = encode_score_sketch(np.concatenate(p_ben_parts), edges).astype(np.int64)
            q_stat = sketch_conformal_quantile(init_h, 0.01, edges)
            stat_err = (s_drift > q_stat).astype(np.float64)
            # Run ACI manually to capture pre/post FPR & final attack AB TPR!
            hist = init_h.copy(); a_t = 0.01; errs = np.zeros(len(s_drift))
            for ti, sv in enumerate(s_drift):
                qt = sketch_conformal_quantile(hist, float(np.clip(a_t, 1e-5, 0.5)), edges)
                et = 1.0 if sv > qt else 0.0; errs[ti] = et
                a_t += 0.005 * (0.01 - et)
                b = int(np.searchsorted(edges[1:], min(1.0, max(0.0, float(sv))), side="left"))
                hist[min(b, len(hist) - 1)] += 1
            q_aci_end = sketch_conformal_quantile(hist, float(np.clip(a_t, 1e-5, 0.5)), edges)
            append_jsonl(OUT_KB12, {
                "exp": "online_aci_real_drift", "ds": ds, "seed": seed,
                "static_overall_fpr": float(stat_err.mean()), "static_pre_fpr": float(stat_err[:half].mean()), "static_post_fpr": float(stat_err[half:].mean()),
                "aci_overall_fpr": float(errs.mean()), "aci_pre_fpr": float(errs[:half].mean()), "aci_post_fpr": float(errs[half:].mean()),
                "static_ab_tpr": float(np.mean(s_att_te > q_stat)) if len(s_att_te) else 0.0,
                "aci_end_ab_tpr": float(np.mean(s_att_te > q_aci_end)) if len(s_att_te) else 0.0,
                "n_stream": int(len(s_drift)),
            })

        # KB12-5b: Non-replacement 95%-benign prior shift (honest 5 DS excl. BoT-IoT and zero 7.6x Edge-IIoTset replacement!)
        idx_att = np.where(yte > 0)[0]; idx_ben = np.where(yte == 0)[0]
        if len(idx_ben) >= 380 and len(idx_att) >= 20:
            nb = min(len(idx_ben), 4000); na = min(len(idx_att), max(20, int(nb * 0.05 / 0.95)))
            si = np.concatenate([rng.choice(idx_ben, size=nb, replace=False), rng.choice(idx_att, size=na, replace=False)])
            rng.shuffle(si); m_s = len(si) // 2; u0, ut = si[:m_s], si[m_s:]
            pg_u0 = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_glob)[u0]
            pi_em = estimate_target_prior_mlls_em(pg_u0, pi_glob)
            for mn, ptgt in [("bal", pi_bal), ("glob", pi_glob), ("da_em_u0", pi_em)]:
                append_jsonl(OUT_KB12, {"exp": "prior_shift_95ben_norep", "ds": ds, "seed": seed, "method": mn, "n_u0": int(len(u0)), "n_ut": int(len(ut)), **eval_both(yte[ut], pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, ptgt)[ut], N_CLASSES)})

        print(f"Finished KB12 for {ds} seed {seed} in {time.time()-t0:.1f}s")

OUT_AUDITS.write_text(json.dumps(audits, indent=2))
OUT_RULES.write_text(json.dumps(rules_all6, indent=2))
print("=== ALL KB12 SURGICAL FIXES COMPLETE ===")
'''

nb = {
    "cells": [
        md_cell("# KB12 (Final Surgical Fixes, CPU)\n\nCloses every verified experimental/verification item from the Round 2 10-agent review:\n- Exact v3 split audit JSONs (`6 DS × 3 seeds`)\n- Unified `RobustLogScaler` `TrueDP-RF` (`rng.integers` add/remove adjacency, `B∈{1,2,5}`, full FPR)\n- Fair `KR-Distill` vs. Benign-covered cost-weighted & unweighted `RIPPER`-style rules on disjoint `Xva_half1` + exact `kept_rules<=25` eval + `CICIoT2023` shortcut-dropped rules + all-6-DS simplified rules\n- Fixed Theorem 4 (`count_cap_only`, `mad_and_cap`, `rob_fcp_l1`, Dirichlet cal shards, true `high_blind` `s=0.9999`) + 6-DS tail-refined `FedCP-QQ`\n- `online_aci` on a **real drifting stream** (feature shift + `+0.25` midpoint jump)\n- `FedTree-Hist` seeds `43, 44` (dual all-`d` & sampled-16 comm!), non-replacement `prior_shift_95ben`, and scaled `LightGBM`!"),
        code_cell(CORE_SRC),
        code_cell(cell_kb12),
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
