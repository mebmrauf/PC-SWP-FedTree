"""Builds KB08b_fast_neural_and_part3.ipynb: VRAM-resident dual-GPU resume of remaining fair_mlp + all Part 3."""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text()
EXISTING_NN = (REPO / "results" / "metrics_v2" / "kb08_fair_neural.jsonl").read_text()
DONE_KEYS = sorted({json.loads(l)["run_key"] for l in EXISTING_NN.splitlines() if l.strip()})
OUT_NB = REPO / "notebooks" / "KB08b_fast_neural_and_part3.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.rstrip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.rstrip("\n").splitlines()]}


cell_setup = r'''
import gc, json, math, os, tempfile, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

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
            SPLIT_LOCATIONS[ds] = ("parquet", pq[0].parents[1])
            break
AVAILABLE_DS = list(SPLIT_LOCATIONS.keys())
print(f"KB08b discovered {len(AVAILABLE_DS)} dataset(s):", AVAILABLE_DS)

def append_jsonl(path: Path, rec: dict):
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")

def _sanitize_X(X: np.ndarray) -> np.ndarray:
    return np.clip(np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6).astype(np.float32)

def load_split_seed(ds: str, seed: int = 42):
    _, base = SPLIT_LOCATIONS[ds]
    sp = base / f"seed{seed}"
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

def dirichlet_partition(y: np.ndarray, K: int, alpha, seed: int):
    rng = np.random.default_rng(seed)
    if str(alpha).lower() == "iid":
        return [idx for idx in np.array_split(rng.permutation(len(y)), K)]
    a = float(alpha)
    buckets = [[] for _ in range(K)]
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]; rng.shuffle(idx_c)
        cuts = (np.cumsum(rng.dirichlet(np.full(K, a)))[:-1] * len(idx_c)).astype(int)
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
        "acc": float(np.mean(pred == y_true)),
    }

K = 15
N_CLASSES = 8
'''

cell_fast_nn = f"DONE_NN_KEYS = set({DONE_KEYS!r})\n" + r'''
import threading, torch
import torch.nn as nn
import torch.nn.functional as F

OUT_NN = OUT_DIR / "kb08b_fair_neural_remaining.jsonl"
if OUT_NN.exists():
    OUT_NN.unlink()
_NN_LOCK = threading.Lock()
N_GPUS = torch.cuda.device_count()
print(f"=== KB08b FAST VRAM-RESIDENT NEURAL FL (GPUs={N_GPUS}, skipping {len(DONE_NN_KEYS)} done keys) ===")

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

def run_fast_fl_mlp(method: str, shards_gpu, Xte_t, yte, pi_glob, d_in: int, device, seed=42, rounds=50, local_ep=2, lr=1e-3):
    """Zero-DataLoader VRAM-resident training (~10-20x faster than CPU DataLoader!)."""
    torch.manual_seed(seed)
    glob = CanonicalMLP(d_in, N_CLASSES).to(device)
    log_pi = torch.tensor(np.log(np.clip(pi_glob, 1e-6, 1.0)), dtype=torch.float32, device=device)
    prev_locals = [None] * len(shards_gpu)

    for r in range(rounds):
        sds, ws = [], []
        g_sd = {k: v.detach().clone() for k, v in glob.state_dict().items()}
        for k, (Xk_t, yk_t, log_pk_t, bs) in enumerate(shards_gpu):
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
                    if method == "fedlc":
                        loss = F.cross_entropy(logits + 0.5 * log_pk_t[None, :], yb)
                    elif method == "fedprox":
                        loss = F.cross_entropy(logits, yb)
                        prox = sum(((p - gp) ** 2).sum() for p, gp in zip(loc.parameters(), g_params))
                        loss = loss + 0.0005 * prox
                    elif method == "moon" and prev_locals[k] is not None:
                        loss = F.cross_entropy(logits, yb)
                        with torch.no_grad():
                            _, zg = glob(xb)
                            _, zp = prev_locals[k](xb)
                        sp = F.cosine_similarity(z, zg, dim=1) / 0.5
                        sn = F.cosine_similarity(z, zp, dim=1) / 0.5
                        loss = loss + F.cross_entropy(torch.stack([sp, sn], dim=1), torch.zeros(xb.shape[0], dtype=torch.long, device=device))
                    else:
                        loss = F.cross_entropy(logits, yb)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            sds.append({n: v.detach().clone() for n, v in loc.state_dict().items()})
            ws.append(float(n_k))
            if method == "moon":
                prev_locals[k] = loc.eval()
        ws = np.array(ws, dtype=np.float32); ws /= ws.sum()
        agg = {}
        for n in g_sd.keys():
            if "num_batches_tracked" in n:
                agg[n] = sds[0][n].clone()
            else:
                agg[n] = sum(float(ws[i]) * sds[i][n].float() for i in range(len(sds))).to(g_sd[n].dtype)
        glob.load_state_dict(agg)

    glob.eval()
    with torch.no_grad():
        logits, _ = glob(Xte_t)
        p_raw = F.softmax(logits, dim=1).cpu().numpy()
        p_adj05 = F.softmax(logits - 0.5 * log_pi[None, :], dim=1).cpu().numpy()
        p_adj10 = F.softmax(logits - 1.0 * log_pi[None, :], dim=1).cpu().numpy()
    return {
        "raw": eval_metrics(yte, p_raw, N_CLASSES),
        "posthoc_menon_tau05": eval_metrics(yte, p_adj05, N_CLASSES),
        "posthoc_menon_tau10": eval_metrics(yte, p_adj10, N_CLASSES),
    }

def run_ds_group(ds_list, gpu_id: int):
    dev = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    for ds in ds_list:
        if ds not in SPLIT_LOCATIONS:
            continue
        Xtr, ytr, Xva, yva, Xte, yte, _ = load_split_seed(ds, 42)
        d_in = Xtr.shape[1]
        global_counts = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob = global_counts / max(global_counts.sum(), 1.0)
        Xte_t = torch.tensor(Xte, dtype=torch.float32, device=dev)
        for alpha in ["iid", 0.5, 0.1]:
            todo = [m for m in ["fedavg", "fedprox", "fedlc", "moon"] if f"fair_mlp_{m}|{ds}|seed42|a{alpha}" not in DONE_NN_KEYS]
            if not todo:
                continue
            shards = dirichlet_partition(ytr, K, alpha, 4200 + hash(str(alpha)) % 97)
            shards_gpu = []
            for idx in shards:
                ck = np.bincount(ytr[idx], minlength=N_CLASSES).astype(np.float64)
                log_pk_t = torch.tensor(np.log(np.clip(ck / max(ck.sum(), 1.0), 1e-6, 1.0)), dtype=torch.float32, device=dev)
                # Fast VRAM-resident batching: larger cap for big shards (>=1024) while keeping small shards fine-grained (32..256)!
                bs = int(min(1024, max(32, len(idx) // 8)))
                shards_gpu.append((
                    torch.tensor(Xtr[idx], dtype=torch.float32, device=dev),
                    torch.tensor(ytr[idx], dtype=torch.long, device=dev),
                    log_pk_t, bs,
                ))
            for mname in todo:
                t0 = time.time()
                rk = f"fair_mlp_{mname}|{ds}|seed42|a{alpha}"
                res = run_fast_fl_mlp(mname, shards_gpu, Xte_t, yte, pi_glob, d_in, dev, seed=42)
                with _NN_LOCK:
                    append_jsonl(OUT_NN, {"run_key": rk, "method": f"fair_mlp_{mname}", "ds": ds, "seed": 42, "alpha": str(alpha), **res})
                print(f"[GPU{gpu_id}] {rk} raw={res['raw']['macro_f1']:.4f} tau0.5={res['posthoc_menon_tau05']['macro_f1']:.4f} ({time.time()-t0:.1f}s)")
            del shards_gpu
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

rem_ds = ["toniot_network", "ciciot2023", "unswnb15", "botiot"]
if N_GPUS >= 2:
    with ThreadPoolExecutor(max_workers=2) as ex:
        f0 = ex.submit(run_ds_group, ["toniot_network", "ciciot2023"], 0)
        f1 = ex.submit(run_ds_group, ["unswnb15", "botiot"], 1)
        f0.result(); f1.result()
else:
    run_ds_group(rem_ds, 0)
print("=== FINISHED KB08b FAST NEURAL FL ===")
'''

cell_part3 = r'''
print("=== KB08b PART 3: UNIFIED BYZANTINE (BLUNT + ADAPTIVE) + DEDES VS C2-KNAPSACK + SEVERE PRIOR-SHIFT EM ===")
OUT_BYZ = OUT_DIR / "kb08_unified_byz_and_pruning.jsonl"
if OUT_BYZ.exists():
    OUT_BYZ.unlink()

def run_unified_byz_pruning_shift(ds: str, seed: int = 42, alpha: float = 0.5):
    Xtr, ytr, Xva, yva, Xte, yte, fnames = load_split_seed(ds, seed)
    shards = dirichlet_partition(ytr, K, alpha, seed * 100 + 13)
    d = Xtr.shape[1]
    global_counts = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
    pi_glob = global_counts / max(global_counts.sum(), 1.0)
    pi_bal = (global_counts > 0).astype(np.float64); pi_bal /= pi_bal.sum()

    probas_va, probas_te, counts_mat, rel_mat, cost_bytes, feat_gains = [], [], [], [], [], []
    for k, idx in enumerate(shards):
        Xk, yk = Xtr[idx], ytr[idx]
        ck = np.bincount(yk, minlength=N_CLASSES).astype(np.float64)
        present = np.where(ck > 0)[0]
        if len(present) == 1:
            g = SoleHolderGuard(present[0], N_CLASSES, seed=seed + k).fit(Xk)
            probas_va.append(g.predict_proba(Xva))
            probas_te.append(g.predict_proba(Xte))
            counts_mat.append(ck)
            rv = np.zeros(N_CLASSES); rv[present[0]] = 0.25
            rel_mat.append(rv); cost_bytes.append(64_000.0); feat_gains.append(np.full(d, 1.0 / d))
            continue

        def fit_pred(Xa, ya, Xb):
            u2 = np.unique(ya); rm2 = {int(u): i for i, u in enumerate(u2)}
            m2 = xgb.XGBClassifier(n_estimators=60, max_depth=6, learning_rate=0.2, tree_method="hist", random_state=seed + k, n_jobs=4, verbosity=0)
            m2.fit(Xa, np.array([rm2[int(v)] for v in ya]))
            pr = m2.predict_proba(Xb)
            o = np.zeros((len(Xb), N_CLASSES), dtype=np.float64)
            for ii, uu in enumerate(u2): o[:, int(uu)] = pr[:, ii]
            return o

        _, rv = compute_probe_reliability(yk, fit_pred, Xk, N_CLASSES, seed=seed + k)
        uniq = np.unique(yk); rm = {int(u): i for i, u in enumerate(uniq)}
        mdl = xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.3, tree_method="hist", random_state=seed + k, n_jobs=4, verbosity=0)
        mdl.fit(Xk, np.array([rm[int(v)] for v in yk]))
        with tempfile.NamedTemporaryFile(suffix=".ubj") as tf:
            mdl.get_booster().save_model(tf.name)
            cb = float(os.path.getsize(tf.name))
        pvr, ptr = mdl.predict_proba(Xva), mdl.predict_proba(Xte)
        pv = np.zeros((len(Xva), N_CLASSES)); pt = np.zeros((len(Xte), N_CLASSES))
        for ii, uu in enumerate(uniq):
            pv[:, int(uu)] = pvr[:, ii]; pt[:, int(uu)] = ptr[:, ii]
        probas_va.append(pv); probas_te.append(pt)
        counts_mat.append(ck); rel_mat.append(rv); cost_bytes.append(cb); feat_gains.append(mdl.feature_importances_)

    counts_mat = np.array(counts_mat); rel_mat = np.array(rel_mat)
    cost_bytes = np.array(cost_bytes); feat_gains = np.array(feat_gains)
    sim_mat = build_similarity_matrix(feat_gains, counts_mat)

    # A) Unified Pruning: C2-Knapsack vs C2-CovOnly vs DeDES vs Top-Rel vs Top-n_k vs Random
    rng = np.random.default_rng(seed)
    for b_mb in [0.5, 1.0, 2.0, 4.0]:
        budget = b_mb * 1024 * 1024
        s_c2, _ = select_c2_knapsack_incremental(counts_mat, rel_mat, cost_bytes, budget, sim_mat, beta_div=0.25)
        s_cov, _ = select_c2_knapsack_incremental(counts_mat, rel_mat, cost_bytes, budget, sim_mat, beta_div=0.0)
        s_ded = select_dedes_style(rel_mat, sim_mat, cost_bytes, budget)
        # Byte-matched Top-Rel and Top-n_k
        def greedy_rank(scores):
            sel, used = [], 0.0
            for k in np.argsort(-scores):
                if used + cost_bytes[k] <= budget:
                    sel.append(int(k)); used += float(cost_bytes[k])
            return sel
        s_rel = greedy_rank(rel_mat.mean(axis=1))
        s_nk = greedy_rank(counts_mat.sum(axis=1))
        s_rnd = greedy_rank(rng.random(K))
        for name, sel in [("c2_knapsack", s_c2), ("c2_cov_only", s_cov), ("dedes_style", s_ded),
                          ("byte_top_rel", s_rel), ("byte_top_nk", s_nk), ("byte_random", s_rnd)]:
            if not sel: continue
            p = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_bal, subset_idx=sel)
            m = eval_metrics(yte, p, N_CLASSES)
            append_jsonl(OUT_BYZ, {"run_key": f"prune|{name}|{ds}|seed{seed}|a{alpha}|b{b_mb}", "exp": "pruning", "method": name, "ds": ds, "seed": seed, "alpha": alpha, "budget_mb": b_mb, "n_sel": len(sel), "ubj_mb": float(cost_bytes[sel].sum() / (1024*1024)), **m})

    # B) Severe Target-Prior-Shift Test (95% Benign / 5% Attack, disjoint burn-in U_0!)
    idx_att = np.where(yte > 0)[0]; idx_ben = np.where(yte == 0)[0]
    if len(idx_att) > 100 and len(idx_ben) > 100:
        n_b = min(len(idx_ben), 3000); n_a = max(50, int(n_b * 0.05 / 0.95))
        draw_b = rng.choice(idx_ben, size=n_b, replace=(n_b > len(idx_ben)))
        draw_a = rng.choice(idx_att, size=n_a, replace=(n_a > len(idx_att)))
        shift_idx = np.concatenate([draw_b, draw_a]); rng.shuffle(shift_idx)
        mid = len(shift_idx) // 2
        u0_idx, ut_idx = shift_idx[:mid], shift_idx[mid:]
        p_glob_u0 = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, pi_glob)[u0_idx]
        pi_em_u0 = estimate_target_prior_mlls_em(p_glob_u0, pi_glob)
        for mname, ptgt in [("bal", pi_bal), ("glob", pi_glob), ("da_em_u0", pi_em_u0)]:
            p_ut = pool_calibrated_ensemble(probas_te, counts_mat, rel_mat, ptgt)[ut_idx]
            m = eval_metrics(yte[ut_idx], p_ut, N_CLASSES)
            append_jsonl(OUT_BYZ, {"run_key": f"priorshift95ben|{mname}|{ds}|seed{seed}|a{alpha}", "exp": "prior_shift_95ben", "method": mname, "ds": ds, "seed": seed, "alpha": alpha, **m})

    # C) Unified Byzantine (blunt 1e9 + adaptive 1.9x med stealth; SAME script & col-norm W!)
    for atk_type in ["blunt_1e9", "adaptive_1p9x_med"]:
        for f in [0, 1, 2, 3]:
            c_atk = counts_mat.copy(); r_atk = rel_mat.copy()
            p_atk_va = [p.copy() for p in probas_va]; p_atk_te = [p.copy() for p in probas_te]
            for j in range(f):
                if atk_type == "blunt_1e9":
                    c_atk[j] = np.where(c_atk[j] > 0, 1e9, 0.0)
                    r_atk[j] = np.where(c_atk[j] > 0, 1.0, 0.0)
                    p_atk_va[j] = np.roll(p_atk_va[j], 1, axis=1); p_atk_te[j] = np.roll(p_atk_te[j], 1, axis=1)
                else:
                    for c in range(N_CLASSES):
                        pos = counts_mat[:, c] > 0
                        if pos.any():
                            c_atk[j, c] = 1.9 * float(np.median(counts_mat[pos, c]))
                            rv = rel_mat[pos, c]; med_r = float(np.median(rv)); mad_r = float(np.median(np.abs(rv - med_r)))
                            r_atk[j, c] = min(1.0, med_r + 1.4 * max(mad_r, 0.05))
                    for tgt in [1, 6]:
                        p_atk_va[j][:, 0] += p_atk_va[j][:, tgt]; p_atk_va[j][:, tgt] = 0.0
                        p_atk_te[j][:, 0] += p_atk_te[j][:, tgt]; p_atk_te[j][:, tgt] = 0.0
            c_cln, r_cln = winsorize_and_mad_cap(c_atk, r_atk)
            trust = compute_supported_l1_trust(p_atk_va, c_cln)
            p_rob = pool_calibrated_ensemble(p_atk_te, c_cln, r_cln, pi_glob, trust=trust)
            p_eq = np.mean(p_atk_te, axis=0)
            p_med = np.median(np.stack(p_atk_te, axis=0), axis=0); p_med /= np.maximum(p_med.sum(axis=1, keepdims=True), 1e-12)
            # Trimmed mean (20%)
            stk = np.sort(np.stack(p_atk_te, axis=0), axis=0)
            p_tm = stk[3:-3].mean(axis=0); p_tm /= np.maximum(p_tm.sum(axis=1, keepdims=True), 1e-12)
            for name, pred_p in [("rc_robust_unified", p_rob), ("equal", p_eq), ("coord_median", p_med), ("trimmed_mean_20", p_tm)]:
                m = eval_metrics(yte, pred_p, N_CLASSES)
                append_jsonl(OUT_BYZ, {"run_key": f"byz|{atk_type}|f{f}|{name}|{ds}|seed{seed}|a{alpha}", "exp": "unified_byzantine", "attack": atk_type, "f": f, "method": name, "ds": ds, "seed": seed, "alpha": alpha, **m})

for ds in AVAILABLE_DS:
    t0 = time.time()
    run_unified_byz_pruning_shift(ds, seed=42, alpha=0.5)
    run_unified_byz_pruning_shift(ds, seed=42, alpha=0.1)
    print(f"Finished Part 3 for {ds} in {time.time()-t0:.1f}s")
print("=== ALL KB08b COMPLETE ===")
'''

nb = {
    "cells": [
        md_cell("# KB08b (Path A): Fast VRAM-Resident Dual-GPU Resume of `fair_mlp` (Remaining 45 Keys) + All Part 3 (`DeDES`, `C2-Knapsack`, Prior-Shift `U_0`, Unified Blunt & Adaptive Byzantine)"),
        code_cell(CORE_SRC),
        code_cell(cell_setup),
        code_cell(cell_fast_nn),
        code_cell(cell_part3),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2))
print(f"Saved valid notebook: {OUT_NB} ({len(nb['cells'])} cells, skipping {len(DONE_KEYS)} completed fair_mlp keys)")
