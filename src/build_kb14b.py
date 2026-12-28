"""
Builds KB14b_neural_4new.ipynb (Dual-T4 GPU ONLY, zero redundant tree re-runs!):
Runs the exact same 5 Neural FL MLPs (FedAvg, FedProx, Menon-LA, True-FedLC, MOON;
batch=1024, 50R x 2E, unified TrainOnlyRobustLogScaler, seeds 42/43/44, alpha in {0.5, 0.1})
on the EXACT same 4 cleaned datasets produced by KB14 Cell 2.
Fixes missing `with torch.no_grad():` in inference evaluation.
"""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
src_kb14 = (REPO / "src" / "build_kb14.py").read_text(encoding="utf-8")

# Reuse exact CORE_SRC + cell_audit_and_build + fixed cell_neural_4new!
ns = {}
exec(src_kb14.split("nb = {")[0], ns)  # safe: only loads strings & ast.parse helper

# Replace OUT_JSONL name inside cell_audit_and_build so it doesn't touch kb14_4new_datasets.jsonl
cell_audit = ns["cell_audit_and_build"].replace("kb14_4new_datasets.jsonl", "kb14b_neural_4new.jsonl").replace("kb14_split_audits.json", "kb14b_split_audits.json").replace("kb14_crc_rule_tables_4new.json", "kb14b_unused_rules.json")

cell_helpers = r'''
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score

class TrainOnlyRobustLogScaler:
    def fit(self, X: np.ndarray):
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.lo = np.percentile(X, 0.5, axis=0)
        self.hi = np.percentile(X, 99.5, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.heavy = (self.hi - self.lo) > 50.0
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

def split_60_20_20(y, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    itr, ivt = next(sss1.split(np.zeros(len(y)), y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 11)
    iva, ite = next(sss2.split(np.zeros(len(ivt)), y[ivt]))
    return itr, ivt[iva], ivt[ite]

def eval_macro(y_true, probas, present_only=False):
    pred = np.argmax(probas, axis=1)
    is_ben = y_true == 0
    labels = sorted(np.unique(y_true).tolist()) if present_only else list(range(N_CLASSES))
    return (
        float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        float(np.mean(pred[is_ben] != 0)) if np.any(is_ben) else 0.0,
    )
'''

cell_nn = ns["cell_neural_4new"]
assert "with torch.no_grad():" in cell_nn and "pr_np = pr.cpu().numpy()" in cell_nn, "no_grad fix missing!"

OUT_NB = REPO / "notebooks" / "KB14b_neural_4new.ipynb"
nb = {
    "cells": [
        ns["md_cell"]("# KB14b: 3-Seed Fairly-Scaled Neural FL on 4 New Datasets (`X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, `CSE-CIC-IDS2018`)\n\n"
                      "Completes the `10`-dataset neural comparison (`batch=1024`, `50R x 2E`, 5 methods, 3 seeds, `with torch.no_grad():` fixed) using the exact same cleaned splits as `KB14`."),
        ns["code_cell"](ns["CORE_SRC"]),
        ns["code_cell"](cell_audit),
        ns["code_cell"](cell_helpers),
        ns["code_cell"](cell_nn),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes) — all cells passed ast.parse() & no_grad assertion!")
