"""
Per-skew significance tables for RC-FedTree (issue A-3): one table per Dirichlet alpha,
with Hodges-Lehmann shifts and exact Wilcoxon confidence intervals. numpy only.

  python src/per_alpha_significance.py                 # published logs (KB08/12/13/14/14b)
  python src/per_alpha_significance.py --source kb15   # corrected rerun

IID rows are excluded. Datasets, not cells, are the unit (three seeds averaged first).
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "results" / "metrics_v2"
LABELS = {
    "equal": "Equal Avg", "coord_median": "Coord. Median", "trimmed_mean": "Trimmed-Mean 20%",
    "true_cyclic_xgb": "Cyclic XGB", "mlp_fedavg": "MLP FedAvg", "mlp_fedprox": "MLP FedProx",
    "mlp_menon_la": "MLP Menon-LA", "mlp_true_fedlc": "MLP True-FedLC", "mlp_moon": "MLP MOON",
    "fedtree_hist_50r": "FedTree-Hist (50R)",
}


def read(name):
    return [json.loads(l) for l in (LOGS / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def load(source, defended=False):
    rec = defaultdict(dict)

    def put(method, r, col):
        if str(r["alpha"]) in ("0.5", "0.1"):
            key = (r["ds"], float(r["alpha"]), int(r["seed"]))
            assert key not in rec[method], f"duplicate {method} {key}"
            rec[method][key] = r[col]

    for r in read("kb13_novelty_6ds.jsonl"):
        if r["part"] == "E_neural_3seed":
            put("mlp_" + r["method"], r, "f1_8cls_raw")
        elif source == "legacy" and r["part"] == "D_byz_3seed" and r["attack"] == "clean":
            put(r["agg"], r, "macro_f1_8cls")
    for r in read("kb14b_neural_4new.jsonl"):
        if source == "legacy" or r["ds"] != "iotid20":
            put("mlp_" + r["method"], r, "f1_8cls_raw")
    if source == "legacy":
        for r in read("kb14_4new_datasets.jsonl"):
            if r["part"] == "main_tree":
                put(r["method"], r, "macro_f1_8cls")
        for r in read("kb08_fair_trees.jsonl"):
            if r["method"] in ("true_cyclic_xgb_all15", "fedtree_hist_r50_d6"):
                put({"t": "true_cyclic_xgb", "f": "fedtree_hist_50r"}[r["method"][0]], r, "macro_f1")
        for r in read("kb12_surgical_fixes.jsonl"):
            if r["exp"] == "fedtree_hist_s43_44":
                put("fedtree_hist_50r", r, "macro_f1_8cls")
    else:
        for name in ("kb15a_unified_6legacy.jsonl", "kb15b_unified_4new.jsonl", "kb15c_neural_iotid20.jsonl"):
            for r in read(name):
                if r["part"] == "main_tree" and not (defended and r["method"] == "rc_fedtree"):
                    put(r["method"], r, "macro_f1_8cls")
                elif defended and r["part"] == "byzantine" and r["attack"] == "clean" and r["agg"] == "rc_fedtree_robust":
                    put("rc_fedtree", r, "macro_f1_8cls")
                elif r["part"] == "neural_4new":
                    put("mlp_" + r["method"], r, "f1_8cls_raw")
    return rec


def signed_rank_null(n):
    """Exact null counts of W+ (no ties)."""
    c = np.zeros(n * (n + 1) // 2 + 1)
    c[0] = 1
    for i in range(1, n + 1):
        c[i:] = c[i:] + c[:-i].copy()
    return c / 2.0 ** n


def wilcoxon_hl(d, level=0.95):
    d = np.asarray(d, dtype=float)
    n = len(d)
    assert np.all(d != 0) and len(np.unique(np.abs(d))) == n, "ties or zeros: exact test not valid"
    rank = np.argsort(np.argsort(np.abs(d))) + 1
    w = rank[d > 0].sum()
    cdf = np.cumsum(signed_rank_null(n))
    p = min(1.0, 2 * cdf[min(w, n * (n + 1) // 2 - w)])
    walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
    k = int(np.searchsorted(cdf, (1 - level) / 2, side="right"))  # largest k with P(W <= k-1) <= a/2
    lo, hi = (walsh[k - 1], walsh[len(walsh) - k]) if k else (-np.inf, np.inf)
    return p, float(np.median(walsh)), float(lo), float(hi)


def holm(p):
    p = np.asarray(p)
    out, run = np.empty(len(p)), 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        out[i] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=("legacy", "kb15"), default="legacy")
    ap.add_argument("--defended", action="store_true", help="kb15 only: RC-FedTree with metadata capping and L1 trust switched on")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v4")
    args = ap.parse_args()
    assert not (args.defended and args.source == "legacy"), "--defended needs --source kb15"
    rec = load(args.source, args.defended)
    dss = sorted({k[0] for k in rec["rc_fedtree"]})
    assert len(dss) == 10, f"expected 10 datasets, found {dss}"

    rows = []
    for alpha in (0.5, 0.1):
        def mean(m):
            for d in dss:
                missing = [s for s in (42, 43, 44) if (d, alpha, s) not in rec[m]]
                assert not missing, f"{m} {d} alpha={alpha} lacks seeds {missing}"
            return np.array([np.mean([rec[m][(d, alpha, s)] for s in (42, 43, 44)]) for d in dss])

        rc = mean("rc_fedtree")
        block = []
        for m, label in LABELS.items():
            b = mean(m)
            p, hl, lo, hi = wilcoxon_hl(rc - b)
            block.append({"alpha": alpha, "comparator": label, "rc_mean": rc.mean(), "base_mean": b.mean(), "mean_delta": (rc - b).mean(),
                          "hodges_lehmann": hl, "ci95_low": lo, "ci95_high": hi, "wins": int((rc > b).sum()), "n_ds": len(dss), "wilcoxon_p": p})
        for r, h in zip(block, holm([r["wilcoxon_p"] for r in block])):
            r["holm_p_within_alpha"] = h
        rows += block
    for r, h in zip(rows, holm([r["wilcoxon_p"] for r in rows])):
        r["holm_p_all_20"] = h

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"table_significance_per_alpha_{args.source}{'_defended' if args.defended else ''}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for r in rows:
        print(f"a={r['alpha']} {r['comparator']:20s} {r['base_mean']:.4f} HL {r['hodges_lehmann']:+.4f} [{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] "
              f"{r['wins']}/10 p={r['wilcoxon_p']:.4f} Holm={r['holm_p_within_alpha']:.4f} Holm20={r['holm_p_all_20']:.4f}")


if __name__ == "__main__":
    main()
