"""
Evaluation of the liar-tolerant threshold on the KB23 score files.

Systems: the ensemble, CRC-RuleList and ICDTA (all block a flow when its score is above one threshold).
Thresholds at a 1% false-block target: pooled sketch without a guard, count cap, L1 screen, Rob-FCP, FedCP-QQ as
published, the partial-conjunction merger of Dubey et al. (Proposition G.2), and ours, the last three for f = 1 and 2.
Attacks, never mixed in one comparison:
  "sketch"  the paper's attack by gateways 1 and 2 on the sketch guards, worst of five strengths per run
  "any"     every set of f gateways, each reporting the largest or smallest value, worst set per run. Applied to the
            rules that send one number per gateway. For true sizes this is their exact worst case.
  "sizes"   the same sets also state false sizes before the ranks are chosen: all liars claim 1, 100, 1000 or 10^6
            flows, or one claims 1 and the other keeps its true size. Worst case found, not a proven worst case.
"bound" and "floor" are the largest and smallest expected false-block rates under any f liars, also when they are
picked after the scores are seen. A threshold that blocks nothing counts with its real values (0 and 0).
Gateways are Dirichlet shards (0.5, 0.1) or, for CSE-CIC-IDS2018, its ten capture days (natural_day).

  python src/liar_threshold_comparison.py --scores [STEM ...]   # score archives in results/metrics_v2 -> <stem>_thresholds.csv
  python src/liar_threshold_comparison.py                       # from those files: the tables

Writes results/paper_tables_v5/table_liar_threshold_{cells,mean,benchmark}.csv and table_icdta.csv.
"""
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import liar_tolerant_threshold as lt
import rc_fedtree_core as C

ROOT = Path(__file__).resolve().parents[1]
LOGS, OUT = ROOT / "results" / "metrics_v2", ROOT / "results" / "paper_tables_v5"
STEMS = ("kb23a_liar_threshold_icdta_6_original_datasets", "kb23b_liar_threshold_icdta_4_added_datasets")
WORKERS = 4
A, L1 = 0.01, (0.04, 0.08, 0.16, 0.32, 0.64)


def fedcp_qq_plan(sizes, alpha, f):
    """FedCP-QQ for unequal sizes as published. Its ranks do not depend on f; the bounds do."""
    n = np.asarray(sizes, dtype=int); use = n > 0
    l = np.ceil((1 - alpha) * (n + 1) - 1e-9).astype(int)
    ok = np.flatnonzero(C.fedcp_qq_coverage(n[use], l[use]) >= 1 - alpha - 1e-9)
    if not len(ok):
        return None
    k = int(ok[0]) + 1
    return lt.Plan(use, l, k, *lt.bounds(l[use], n[use], k, f))


RULES = {"fedcp_qq": fedcp_qq_plan, "partial_conjunction": lt.partial_conjunction_plan, "ours": lt.make_plan}


def size_lies(sizes, f):
    """(liars, stated sizes)"""
    for liars in combinations(range(len(sizes)), f):
        claims = [[c] * f for c in (1, 100, 1000, 10 ** 6)]
        if f == 2:
            claims += [[1, sizes[liars[1]]], [sizes[liars[0]], 1]]
        for c in claims:
            z = np.array(sizes); z[list(liars)] = c
            yield list(liars), z


def cell(task):
    path, name = task
    ds, alpha, seed = re.match(r"(.+)_a([\d.]+|natural_day)_s(\d+)\.npz", name.split("/")[-1]).groups()
    d = np.load(io.BytesIO(zipfile.ZipFile(path).read(name)))
    edges = C.make_tail_refined_edges(256, 128, 0.90)
    y, own, rows = d["y_test"], d["cal_client"], []
    K = 10 if alpha == "natural_day" else 15
    sizes = np.bincount(own, minlength=K)
    plans = {(m, f): make(sizes, A, f) for m, make in RULES.items() for f in (1, 2)}
    lies = {(m, f): [(liars, make(z, A, f)) for liars, z in size_lies(sizes, f)] for m, make in RULES.items() for f in (1, 2)}
    for system in ("ensemble", "rules", "icdta"):
        s, cal = d[f"{system}_test"], d[f"{system}_cal"]
        shards = [cal[own == k] for k in range(K)]

        shards = [np.sort(x) for x in shards]

        def rate(q):
            return float(np.mean(s[y == 0] > q)), float(np.mean(s[y > 0] > q))

        def log(method, f, clean, flood, blind, attack="any", **kw):
            (cf, ct), (ff, _), (_, bt) = rate(clean), rate(flood), rate(blind)
            if "day_test" in d:
                kw["fpr_clean_worst_day"] = max(float(np.mean(s[(y == 0) & (d["day_test"] == g)] > clean)) for g in np.unique(d["day_test"][y == 0]))
            rows.append(dict(ds=ds, alpha=alpha, seed=int(seed), system=system, method=method, f=f, attack=attack, fpr_clean=cf, tpr_clean=ct,
                             fpr_flood=ff, tpr_blind=bt, **kw))

        def threshold(p, liars=(), value=0.0):
            if p is None:
                return 1.0
            q = np.array([x[r - 1] if 0 < r <= len(x) else 1.0 for x, r in zip(shards, p.local_rank)]); q[list(liars)] = value
            return lt.server_threshold(p, q)

        for (method, f), p in plans.items():
            sets, fake = list(combinations(range(K), f)), lies[method, f]
            log(method, f, threshold(p), min(threshold(p, g, 0.0) for g in sets), max(threshold(p, g, 1.0) for g in sets),
                bound=p.fpr_bound if p else 0.0, floor=p.fpr_floor if p else 0.0,
                fpr_flood_sizes=rate(min(threshold(q, g, 0.0) for g, q in fake))[0], tpr_blind_sizes=rate(max(threshold(q, g, 1.0) for g, q in fake))[1],
                floor_sizes=min(q.fpr_floor if q else 0.0 for _, q in fake))
        if system != "ensemble" or alpha == "natural_day":
            continue        # the sketch guards are evaluated where the paper uses them
        sk = np.array([C.encode_score_sketch(x, edges) if len(x) else np.zeros(256, dtype=np.int64) for x in shards])
        pos = sk.sum(axis=1) > 0
        med = np.median(sk[pos] / sk[pos].sum(axis=1, keepdims=True), axis=0); cap = int(3 * np.median(sk[pos].sum(axis=1)))

        def guarded(direction, l1, guard):
            x = sk.copy()
            if direction:
                for g in (0, 1):
                    x[g] = C.craft_tail_surgery_sketch(med, cap, A, l1_budget=l1, direction=direction)
            kb = max(1, int((x.sum(axis=1) > 0).sum()) - (2 if direction else 0))
            agg = x.sum(axis=0) if guard == "none" else C.robust_aggregate_conformal_sketches(x, x.sum(axis=1), mode=guard, edges=edges, n_benign=kb)[0]
            return C.sketch_conformal_quantile(agg, A, edges, n_extra=kb if guard == "rob_fcp" else 1.0)

        for guard in ("none", "count_cap_only", "l1_median", "rob_fcp"):
            log(guard, 2, guarded(None, None, guard), min(guarded("low_fpr_flood", b, guard) for b in L1),
                max(guarded("high_blind", b, guard) for b in L1), attack="sketch")
    return rows


def main():
    if "--scores" in sys.argv:
        for stem in sys.argv[sys.argv.index("--scores") + 1:] or STEMS:
            z = LOGS / f"{stem}_scores.zip"
            tasks = [(str(z), n) for n in sorted(zipfile.ZipFile(z).namelist()) if n.endswith(".npz")]
            with ProcessPoolExecutor(WORKERS) as ex:
                rows = [r for rows in ex.map(cell, tasks) for r in rows]
            pd.DataFrame(rows).to_csv(LOGS / f"{stem}_thresholds.csv", index=False)
            print(f"=== THRESHOLDS COMPLETE: {len(tasks)} cells, {len(rows)} rows -> {stem}_thresholds.csv ===")
        return
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.concat([pd.read_csv(LOGS / f"{s}_thresholds.csv") for s in STEMS], ignore_index=True)
    R["alpha"] = R.alpha.astype(str)
    assert len(R[["ds", "alpha", "seed"]].drop_duplicates()) == 63 and not R.duplicated(["ds", "alpha", "seed", "system", "method", "f"]).any()
    ours = R[R.method == "ours"]
    assert (ours.bound <= A + 1e-12).all()
    R.to_csv(OUT / "table_liar_threshold_cells.csv", index=False)
    vals = ["fpr_clean", "tpr_clean", "fpr_flood", "tpr_blind", "bound", "floor", "fpr_flood_sizes", "tpr_blind_sizes", "floor_sizes", "fpr_clean_worst_day"]
    keys = ["alpha", "system", "attack", "f", "method"]
    per_ds = R.groupby(keys + ["ds"])[vals].mean()
    mean = per_ds.groupby(keys).mean()
    g = R.groupby(keys)
    mean["runs_bound_over_target"] = g.bound.apply(lambda v: int((v > A + 1e-9).sum()))
    mean["runs_flood_over_target"] = g.fpr_flood.apply(lambda v: int((v > A).sum()))
    for c in ("tpr_clean", "tpr_blind", "tpr_blind_sizes"):
        mean[f"runs_zero_{c}"] = g[c].apply(lambda v: int((v < 1e-9).sum()))
    mean["runs"] = g.size()
    mean.to_csv(OUT / "table_liar_threshold_mean.csv"); per_ds.to_csv(OUT / "table_liar_threshold_benchmark.csv")
    print(mean.round(4).to_string())

    L = pd.concat([pd.read_json(LOGS / f"{s}.jsonl", lines=True) for s in STEMS])
    ic = L[L.part == "icdta"].assign(method=lambda d: "icdta_" + d.max_rules.astype(int).astype(str) + np.where(d.literal.astype(bool), "_literal", ""))
    ic = pd.concat([ic, L[L.part == "local_cart"].assign(method="local_cart_mean"), L[L.part == "repeat"].assign(method="rc_fedtree"), L[L.part == "rule_list"].assign(method="rule_list")])
    m = ["macro_f1_present", "macro_f1_8cls", "benign_fpr"]
    t = ic.groupby(["alpha", "method", "ds"])[m].mean()
    t.to_csv(OUT / "table_icdta.csv")
    print(t.groupby(["alpha", "method"]).mean().round(4).to_string())
    for al, d in t.macro_f1_present.groupby("alpha"):
        if al == "natural_day":
            continue
        w = d.droplevel("alpha").unstack("method")
        for a in ("rule_list", "rc_fedtree"):
            x = (w[a] - w.icdta_5000)
            print(f"alpha {al}: {a} minus ICDTA, present-class F1 {x.mean():+.4f}, better on {(x > 0).sum()} of {len(x)}, exact Wilcoxon p = {wilcoxon(x, method='exact').pvalue:.4f}")


if __name__ == "__main__":
    main()
