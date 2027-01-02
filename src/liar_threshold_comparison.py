"""
Evaluation of the liar-tolerant threshold on the KB23 score files. Written before those results were seen.

Systems: the ensemble, CRC-RuleList and ICDTA (all block a flow when its score is above one threshold).
Thresholds at a 1% false-block target: pooled sketch without a guard, count cap, L1 screen, Rob-FCP, FedCP-QQ as
published, and ours with f = 1 and f = 2.
Two attack sets, never mixed in one comparison:
  "sketch"  the paper's attack by gateways 1 and 2 on the sketch guards, worst of five strengths per run
  "any"     every set of f gateways, each reporting the largest or smallest value, worst set per run. Applied to the
            two rules that send one number per gateway. This is the exact worst case for them.
For those two rules the exact worst expected false-block rate over all liars is computed as well. A threshold that
blocks nothing counts with its real values (0 detection, 0 false blocks) and is counted separately.

  python src/liar_threshold_comparison.py --scores DIR   # where the score archives are (Kaggle): <stem>_thresholds.csv
  python src/liar_threshold_comparison.py                # from those files in results/metrics_v2: the tables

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
from scipy.stats import beta

import liar_tolerant_threshold as lt
import rc_fedtree_core as C

ROOT = Path(__file__).resolve().parents[1]
LOGS, OUT = ROOT / "results" / "metrics_v2", ROOT / "results" / "paper_tables_v5"
STEMS = ("kb23a_liar_threshold_icdta_6_original_datasets", "kb23b_liar_threshold_icdta_4_added_datasets")
K, A, L1 = 15, 0.01, (0.04, 0.08, 0.16, 0.32, 0.64)


def worst_expected_fpr(n, ranks, k, f):
    """Largest expected false-block rate of 'k-th smallest of the local order statistics' under any f liars."""
    if k - f < 1:
        return 1.0
    F = np.sort([beta.cdf(lt._U, l, m - l + 1) if 0 < l <= m else np.zeros_like(lt._U) for l, m in zip(ranks, n)], axis=0)
    return lt._expected_fpr(F[f:], k - f, True)


def one_number_rules(shards):
    """name, f -> (messages, server rank, worst expected rate). None: the rule never blocks."""
    n = np.array([len(s) for s in shards]); held = [s for s in shards if len(s)]; m = n[n > 0]
    out = {}
    _, k, _ = C.fedcp_qq_threshold(held, A)
    ranks = np.ceil((1 - A) * (m + 1) - 1e-9).astype(int)
    msgs = np.array([lt.local_message(s, r) for s, r in zip(held, ranks)])
    for f in (1, 2):
        out["fedcp_qq", f] = (msgs, k, worst_expected_fpr(m, ranks, k, f)) if k else None
        p = lt.make_plan(n, A, f)
        out["ours", f] = None if p is None else (np.array([lt.local_message(s, r) for s, r, u in zip(shards, p.local_rank, p.use) if u]), p.server_rank, p.fpr_bound)
    return out


def cell(task):
    path, name = task
    ds, alpha, seed = re.match(r"(.+)_a([\d.]+)_s(\d+)\.npz", name.split("/")[-1]).groups()
    d = np.load(io.BytesIO(zipfile.ZipFile(path).read(name)))
    edges = C.make_tail_refined_edges(256, 128, 0.90)
    y, own, rows = d["y_test"], d["cal_client"], []
    for system in ("ensemble", "rules", "icdta"):
        s, cal = d[f"{system}_test"], d[f"{system}_cal"]
        shards = [cal[own == k] for k in range(K)]

        def rate(q):
            return float(np.mean(s[y == 0] > q)), float(np.mean(s[y > 0] > q))

        def log(method, f, clean, flood, blind, bound=np.nan, attack="any"):
            (cf, ct), (ff, _), (_, bt) = rate(clean), rate(flood), rate(blind)
            rows.append(dict(ds=ds, alpha=alpha, seed=int(seed), system=system, method=method, f=f, attack=attack, fpr_clean=cf, tpr_clean=ct,
                             fpr_flood=ff, tpr_blind=bt, worst_expected_fpr=bound))

        for (method, f), r in one_number_rules(shards).items():
            if r is None:
                log(method, f, 1.0, 1.0, 1.0, 0.0)
                continue
            q, k, bound = r
            worst = {}
            for v in (0.0, 1.0):
                worst[v] = []
                for liars in combinations(range(len(q)), f):
                    x = q.copy(); x[list(liars)] = v
                    worst[v].append(np.sort(x)[k - 1])
            log(method, f, np.sort(q)[k - 1], min(worst[0.0]), max(worst[1.0]), bound)
        if system != "ensemble":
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
        for z in sorted(Path(sys.argv[sys.argv.index("--scores") + 1]).glob("kb23*_scores.zip")):
            tasks = [(str(z), n) for n in sorted(zipfile.ZipFile(z).namelist()) if n.endswith(".npz")]
            with ProcessPoolExecutor() as ex:
                rows = [r for rows in ex.map(cell, tasks) for r in rows]
            out = z.with_name(z.name.replace("_scores.zip", "_thresholds.csv"))
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"=== THRESHOLDS COMPLETE: {len(tasks)} cells, {len(rows)} rows -> {out} ===")
        return
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    R = pd.concat([pd.read_csv(LOGS / f"{s}_thresholds.csv") for s in STEMS], ignore_index=True)
    R["alpha"] = R.alpha.astype(str)
    assert len(R[["ds", "alpha", "seed"]].drop_duplicates()) == 60 and not R.duplicated(["ds", "alpha", "seed", "system", "method", "f"]).any()
    ours = R[R.method == "ours"]
    assert (ours.worst_expected_fpr <= A + 1e-12).all()
    R.to_csv(OUT / "table_liar_threshold_cells.csv", index=False)
    vals = ["fpr_clean", "tpr_clean", "fpr_flood", "tpr_blind", "worst_expected_fpr"]
    keys = ["alpha", "system", "attack", "f", "method"]
    per_ds = R.groupby(keys + ["ds"])[vals].mean()
    mean = per_ds.groupby(keys).mean()
    g = R.groupby(keys)
    mean["runs_bound_over_target"] = g.worst_expected_fpr.apply(lambda v: int((v > A + 1e-9).sum()))
    mean["runs_flood_over_target"] = g.fpr_flood.apply(lambda v: int((v > A).sum()))
    mean["runs_no_detection_when_blinded"] = g.tpr_blind.apply(lambda v: int((v < 1e-9).sum()))
    mean["runs"] = g.size()
    mean.to_csv(OUT / "table_liar_threshold_mean.csv"); per_ds.to_csv(OUT / "table_liar_threshold_benchmark.csv")
    print(mean.round(4).to_string())

    L = pd.concat([pd.read_json(LOGS / f"{s}.jsonl", lines=True) for s in STEMS])
    ic = L[L.part == "icdta"].assign(method=lambda d: "icdta_" + d.max_rules.astype(int).astype(str) + np.where(d.literal.astype(bool), "_literal", ""))
    ic = pd.concat([ic, L[L.part == "repeat"].assign(method="rc_fedtree"), L[L.part == "rule_list"].assign(method="rule_list")])
    m = ["macro_f1_present", "macro_f1_8cls", "benign_fpr"]
    t = ic.groupby(["alpha", "method", "ds"])[m].mean()
    t.to_csv(OUT / "table_icdta.csv")
    print(t.groupby(["alpha", "method"]).mean().round(4).to_string())
    for al, d in t.macro_f1_present.groupby("alpha"):
        w = d.droplevel("alpha").unstack("method")
        from scipy.stats import wilcoxon
        for a in ("rule_list", "rc_fedtree"):
            x = (w[a] - w.icdta_5000)
            print(f"alpha {al}: {a} minus ICDTA, present-class F1 {x.mean():+.4f}, better on {(x > 0).sum()} of {len(x)}, exact Wilcoxon p = {wilcoxon(x, method='exact').pvalue:.4f}")


if __name__ == "__main__":
    main()
