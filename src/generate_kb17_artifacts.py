"""
Tables from the KB17 run (KB17a-d; KB18 logs replace those of the four added benchmarks): byte-budgeted pruning, model traffic, tail sketch, prior shift,
centralized references, latency, capture-day shift and stream, and the FedLC tau search.
Every number is read from the logs in results/metrics_v2; nothing is typed in by hand.

  python src/generate_kb17_artifacts.py
  python src/generate_kb17_artifacts.py --logs DIR --out DIR --partial   # incomplete logs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from generate_kb16_artifacts import ds_mean, seed_sd
from per_alpha_significance import holm, wilcoxon_hl
from run_logs import check_same_splits, log_files

REPO = Path(__file__).resolve().parents[1]
F1 = ["macro_f1_8cls", "macro_f1_present", "benign_fpr"]
SELECTORS = ["c2_knapsack", "c2_cov_only", "dedes_style", "byte_top_rel", "byte_top_nk", "byte_random"]
BUDGETS = [0.5, 1.0, 2.0, 4.0]
SETTINGS = [(15, 0.5), (15, 0.1), (100, 0.5)]
TAUS = [0.01, 0.1, 1.0]


def check_complete(kb, nn):
    for part, per_run in (("centralized", 3), ("pruning", len(SETTINGS) * (1 + len(SELECTORS) * len(BUDGETS))),
                          ("traffic", 2), ("tail_sketch", 8), ("latency", 1)):
        runs = kb[kb.part == part].groupby(["ds", "seed"]).size()
        assert len(runs) == 30 and (runs == per_run).all(), f"{part}: {len(runs)} runs, rows {runs.unique()}"
    runs = kb[kb.part == "prior_shift"].groupby(["ds", "seed"]).size()
    assert (runs == 8).all() and (runs.groupby(level=0).size() == 3).all(), f"prior_shift: {runs.to_dict()}"
    for part in ("day_shift", "day_stream"):
        d = kb[kb.part == part]
        assert d.seed.nunique() == 3 and d.groupby("seed").size().nunique() == 1, part
    n = nn[nn.alpha != "natural_day"].groupby(["ds", "alpha", "seed", "tau"]).size()
    assert len(n) == 60 * len(TAUS) and n.max() == 1, f"FedLC cells: {len(n)}"
    assert len(nn[nn.alpha == "natural_day"]) == 3 * len(TAUS)


def signed_rank_p(d):
    """Exact two-sided signed-rank test by enumerating signs. Two selectors can keep the same clients, so ties
    get mean ranks and zero differences are dropped. Equals the usual exact test when there are neither."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 1.0
    r = pd.Series(np.abs(d)).rank().to_numpy()
    signs = (np.arange(2 ** len(d))[:, None] >> np.arange(len(d))) & 1
    null, w = signs @ r, r[d > 0].sum()
    return float(min(1.0, 2 * min(np.mean(null <= w + 1e-9), np.mean(null >= w - 1e-9))))


def hodges_lehmann(d):
    """Median of the pairwise means: the usual effect size next to a signed-rank test (ties allowed)."""
    i, j = np.triu_indices(len(d))
    return float(np.median((d[i] + d[j]) / 2))


def pruning(kb, out, facts):
    p = kb[kb.part == "pruning"].copy()
    p["K"] = p.K.astype(int)
    full = p[p.method == "full"]
    sel = p[p.method != "full"]
    t = ds_mean(sel, ["K", "alpha", "budget_mb", "method"], F1 + ["n_sel", "ubj_mb"])
    t.to_csv(out / "table_pruning.csv")
    ds_mean(full, ["K", "alpha"], F1 + ["ubj_mb"]).to_csv(out / "table_pruning_full.csv")
    sel.groupby(["K", "alpha", "budget_mb", "method", "ds"]).macro_f1_8cls.mean().unstack("ds").to_csv(
        out / "table_pruning_per_dataset.csv")

    rows = []
    for (K, a, b), g in sel.groupby(["K", "alpha", "budget_mb"]):
        m = g.pivot_table(index="ds", columns="method", values="macro_f1_8cls")
        for other in [s for s in SELECTORS if s != "c2_knapsack"]:
            d = (m["c2_knapsack"] - m[other]).to_numpy()
            rows.append(dict(K=K, alpha=a, budget_mb=b, versus=other, n_ds=len(d), diff=d.mean(),
                             hl=hodges_lehmann(d), p=signed_rank_p(d), wins=int((d > 0).sum()), ties=int((d == 0).sum())))
    s = pd.DataFrame(rows)
    s["p_holm"] = holm(s.p.to_numpy())  # one family: every budget, setting and selector
    empty = sel.assign(empty=sel.n_sel == 0).groupby(["K", "alpha", "budget_mb"])["empty"].agg(empty_selections="sum", selections="size")
    empty.to_csv(out / "table_pruning_empty_selections.csv")
    s.to_csv(out / "table_pruning_significance.csv", index=False)
    facts["pruning"] = {"n_tests": len(s), "n_sig_05": int((s.p_holm < 0.05).sum()), "min_p_holm": float(s.p_holm.min()),
                        "smallest_attainable_p_holm": len(s) * 2 / 2 ** sel.ds.nunique()}


def fedlc(nn, out, facts, logs):
    """tau is chosen per dataset, alpha and seed on validation rows; test scores never enter the choice."""
    key = ["ds", "alpha", "seed"]
    nn = nn.copy()
    nn["alpha"] = nn.alpha.astype(str)
    pick = nn.loc[nn.groupby(key).val_f1_present.idxmax()].assign(tau="validation")
    cols = ["f1_8cls_raw", "f1_present_raw", "fpr_raw"]
    a = pd.concat([nn.assign(tau=nn.tau.astype(str)), pick])
    ds_mean(a, ["alpha", "tau"], cols).join(seed_sd(a, ["alpha", "tau"], cols)).to_csv(out / "table_fedlc_tau.csv")
    pick[key + ["val_f1_present"] + cols].to_csv(out / "table_fedlc_selected_runs.csv", index=False)
    raw = nn.loc[nn.groupby(key).val_f1_present.idxmax()]
    facts["fedlc_tau_chosen"] = {f"{k[0]}|{k[1]}": int(v) for k, v in raw.groupby(["alpha", "tau"]).size().items()}

    # Does a tuned tau change the paper's comparison? RC-FedTree scores come from the main comparison.
    kb16 = [json.loads(l) for f in log_files(logs, ("kb16a", "kb16b")) for l in f.open()]
    rc = pd.DataFrame([r for r in kb16 if r["part"] == "main_tree" and r["method"] == "rc_fedtree"])
    res = []
    for alpha, g in pick[pick.alpha != "natural_day"].groupby("alpha"):
        x = rc[rc.alpha == float(alpha)].groupby("ds").macro_f1_8cls.mean()
        y = g.groupby("ds").f1_8cls_raw.mean()
        d = (x.reindex(y.index) - y)
        assert d.notna().all()
        res.append(dict(alpha=alpha, n_ds=len(d), rc=x.reindex(y.index).mean(), fedlc=y.mean(), diff=d.mean(),
                        wins=int((d > 0).sum()), per_ds={k: float(v) for k, v in d.items()}))
    facts["rc_vs_tuned_fedlc"] = res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=REPO / "results/metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results/paper_tables_v6")
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for f in log_files(a.logs, ("kb17a", "kb17b", "kb17c", "kb17d")) for l in f.open()]
    df = pd.DataFrame(rows)
    nn = df[df.part == "fedlc_tau"].dropna(axis=1, how="all")
    kb = df[df.part != "fedlc_tau"].dropna(axis=1, how="all")
    if not a.partial:
        check_complete(kb, nn)
        check_same_splits(a.logs)
    facts = {"n_records": len(df)}

    pruning(kb, a.out, facts)
    P = lambda part: kb[kb.part == part].dropna(axis=1, how="all")

    c = P("centralized")
    ds_mean(c, ["method"], F1).to_csv(a.out / "table_centralized.csv")
    c.groupby(["method", "ds"])[F1].mean().to_csv(a.out / "table_centralized_per_dataset.csv")
    # Pooled 100-tree XGBoost against RC-FedTree and the 50-round reference of the main comparison (uncorrected, post hoc).
    main_tree = pd.DataFrame([r for f in log_files(a.logs, ("kb16a", "kb16b")) for r in map(json.loads, f.open()) if r["part"] == "main_tree"])
    rows = []
    for al, meth in ((0.5, "rc_fedtree"), (0.1, "rc_fedtree"), (0.5, "fedtree_hist_50r")):
        m = main_tree[(main_tree.alpha.astype(float) == al) & (main_tree.method == meth)]
        for metric in F1[:2]:
            x = c[c.method == "xgboost_100"].groupby("ds")[metric].mean()
            d = (x - m.groupby("ds")[metric].mean()).dropna()
            p, hl, lo, hi = wilcoxon_hl(d.to_numpy())[:4]
            rows.append(dict(versus=meth, alpha=al, metric=metric, n_ds=len(d), xgboost_100=x.mean(), other=x.mean() - d.mean(),
                             hl=hl, hl_low=lo, hl_high=hi, xgboost_wins=int((d > 0).sum()), p_uncorrected=p))
    pd.DataFrame(rows).to_csv(a.out / "table_centralized_vs_rc_fedtree.csv", index=False)
    traffic = ["up_mib_per_client", "down_mib_per_client", "n_single_class"]
    ds_mean(P("traffic"), ["alpha"], traffic).to_csv(a.out / "table_traffic.csv")
    P("traffic").groupby(["alpha", "ds"])[traffic].mean().to_csv(a.out / "table_traffic_per_dataset.csv")

    ps = P("prior_shift")
    ds_mean(ps, ["alpha", "method"], F1 + ["n_benign", "n_attack"]).to_csv(a.out / "table_prior_shift.csv")
    ps.groupby(["alpha", "method", "ds"])[F1].mean().to_csv(a.out / "table_prior_shift_per_dataset.csv")
    facts["prior_shift_datasets"] = sorted(ps.ds.unique())

    soc = ["benign_fpr", "auto_block_tpr", "total_caught_tpr", "total_esc_rate", "benign_esc_rate",
           "attack_esc_rate", "soc_cost", "precision_at_0.1pct"]
    ts = P("tail_sketch")
    ds_mean(ts, ["alpha_soc", "sketch"], soc).to_csv(a.out / "table_tail_sketch.csv")
    ts.groupby(["alpha_soc", "sketch", "ds"])[[x for x in soc if x in ts] + ["n_cal_benign"]].mean().to_csv(
        a.out / "table_tail_sketch_per_dataset.csv")

    lat = P("latency")
    num = [x for x in lat.select_dtypes("number") if x not in ("seed", "alpha")]
    t = lat.groupby("ds")[num].mean()
    t.loc["mean"] = t.mean()
    t.to_csv(a.out / "table_latency.csv")
    facts["latency_cpu"] = sorted(lat.cpu.unique())

    if (kb.part == "day_shift").any():
        for part, by in (("day_shift", ["calibration", "alpha_soc", "method"]), ("day_stream", ["method"])):
            d = P(part)
            cols = ["benign_fpr", "auto_block_tpr"]
            day = d.groupby(by + ["day"])[cols + ["n_benign"]].mean()
            day.to_csv(a.out / f"table_{part}_per_day.csv")
            g = day.groupby(level=by)
            s = g[cols].mean()
            s["worst_day_fpr"] = g.benign_fpr.max()
            s["pooled_fpr"] = d.assign(w=d.benign_fpr * d.n_benign).groupby(by).w.sum() / d.groupby(by).n_benign.sum()
            s.to_csv(a.out / f"table_{part}.csv")
    if len(nn):
        fedlc(nn, a.out, facts, a.logs)
    (a.out / "facts.json").write_text(json.dumps(facts, indent=1))
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
