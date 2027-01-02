"""
Tables for the KB20 and KB21 runs: ablation ladder, local-only gateways, rule lists at alpha = 0.1, and FedKT.

  python src/missing_experiments_comparison.py      # writes results/paper_tables_v5/table_{ablation,local,skew,fedkt}_*.csv

Written before the runs. All tests are secondary, paired over the ten benchmarks (3-seed means), and
Holm-corrected within one family and one skew level:
  ablation   calibration alone (mean, lam 0 to 0.5), then each added step at lam = 0.5: column normalization,
             single-class guard, size and reliability weights; and calibration on top of the full weights;
  local      pooled model against the gateway's own model, mean over gateways: 8-class macro-F1 on the whole
             test set, and present-class macro-F1 on the gateway's own class mix (own class shares as prior);
  FedKT      RC-FedTree against "fedkt" (published defaults) and "fedkt_val" (chosen on validation labels).
On its own mix a gateway counts only with at least MIN_ROWS hold-out rows.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from fedrand_comparison import CELL, SCORES, read
from per_alpha_significance import holm, wilcoxon_hl

REPO = Path(__file__).resolve().parents[1]
KB20 = ("kb20a_ablations_local_rules_6_original_datasets.jsonl", "kb20b_ablations_local_rules_4_added_datasets.jsonl")
KB21 = ("kb21a_fedkt_6_original_datasets_part1.jsonl", "kb21b_fedkt_6_original_datasets_part2.jsonl",
        "kb21c_fedkt_4_added_datasets_part1.jsonl", "kb21d_fedkt_4_added_datasets_part2.jsonl")
MAIN = ("kb16a_trees_6_original_datasets.jsonl", "kb18a_trees_4_added_datasets.jsonl")
RULE_PARTS = ("rules", "sketch_attack", "fed_threshold", "aci_synthetic")
MIN_ROWS = 30
FULL = ("size_reliability", 0.5)
STEPS = (("calibration alone", ("mean", 0.5), ("mean", 0.0)),
         ("+ column normalization", ("holders", 0.5), ("mean", 0.5)),
         ("+ single-class guard", ("holders_guarded", 0.5), ("holders", 0.5)),
         ("+ size and reliability", FULL, ("holders_guarded", 0.5)),
         ("calibration on top of the weights", FULL, ("size_reliability", 0.0)))


def paired(d):
    """Two-sided exact signed-rank test; zeros are dropped and tied ranks averaged by full enumeration."""
    d = np.round(np.asarray(d, dtype=float), 12)
    a = np.abs(d)
    if (a > 0).all() and len(np.unique(a)) == len(a):
        return wilcoxon_hl(d)
    walsh = [(d[i] + d[j]) / 2 for i in range(len(d)) for j in range(i, len(d))]
    nz = d[d != 0]
    if len(nz) == 0:
        return 1.0, 0.0, np.nan, np.nan
    rank = pd.Series(np.abs(nz)).rank().to_numpy()
    null = np.array(list(product((0, 1), repeat=len(nz)))) @ rank
    w = rank[nz > 0].sum()
    return min(1.0, 2 * min(np.mean(null <= w + 1e-9), np.mean(null >= w - 1e-9))), float(np.median(walsh)), np.nan, np.nan


def family(rows):
    """rows: (label, per-benchmark differences). Adds the Holm correction over the whole list."""
    out = []
    for label, d in rows:
        assert len(d) == 10 and np.isfinite(d).all(), label
        p, hl, lo, hi = paired(d)
        out.append({"comparison": label, "mean_delta": float(np.mean(d)), "hodges_lehmann": hl, "ci95_low": lo, "ci95_high": hi,
                    "wins": int((np.asarray(d) > 0).sum()), "wilcoxon_p": p})
    for r, h in zip(out, holm([r["wilcoxon_p"] for r in out])):
        r["holm_p"] = h
    return pd.DataFrame(out)


def per_benchmark(d, by, col):
    """3-seed mean per benchmark, one column per level of `by`."""
    return d.groupby(["ds", by])[col].mean().unstack(by)


def ablations(k20):
    a = k20[k20.part == "ablation"].copy()
    assert a.groupby(CELL).size().eq(12).all() and len(a) == 63 * 12, len(a)
    a["variant"] = list(zip(a.weights, a.lam))
    table = a.groupby(["alpha", "weights", "lam"])[SCORES].mean().reset_index()
    tests = []
    for al in ("0.5", "0.1"):
        piv = per_benchmark(a[a.alpha == al], "variant", "macro_f1_8cls")
        t = family([(label, (piv[new] - piv[old]).to_numpy()) for label, new, old in STEPS])
        gain = piv[FULL].mean() - piv["mean", 0.0].mean()
        t["share_of_total_gain"] = t.mean_delta / gain
        tests.append(t.assign(alpha=al))
    return table, pd.concat(tests)


def local_only(k20):
    d = k20[(k20.part == "local_only") & (k20.n_rows >= np.where(k20["view"] == "own_mix", MIN_ROWS, 1))]
    cols = SCORES + ["accuracy", "unseen_attack_flagged"]
    cell = d.groupby(CELL + ["view", "method"])[cols].mean()
    table = cell.groupby(["alpha", "view", "method"]).mean()
    piv = d.pivot_table(index=CELL + ["view", "client"], columns="method", values="macro_f1_present")
    best = d[(d["view"] == "global_test") & (d.method == "local_only")].groupby(CELL).macro_f1_8cls.max().groupby("alpha").mean()
    share = (piv.rc_fedtree_own_prior > piv.local_only).groupby(["alpha", "view"]).mean()
    extra = pd.DataFrame({"gateways_better_with_pooled_model_own_prior": share,
                          "gateways_better_with_pooled_model": (piv.rc_fedtree > piv.local_only).groupby(["alpha", "view"]).mean()}).reset_index()
    extra["best_single_gateway_f1_8cls"] = np.where(extra["view"] == "global_test", extra.alpha.map(best), np.nan)
    tests = []
    for al in ("0.5", "0.1"):
        c = cell.loc[pd.IndexSlice[:, al], :].reset_index()
        g = per_benchmark(c[c["view"] == "global_test"], "method", "macro_f1_8cls")
        o = per_benchmark(c[c["view"] == "own_mix"], "method", "macro_f1_present")
        tests.append(family([("global test set, 8-class F1", (g.rc_fedtree - g.local_only).to_numpy()),
                             ("own class mix, present-class F1", (o.rc_fedtree_own_prior - o.local_only).to_numpy())]).assign(alpha=al))
    return table.reset_index(), extra, pd.concat(tests)


def own_mix_detail(k20):
    """Both target priors against the own model on the gateway's own class mix. Written after the run; p is uncorrected.

    False alarms count only gateways that hold at least one benign hold-out row (the logs hold 0 for the others).
    """
    d = k20[(k20.part == "local_only") & (k20["view"] == "own_mix") & (k20.n_rows >= MIN_ROWS)].copy()
    d["benign_fpr"] = d.benign_fpr.where(d.n_benign > 0)
    cols = ["macro_f1_present", "accuracy", "benign_fpr"]
    out = []
    for al, g in d.groupby("alpha"):
        cell = g.groupby(["ds", "seed", "method"])[cols].mean()
        mean = cell.groupby("method").mean()
        for me in ("rc_fedtree", "rc_fedtree_own_prior"):
            for c in cols:
                piv = g.pivot_table(index=["ds", "seed", "client"], columns="method", values=c)
                x = (piv[me] - piv.local_only).dropna()
                b = cell[c].unstack("method").groupby("ds").mean()
                row = {"alpha": al, "method": me, "metric": c, "own_model": mean.loc["local_only", c], "pooled_model": mean.loc[me, c],
                       "gateways": len(x), "gateways_higher": (x > 0).mean(), "gateways_lower": (x < 0).mean(), "median_gateway_difference": x.median()}
                if al != "natural_day":
                    diff = (b[me] - b.local_only).to_numpy()
                    row |= {"benchmarks_higher": int((diff > 0).sum()), "wilcoxon_p": paired(diff)[0]}
                out.append(row)
    return pd.DataFrame(out)


def rules_by_skew(k20, main):
    r = k20[k20.part.isin(RULE_PARTS)]
    n = r.groupby(["part"] + CELL).size().groupby("part").agg(["size", "nunique"])
    assert (n["size"] == 60).all() and (n["nunique"] == 1).all(), n
    # The alpha = 0.5 half repeats KB16a/KB18a.
    key = CELL + ["method", "alpha_soc"]
    new, old = (d[(d.part == "rules") & (d.alpha == "0.5")].set_index(key).sort_index() for d in (r, main))
    assert new.index.equals(old.index) and new.index.is_unique
    repeat = pd.DataFrame({c: (new[c] - old[c]).abs().agg(["max", "mean"]) for c in ("benign_fpr", "auto_block_tpr", "soc_cost", "macro_f1_present")})
    d = r[r.part == "rules"].copy()
    cols = ["macro_f1_present", "benign_fpr", "auto_block_tpr", "total_caught_tpr", "total_esc_rate", "soc_cost", "cost_per_benign", "cost_per_attack", "n_rules",
            "growth_covering_rounds", "growth_upload_bytes_per_client_max"]
    d["fpr_above_target"] = (d.benign_fpr > d.alpha_soc).where(d.alpha_soc > 0)
    t = d.groupby(["alpha", "method", "alpha_soc"])[cols + ["fpr_above_target"]].mean().reset_index()
    B, A = t.cost_per_benign, t.cost_per_attack
    t["pays_off_from_attack_share"] = B / (B + 25.0 - A)     # equal to clearing every flow
    t["pays_off_to_attack_share"] = np.where(A > 0.5, (1 - B) / ((1 - B) + (A - 0.5)), 1.0)  # equal to escalating every flow
    t.loc[t.pays_off_from_attack_share >= t.pays_off_to_attack_share, ["pays_off_from_attack_share", "pays_off_to_attack_share"]] = np.nan
    g = lambda part, by, cols: r[r.part == part].groupby(["alpha"] + by, dropna=False)[cols].mean().reset_index()
    return t, repeat, {"sketch_attack": g("sketch_attack", ["attack", "l1_budget", "guard"], ["emp_fpr", "ab_tpr", "kept", "adv_kept", "thm4_bound"]),
                       "fed_threshold": g("fed_threshold", ["method", "alpha_soc"], ["emp_fpr", "ab_tpr"]),
                       "aci": g("aci_synthetic", ["shift"], ["static_fpr_post", "aci_fpr_post", "static_ab_tpr", "aci_ab_tpr_mean", "aci_ab_tpr_end"])}


def fedkt(k21, main):
    assert k21.groupby(CELL).size().eq(6).all() and len(k21) == 63 * 6, f"{len(k21)} rows: a KB21 notebook is incomplete"
    rc = main[main.part.isin(["main_tree", "natural_day"]) & main.method.isin(["rc_fedtree", "equal"])]
    pa, pb = (d[d.alpha != "natural_day"].groupby(CELL).partition.agg(lambda s: "|".join(sorted(set(s)))).sort_index() for d in (k21, rc))
    pd.testing.assert_series_equal(pa, pb)  # same client partitions
    d = pd.concat([k21, rc], ignore_index=True)
    t = d.groupby(["alpha", "method"])[SCORES + ["public_label_acc", "no_vote_frac", "tie_frac"]].mean()
    t["seed_sd"] = d.groupby(["alpha", "method", "seed"]).macro_f1_8cls.mean().groupby(["alpha", "method"]).std(ddof=1)
    tests, per_ds = [], []
    for al in ("0.5", "0.1"):
        piv = per_benchmark(d[d.alpha == al], "method", "macro_f1_8cls")
        per_ds.append(piv.assign(alpha=al).reset_index())
        tests.append(family([(m, (piv.rc_fedtree - piv[m]).to_numpy()) for m in ("fedkt", "fedkt_val")]).assign(alpha=al))
    return t.reset_index(), pd.concat(tests), pd.concat(per_ds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=REPO / "results" / "metrics_v2", help="folder with the KB20 and KB21 logs")
    ap.add_argument("--logs", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v5")
    a = ap.parse_args()
    old = pd.concat([read(a.logs / n) for n in MAIN], ignore_index=True)
    tables = {}
    if (a.new / KB20[0]).exists():
        k20 = pd.concat([read(a.new / n) for n in KB20], ignore_index=True)
        abl, abl_t = ablations(k20)
        loc, loc_x, loc_t = local_only(k20)
        rul, repeat, other = rules_by_skew(k20, old)
        # The first and last ablation rows repeat "equal" and "rc_fedtree" of the main run.
        for (w, lam), m in ((("mean", 0.0), "equal"), (FULL, "rc_fedtree")):
            x = k20[(k20.part == "ablation") & (k20.weights == w) & (k20.lam == lam) & (k20.alpha != "natural_day")].set_index(CELL).macro_f1_8cls
            y = old[(old.part == "main_tree") & (old.method == m)].set_index(CELL).macro_f1_8cls
            repeat[f"{m}_macro_f1_8cls"] = (x - y).abs().agg(["max", "mean"])
        tables |= {"ablation_ladder": abl, "ablation_tests": abl_t, "local_only": loc, "local_only_shares": loc_x, "local_only_tests": loc_t,
                   "local_only_own_mix": own_mix_detail(k20),
                   "skew_rules": rul, "skew_repeat_check": repeat.reset_index(names="difference"), **{f"skew_{k}": v for k, v in other.items()}}
    else:
        print("KB20 logs not found: FedKT tables only")
    k21 = pd.concat([read(a.new / n) for n in KB21], ignore_index=True)
    kt, kt_t, kt_ds = fedkt(k21, old)
    tables |= {"fedkt_comparison": kt, "fedkt_tests": kt_t, "fedkt_per_benchmark": kt_ds}
    # All tests of the main comparison, FedRand and FedKT at one skew level corrected together (10 + 5 + 2).
    j = pd.concat([pd.read_csv(REPO / "results/paper_tables_v5/table_joint_holm_with_fedrand.csv", dtype={"alpha": str})[["alpha", "method", "p"]],
                   kt_t.rename(columns={"comparison": "method", "wilcoxon_p": "p"})[["alpha", "method", "p"]]])
    assert j.groupby("alpha").size().eq(17).all()
    tables["fedkt_joint_holm"] = j.assign(joint_holm_p=j.groupby("alpha").p.transform(lambda p: holm(p.to_numpy())))

    a.out.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 230, "display.max_columns", 40):
        for name, t in tables.items():
            t.round(8).to_csv(a.out / f"table_{name}.csv", index=False)
            print(f"== {name}\n{t.round(4).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
