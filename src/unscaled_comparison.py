"""
Effect of the common feature scaler: KB22 (unscaled) against KB16a/KB18a and KB20a-b (scaled).

  python src/unscaled_comparison.py      # writes results/paper_tables_v5/table_unscaled_*.csv

Written before the KB22 runs. All tests are secondary: two-sided exact Wilcoxon tests over the ten
benchmarks (3-seed means of 8-class macro-F1), Holm-corrected within one family and one skew level:
  effect     unscaled minus scaled for RC-FedTree and the five tree baselines;
  ranking    unscaled RC-FedTree against the five unscaled baselines.
Sensitivity: the same differences without UNSW-NB15 and BoT-IoT, whose prepared files are already scaled.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fedrand_comparison import CELL, SCORES, read
from missing_experiments_comparison import KB20, MAIN, MIN_ROWS, family, per_benchmark

REPO = Path(__file__).resolve().parents[1]
KB22 = ("kb22a_unscaled_trees_rules_6_original_datasets_part1.jsonl", "kb22b_unscaled_trees_rules_4_added_datasets.jsonl",
        "kb22c_unscaled_trees_rules_6_original_datasets_part2.jsonl")
BASELINES = ["equal", "coord_median", "trimmed_mean", "true_cyclic_xgb", "fedtree_hist_50r"]
PREPARED_SCALED = ["unswnb15", "botiot"]
ARMS = ("scaled", "unscaled")


def both(new, old, part, keys, cols):
    """Scaled and unscaled rows of one experiment, matched cell by cell."""
    a, b = (d[d.part == part].set_index(CELL + keys)[cols].sort_index() for d in (old, new))
    assert a.index.is_unique and a.index.equals(b.index), f"{part}: the two arms hold different cells"
    return pd.concat({"scaled": a, "unscaled": b}, names=["arm"]).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, default=REPO / "results" / "metrics_v2", help="folder with the KB22 logs")
    ap.add_argument("--logs", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v5")
    a = ap.parse_args()
    new = pd.concat([read(a.new / n) for n in KB22], ignore_index=True)
    main_, k20 = (pd.concat([read(a.logs / n) for n in names], ignore_index=True) for names in (MAIN, KB20))
    day = main_.part == "natural_day"
    main_.loc[day, "part"], main_.loc[day, "alpha"] = "main_tree", "natural_day"
    main_ = main_[main_.method != "always_benign"]
    assert new[new.part == "scaler_effect"].groupby("ds").size().eq(3).all() and new.ds.nunique() == 10

    rep = new[new.part == "scaled_repeat"].set_index(CELL + ["method"]).macro_f1_8cls
    ref = main_[main_.part == "main_tree"].set_index(CELL + ["method"]).macro_f1_8cls
    assert len(rep) == 20
    gap = (rep - ref.reindex(rep.index)).abs().max()
    print(f"Scaled cells repeated in the KB22 sessions: largest difference {gap:.6f}")
    assert gap <= 0.005, "the KB22 sessions do not reproduce the scaled scores, so the arms cannot be compared"

    m = both(new, main_, "main_tree", ["method"], SCORES)
    p = [d[(d.part == "main_tree") & (d.alpha != "natural_day")].groupby(CELL).partition.agg(lambda s: "|".join(sorted(set(s)))).sort_index() for d in (new, main_)]
    pd.testing.assert_series_equal(*p)   # same client partitions

    tables = {"unscaled_main": m.groupby(["alpha", "method", "arm"])[SCORES].mean().unstack("arm")}
    tests, bench = [], []
    for al in ("0.5", "0.1"):
        d = m[m.alpha == al]
        s, u = (per_benchmark(d[d.arm == arm], "method", "macro_f1_8cls") for arm in ARMS)
        few = ~u.index.isin(PREPARED_SCALED)
        for fam, rows in (("effect of removing the scaler", {k: u[k] - s[k] for k in ["rc_fedtree"] + BASELINES}),
                          ("unscaled RC-FedTree minus unscaled baseline", {k: u.rc_fedtree - u[k] for k in BASELINES})):
            t = family([(k, v.to_numpy()) for k, v in rows.items()])
            tests.append(t.assign(alpha=al, family=fam, mean_delta_8_benchmarks=[v[few].mean() for v in rows.values()]))
        bench.append(pd.concat({"scaled": s, "unscaled": u}, names=["arm"]).assign(alpha=al).reset_index())
    tables["unscaled_tests"], tables["unscaled_per_benchmark"] = pd.concat(tests), pd.concat(bench)

    cols = ["benign_fpr", "auto_block_tpr", "total_caught_tpr", "total_esc_rate", "soc_cost", "macro_f1_present", "n_rules"]
    tables["unscaled_rules"] = both(new, k20, "rules", ["method", "alpha_soc"], cols).groupby(["alpha", "method", "alpha_soc", "arm"])[cols].mean().unstack("arm")
    tables["unscaled_ablation"] = both(new, k20, "ablation", ["weights", "lam"], SCORES).groupby(["alpha", "weights", "lam", "arm"])[SCORES].mean().unstack("arm")
    cols = SCORES + ["accuracy"]
    loc = both(new, k20, "local_only", ["view", "method", "client"], cols + ["n_rows"])
    loc = loc[(loc["view"] != "own_mix") | (loc.n_rows >= MIN_ROWS)]
    tables["unscaled_local_only"] = loc.groupby(CELL + ["view", "method", "arm"])[cols].mean().groupby(["alpha", "view", "method", "arm"]).mean().unstack("arm")

    e = new[new.part == "scaler_effect"]
    num = [c for c in e.columns if c.startswith(("n_features", "raw_", "scaled_", "clipped", "rows_with")) and e[c].notna().all()]
    tables["unscaled_scaler_effect"] = e.groupby("ds")[["n_train", "n_test", "n_attack_test"] + num].mean()
    lost = [{"ds": r.ds, "seed": r.seed, **f} for r in e.itertuples() for f in r.features_made_constant]
    tables["unscaled_lost_features"] = pd.DataFrame(lost, columns=["ds", "seed", "feature", "share_of_rows", "top_class", "share_in_top_class"])
    c = new[new.part == "centralized"].groupby("ds")[SCORES].mean()
    tables["unscaled_centralized"] = c

    a.out.mkdir(parents=True, exist_ok=True)
    with pd.option_context("display.width", 230, "display.max_columns", 40):
        for name, t in tables.items():
            if isinstance(t.columns, pd.MultiIndex):
                t.columns = ["_".join(c) for c in t.columns]
            if not isinstance(t.index, pd.RangeIndex) and t.index.names[0]:
                t = t.reset_index()
            t.round(8).to_csv(a.out / f"table_{name}.csv", index=False)
            print(f"== {name}\n{t.round(4).head(60).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
