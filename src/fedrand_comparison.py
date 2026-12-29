"""
Compare RC-FedTree with FedRand on the main comparison's splits (KB19 against KB16a and KB18a).

  python src/fedrand_comparison.py      # writes results/paper_tables_v5/table_fedrand_*.csv

The headline row ("fedrand": one round, all clients, 100 trees per client, purity sorting with the
strategy its authors recommend) was fixed before the run. All rows here are secondary tests, Holm-corrected
within each alpha, and stay outside the paper's primary family.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from per_alpha_significance import holm, wilcoxon_hl

REPO = Path(__file__).resolve().parents[1]
PAIRS = (("kb19a_fedrand_6_original_datasets.jsonl", "kb16a_trees_6_original_datasets.jsonl"),
         ("kb19b_fedrand_4_added_datasets.jsonl", "kb18a_trees_4_added_datasets.jsonl"))
SCORES = ["macro_f1_8cls", "macro_f1_present", "benign_fpr"]
CELL = ["ds", "alpha", "seed"]
ROWS_PER_CELL = 24
TESTED = ["fedrand", "fedrand_val", "fedrand_published_protocol", "rf_equal_soft", "rf_rc_pooling"]
XGB = ["rc_fedtree", "equal"]


def read(path):
    d = pd.read_json(path, lines=True, dtype={"alpha": object})
    d["alpha"] = d.alpha.astype(str)
    return d


def load(kb19_dir, logs):
    fr, main = [], []
    for new, old in PAIRS:
        a, b = read(kb19_dir / new), read(logs / old)
        assert a.groupby(CELL).size().eq(ROWS_PER_CELL).all(), f"{new}: incomplete cells"
        m = b[(b.part == "main_tree") & b.method.isin(XGB)]
        pa, pb = (d.groupby(CELL).partition.agg(lambda s: "|".join(sorted(set(s)))) for d in (a[a.alpha != "natural_day"], m))
        pd.testing.assert_series_equal(pa.sort_index(), pb.sort_index())  # same client partitions
        nat = b[(b.part == "natural_day") & b.method.isin(XGB)]
        fr.append(a)
        main += [m, nat]
    fr, main = pd.concat(fr, ignore_index=True), pd.concat(main, ignore_index=True)
    assert np.isfinite(fr[SCORES].to_numpy()).all() and fr[SCORES].stack().between(0, 1).all()
    assert fr[fr.alpha != "natural_day"].ds.nunique() == 10 and len(fr) == 63 * ROWS_PER_CELL, len(fr)
    return fr, main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb19", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--logs", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v5")
    a = ap.parse_args()
    fr, xgb = load(a.kb19, a.logs)
    named = fr[fr.method.isin(TESTED) & ((fr.method != "fedrand_published_protocol") | (fr.trees_per_client == 100))]
    allm = pd.concat([named, xgb], ignore_index=True)
    assert allm.groupby(CELL + ["method"]).size().max() == 1

    rows, per_ds = [], []
    for al in ("0.5", "0.1"):
        d = allm[allm.alpha == al]
        piv = d.groupby(["ds", "method"])[SCORES].mean().unstack("method")
        per_ds.append(piv.macro_f1_8cls.assign(alpha=al).reset_index())
        sd = d.groupby(["method", "seed"]).macro_f1_8cls.mean().groupby("method").std(ddof=1)
        block = []
        for m in ["rc_fedtree", "equal"] + TESTED:
            r = {"alpha": al, "method": m, **{s: piv[s][m].mean() for s in SCORES}, "seed_sd": sd[m]}
            if m in TESTED:
                diff = (piv.macro_f1_8cls.rc_fedtree - piv.macro_f1_8cls[m]).to_numpy()
                r["wilcoxon_p"], r["hodges_lehmann"], r["ci95_low"], r["ci95_high"] = wilcoxon_hl(diff)
                r["wins"], r["min_delta"] = int((diff > 0).sum()), diff.min()
            block.append(r)
        tested = [r for r in block if "wilcoxon_p" in r]
        for r, h in zip(tested, holm([r["wilcoxon_p"] for r in tested])):
            r["holm_p_within_alpha"] = h
        rows += block
    sig, per_ds = pd.DataFrame(rows), pd.concat(per_ds)
    nat = allm[allm.alpha == "natural_day"].groupby("method")[SCORES].agg(["mean", "std"])
    s = fr[fr.alpha != "natural_day"]
    s = s[s.method.isin(["fedrand", "fedrand_setting", "fedrand_published_protocol"])]
    settings = s.groupby(["protocol", "strategy", "trees_per_client", "alpha"]).macro_f1_8cls.mean().unstack("alpha")
    size = named.groupby(["alpha", "method"])[["global_trees", "nodes_total", "nodes_max_client"]].mean()

    a.out.mkdir(parents=True, exist_ok=True)
    sig.round(8).to_csv(a.out / "table_fedrand_comparison.csv", index=False)
    per_ds.round(8).to_csv(a.out / "table_fedrand_per_benchmark.csv", index=False)
    settings.round(8).to_csv(a.out / "table_fedrand_settings.csv")
    nat.columns = ["_".join(c) for c in nat.columns]
    nat.round(8).to_csv(a.out / "table_fedrand_natural_day.csv")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for t in (sig, per_ds, nat, settings, size):
            print(t.round(4).to_string(), "\n")


if __name__ == "__main__":
    main()
