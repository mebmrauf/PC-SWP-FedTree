"""
Tables and figures from the corrected rerun (KB15a, KB15b, KB15c). Every number is read from
the logs in results/metrics_v2; nothing is typed in by hand.

  python src/generate_kb15_artifacts.py
  python src/generate_kb15_artifacts.py --logs DIR --out DIR --partial   # test on incomplete logs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SCORES = ["macro_f1_8cls", "macro_f1_present", "benign_fpr"]
SOC = ["macro_f1_present", "benign_fpr", "auto_block_tpr", "total_caught_tpr", "total_esc_rate", "soc_cost",
       "n_rules", "avg_rule_len", "sketch_bytes", "teacher_query_frac"]
TREE_METHODS = ["equal", "coord_median", "trimmed_mean", "rc_fedtree", "ablation_lam1.0", "true_cyclic_xgb", "fedtree_hist_50r"]
LABEL = {
    "rc_fedtree": "RC-FedTree (1 round)", "fedtree_hist_50r": "FedTree-Hist (50 rounds)", "equal": "Equal Avg",
    "trimmed_mean": "Trimmed-Mean 20%", "coord_median": "Coord. Median", "true_cyclic_xgb": "Cyclic XGB",
    "mlp_menon_la": "MLP Menon-LA", "mlp_fedprox": "MLP FedProx", "mlp_true_fedlc": "MLP True-FedLC",
    "mlp_moon": "MLP MOON", "mlp_fedavg": "MLP FedAvg",
}
TEAL, BLUE, RED, AMBER, GREY = "#0f766e", "#2563eb", "#dc2626", "#b45309", "#64748b"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.2, "axes.titlesize": 9.2, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 6.8, "pdf.fonttype": 42,
})


def read(path):
    return pd.read_json(path, lines=True)


def ds_mean(df, by, cols):
    """Average seeds within a dataset first, then datasets, so each dataset counts once."""
    cols = [c for c in cols if c in df]
    per_ds = df.groupby(by + ["ds"], dropna=False)[cols].mean()
    out = per_ds.groupby(level=by, dropna=False).mean()
    out["n_ds"] = per_ds.groupby(level=by, dropna=False).size()
    return out


def check_complete(kb):
    main = kb[kb.part == "main_tree"]
    assert main.ds.nunique() == 10, sorted(main.ds.unique())
    n = main.groupby(["ds", "alpha", "seed", "method"]).size()
    assert len(n) == 10 * 2 * 3 * len(TREE_METHODS) and n.max() == 1, f"main_tree cells: {len(n)}"
    assert set(main.method) == set(TREE_METHODS)
    # Every method in a cell must have used the same client partition.
    assert (main.groupby(["ds", "alpha", "seed"]).partition.nunique() == 1).all()
    for part in ("byzantine", "dp_forest", "rules", "sketch_attack"):
        cells = kb[kb.part == part].groupby("ds").seed.nunique()
        assert len(cells) == 10 and (cells == 3).all(), f"{part} incomplete: {cells.to_dict()}"
        per = kb[kb.part == part].groupby(["ds", "seed"]).size()
        assert per.nunique() == 1, f"{part}: unequal rows per run {per.unique()}"
    assert kb[kb.part == "natural_day"].seed.nunique() == 3
    f1 = kb["macro_f1_8cls"].dropna()
    assert f1.between(0, 1).all() and kb["benign_fpr"].dropna().between(0, 1).all()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v4")
    ap.add_argument("--figs", type=Path, default=REPO / "figures")
    ap.add_argument("--partial", action="store_true", help="skip completeness checks")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.figs.mkdir(parents=True, exist_ok=True)

    kb = pd.concat([read(p) for p in sorted(a.logs.glob("kb15[ab]_unified_*.jsonl"))], ignore_index=True)
    if not a.partial:
        check_complete(kb)
    old = REPO / "results" / "metrics_v2"
    k13, k14b = read(old / "kb13_novelty_6ds.jsonl"), read(old / "kb14b_neural_4new.jsonl")
    nn = [k13[k13.part == "E_neural_3seed"], k14b[k14b.ds != "iotid20"]]
    if (a.logs / "kb15c_neural_iotid20.jsonl").exists():
        nn.append(read(a.logs / "kb15c_neural_iotid20.jsonl"))
    nn = pd.concat([d[["ds", "alpha", "seed", "method", "f1_8cls_raw", "fpr_raw"]] for d in nn], ignore_index=True)
    nn = nn[nn.alpha.astype(str).isin(("0.5", "0.1"))].rename(columns={"f1_8cls_raw": "macro_f1_8cls", "fpr_raw": "benign_fpr"})
    nn = nn.assign(method="mlp_" + nn.method, alpha=nn.alpha.astype(float))

    def save(df, name):
        df.round(5).to_csv(a.out / f"{name}.csv")
        print(f"\n== {name}\n{df.round(4).to_string()}")

    # ---- tables ----
    cols = ["ds", "alpha", "seed", "method", "macro_f1_8cls", "macro_f1_present", "benign_fpr"]
    main_t = kb[kb.part == "main_tree"]
    allm = pd.concat([main_t[cols], nn[[c for c in cols if c in nn]]], ignore_index=True)
    save(ds_mean(allm, ["alpha", "method"], SCORES), "table_main_by_alpha")
    per_ds = allm.pivot_table(index=["alpha", "ds"], columns="method", values="macro_f1_8cls")
    save(per_ds, "table_main_per_dataset_f1")
    comm = [c for c in main_t if c.startswith("comm_")]
    save(main_t[main_t.method == "fedtree_hist_50r"].groupby(["ds", "alpha"])[comm].mean(), "table_fedtree_hist_comm")

    byz = kb[kb.part == "byzantine"]
    save(ds_mean(byz, ["alpha", "attack", "f_adv", "agg"], SCORES), "table_byzantine")
    dp = kb[kb.part == "dp_forest"]
    save(ds_mean(dp, ["T_trees", "eps", "mode"], SCORES), "table_dp_forest")
    rules = kb[kb.part == "rules"]
    r10 = ds_mean(rules, ["method", "alpha_soc"], SOC)
    save(r10, "table_rules")
    r_fed = rules[(rules.method == "crc_rl_federated_conformal_score")]
    save(r_fed.pivot_table(index="ds", columns="alpha_soc", values="benign_fpr"), "table_rules_fpr_per_dataset")
    save(rules[rules.method == "uncertified_federated"].groupby("ds")[[c for c in rules if c.startswith("growth_")] + ["n_rules"]].mean(),
         "table_rules_growth_cost")
    sk = kb[kb.part == "sketch_attack"].copy()
    sk["l1_budget"] = sk.l1_budget.fillna(0.0)
    s10 = ds_mean(sk, ["attack", "l1_budget", "guard"], ["emp_fpr", "ab_tpr", "kept", "adv_kept", "thm4_bound"])
    save(s10, "table_sketch_attack")
    nd = kb[kb.part == "natural_day"]
    if len(nd):
        save(nd.groupby("method")[SCORES].agg(["mean", "std"]), "table_natural_day")
    for p in sorted(a.logs.glob("kb15[ab]_crc_rule_tables.json")):
        for ds, rl in json.loads(p.read_text(encoding="utf-8")).items():
            print(f"rules {ds}: n={len(rl)} json={len(json.dumps(rl))}B actions={pd.Series([r['soc_action'] for r in rl]).value_counts().to_dict()}")

    # ---- Figure 2: main comparison, one bar pair and one margin block per alpha ----
    order = allm[allm.method.isin(LABEL)].groupby("method").macro_f1_8cls.mean().sort_values().index
    m = ds_mean(allm, ["alpha", "method"], SCORES).macro_f1_8cls
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), gridspec_kw={"width_ratios": [1, 1.25]})
    y = np.arange(len(order))
    for off, al, col in ((0.2, 0.5, "#94a3b8"), (-0.2, 0.1, TEAL)):
        v = [m.get((al, k), np.nan) for k in order]
        ax1.barh(y + off, v, 0.38, color=col, label=f"alpha = {al}")
        for yi, vi in zip(y + off, v):
            ax1.text(vi + 0.006, yi, f"{vi:.3f}", va="center", fontsize=6.2)
    ax1.set_yticks(y, [LABEL[k] for k in order], fontsize=7.2)
    ax1.set_xlim(0, 0.85)
    ax1.set_xlabel("8-class Macro-F1, mean over benchmarks")
    ax1.set_title("(a) Mean score at each skew level")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2)
    comps = ["equal", "true_cyclic_xgb", "mlp_menon_la", "fedtree_hist_50r"]
    dss = sorted(per_ds.index.get_level_values("ds").unique())
    mat = np.array([[per_ds.loc[(al, d), "rc_fedtree"] - per_ds.loc[(al, d), c] if c in per_ds else np.nan
                     for al in (0.5, 0.1) for c in comps] for d in dss])
    im = ax2.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=-0.3, vmax=0.3)
    ax2.set_xticks(range(8), [f"{t}\na={al}" for al in (0.5, 0.1) for t in ("Equal", "Cyclic", "Menon-LA", "FT-Hist")], fontsize=6.4)
    ax2.set_yticks(range(len(dss)), dss, fontsize=7)
    ax2.axvline(3.5, color="white", linewidth=3)
    for i in range(mat.shape[0]):
        for j in range(8):
            ax2.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=5.9,
                     color="white" if abs(mat[i, j]) > 0.24 else "#0f172a")
    ax2.set_title("(b) RC-FedTree minus comparator")
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(a.figs / "figA2_fair_sota_pareto.pdf", bbox_inches="tight")

    # ---- Figure 3: drift (unchanged log) and the sketch stress test ----
    aci = pd.read_csv(REPO / "results" / "paper_tables_v2" / "table_online_aci_real_drift_5ds.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    x = np.arange(len(aci))
    ax1.bar(x - 0.18, aci.static_post_fpr * 100, 0.36, label="Static CRC-SOC", color=RED, alpha=0.85)
    ax1.bar(x + 0.18, aci.aci_post_fpr * 100, 0.36, label="Online ACI (step 0.005)", color=TEAL)
    ax1.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1, label="1.0% SLA")
    ax1.set_xticks(x, aci.ds, fontsize=7, rotation=12)
    ax1.set_ylabel("Post-drift benign FPR (%)")
    ax1.set_title("(a) Abrupt +0.25 drift, 5 benchmarks")
    ax1.legend()
    for direc, guard, col, ls, metric, lab in (
        ("high_blind", "rob_fcp_l1", BLUE, "-", "ab_tpr", "High-blind, L1 screen: Auto-Block TPR"),
        ("high_blind", "count_cap_only", RED, "--", "ab_tpr", "High-blind, count cap: Auto-Block TPR"),
        ("low_fpr_flood", "rob_fcp_l1", TEAL, "-", "emp_fpr", "Low-FPR flood, L1 screen: benign FPR"),
        ("low_fpr_flood", "count_cap_only", AMBER, "--", "emp_fpr", "Low-FPR flood, count cap: benign FPR"),
    ):
        s = s10.xs((direc, guard), level=("attack", "guard"))[metric] * 100
        ax2.plot(s.index, s.values, color=col, linestyle=ls, marker="o", label=lab)
    ax2.set_xlabel("Adversary L1 budget")
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) Tail-surgery stress test (2 of 15 clients, 1% SLA)")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(a.figs / "figA3_crc_soc_and_sketch_defense.pdf", bbox_inches="tight")

    # ---- Figure 5 file A4: Byzantine sweep and DP forest ----
    b = ds_mean(byz[byz.alpha == 0.1], ["attack", "f_adv", "agg"], SCORES).macro_f1_8cls
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    for agg, col, mk, lab in (("rc_fedtree_robust", TEAL, "o", "RC-FedTree, defended"), ("rc_fedtree_no_defence", BLUE, "v", "RC-FedTree, undefended"),
                              ("equal", GREY, "s", "Equal Avg"), ("trimmed_mean", AMBER, "^", "Trimmed-Mean 20%"), ("coord_median", RED, "d", "Coord. Median")):
        ax1.plot(range(4), [b[("clean", 0, agg)]] + [b[("stealth", f, agg)] for f in (1, 2, 3)], color=col, marker=mk, label=lab)
    ax1.set_xticks(range(4))
    ax1.set_xlabel("Byzantine clients f (of 15, alpha = 0.1)")
    ax1.set_ylabel("8-class Macro-F1")
    ax1.set_title("(a) Stealth attack")
    ax1.set_ylim(0, None)
    ax1.legend(loc="lower left", ncol=2)
    d = ds_mean(dp, ["T_trees", "eps", "mode"], SCORES)
    cfg = [(20, 10.0, "raw"), (20, 10.0, "recal_deployed"), (50, 10.0, "recal_deployed"), (100, 10.0, "recal_deployed"), (20, 10.0, "ablation_lam1.0")]
    cfg = [c for c in cfg if c in d.index]
    xd = np.arange(len(cfg))
    for off, metric, col, lab in ((-0.18, "macro_f1_present", TEAL, "Present-class F1"), (0.18, "benign_fpr", RED, "Benign FPR (lower is better)")):
        v = d.loc[cfg, metric].values
        ax2.bar(xd + off, v, 0.36, color=col, label=lab)
        for xi, vi in zip(xd + off, v):
            ax2.text(xi, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=6)
    short = {"raw": "raw", "recal_deployed": "lam 0.5", "ablation_lam1.0": "lam 1.0"}
    ax2.set_xticks(xd, [f"T={t}\n{short[mo]}" for t, _, mo in cfg], fontsize=6.8)
    ax2.set_ylim(0, 1.1)
    ax2.set_title("(b) DP forest, epsilon = 10")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(a.figs / "figA4_kr_distill_byz_truedp.pdf", bbox_inches="tight")

    # ---- Figure 4 file A5: rule lists and natural-day clients ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.6))
    bars = [("crc_rl_federated_conformal_score", s, f"Certified\n{s:.1%}", TEAL) for s in (0.001, 0.005, 0.01, 0.05)]
    bars += [("uncertified_federated", 0.0, "Same rules\nuncertified", AMBER), ("kr_distill_kept25", 0.0, "KR-Distill", GREY), ("direct_dt", 0.0, "Direct DT", RED)]
    v = [r10.loc[(me, s), "benign_fpr"] * 100 for me, s, _, _ in bars]
    ax1.bar(range(len(bars)), v, 0.64, color=[c for *_, c in bars])
    for i, vi in enumerate(v):
        ax1.text(i, vi + max(v) * 0.015, f"{vi:.2f}%", ha="center", fontsize=6.2)
    ax1.set_xticks(range(len(bars)), [t for _, _, t, _ in bars], fontsize=6.5)
    ax1.set_ylabel("Held-out benign FPR (%)")
    ax1.set_title("(a) Federated rule list, 10 benchmarks")
    if len(nd):
        g = nd.groupby("method")[SCORES].mean()
        mo = ["always_benign", "equal", "coord_median", "trimmed_mean", "rc_fedtree"]
        for off, metric, col, lab in ((-0.18, "macro_f1_8cls", TEAL, "8-class F1"), (0.18, "macro_f1_present", BLUE, "Present-class F1")):
            v = g.loc[mo, metric].values
            ax2.bar(np.arange(5) + off, v, 0.36, color=col, label=lab)
            for xi, vi in zip(np.arange(5) + off, v):
                ax2.text(xi, vi + 0.01, f"{vi:.3f}", ha="center", fontsize=6)
        ax2.set_xticks(range(5), ["Always\nBenign", "Equal", "Coord.\nMedian", "Trimmed\nMean", "RC-FedTree"], fontsize=7)
        ax2.set_title("(b) Capture days as clients, CSE-CIC-IDS2018")
        ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(a.figs / "figA5_crc_rulelist_and_natural_day.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
