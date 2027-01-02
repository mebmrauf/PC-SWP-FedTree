"""
Tables and figures from the KB16 rerun (KB16a-d), with FedLC taken from the KB17c/d tau search. KB18 logs
replace those of the four added benchmarks (see run_logs.py). Every number is read from the logs in
results/metrics_v2; nothing is typed in by hand.

  python src/generate_kb16_artifacts.py
  python src/generate_kb16_artifacts.py --logs DIR --out DIR --figs DIR --partial   # incomplete logs
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from per_alpha_significance import holm, wilcoxon_hl
from run_logs import check_same_splits, log_files

REPO = Path(__file__).resolve().parents[1]
SCORES = ["macro_f1_8cls", "macro_f1_present", "benign_fpr"]
SOC = ["benign_fpr", "auto_block_tpr", "total_caught_tpr", "total_esc_rate", "soc_cost", "cost_per_benign",
       "cost_per_attack", "macro_f1_present", "n_rules", "avg_rule_len", "sketch_bytes", "teacher_query_frac"]
ABL = ["ablation_weights_only", "ablation_calibration_only", "ablation_guard_off", "ablation_lam1.0", "rc_fedtree_lam_val"]
TREES = ["equal", "coord_median", "trimmed_mean", "rc_fedtree", "true_cyclic_xgb", "fedtree_hist_50r"] + ABL
NEURAL = ["mlp_fedavg", "mlp_fedprox", "mlp_menon_la", "mlp_true_fedlc", "mlp_moon"]
COMPARATORS = ["equal", "coord_median", "trimmed_mean", "true_cyclic_xgb"] + NEURAL + ["fedtree_hist_50r"]
LABEL = {
    "rc_fedtree": "RC-FedTree (1 round)", "fedtree_hist_50r": "FedTree-Hist (50 rounds)", "equal": "Equal Avg",
    "trimmed_mean": "Trimmed-Mean 20%", "coord_median": "Coord. Median", "true_cyclic_xgb": "Cyclic XGB",
    "mlp_menon_la": "MLP Menon-LA", "mlp_fedprox": "MLP FedProx", "mlp_true_fedlc": "MLP FedLC",
    "mlp_moon": "MLP MOON", "mlp_fedavg": "MLP FedAvg",
}
DS_LABEL = {"botiot": "BoT-IoT", "cicids2017": "CICIDS2017", "ciciot2023": "CICIoT2023", "csecicids2018": "CSE-CIC-IDS2018",
            "edgeiiot": "Edge-IIoTset", "iotid20": "IoTID20", "toniot_network": "ToN-IoT", "unswnb15": "UNSW-NB15",
            "wustl_iiot_2021": "WUSTL-IIoT-2021", "xiiotid": "X-IIoTID"}
MISSED_ATTACK_COST = 25.0  # cost table of the paper: (false block, missed attack, benign esc., attack esc.) = (10, 25, 1, 0.5)
# Benchmarks from the same laboratory are not independent evidence.
FAMILY = {"cicids2017": "CIC", "csecicids2018": "CIC", "ciciot2023": "CIC", "toniot_network": "UNSW", "botiot": "UNSW",
          "unswnb15": "UNSW", "xiiotid": "UNSW", "edgeiiot": "Edge-IIoTset", "wustl_iiot_2021": "WUSTL", "iotid20": "IoTID20"}
TEAL, BLUE, RED, AMBER, GREY, LIGHT = "#0f766e", "#2563eb", "#dc2626", "#b45309", "#64748b", "#94a3b8"

plt.rcParams.update({
    # Drawn at print width (7.2 in, two columns), so these are the printed sizes. Nothing is below 7 pt.
    "font.family": "DejaVu Sans", "font.size": 7.4, "axes.titlesize": 8, "axes.titleweight": "bold",
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.4,
    "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 7, "pdf.fonttype": 42,
})


def ds_mean(df, by, cols):
    """Average seeds within a dataset first, then datasets, so each dataset counts once."""
    cols = [c for c in cols if c in df]
    per_ds = df.groupby(by + ["ds"], dropna=False)[cols].mean()
    out = per_ds.groupby(level=by, dropna=False).mean()
    out["n_ds"] = per_ds.groupby(level=by, dropna=False).size()
    return out


def seed_sd(df, by, cols):
    """Standard deviation over seeds of the across-dataset mean."""
    return df.groupby(by + ["seed"])[cols].mean().groupby(level=by).std(ddof=1).add_suffix("_seed_sd")


def check_complete(kb, nn):
    main = kb[kb.part == "main_tree"]
    assert main.ds.nunique() == 10, sorted(main.ds.unique())
    n = main.groupby(["ds", "alpha", "seed", "method"]).size()
    assert len(n) == 60 * len(TREES) and n.max() == 1, f"main_tree cells: {len(n)}"
    assert set(main.method) == set(TREES)
    # Every method in a cell must have used the same client partition.
    assert (main.groupby(["ds", "alpha", "seed"]).partition.nunique() == 1).all()
    for part in ("byzantine", "dp_forest", "rules", "sketch_attack", "fed_threshold", "aci_synthetic", "lam_sweep"):
        runs = kb[kb.part == part].groupby(["ds", "seed"]).size()
        assert len(runs) == 30 and runs.nunique() == 1, f"{part}: {len(runs)} runs, rows per run {runs.unique()}"
    assert kb[kb.part == "natural_day"].seed.nunique() == 3
    assert len(kb[kb.part == "shortcut_ablation"]) == 4 * 3 * 2 * 3
    n = nn[nn.alpha != "natural_day"].groupby(["ds", "alpha", "seed", "method"]).size()
    assert len(n) == 60 * len(NEURAL) and n.max() == 1, f"neural cells: {len(n)}"
    assert len(nn[nn.alpha == "natural_day"]) == 3 * len(NEURAL)
    for d in (kb, nn):
        for c in SCORES:
            assert d[c].dropna().between(0, 1).all()


def with_tuned_fedlc(nn, logs):
    """KB16 ran FedLC with tau = 1. KB17c/d searched tau, so the comparison uses, for each dataset, skew and seed,
    the tau with the best validation score. tau = 1 is among the candidates; test scores never enter the choice."""
    t = pd.concat([pd.read_json(p, lines=True, dtype={"alpha": object}) for p in log_files(logs, ("kb17c", "kb17d"))])
    t["alpha"] = t.alpha.map(lambda v: v if v == "natural_day" else float(v))
    key = ["ds", "alpha", "seed"]
    t = t.assign(k=t[key].astype(str).agg("|".join, axis=1)).reset_index(drop=True)
    best = t.loc[t.groupby("k").val_f1_present.idxmax()].drop(columns=["k", "part", "tau", "val_f1_present"])
    old = nn[nn.method == "true_fedlc"]
    assert set(map(tuple, best[key].astype(str).values)) == set(map(tuple, old[key].astype(str).values)), "FedLC cells differ"
    return pd.concat([nn[nn.method != "true_fedlc"], best], ignore_index=True)


def significance(allm, methods):
    rows = []
    for al in (0.5, 0.1):
        piv = allm[allm.alpha == al].groupby(["ds", "method"]).macro_f1_8cls.mean().unstack()
        block = []
        for m in methods:
            d = (piv.rc_fedtree - piv[m]).to_numpy()
            assert not np.isnan(d).any(), m
            r = {"alpha": al, "comparator": m, "rc_mean": piv.rc_fedtree.mean(), "base_mean": piv[m].mean(), "mean_delta": d.mean(),
                 "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
            nz = d[np.abs(d) > 1e-12]
            if len(nz) == len(d) and len(np.unique(np.abs(d))) == len(d):
                r["wilcoxon_p"], r["hodges_lehmann"], r["ci95_low"], r["ci95_high"] = wilcoxon_hl(d)
            else:  # exact zeros or ties: no exact test
                r["wilcoxon_p"] = np.nan
            block.append(r)
        ok = [r for r in block if not np.isnan(r["wilcoxon_p"])]
        for r, h in zip(ok, holm([r["wilcoxon_p"] for r in ok]) if ok else []):
            r["holm_p_within_alpha"] = h
        rows += block
    return pd.DataFrame(rows).set_index(["alpha", "comparator"])


def leave_one_family_out(allm):
    piv = allm.groupby(["alpha", "ds", "method"]).macro_f1_8cls.mean().unstack()
    rows = {}
    for al in (0.5, 0.1):
        p = piv.loc[al]
        fam = p.index.map(FAMILY)
        assert not fam.isna().any()
        for f in [None] + sorted(set(fam)):
            q = p if f is None else p[fam != f]
            rows[(al, "none" if f is None else f)] = {"n_ds": len(q), **{m: (q.rc_fedtree - q[m]).mean() for m in COMPARATORS if m in q}}
        # One vote per laboratory.
        g = p.sub(p.rc_fedtree, axis=0).mul(-1).groupby(fam).mean().mean()
        rows[(al, "family_mean")] = {"n_ds": len(set(fam)), **{m: g[m] for m in COMPARATORS if m in g}}
    return pd.DataFrame(rows).T


def bar_labels(ax, xs, vs, fmt="{:.3f}", dy=0.01, fs=7):
    for x, v in zip(xs, vs):
        if not np.isnan(v):
            ax.text(x, v + dy, fmt.format(v), ha="center", fontsize=fs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", type=Path, default=REPO / "results" / "metrics_v2")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "paper_tables_v5")
    ap.add_argument("--figs", type=Path, default=REPO / "figures")
    ap.add_argument("--partial", action="store_true", help="skip completeness checks and the paired tests")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.figs.mkdir(parents=True, exist_ok=True)

    def load(*tags):
        ps = log_files(a.logs, tags)
        return pd.concat([pd.read_json(p, lines=True, dtype={"eps": str, "alpha": object}) for p in ps], ignore_index=True)

    kb = load("kb16a", "kb16b")
    kb["alpha"] = kb.alpha.astype(float)
    kb["eps"] = kb.eps.map(lambda v: "inf" if str(v).startswith("inf") else v)
    nn = load("kb16c", "kb16d")
    nn_adj = nn.copy()  # also holds the scores after post-hoc prior adjustment (tau = 0.5); FedLC here has tau = 1
    if log_files(a.logs, ("kb17c", "kb17d")):
        nn = with_tuned_fedlc(nn, a.logs)
    nn = nn.rename(columns={"f1_8cls_raw": "macro_f1_8cls", "f1_present_raw": "macro_f1_present", "fpr_raw": "benign_fpr"})
    nn["method"] = "mlp_" + nn.method
    nn["alpha"] = nn.alpha.map(lambda v: v if v == "natural_day" else float(v))
    if not a.partial:
        check_complete(kb, nn)
        print("identical splits checked in:", check_same_splits(a.logs))

    def save(df, name):
        df.round(5).to_csv(a.out / f"{name}.csv")
        print(f"\n== {name}\n{df.round(4).to_string()}")

    # ---- main comparison ----
    cols = ["ds", "alpha", "seed", "method"] + SCORES
    nn_dir = nn[nn.alpha != "natural_day"]
    allm = pd.concat([kb[kb.part == "main_tree"][cols], nn_dir[cols]], ignore_index=True)
    allm["alpha"] = allm.alpha.astype(float)
    save(ds_mean(allm, ["alpha", "method"], SCORES).join(seed_sd(allm, ["alpha", "method"], SCORES)), "table_main_by_alpha")
    f1_ds = allm.pivot_table(index=["alpha", "ds"], columns="method", values="macro_f1_8cls")
    save(f1_ds, "table_main_per_dataset_f1")
    save(allm.pivot_table(index=["alpha", "ds"], columns="method", values="benign_fpr"), "table_main_per_dataset_fpr")
    mt = kb[kb.part == "main_tree"]
    comm = [c for c in mt if c.startswith("comm_")]
    save(mt[mt.method == "fedtree_hist_50r"].groupby(["ds", "alpha"])[comm].mean(), "table_fedtree_hist_comm")
    save(mt[mt.method == "rc_fedtree_lam_val"].pivot_table(index=["alpha", "ds"], columns="seed", values="lam"), "table_lam_selected")
    if not a.partial:
        save(significance(allm, COMPARATORS), "table_significance")
        save(significance(allm, ABL), "table_significance_ablation")
        save(leave_one_family_out(allm), "table_leave_one_family_out")
    lam = ds_mean(kb[kb.part == "lam_sweep"], ["alpha", "lam"], SCORES + ["val_f1_present"])
    save(lam, "table_lam_sweep")
    sc = kb[kb.part == "shortcut_ablation"]
    if len(sc):
        full = allm[allm.ds.isin(sc.ds.unique()) & allm.method.isin(sc.method.unique())]
        key = ["alpha", "ds", "method"]
        save(sc.groupby(key)[SCORES].mean().join(full.groupby(key)[SCORES].mean(), rsuffix="_all_features"), "table_shortcut_ablation")

    # ---- Byzantine clients, private forest ----
    byz = kb[kb.part == "byzantine"]
    save(ds_mean(byz, ["alpha", "attack", "f_adv", "agg"], SCORES), "table_byzantine")
    dp = kb[kb.part == "dp_forest"]
    dps = ds_mean(dp, ["scaling", "T_trees", "eps", "mode"], SCORES)
    save(dps, "table_dp_forest")
    save(dp[dp["mode"] == "recal_deployed"].pivot_table(index="ds", columns=["scaling", "T_trees", "eps"], values="benign_fpr"), "table_dp_fpr_per_dataset")

    # ---- rules, thresholds, sketches, drift ----
    rules = kb[kb.part == "rules"]
    r10 = ds_mean(rules, ["method", "alpha_soc"], SOC)
    esc = r10.loc[("escalate_all", 0.0)]
    r10["cost_minus_escalate_all"] = r10.soc_cost - esc.soc_cost
    # Attack share at which a policy costs the same as escalating everything (cost linear in prevalence).
    db, da = r10.cost_per_benign - esc.cost_per_benign, r10.cost_per_attack - esc.cost_per_attack
    r10["breakeven_attack_share"] = np.where((da > 0) & (db < 0), -db / (da - db), np.nan)
    per = rules.groupby(["method", "alpha_soc", "ds"]).soc_cost.mean().unstack()
    r10["n_ds_cheaper_than_escalate_all"] = (per < per.loc[("escalate_all", 0.0)] - 1e-12).sum(axis=1)
    save(r10, "table_rules")
    # Same policies at the 1% target when attacks are a given share of traffic: cost is linear in that share.
    share = {}
    for meth, asoc in (("escalate_all", 0.0), ("crc_rl_federated_conformal_score", 0.01), ("cost_aware_federated", 0.01),
                       ("hybrid_split_alpha", 0.01), ("teacher_crc_soc", 0.01)):
        c = rules[(rules.method == meth) & (rules.alpha_soc == asoc)].groupby("ds")[["cost_per_benign", "cost_per_attack"]].mean()
        for q in (0.001, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75):
            share[(meth, q)] = (1 - q) * c.cost_per_benign + q * c.cost_per_attack
            share[("clear_all", q)] = pd.Series(q * MISSED_ATTACK_COST, index=c.index)  # blocks and escalates nothing
    share = pd.DataFrame(share).T
    share.index.names = ["method", "attack_share"]
    esc_share = share.xs("escalate_all").reindex(share.index.get_level_values("attack_share")).set_axis(share.index)
    clr_share = share.xs("clear_all").reindex(share.index.get_level_values("attack_share")).set_axis(share.index)
    save(pd.DataFrame({"mean_cost": share.mean(axis=1), "n_ds_cheaper_than_escalate_all": (share < esc_share - 1e-12).sum(axis=1),
                       "n_ds_cheaper_than_clear_all": (share < clr_share - 1e-12).sum(axis=1)}).join(share),
         "table_cost_by_attack_share")
    for meth in ("crc_rl_federated_conformal_score", "cost_aware_federated", "hybrid_split_alpha", "teacher_crc_soc"):
        r = r10.loc[(meth, 0.01)]
        low = r.cost_per_benign / (r.cost_per_benign + MISSED_ATTACK_COST - r.cost_per_attack)
        print(f"{meth} (1%): cheaper on average than clearing everything above an attack share of {low:.4f}")
    ca, ce = (r10.loc[(m, 0.01)] for m in ("cost_aware_federated", "crc_rl_federated_conformal_score"))
    gb, ga = ca.cost_per_benign - ce.cost_per_benign, ce.cost_per_attack - ca.cost_per_attack
    print("cost-aware is cheaper than the certified list above an attack share of", round(gb / (gb + ga), 4))
    cr = rules[(rules.method == "crc_rl_federated_conformal_score") & (rules.alpha_soc > 0)]
    save(cr.pivot_table(index="ds", columns=["alpha_soc", "seed"], values="auto_block_tpr"), "table_rules_block_rate_by_seed")
    miss = rules.assign(missed=1 - rules.total_caught_tpr).query("alpha_soc == 0.01").groupby("method").missed
    save(pd.DataFrame({"mean": miss.mean(), "max": miss.max(), "runs_above_5pct": miss.apply(lambda v: int((v > 0.05).sum())), "runs": miss.size()}),
         "table_rules_missed_attacks")
    per_fpr = cr.groupby(["alpha_soc", "ds"]).benign_fpr.mean().unstack()
    save(pd.DataFrame({"all": per_fpr.mean(axis=1), "without_botiot": per_fpr.drop(columns="botiot", errors="ignore").mean(axis=1)}),
         "table_rules_fpr_without_botiot")
    save(cr.groupby("alpha_soc").auto_block_tpr.agg(runs="size", runs_blocking_nothing=lambda v: (v == 0).sum()), "table_rules_empty_runs")
    for meth in ("crc_rl_federated_conformal_score", "cost_aware_federated", "hybrid_rules_teacher", "teacher_crc_soc"):
        save(rules[rules.method == meth].pivot_table(index="ds", columns="alpha_soc", values=["benign_fpr", "auto_block_tpr", "soc_cost"]), f"table_rules_per_dataset_{meth}")
    g = [c for c in rules if c.startswith("growth_")]
    save(rules[rules.method == "uncertified_federated"].groupby("ds")[g + ["n_rules"]].mean(), "table_rules_growth_cost")
    ft = kb[kb.part == "fed_threshold"]
    fts = ds_mean(ft, ["alpha_soc", "method"], ["emp_fpr", "ab_tpr", "nominal_coverage"])
    fts["max_ds_fpr"] = ft.groupby(["alpha_soc", "method", "ds"]).emp_fpr.mean().groupby(level=[0, 1]).max()
    save(fts, "table_fed_threshold")
    sk = kb[kb.part == "sketch_attack"].copy()
    sk["l1_budget"] = sk.l1_budget.fillna(0.0)
    s10 = ds_mean(sk, ["attack", "l1_budget", "guard"], ["emp_fpr", "ab_tpr", "kept", "adv_kept", "thm4_bound"])
    save(s10, "table_sketch_attack")
    cap = sk[sk.guard == "count_cap_only"]
    over = cap.assign(exceeds=cap.emp_fpr > cap.thm4_bound).groupby(["attack", "l1_budget"]).agg(
        exceeds=("exceeds", "sum"), runs=("exceeds", "size"), mean_fpr=("emp_fpr", "mean"), mean_bound=("thm4_bound", "mean"))
    save(over, "table_theorem4_check")
    aci = kb[kb.part == "aci_synthetic"]
    acols = ["static_fpr_pre", "static_fpr_post", "aci_fpr_pre", "aci_fpr_post", "static_ab_tpr", "aci_ab_tpr_mean", "aci_ab_tpr_end"]
    save(ds_mean(aci, ["shift"], acols), "table_aci_synthetic")
    save(aci.groupby(["shift", "ds"])[acols].mean(), "table_aci_synthetic_per_dataset")

    # ---- natural-day clients ----
    nd = pd.concat([kb[kb.part == "natural_day"][["seed", "method"] + SCORES], nn[nn.alpha == "natural_day"][["seed", "method"] + SCORES]])
    if len(nd):
        save(nd.groupby("method")[SCORES].agg(["mean", "std"]), "table_natural_day")
    adj = nn_adj.assign(alpha=nn_adj.alpha.astype(str)).groupby(["alpha", "method", "seed"])[
        ["f1_8cls_raw", "f1_8cls_menon05", "fpr_raw", "fpr_menon05"]].mean().groupby(level=[0, 1])
    save(adj.mean().join(adj.std(ddof=1).add_suffix("_seed_sd")), "table_neural_prior_adjusted")
    for p in log_files(a.logs, ("kb16a", "kb16b"), "_rule_tables.json"):
        for ds, rl in json.loads(p.read_text(encoding="utf-8")).items():
            print(f"rules {ds}: n={len(rl)} actions={pd.Series([r['soc_action'] for r in rl]).value_counts().to_dict()}")

    # ---- Figure: main comparison ----
    # Comparators from other logs: FedRand tuned on validation rows (KB19), XGBoost on pooled rows (KB17a, KB18b),
    # FedKT and XGBoost on the labelled validation rows (KB21).
    extra = []
    fr = load("kb19a", "kb19b")
    fr = fr[(fr.method == "fedrand_val") & (fr.alpha.astype(str) != "natural_day")]
    extra.append(fr.assign(method="fedrand_val", alpha=fr.alpha.astype(float)))
    px = load("kb17a", "kb18b")
    px = px[(px.part == "centralized") & (px.method == "xgboost_100")]
    extra += [px.assign(method="pooled_xgboost", alpha=al) for al in (0.5, 0.1)]
    kt = pd.concat([pd.read_json(p, lines=True, dtype={"alpha": object}) for p in sorted(a.logs.glob("kb21?_fedkt_*.jsonl"))], ignore_index=True)
    kt = kt[kt.method.isin(["fedkt", "public_rows_with_labels"]) & (kt.alpha.astype(str) != "natural_day")]
    extra.append(kt.assign(alpha=kt.alpha.astype(float)))
    keys = ["ds", "alpha", "seed", "method"] + SCORES
    bars = pd.concat([allm[keys]] + [e[keys] for e in extra], ignore_index=True)
    label = LABEL | {"fedrand_val": "FedRand, tuned", "fedkt": "FedKT", "pooled_xgboost": "XGBoost, pooled rows",
                     "public_rows_with_labels": "XGBoost, labelled val. rows", "fedtree_hist_50r": "FedTree-Hist, pooled rows"}
    assert bars[bars.method.isin(label)].groupby(["method", "alpha"]).size().eq(30).all()
    order = bars[bars.method.isin(label)].groupby("method").macro_f1_8cls.mean().sort_values().index
    m = ds_mean(bars, ["alpha", "method"], SCORES)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    y = np.arange(len(order))
    for off, al, col in ((0.25, 0.5, LIGHT), (-0.25, 0.1, TEAL)):
        v = np.array([m.macro_f1_8cls.get((al, k), np.nan) for k in order])
        ax1.barh(y + off, v, 0.46, color=col, label=f"alpha = {al}")
        for yi, vi in zip(y + off, v):
            if not np.isnan(vi):
                ax1.text(vi + 0.006, yi, f"{vi:.3f}", va="center", fontsize=7)
    ax1.set_yticks(y, [label[k] for k in order])
    ax1.set_xlim(0, 0.9)
    ax1.set_xlabel("8-class Macro-F1, mean over benchmarks")
    ax1.set_title("(a) Mean score at each skew level")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.3, -0.11), ncol=2)
    comps = ["equal", "true_cyclic_xgb", "mlp_menon_la", "fedtree_hist_50r"]
    dss = sorted(f1_ds.index.get_level_values("ds").unique())
    cell = lambda al, d, c: f1_ds.loc[(al, d), "rc_fedtree"] - f1_ds.loc[(al, d), c] if c in f1_ds and (al, d) in f1_ds.index else np.nan
    mat = np.array([[cell(al, d, c) for al in (0.5, 0.1) for c in comps] for d in dss])
    ax2.imshow(mat, aspect="auto", cmap="RdBu", vmin=-0.3, vmax=0.3)
    ax2.set_xticks(range(8), ["Equal Avg", "Cyclic XGB", "Menon-LA", "FedTree-Hist"] * 2, rotation=40, ha="right", rotation_mode="anchor")
    for xm, al in ((1.5, 0.5), (5.5, 0.1)):
        ax2.text(xm, -0.62, f"alpha = {al}", ha="center", va="bottom")
    ax2.set_yticks(range(len(dss)), [DS_LABEL[k] for k in dss])
    ax2.axvline(3.5, color="white", linewidth=3)
    for i in range(mat.shape[0]):
        for j in range(8):
            if not np.isnan(mat[i, j]):
                ax2.text(j, i, f"{100 * mat[i, j]:+.1f}", ha="center", va="center", fontsize=7, color="white" if abs(mat[i, j]) > 0.2 else "#0f172a")
    ax2.set_title("(b) RC-FedTree minus comparator, F1 points", pad=16)
    fig.tight_layout()
    fig.savefig(a.figs / "figA2_fair_sota_pareto.pdf", bbox_inches="tight")

    # ---- Figure: synthetic drift (false alarms and detection) and the sketch stress test ----
    d = ds_mean(aci[aci["shift"] > 0], ["ds"], acols) if aci.ds.nunique() == 1 else aci[aci["shift"] > 0].groupby("ds")[acols].mean()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.5))
    x = np.arange(len(d))
    ax1.bar(x - 0.2, d.static_ab_tpr * 100, 0.4, color=LIGHT, label="Attacks blocked, static")
    ax1.bar(x + 0.2, d.aci_ab_tpr_end * 100, 0.4, color=TEAL, label="Attacks blocked, ACI (stream end)")
    ax1.plot(x - 0.2, d.static_fpr_post * 100, "v", color=RED, label="Benign FPR, static")
    ax1.plot(x + 0.2, d.aci_fpr_post * 100, "o", color=AMBER, label="Benign FPR, ACI")
    ax1.set_xticks(x, [DS_LABEL[k] for k in d.index], rotation=45, ha="right", rotation_mode="anchor")
    ax1.set_ylabel("Rate (%)")
    ax1.set_ylim(0, 104)
    ax1.set_yticks(range(0, 101, 20))
    ax1.set_title("(a) Synthetic +0.25 score shift")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.57), ncol=2, columnspacing=1, handletextpad=0.4)
    for direc, guard, col, ls, metric, lab in (
        ("high_blind", "none", "#7c3aed", "-.", "ab_tpr", "High-tail attack, no guard: Auto-Block TPR"),
        ("high_blind", "count_cap_only", RED, "--", "ab_tpr", "High-tail attack, count cap: Auto-Block TPR"),
        ("high_blind", "l1_median", BLUE, "-", "ab_tpr", "High-tail attack, L1 screen: Auto-Block TPR"),
        ("high_blind", "rob_fcp", GREY, ":", "ab_tpr", "High-tail attack, Rob-FCP: Auto-Block TPR"),
        ("low_fpr_flood", "count_cap_only", AMBER, "--", "emp_fpr", "Low-tail attack, count cap: benign FPR"),
        ("low_fpr_flood", "rob_fcp", TEAL, ":", "emp_fpr", "Low-tail attack, Rob-FCP: benign FPR"),
    ):
        s = s10.xs((direc, guard), level=("attack", "guard"))[metric] * 100
        ax2.plot(s.index, s.values, color=col, linestyle=ls, marker="o", markersize=4, label=lab)
    liar = pd.concat([pd.read_csv(f) for f in sorted(a.logs.glob("kb23*_thresholds.csv"))])
    liar = liar[(liar.system == "ensemble") & (liar.method == "ours") & (liar.f == 2) & (liar.alpha.astype(str) == "0.5")]
    assert len(liar) == 30, len(liar)
    ax2.axhline(liar.groupby("ds").tpr_blind_sizes.mean().mean() * 100, color="#0f172a", linewidth=1.6, label="Theorem 6, worst 2 liars, false sizes: Auto-Block TPR")
    ax2.set_ylim(0, 104)
    ax2.set_xlabel("Adversary L1 budget")
    ax2.set_ylabel("Rate (%)")
    ax2.set_title("(b) Poisoned calibration sketches (2 of 15 clients)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.45, -0.27))
    fig.tight_layout()
    fig.savefig(a.figs / "figA3_crc_soc_and_sketch_defense.pdf", bbox_inches="tight")

    # ---- Figure: Byzantine sweep and DP forest ----
    b = ds_mean(byz[byz.alpha == 0.1], ["attack", "f_adv", "agg"], SCORES).macro_f1_8cls
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for agg, col, mk, lab in (("rc_fedtree_robust", TEAL, "o", "RC-FedTree, defended"), ("rc_fedtree_no_defence", BLUE, "v", "RC-FedTree, undefended"),
                              ("equal", GREY, "s", "Equal Avg"), ("trimmed_mean", AMBER, "^", "Trimmed-Mean 20%"), ("coord_median", RED, "d", "Coord. Median")):
        ax1.plot(range(4), [b[("clean", 0, agg)]] + [b[("stealth", f, agg)] for f in (1, 2, 3)], color=col, marker=mk, label=lab)
    ax1.set_xticks(range(4))
    ax1.set_xlabel("Byzantine clients f (of 15, alpha = 0.1)")
    ax1.set_ylabel("8-class Macro-F1")
    ax1.set_title("(a) Stealth attack")
    ax1.set_ylim(0, None)
    ax1.legend(loc="lower left")
    cfg = [("public_signed_log", 20, "0.5"), ("public_signed_log", 20, "2.0"), ("public_signed_log", 20, "10.0"), ("public_signed_log", 20, "inf"),
           ("public_signed_log", 100, "inf"), ("train_fit_nonprivate", 100, "inf")]
    norm = dps.reset_index()
    norm["eps"] = norm.eps.map(lambda v: "inf" if v == "inf" else str(float(v)))
    norm = norm.set_index(["mode", "scaling", "T_trees", "eps"])
    xd = np.arange(len(cfg))
    for off, mode, col, mk, lab in ((-0.2, "recal_deployed", TEAL, "o", "0.5"), (0.2, "ablation_lam1.0", BLUE, "D", "1")):
        ok = [i for i, c in enumerate(cfg) if (mode, *c) in norm.index]
        rows = norm.loc[[(mode, *cfg[i]) for i in ok]]
        ax2.bar(xd[ok] + off, rows.macro_f1_present, 0.38, color=col, label=f"Present-class F1, $\\lambda$={lab}")
        bar_labels(ax2, xd[ok] + off, rows.macro_f1_present.to_numpy(), "{:.2f}", 0.012, 7)
        ax2.plot(xd[ok] + off, rows.benign_fpr, mk, color=RED, markersize=5, label=f"Benign FPR, $\\lambda$={lab}")
    ax2.set_xticks(xd, [f"T={int(t)}\n$\\varepsilon$=" + ("$\\infty$" if e == "inf" else f"{float(e):g}") + ("\nfitted\nscaler" if s == "train_fit_nonprivate" else "")
                        for s, t, e in cfg])
    ax2.set_ylim(0, 1.42)
    ax2.set_yticks(np.arange(0, 1.01, 0.2))
    ax2.set_title("(b) DP forest with prior recalibration")
    ax2.legend(loc="upper center", ncol=2, columnspacing=1, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(a.figs / "figA4_kr_distill_byz_truedp.pdf", bbox_inches="tight")

    # ---- Figure: rule-list cost against escalate-all, natural-day clients ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.9))
    bars = [("escalate_all", 0.0, "Escalate all", GREY), ("uncertified_federated", 0.0, "Rules, uncertified", AMBER),
            ("crc_rl_federated_conformal_score", 0.01, "Certified rules", TEAL), ("cost_aware_federated", 0.01, "Certified, cost-aware", TEAL),
            ("hybrid_split_alpha", 0.01, "Rules + ensemble", BLUE), ("teacher_crc_soc", 0.01, "Ensemble only", BLUE)]
    v = [r10.loc[(me, s), "soc_cost"] for me, s, _, _ in bars]
    w = [0.95 * r10.loc[(me, s), "cost_per_benign"] + 0.05 * r10.loc[(me, s), "cost_per_attack"] for me, s, _, _ in bars]
    yb = np.arange(len(bars))[::-1]
    for off, vals, col, lab in ((0.2, v, LIGHT, "Test sets (55% attacks)"), (-0.2, w, TEAL, "5% attacks")):
        ax1.barh(yb + off, vals, 0.4, color=col, label=lab)
        for yi, vi in zip(yb + off, vals):
            ax1.text(vi + 0.02, yi, f"{vi:.2f}", va="center", fontsize=7)
    ax1.set_xlim(0, max(v + w) * 1.15)
    ax1.set_yticks(yb, [t + f"\nFPR {r10.loc[(me, s), 'benign_fpr']:.1%}" for me, s, t, _ in bars])
    ax1.legend(loc="upper center", bbox_to_anchor=(0.35, -0.12), ncol=2, columnspacing=1)
    ax1.set_xlabel("Mean SOC cost per flow")
    ax1.set_title("(a) Cost at the 1% target")
    if len(nd):
        g = nd.groupby("method")[SCORES].mean()
        ap = nn_adj[(nn_adj.alpha.astype(str) == "natural_day") & (nn_adj.method == "fedprox")]
        # Only the 8-class score is logged after adjustment; 6 of the 8 classes occur in this benchmark.
        g.loc["fedprox_adj"] = [ap.f1_8cls_menon05.mean(), ap.f1_8cls_menon05.mean() * 8 / 6, ap.fpr_menon05.mean()]
        mo = [k for k in ["always_benign", "equal", "coord_median", "trimmed_mean", "true_cyclic_xgb", "mlp_fedavg", "mlp_fedprox", "fedprox_adj", "mlp_menon_la", "mlp_true_fedlc", "mlp_moon",
                          "ablation_weights_only", "rc_fedtree", "fedtree_hist_50r"] if k in g.index]
        nm = {**LABEL, "fedprox_adj": "FedProx, prior adj.", "always_benign": "Always Benign", "ablation_weights_only": "Weights only", "rc_fedtree": "RC-FedTree", "fedtree_hist_50r": "FedTree-Hist"}
        yb = np.arange(len(mo))[::-1]
        v = g.loc[mo]
        ax2.barh(yb, v.macro_f1_present, 0.7, color=TEAL)
        for yi, f1, fpr in zip(yb, v.macro_f1_present, v.benign_fpr):
            ax2.text(f1 + 0.01, yi, f"{f1:.2f} ({fpr:.1%})", va="center", fontsize=7)
        ax2.set_yticks(yb, [nm[k] for k in mo])
        ax2.set_xlim(0, 1.15)
        ax2.set_xticks(np.arange(0, 1.01, 0.2))
        ax2.set_xlabel("Present-class F1 (benign FPR in brackets)")
        ax2.set_title("(b) Capture days as clients")
    fig.tight_layout()
    fig.savefig(a.figs / "figA5_crc_rulelist_and_natural_day.pdf", bbox_inches="tight")


if __name__ == "__main__":
    main()
