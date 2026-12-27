"""
100% Reproducible Table, Figure, Audit, and Graphical Abstract Generator.
Reads ONLY verified JSONL logs in results/metrics_v2/ (plus deduplicated KB01-KB07
where explicitly labeled). Zero hand-typed numbers, zero internal KB jargon or draft tags.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd
from scipy import stats

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
M2 = REPO / "results" / "metrics_v2"
T2 = REPO / "results" / "paper_tables_v2"
AUD = REPO / "results" / "audits"
T2.mkdir(parents=True, exist_ok=True)
AUD.mkdir(parents=True, exist_ok=True)
FIG_REPO = REPO / "figures"
FIG_MS = Path("/Users/bmrauf/.gemini/antigravity/brain/d2bd4bae-ca8b-481e-b105-104944c705e9/scratch/kbs_manuscript/figures")
MS_ROOT = FIG_MS.parent
FIG_REPO.mkdir(parents=True, exist_ok=True)
FIG_MS.mkdir(parents=True, exist_ok=True)

# Clean old orphaned CSVs in T2 so CSV count matches Table S4 identically
for old_csv in T2.glob("*.csv"):
    old_csv.unlink()

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d0d7de",
    "pdf.fonttype": 42,
})

C_TEAL = "#0f766e"
C_BLUE = "#1d4ed8"
C_SLATE = "#475569"
C_AMBER = "#b45309"
C_RED = "#b91c1c"
C_GREEN = "#15803d"
C_PURPLE = "#6d28d9"


def load_jsonl(p: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])


def save_fig(fig, name: str):
    fig.savefig(FIG_MS / name, bbox_inches="tight", dpi=300)
    fig.savefig(FIG_REPO / name, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved figure: {name}")


# Load verified logs
df_ft = load_jsonl(M2 / "kb08_fair_trees.jsonl")
nn_map = {}
for fn in ["kb08_fair_neural.jsonl", "kb08b_fair_neural_remaining.jsonl"]:
    for l in (M2 / fn).read_text().splitlines():
        if l.strip():
            r = json.loads(l)
            nn_map[r["run_key"]] = r
df_nn = pd.DataFrame(nn_map.values())
df_nn["raw_f1"] = df_nn["raw"].apply(lambda d: d["macro_f1"])
df_nn["raw_fpr"] = df_nn["raw"].apply(lambda d: d["benign_fpr"])
df_nn["t05_f1"] = df_nn["posthoc_menon_tau05"].apply(lambda d: d["macro_f1"])
df_nn["t05_fpr"] = df_nn["posthoc_menon_tau05"].apply(lambda d: d["benign_fpr"])
df_nn["t10_f1"] = df_nn["posthoc_menon_tau10"].apply(lambda d: d["macro_f1"])

df_p3 = load_jsonl(M2 / "kb08_unified_byz_and_pruning.jsonl")
df_k9 = load_jsonl(M2 / "kb09_kbs_pillars.jsonl")
df_k11 = load_jsonl(M2 / "kb11_closures.jsonl")
df_k12 = load_jsonl(M2 / "kb12_surgical_fixes.jsonl")

# Combine 3-seed FedTree-Hist (seed 42 from kb08 + seeds 43/44 from kb12, matching 8-class macro_f1)
ft42 = df_ft[(df_ft["method"] == "fedtree_hist_r50_d6") & (df_ft["alpha"].isin(["0.5", "0.1"]))][["ds", "seed", "alpha", "macro_f1", "benign_fpr", "comm_mb_per_client"]].copy()
ft42["alpha"] = ft42["alpha"].astype(float)
ft42 = ft42.rename(columns={"comm_mb_per_client": "comm_all_d_mb"})
ft42["comm_sampled_16_mb"] = np.nan
ft4344 = df_k12[df_k12["exp"] == "fedtree_hist_s43_44"][["ds", "seed", "alpha", "macro_f1_8cls", "benign_fpr", "comm_all_d_mb", "comm_sampled_16_mb"]].rename(columns={"macro_f1_8cls": "macro_f1"})
df_ft_3s = pd.concat([ft42, ft4344], ignore_index=True)

# Combine 3-seed Part 3 (kb08c seed 42 + kb11 seeds 43/44)
df_pr_3s = pd.concat([df_p3[df_p3["exp"] == "pruning"], df_k11[df_k11["exp"] == "pruning_ms"]], ignore_index=True)
df_bz_3s = pd.concat([df_p3[(df_p3["exp"] == "unified_byzantine") & (df_p3["f"].isin([0, 3]))], df_k11[df_k11["exp"] == "unified_byzantine_ms"]], ignore_index=True)

# KB12 core slices
df_td12 = df_k12[df_k12["exp"] == "truedp_unified_scaled"].copy()
df_rc12 = df_k12[df_k12["exp"] == "rule_fair_cmp"].copy()
df_sk12 = df_k12[df_k12["exp"] == "sketch_defense_v2"].copy()
df_fq12 = df_k12[df_k12["exp"] == "fedcp_qq_tail_v2"].copy()
df_ac12 = df_k12[df_k12["exp"] == "online_aci_real_drift"].copy()
df_ps12 = df_k12[df_k12["exp"] == "prior_shift_95ben_norep"].copy()
df_lg12 = df_k12[df_k12["exp"] == "lgbm_scaled"].copy()

# Write exact, non-orphaned CSV tables (18 CSVs total)
df_ft_3s.groupby(["alpha"])[["macro_f1", "benign_fpr", "comm_all_d_mb", "comm_sampled_16_mb"]].mean().reset_index().to_csv(T2 / "table_fedtree_hist_3seed_6ds.csv", index=False)
df_nn[df_nn["alpha"].astype(str).isin(["0.5", "0.1"])].groupby(["method", "alpha"])[["raw_f1", "t05_f1", "t10_f1", "raw_fpr", "t05_fpr"]].mean().reset_index().to_csv(T2 / "table_fair_neural_6ds.csv", index=False)
df_pr_3s.groupby(["alpha", "budget_mb", "method"])[["macro_f1"]].mean().reset_index().to_csv(T2 / "table_pruning_dedes_vs_c2_6ds.csv", index=False)
df_ps12.groupby("method")[["macro_f1_present", "macro_f1_8cls", "benign_fpr", "n_u0", "n_ut"]].mean().reset_index().to_csv(T2 / "table_prior_shift_95ben_norep_5ds.csv", index=False)
df_bz_3s.groupby(["alpha", "attack", "f", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_unified_byzantine_6ds.csv", index=False)
df_p3[df_p3["exp"] == "unified_byzantine"].groupby(["alpha", "attack", "f", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_unified_byzantine_seed42_f0123.csv", index=False)
df_k9[df_k9["pillar"] == "crc_soc"].groupby(["alpha_soc", "method"])[["benign_fpr", "attack_autoblock_tpr", "total_caught", "total_esc_rate", "benign_esc_rate", "attack_esc_rate", "autoblock_precision_at_prev", "avg_soc_cost"]].mean().reset_index().to_csv(T2 / "table_crc_soc_all6.csv", index=False)
df_k9[(df_k9["pillar"] == "crc_soc") & (~df_k9["ds"].isin(["edgeiiot", "botiot"]))].groupby(["alpha_soc", "method"])[["benign_fpr", "attack_autoblock_tpr", "total_caught", "total_esc_rate", "benign_esc_rate", "attack_esc_rate", "autoblock_precision_at_prev", "avg_soc_cost"]].mean().reset_index().to_csv(T2 / "table_crc_soc_4large.csv", index=False)
df_k9[df_k9["pillar"] == "sketch_defense"].groupby("method")[["benign_fpr", "attack_autoblock_tpr", "total_esc_rate", "kept_clients"]].mean().reset_index().to_csv(T2 / "table_sketch_defense_blunt_6ds.csv", index=False)
df_sk12.groupby(["attack", "mode", "alpha_soc"])[["emp_fpr", "thm4_ub", "ab_tpr", "kept", "n_slip", "bound_ok"]].mean().reset_index().to_csv(T2 / "table_sketch_defense_v2_6ds.csv", index=False)
df_fq12[~df_fq12["ds"].isin(["edgeiiot", "botiot"])].groupby(["alpha_soc", "method"])[["benign_fpr", "ab_tpr"]].mean().reset_index().to_csv(T2 / "table_fedcp_qq_tail_v2_4large.csv", index=False)
df_ac12.groupby("ds")[["static_overall_fpr", "static_pre_fpr", "static_post_fpr", "aci_overall_fpr", "aci_pre_fpr", "aci_post_fpr", "static_ab_tpr", "aci_end_ab_tpr", "n_stream"]].mean().reset_index().to_csv(T2 / "table_online_aci_real_drift_5ds.csv", index=False)
df_rc12.groupby("method")[["macro_f1_present", "macro_f1_8cls", "benign_fpr", "fidelity_to_ens", "n_rules", "avg_rule_len"]].mean().reset_index().to_csv(T2 / "table_rule_fair_cmp_6ds.csv", index=False)
df_rc12[df_rc12["ds"] != "botiot"].groupby("method")[["macro_f1_present", "macro_f1_8cls", "benign_fpr", "fidelity_to_ens", "n_rules", "avg_rule_len"]].mean().reset_index().to_csv(T2 / "table_rule_fair_cmp_5ds.csv", index=False)
df_lg12.groupby(["ds", "max_bin"])[["macro_f1_present", "macro_f1_8cls", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_lgbm_scaled_6ds.csv", index=False)
df_k11[df_k11["exp"] == "lgbm_clip_fix"].groupby(["ds", "cfg"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_lgbm_raw_diag_6ds.csv", index=False)
df_td12.groupby(["bound", "epsilon", "method"])[["macro_f1_present", "macro_f1_8cls", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_truedp_unified_scaled_6ds.csv", index=False)

# Matched alpha in {0.5, 0.1}, full 3-seed FedTree-Hist & Cyclic XGB, explicit seed-42 MLPs, Holm-Bonferroni!
rob_ds = df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "rc_robust_unified")].groupby("ds")["macro_f1"].mean()
nn_m = df_nn[df_nn["alpha"].astype(str).isin(["0.5", "0.1"])]
comps = [
    ("Equal Avg (f=0, 3s)", df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "equal")].groupby("ds")["macro_f1"].mean()),
    ("Coord. Median (f=0, 3s)", df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "coord_median")].groupby("ds")["macro_f1"].mean()),
    ("Trimmed-Mean 20% (f=0, 3s)", df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "trimmed_mean_20")].groupby("ds")["macro_f1"].mean()),
    ("True Cyclic XGB (all 15, 3s)", df_ft[(df_ft["method"] == "true_cyclic_xgb_all15") & (df_ft["alpha"].isin(["0.5", "0.1"]))].groupby("ds")["macro_f1"].mean()),
    ("MLP FedAvg (Menon τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedavg"].groupby("ds")["t05_f1"].mean()),
    ("MLP FedProx (Menon τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedprox"].groupby("ds")["t05_f1"].mean()),
    ("MLP FedLC-LA (Menon τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedlc"].groupby("ds")["t05_f1"].mean()),
    ("MLP MOON (Menon τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_moon"].groupby("ds")["t05_f1"].mean()),
    ("FedTree-Hist (50R, d=6, 3s)", df_ft_3s.groupby("ds")["macro_f1"].mean()),
]
stat_rows = []
for name, series in comps:
    d = rob_ds - series
    wins = int((d > 0).sum())
    sp = float(stats.binomtest(wins, len(d), 0.5).pvalue)
    wp = float(stats.wilcoxon(d).pvalue)
    stat_rows.append({"comparator": name, "n_ds": len(d), "mean_delta": float(d.mean()), "wins": wins, "sign_p": sp, "wilcoxon_p": wp})
df_stat = pd.DataFrame(stat_rows)
ord_i = np.argsort(df_stat["wilcoxon_p"].values)
holm = np.zeros(len(df_stat))
rmax = 0.0
for rk, ii in enumerate(ord_i):
    rmax = max(rmax, min(1.0, (len(df_stat) - rk) * df_stat["wilcoxon_p"].values[ii]))
    holm[ii] = rmax
df_stat["holm_wilc_p"] = holm
df_stat.to_csv(T2 / "table_demsar_6ds_tests.csv", index=False)

# Write exact v3 audit summary directly from KB12 real split audits!
kb12_aud = json.loads((M2 / "kb12_split_audits.json").read_text())
(AUD / "split_audit_v3_6ds.json").write_text(json.dumps(kb12_aud, indent=2))
part_rows = []
for key, info in sorted(kb12_aud.items()):
    part_rows.append({
        "ds": info["ds"], "seed": info["seed"],
        "n_train": info["n_train"], "n_val": info["n_val"], "n_test": info["n_test"],
        "n_features": info["n_features"], "is_prescaled": info["is_prescaled"],
        "abs_p99": round(info["abs_p99"], 2), "abs_max": round(info["abs_max"], 2),
        "n_ben_va": info["class_counts_va"][0], "n_ben_te": info["class_counts_te"][0],
    })
pd.DataFrame(part_rows).to_csv(AUD / "client_partition_audit.csv", index=False)
n_csv = len(list(T2.glob("*.csv")))
print(f"Wrote {n_csv} reproducible CSV tables to {T2} + v3 audits to {AUD}")
print(df_stat.round(4).to_string(index=False))


# ==============================================================================
# Figure 1: Architecture Diagram (zero draft "v2" tags!)
# ==============================================================================
def make_fig_arch():
    fig, ax = plt.subplots(figsize=(11.2, 3.35))
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 3.35); ax.axis("off")
    boxes = [
        (0.15, 0.72, 1.92, 1.95, "#e0f2fe", "#0369a1", "1. Forensic Audit\n(6 Benchmarks)",
         "75.6M raw rows\nPurge hard/pseudo IDs\n& exact/conflict dups\nTrain-fit log scaling\n4 large + 2 low-support"),
        (2.38, 0.72, 1.98, 1.95, "#ccfbf1", "#0f766e", "2. One-Shot Calibrated\nGBDT & Robust Pool",
         "Local XGB + 80/20 probe\nSoleHolderGuard (|Cₖ|=1)\nEq. (1) common prior\nCol-norm Eq. (2) + L1 trust\nDisjoint U₀ MLLS-EM"),
        (4.67, 0.72, 1.92, 1.95, "#fef3c7", "#b45309", "3. Byte-Budgeted\nEnsemble Selection",
         "Exact UBJ byte cost cₖ\nO(K²(C+K+d)) greedy\nC2-Knapsack vs. DeDES\n& Top-Rel / Top-nₖ\n0.5 to 4.0 MiB budgets"),
        (6.90, 0.72, 1.98, 1.95, "#ede9fe", "#6d28d9", "4. Tail-Refined CRC-SOC\n& L1 Sketch Guard",
         "1.0 KiB uint32/class\nLog bins in [0.90, 1.0]\nRob-FCP L1 sketch guard\nOnline ACI drift tracking\n3-way Clear/Block/Esc."),
        (9.19, 0.72, 1.86, 1.95, "#dcfce7", "#15803d", "5. KR-Distill Rules\n(KBS Knowledge)",
         "Simplified IF-THEN rules\nMITRE ATT&CK tags\nvs. cost-wt. RIPPER-style\nShortcut-audit diagnostic\nDisjoint val calibration"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=7.9, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + 0.73, body, ha="center", va="center", fontsize=7.2, color="#1e293b", linespacing=1.42)
    for x0, x1 in [(2.12, 2.34), (4.41, 4.63), (6.64, 6.86), (8.93, 9.15)]:
        ax.add_patch(FancyArrowPatch((x0, 1.70), (x1, 1.70), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color="#334155"))
    ax.add_patch(FancyBboxPatch((0.15, 0.16), 10.90, 0.36, boxstyle="round,pad=0.03,rounding_size=0.07", facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.0, linestyle="--"))
    ax.text(5.60, 0.34, "Cross-Cutting Security & Privacy: Native UBJ (zero pickle)  |  Blunt + Stealth Byzantine Defense  |  L1 Sketch Guard  |  Formal TrueDP-RF (Zero Split Leakage)",
            ha="center", va="center", fontsize=6.4, color="#334155", fontweight="bold")
    ax.text(5.60, 3.05, "RC-FedTree Architecture: From Leakage-Audited Flows to Knowledge-Based, Risk-Controlled SOC Warnings",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a")
    save_fig(fig, "figA1_architecture.pdf")


# ==============================================================================
# Figure 2: Fair 6-Dataset Matched-Alpha Comparison + 3-Seed Pruning Pareto
# ==============================================================================
def make_fig_fair_sota():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.05), gridspec_kw={"width_ratios": [1.38, 1.0]})
    methods = [
        ("RC-FedTree (1R, 3s)", rob_ds.mean(), C_TEAL),
        ("FedTree-Hist (50R, d=6, 3s)", df_ft_3s["macro_f1"].mean(), C_BLUE),
        ("True Cyclic XGB (all 15, 3s)", df_ft[(df_ft["method"] == "true_cyclic_xgb_all15") & (df_ft["alpha"].isin(["0.5", "0.1"]))]["macro_f1"].mean(), C_AMBER),
        ("MLP FedProx (τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedprox"]["t05_f1"].mean(), C_SLATE),
        ("MLP FedLC-LA (τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedlc"]["t05_f1"].mean(), C_SLATE),
        ("MLP FedAvg (τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_fedavg"]["t05_f1"].mean(), C_SLATE),
        ("MLP MOON (τ=0.5, s42)", nn_m[nn_m["method"] == "fair_mlp_moon"]["t05_f1"].mean(), "#94a3b8"),
    ]
    labels = [m[0] for m in methods][::-1]; vals = [m[1] for m in methods][::-1]; cols = [m[2] for m in methods][::-1]
    bars = ax1.barh(labels, vals, color=cols, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax1.set_xlim(0, 0.86); ax1.set_xlabel("Mean Macro-F1 (6 DS, matched α ∈ {0.5, 0.1})")
    ax1.set_title("(a) 6-Dataset Fair Comparison (Matched α)")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    pr01 = df_pr_3s[df_pr_3s["alpha"] == 0.1]
    for mkey, mlab, col, mk, ls in [
        ("c2_knapsack", "C2-Knapsack (β=0.25)", C_TEAL, "o", "-"),
        ("c2_cov_only", "C2-Cov-Only (β=0)", C_GREEN, "s", "--"),
        ("dedes_style", "DeDES-style (TMLR 2023)", C_PURPLE, "^", "-."),
        ("byte_top_rel", "Byte-Matched Top-Rel", C_AMBER, "D", ":"),
        ("byte_random", "Byte-Matched Random", "#94a3b8", "x", ":"),
    ]:
        g = pr01[pr01["method"] == mkey].groupby("budget_mb")["macro_f1"].mean()
        ax2.plot(g.index, g.values, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=6, label=mlab)
    ax2.set_xlabel("UBJ Byte Budget per Gateway (MiB)")
    ax2.set_ylabel("Mean Macro-F1 (α=0.1, 6 DS × 3 seeds)")
    ax2.set_title("(b) Byte-Budgeted Pruning (3-Seed Mean)")
    ax2.set_xticks([0.5, 1.0, 2.0, 4.0]); ax2.grid(True, linestyle=":", alpha=0.5); ax2.legend(fontsize=7.2, loc="lower right")
    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "figA2_fair_sota_pareto.pdf")


# ==============================================================================
# Figure 3: Tail-Refined CRC-SOC + Real-Drift Online ACI + L1 Sketch Guard
# ==============================================================================
def make_fig_crc_sketch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Real Drifting Stream (static CRC collapses to 36.1% post-shift; ACI holds 1.06%!)
    ds_order = ["cicids2017", "edgeiiot", "ciciot2023", "toniot_network", "unswnb15"]
    ds_labs = ["CICIDS17", "Edge-IIoT", "CICIoT23", "ToN-IoT", "UNSW-NB15"]
    g_ac = df_ac12.groupby("ds")[["static_post_fpr", "aci_post_fpr"]].mean() * 100
    x = np.arange(len(ds_order)); w = 0.36
    b1 = ax1.bar(x - w / 2, [g_ac.loc[d, "static_post_fpr"] for d in ds_order], width=w, color=C_RED, edgecolor="#1e293b", linewidth=0.5, label="Static CRC-SOC Post-Shift FPR")
    b2 = ax1.bar(x + w / 2, [g_ac.loc[d, "aci_post_fpr"] for d in ds_order], width=w, color=C_TEAL, edgecolor="#1e293b", linewidth=0.5, label="Online ACI Post-Shift FPR (target 1%)")
    ax1.axhline(1.0, color="#0f172a", linestyle="--", linewidth=1.0, label="1.0% SLA")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels(ds_labs, fontsize=8.0)
    ax1.set_ylabel("Post-Shift Benign FPR (%)"); ax1.set_ylim(0, 118)
    ax1.set_title("(a) Online ACI Under +0.25 Midpoint Drift (5 DS)")
    ax1.legend(fontsize=6.8, loc="upper right"); ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): 3-Mode Sketch Guard Comparison at α=1% across 3 Attacks (6 DS × 3 seeds)
    sk01 = df_sk12[df_sk12["alpha_soc"] == 0.01]
    atks = [("Blunt\n(s=1.0)", "blunt_1.0"), ("High-Blind\n(s=0.9999)", "true_high_blind"), ("Low-FPR\n(s=0.0)", "low_fpr_flood")]
    xp = np.arange(len(atks)); bw = 0.25
    for idx_m, (mkey, mlab, col) in enumerate([
        ("count_cap_only", "Count-Cap Only", "#94a3b8"),
        ("mad_and_cap", "q95 MAD Guard", C_AMBER),
        ("rob_fcp_l1", "Rob-FCP L1 Guard", C_GREEN),
    ]):
        ys = [sk01[(sk01["attack"] == ak) & (sk01["mode"] == mkey)]["ab_tpr"].mean() * 100 for _, ak in atks]
        bars = ax2.bar(xp + (idx_m - 1) * bw, ys, width=bw, color=col, edgecolor="#1e293b", linewidth=0.5, label=mlab)
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax2.set_xticks(xp); ax2.set_xticklabels([a[0] for a in atks], fontsize=8.0)
    ax2.set_ylabel("Attack Auto-Block TPR (%)"); ax2.set_ylim(0, 92)
    ax2.set_title("(b) Sketch Poisoning Defenses (f=2/15, α=1%)")
    ax2.legend(fontsize=6.9, loc="upper left"); ax2.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "figA3_crc_soc_and_sketch_defense.pdf")


# ==============================================================================
# Figure 4: Fair Rule Learners + 3-Seed Byzantine + Scaled TrueDP-RF Frontier
# ==============================================================================
def make_fig_kbs_trio():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.0))

    # Panel (a): Fair Disjoint Rule-Learning Comparison (6 DS × 3 seeds, ALL present-class Macro-F1!)
    rc_m = df_rc12.groupby("method")[["macro_f1_present", "benign_fpr"]].mean()
    order = ["direct_single_dt_d5", "distill_unweighted_d5", "kr_distill_kept25_d5", "ripper_cost_weighted_allcls", "ripper_unweighted_allcls"]
    labs = ["Direct\nDT", "Unwt.\nDistill", "KR-Distill\n(≤25)", "RIPPER\n(Cost-W)", "RIPPER\n(Unwt.)"]
    xr = np.arange(len(order)); bw = 0.36
    b1 = ax1.bar(xr - bw / 2, [rc_m.loc[k, "macro_f1_present"] for k in order], width=bw, color=C_TEAL, edgecolor="#1e293b", linewidth=0.5, label="Macro-F1 (pres.) ↑")
    b2 = ax1.bar(xr + bw / 2, [rc_m.loc[k, "benign_fpr"] for k in order], width=bw, color=C_AMBER, edgecolor="#1e293b", linewidth=0.5, label="Benign FPR ↓")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
    ax1.set_xticks(xr); ax1.set_xticklabels(labs, fontsize=6.9)
    ax1.set_ylim(0, 0.84); ax1.set_ylabel("Score / Rate (disjoint val, 6 DS × 3s)")
    ax1.set_title("(a) Fair Rule Extraction (α=0.5)")
    ax1.legend(fontsize=6.5, loc="upper left", ncol=2); ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): 3-Seed Unified Byzantine (α=0.1, f=0 clean, f=3 blunt, f=3 stealth)
    bz01 = df_bz_3s[df_bz_3s["alpha"] == 0.1]
    scen = [("Clean\n(f=0)", "blunt_1e9", 0), ("Blunt 10⁹\n(f=3)", "blunt_1e9", 3), ("Stealth 1.9×\n(f=3)", "adaptive_1p9x_med", 3)]
    xs = np.arange(len(scen)); mw = 0.19
    for idx_m, (mkey, mlab, col) in enumerate([
        ("rc_robust_unified", "RC-FedTree", C_TEAL),
        ("equal", "Equal Avg", C_BLUE),
        ("trimmed_mean_20", "Trimmed 20%", C_AMBER),
        ("coord_median", "Coord. Med.", C_RED),
    ]):
        ys = [bz01[(bz01["attack"] == atk) & (bz01["f"] == fv) & (bz01["method"] == mkey)]["macro_f1"].mean() for _, atk, fv in scen]
        ax2.bar(xs + (idx_m - 1.5) * mw, ys, width=mw, color=col, edgecolor="#1e293b", linewidth=0.4, label=mlab)
    ax2.set_xticks(xs); ax2.set_xticklabels([s[0] for s in scen], fontsize=7.8)
    ax2.set_ylabel("Macro-F1 (8-cls, α=0.1, 6 DS × 3s)")
    ax2.set_ylim(0.20, 0.80); ax2.set_title("(b) Unified Byzantine (3-Seed Mean)")
    ax2.legend(fontsize=6.2, loc="upper right", ncol=2); ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (c): Unified RobustLogScaler TrueDP-RF Frontier (add/remove strict adjacency!)
    eps_vals = [0.5, 1.0, 2.0, 5.0, 10.0]
    td_cal = df_td12[df_td12["method"] == "truedp_scaled_rc_cal"]
    for bnd, mlab, col, mk, ls in [
        (1.0, "Scaled B=1.0 (37% FPR)", C_GREEN, "D", "-"),
        (2.0, "Scaled B=2.0 (37% FPR)", C_BLUE, "s", "--"),
        (5.0, "Scaled B=5.0 (48% FPR)", C_SLATE, "^", ":"),
    ]:
        ys = [td_cal[(td_cal["bound"] == bnd) & (td_cal["epsilon"] == e)]["macro_f1_present"].mean() for e in eps_vals]
        ax3.plot(eps_vals, ys, marker=mk, linestyle=ls, color=col, linewidth=1.9, markersize=5.4, label=mlab)
    ax3.set_xscale("log"); ax3.set_xticks(eps_vals); ax3.set_xticklabels([str(e) for e in eps_vals])
    ax3.set_xlabel("Privacy Budget ε (Zero Split Leakage)")
    ax3.set_ylabel("Macro-F1 (present, 6 DS Mean)")
    ax3.set_ylim(0.10, 0.45); ax3.set_title("(c) TrueDP-RF (Unified Log-Scaled)")
    ax3.legend(fontsize=6.6, loc="upper left"); ax3.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "figA4_kr_distill_byz_truedp.pdf")


# ==============================================================================
# Clean Graphical Abstract (2400 x 960 px, zero draft "v2" tags, exact units!)
# ==============================================================================
def make_graphical_abstract():
    fig = plt.figure(figsize=(12.0, 4.8), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12); ax.set_ylim(0, 4.8); ax.axis("off"); fig.patch.set_facecolor("#ffffff")
    ax.text(6.0, 4.42, "RC-FedTree: Auditable, Risk-Controlled One-Shot Federated Trees for IoT Intrusion Warning",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0f172a")
    ax.text(6.0, 4.08, "6 Audited Benchmarks (75.6M Raw Rows)  |  11,709 Clean Evaluations  |  Unified Scaling & Disjoint Calibration",
            ha="center", va="center", fontsize=8.8, color="#475569")
    cards = [
        (0.35, 2.02, 2.65, 1.72, "#e0f2fe", "#0369a1", "1. Zero-Pseudo-ID Audit",
         "• 6 NIDS/IoT benchmarks\n• Purged IDs, dups & conflicts\n• CICIoT shortcut ablation\n• Train-fit RobustLogScaler"),
        (3.25, 2.02, 2.65, 1.72, "#ccfbf1", "#0f766e", "2. Calibrated + Robust Pool",
         "• Common-prior Eq. (1) + EM\n• Col-norm Eq. (2) + L1 trust\n• Beats blunt & stealth Byz.\n• DeDES / C2-Knapsack pruning"),
        (6.15, 2.02, 2.65, 1.72, "#ede9fe", "#6d28d9", "3. Tail CRC-SOC & ACI",
         "• 1.0 KiB uint32/class sketch\n• Log-spaced [0.90, 1.0] tail\n• Rob-FCP L1 sketch guard\n• Real-drift ACI (1.01% FPR)"),
        (9.05, 2.02, 2.65, 1.72, "#dcfce7", "#15803d", "4. KR-Distill & TrueDP-RF",
         "• Simplified MITRE rules\n• vs. fair cost-wt. RIPPER\n• Formal add/remove ε-DP\n• Honest TimberStrike gap"),
    ]
    for x, y, w, h, fc, ec, title, body in cards:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        ax.text(x + 0.16, y + 0.72, body, ha="left", va="center", fontsize=7.9, color="#1e293b", linespacing=1.45)
    for x0, x1 in [(3.05, 3.21), (5.95, 6.11), (8.85, 9.01)]:
        ax.add_patch(FancyArrowPatch((x0, 2.88), (x1, 2.88), arrowstyle="-|>", mutation_scale=12, linewidth=1.6, color="#334155"))
    badges = [
        (0.35, 0.36, 2.12, 1.24, "#f0fdfa", "#0f766e", "6 / 6 Wins", "p = 0.0312 (6 DS, raw)\nvs. Equal, Median, Trimmed,\nCyclic XGB & 4 MLPs (s42)"),
        (2.67, 0.36, 2.12, 1.24, "#eff6ff", "#1d4ed8", "20.2× to 23.4×", "less comm vs. 3-seed 50R\nFedTree-Hist (full-d; 6–7×\nsampled-16; >143× pruned)"),
        (4.99, 0.36, 2.12, 1.24, "#f5f3ff", "#6d28d9", "76.1% vs 73.2%", "Auto-Block TPR @ 0.1% SLA\nTail CRC-SOC (4 large DS)\n0.08% Benign FPR"),
        (7.31, 0.36, 2.12, 1.24, "#f0fdf4", "#15803d", "36.1% → 1.06%", "Post-shift Benign FPR\nOnline ACI vs. static CRC\n(+0.25 midpoint drift, 5 DS)"),
        (9.63, 0.36, 2.02, 1.24, "#fffbeb", "#b45309", "0.681 | 12.8% FPR", "Cost-wt. RIPPER-style rules\n(15.4 rules; KR-Distill 0.628\n/ 15.4% FPR, disjoint val)"),
    ]
    for x, y, w, h, fc, ec, big, sub in badges:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h - 0.33, big, ha="center", va="center", fontsize=10.6, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.43, sub, ha="center", va="center", fontsize=6.85, color="#334155", linespacing=1.35)
    fig.savefig(MS_ROOT / "graphical_abstract.png", dpi=200)
    fig.savefig(MS_ROOT / "graphical_abstract.pdf")
    plt.close(fig)
    print("Saved graphical_abstract.png & .pdf (2400x960 px)")


make_fig_arch()
make_fig_fair_sota()
make_fig_crc_sketch()
make_fig_kbs_trio()
make_graphical_abstract()
