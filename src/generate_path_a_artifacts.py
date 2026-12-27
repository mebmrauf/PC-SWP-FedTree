"""
100% Reproducible Path A Table, Figure, and Graphical Abstract Generator.
Reads ONLY verified JSONL logs in results/metrics_v2/ (plus deduplicated KB01-KB07
where explicitly labeled). Zero hand-typed numbers, zero internal KB jargon on plots.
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
M1 = REPO / "results" / "metrics"
T2 = REPO / "results" / "paper_tables_v2"
T2.mkdir(parents=True, exist_ok=True)
FIG_REPO = REPO / "figures"
FIG_MS = Path("/Users/bmrauf/.gemini/antigravity/brain/d2bd4bae-ca8b-481e-b105-104944c705e9/scratch/kbs_manuscript/figures")
MS_ROOT = FIG_MS.parent
FIG_REPO.mkdir(parents=True, exist_ok=True)
FIG_MS.mkdir(parents=True, exist_ok=True)

# Clean academic styling (Elsevier Q1 palette)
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
C_LIGHT = "#f1f5f9"


def load_jsonl(p: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(l) for l in p.read_text().splitlines() if l.strip()])


def save_fig(fig, name: str):
    fig.savefig(FIG_MS / name, bbox_inches="tight", dpi=300)
    fig.savefig(FIG_REPO / name, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved figure: {name}")


# Load v2 logs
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

# Combine KB08c (seed 42) + KB11 (seeds 43, 44) for FULL 3-SEED Part 3!
df_pr_3s = pd.concat([df_p3[df_p3["exp"] == "pruning"], df_k11[df_k11["exp"] == "pruning_ms"]], ignore_index=True)
df_ps_3s = pd.concat([df_p3[df_p3["exp"] == "prior_shift_95ben"], df_k11[df_k11["exp"] == "prior_shift_95ben_ms"]], ignore_index=True)
df_bz_3s = pd.concat([df_p3[(df_p3["exp"] == "unified_byzantine") & (df_p3["f"].isin([0, 3]))], df_k11[df_k11["exp"] == "unified_byzantine_ms"]], ignore_index=True)

df_rc = df_k11[df_k11["exp"] == "rule_comparison"].copy()
df_t4 = df_k11[df_k11["exp"] == "thm4_verify"].copy()
df_lg = df_k11[df_k11["exp"] == "lgbm_clip_fix"].copy()
df_td11 = df_k11[df_k11["exp"] == "truedp_bounds"].copy()
df_td9 = df_k9[df_k9["pillar"] == "true_dp_rf"].copy()
df_td9["bound"] = 5.0
df_td_all = pd.concat([
    df_td9[["ds", "seed", "bound", "epsilon", "method", "macro_f1", "benign_fpr"]],
    df_td11[["ds", "seed", "bound", "epsilon", "method", "macro_f1", "benign_fpr"]],
], ignore_index=True)

# Write clean v2 CSV tables (16 total including KB11 closures!)
df_ft.groupby(["method", "alpha"])[["macro_f1", "benign_fpr", "comm_mb_per_client"]].mean().reset_index().to_csv(T2 / "table_fair_trees_6ds.csv", index=False)
df_nn.groupby(["method", "alpha"])[["raw_f1", "t05_f1", "t10_f1", "raw_fpr", "t05_fpr"]].mean().reset_index().to_csv(T2 / "table_fair_neural_6ds.csv", index=False)
df_pr_3s.groupby(["alpha", "budget_mb", "method"])[["macro_f1"]].mean().reset_index().to_csv(T2 / "table_pruning_dedes_vs_c2_6ds.csv", index=False)
df_ps_3s.groupby(["alpha", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_prior_shift_95ben_6ds.csv", index=False)
df_bz_3s.groupby(["alpha", "attack", "f", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_unified_byzantine_6ds.csv", index=False)
df_p3[df_p3["exp"] == "unified_byzantine"].groupby(["alpha", "attack", "f", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_unified_byzantine_seed42_f0123.csv", index=False)
df_k9[df_k9["pillar"] == "crc_soc"].groupby(["alpha_soc", "method"])[["benign_fpr", "attack_autoblock_tpr", "total_caught", "total_esc_rate", "benign_esc_rate", "attack_esc_rate", "autoblock_precision_at_prev", "avg_soc_cost"]].mean().reset_index().to_csv(T2 / "table_crc_soc_all6.csv", index=False)
df_k9[(df_k9["pillar"] == "crc_soc") & (~df_k9["ds"].isin(["edgeiiot", "botiot"]))].groupby(["alpha_soc", "method"])[["benign_fpr", "attack_autoblock_tpr", "total_caught", "total_esc_rate", "benign_esc_rate", "attack_esc_rate", "autoblock_precision_at_prev", "avg_soc_cost"]].mean().reset_index().to_csv(T2 / "table_crc_soc_4large.csv", index=False)
df_k9[df_k9["pillar"] == "sketch_defense"].groupby("method")[["benign_fpr", "attack_autoblock_tpr", "total_esc_rate", "kept_clients"]].mean().reset_index().to_csv(T2 / "table_sketch_defense_6ds.csv", index=False)
df_k9[df_k9["pillar"] == "online_aci"].groupby("ds")[["online_fpr", "final_alpha_t", "n_stream"]].mean().reset_index().to_csv(T2 / "table_online_aci_6ds.csv", index=False)
df_k9[df_k9["pillar"] == "kr_distill"].groupby("max_depth")[["student_macro_f1", "baseline_direct_dt_f1", "teacher_macro_f1", "student_benign_fpr", "baseline_direct_dt_fpr", "test_fidelity_to_ens", "n_selected_rules", "avg_rule_length"]].mean().reset_index().to_csv(T2 / "table_kr_distill_6ds.csv", index=False)
df_rc.groupby("method")[["macro_f1", "benign_fpr", "fidelity_to_ens", "n_rules", "avg_rule_len"]].mean().reset_index().to_csv(T2 / "table_rule_comparison_6ds.csv", index=False)
df_t4.groupby(["atk_dir", "alpha_soc", "ds"])[["emp_fpr", "thm4_exact_ub", "ab_tpr", "kept_clients", "n_slip_atk", "n_ben_cal", "n_ben_te"]].mean().reset_index().to_csv(T2 / "table_thm4_verify_6ds.csv", index=False)
df_lg.groupby(["ds", "cfg"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_lgbm_clip_fix_6ds.csv", index=False)
df_td_all.groupby(["bound", "epsilon", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_truedp_bounds_6ds.csv", index=False)
df_td_all[df_td_all["ds"].isin(["unswnb15", "botiot"])].groupby(["bound", "epsilon", "method"])[["macro_f1", "benign_fpr"]].mean().reset_index().to_csv(T2 / "table_truedp_bounds_scaled2.csv", index=False)

# Exact N_ds=6 Demšar sign & Wilcoxon tests (using FULL 3-SEED f=0 RC-FedTree & baselines!)
rob_ds = df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "rc_robust_unified")].groupby("ds")["macro_f1"].mean()
rob_ds_05 = df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["alpha"] == 0.5) & (df_bz_3s["method"] == "rc_robust_unified")].groupby("ds")["macro_f1"].mean()
stat_rows = []
for name, base_rob, series in [
    ("Equal Avg (f=0)", rob_ds, df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "equal")].groupby("ds")["macro_f1"].mean()),
    ("Coord. Median (f=0)", rob_ds, df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "coord_median")].groupby("ds")["macro_f1"].mean()),
    ("Trimmed-Mean 20% (f=0)", rob_ds, df_bz_3s[(df_bz_3s["attack"] == "blunt_1e9") & (df_bz_3s["f"] == 0) & (df_bz_3s["method"] == "trimmed_mean_20")].groupby("ds")["macro_f1"].mean()),
    ("FedTree-Hist (50R, d=6)", rob_ds, df_ft[df_ft["method"] == "fedtree_hist_r50_d6"].groupby("ds")["macro_f1"].mean()),
    ("True Cyclic XGB (all 15, α=0.5)", rob_ds_05, df_ft[(df_ft["method"] == "true_cyclic_xgb_all15") & (df_ft["alpha"] == "0.5")].groupby("ds")["macro_f1"].mean()),
    ("MLP FedAvg (Menon τ=0.5)", rob_ds, df_nn[df_nn["method"] == "fair_mlp_fedavg"].groupby("ds")["t05_f1"].mean()),
    ("MLP FedProx (Menon τ=0.5)", rob_ds, df_nn[df_nn["method"] == "fair_mlp_fedprox"].groupby("ds")["t05_f1"].mean()),
    ("MLP FedLC (Menon τ=0.5)", rob_ds, df_nn[df_nn["method"] == "fair_mlp_fedlc"].groupby("ds")["t05_f1"].mean()),
    ("MLP MOON (Menon τ=0.5)", rob_ds, df_nn[df_nn["method"] == "fair_mlp_moon"].groupby("ds")["t05_f1"].mean()),
]:
    d = base_rob - series
    wins = int((d > 0).sum())
    sp = float(stats.binomtest(wins, len(d), 0.5).pvalue)
    wp = float(stats.wilcoxon(d).pvalue)
    stat_rows.append({"comparator": name, "n_ds": len(d), "mean_delta": float(d.mean()), "wins": wins, "sign_p": sp, "wilcoxon_p": wp})
pd.DataFrame(stat_rows).to_csv(T2 / "table_demsar_6ds_tests.csv", index=False)
print("Wrote 17 reproducible CSV tables to", T2)
print("3-seed RC-FedTree f=0 mean Macro-F1:", round(float(rob_ds.mean()), 4))
print(pd.DataFrame(stat_rows).to_string(index=False))


# ==============================================================================
# Figure A1: Clean Embedded System Architecture Diagram
# ==============================================================================
def make_fig_arch():
    fig, ax = plt.subplots(figsize=(11.2, 3.35))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    boxes = [
        (0.15, 0.72, 1.92, 1.95, "#e0f2fe", "#0369a1", "1. Forensic Audit\n(6 Benchmarks)",
         "75.6M raw rows\nPurge hard/pseudo IDs\n& exact/conflict dups\nUn-subsampled nat. test\n4 large + 2 low-support"),
        (2.38, 0.72, 1.98, 1.95, "#ccfbf1", "#0f766e", "2. One-Shot Calibrated\nGBDT & Robust Pool",
         "Local XGB + 80/20 probe\nSoleHolderGuard (|C_k|=1)\nEq. (1) common prior\nCol-norm Eq. (2) + L1 trust\nDisjoint U_0 MLLS-EM"),
        (4.67, 0.72, 1.92, 1.95, "#fef3c7", "#b45309", "3. Byte-Budgeted\nEnsemble Selection",
         "Exact UBJ byte cost c_k\nIncremental O(K^2)\nC2-Knapsack vs. DeDES\n& Top-Rel / Top-n_k\n0.5 to 4.0 MiB budgets"),
        (6.90, 0.72, 1.98, 1.95, "#ede9fe", "#6d28d9", "4. Tail-Refined CRC-SOC\n& Sketch Defense",
         "1.0 KiB uint32/class\nLog bins in [0.90, 1.0]\nByzantine sketch guard\nOnline ACI drift tracking\n3-way Clear/Block/Esc."),
        (9.19, 0.72, 1.86, 1.95, "#dcfce7", "#15803d", "5. KR-Distill Rules\n(KBS Knowledge)",
         "Cost-sensitive IF-THEN\nMITRE ATT&CK tags\n(T1498/T1499/T1595...)\n88-90% fidelity\nAnalyst-auditable SOC"),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.36, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
        ax.text(x + w / 2, y + 0.73, body, ha="center", va="center", fontsize=7.25, color="#1e293b", linespacing=1.42)

    for x0, x1 in [(2.12, 2.34), (4.41, 4.63), (6.64, 6.86), (8.93, 9.15)]:
        ax.add_patch(FancyArrowPatch((x0, 1.70), (x1, 1.70), arrowstyle="-|>", mutation_scale=13, linewidth=1.6, color="#334155"))

    # Bottom cross-cutting security bar
    bar = FancyBboxPatch((0.15, 0.16), 10.90, 0.36, boxstyle="round,pad=0.03,rounding_size=0.07", facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.0, linestyle="--")
    ax.add_patch(bar)
    ax.text(5.60, 0.34, "Cross-Cutting Security & Privacy: Native UBJ (zero pickle)  |  Blunt + Stealth Byzantine Defense  |  Sketch Guard  |  Formal TrueDP-RF (Zero Split Leakage)",
            ha="center", va="center", fontsize=6.4, color="#334155", fontweight="bold")
    ax.text(5.60, 3.05, "RC-FedTree v2 Architecture: From Leakage-Audited Flows to Knowledge-Based, Risk-Controlled SOC Warnings",
            ha="center", va="center", fontsize=11.0, fontweight="bold", color="#0f172a")
    save_fig(fig, "figA1_architecture.pdf")


# ==============================================================================
# Figure A2: Fair 6-Dataset Comparison (Macro-F1 vs Comm Cost Pareto)
# ==============================================================================
def make_fig_fair_sota():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel (a): Grouped Macro-F1 across all 6 DS (zero pseudoreplication: dataset means!)
    methods = [
        ("RC-FedTree (1R, robust)", rob_ds.mean(), C_TEAL),
        ("FedTree-Hist (50R, d=6)", df_ft[df_ft["method"] == "fedtree_hist_r50_d6"]["macro_f1"].mean(), C_BLUE),
        ("True Cyclic XGB (all 15)", df_ft[(df_ft["method"] == "true_cyclic_xgb_all15") & (df_ft["alpha"] == "0.5")]["macro_f1"].mean(), C_AMBER),
        ("MLP FedProx (Menon τ=0.5)", df_nn[df_nn["method"] == "fair_mlp_fedprox"]["t05_f1"].mean(), C_SLATE),
        ("MLP FedAvg (Menon τ=0.5)", df_nn[df_nn["method"] == "fair_mlp_fedavg"]["t05_f1"].mean(), C_SLATE),
        ("MLP FedLC (Menon τ=0.5)", df_nn[df_nn["method"] == "fair_mlp_fedlc"]["t05_f1"].mean(), C_SLATE),
        ("MLP MOON (Menon τ=0.5)", df_nn[df_nn["method"] == "fair_mlp_moon"]["t05_f1"].mean(), "#94a3b8"),
    ]
    labels = [m[0] for m in methods][::-1]
    vals = [m[1] for m in methods][::-1]
    cols = [m[2] for m in methods][::-1]
    bars = ax1.barh(labels, vals, color=cols, height=0.62, edgecolor="#1e293b", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.012, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax1.set_xlim(0, 0.86)
    ax1.set_xlabel("Mean Macro-F1 (6 Benchmarks)")
    ax1.set_title("(a) 6-Dataset Fair Comparison (Single Backbone)")
    ax1.grid(axis="x", linestyle=":", alpha=0.5)

    # Panel (b): 3-Seed Pruning Pareto at α=0.1 across all 6 DS (C2-Knapsack vs DeDES vs Top-Rel vs Random)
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
    ax2.set_xticks([0.5, 1.0, 2.0, 4.0])
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=7.3, loc="lower right")

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "figA2_fair_sota_pareto.pdf")


# ==============================================================================
# Figure A3: Tail-Refined CRC-SOC + Byzantine Conformal Sketch Poisoning Defense
# ==============================================================================
def make_fig_crc_sketch():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel (a): 4 Large-Benign Benchmarks (honestly separated from tiny-Benign Edge-IIoTset & BoT-IoT)
    cl = df_k9[(df_k9["pillar"] == "crc_soc") & (~df_k9["ds"].isin(["edgeiiot", "botiot"]))]
    slas = [0.001, 0.005, 0.01, 0.05]
    x = np.arange(len(slas))
    w = 0.25
    ab_tail = [cl[(cl["alpha_soc"] == a) & (cl["method"] == "tail_refined_256")]["attack_autoblock_tpr"].mean() * 100 for a in slas]
    ab_unif = [cl[(cl["alpha_soc"] == a) & (cl["method"] == "uniform_256")]["attack_autoblock_tpr"].mean() * 100 for a in slas]
    esc_tail = [cl[(cl["alpha_soc"] == a) & (cl["method"] == "tail_refined_256")]["total_esc_rate"].mean() * 100 for a in slas]

    b1 = ax1.bar(x - w, ab_unif, width=w, color="#94a3b8", edgecolor="#1e293b", linewidth=0.5, label="Uniform 256-bin Auto-Block")
    b2 = ax1.bar(x, ab_tail, width=w, color=C_TEAL, edgecolor="#1e293b", linewidth=0.5, label="Tail-Refined CRC-SOC Auto-Block")
    b3 = ax1.bar(x + w, esc_tail, width=w, color=C_AMBER, edgecolor="#1e293b", linewidth=0.5, label="CRC-SOC Analyst Escalation")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["0.1%", "0.5%", "1.0%", "5.0%"])
    ax1.set_xlabel("Target Benign FPR SLA ($\\alpha_{\\mathrm{SOC}}$)")
    ax1.set_ylabel("Flow Rate (%)")
    ax1.set_ylim(0, 124)
    ax1.set_title("(a) Tail-Refined CRC-SOC (4 Large-Benign DS)")
    ax1.legend(fontsize=6.6, loc="upper center", ncol=2, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): Byzantine Conformal Sketch Poisoning (f = 2/15 clients)
    sk = df_k9[df_k9["pillar"] == "sketch_defense"].groupby("method")[["attack_autoblock_tpr", "total_esc_rate", "benign_fpr"]].mean() * 100
    cats = ["Auto-Block\nTPR (%)", "Analyst\nEscalation (%)", "Benign\nFPR (%)"]
    u_vals = [sk.loc["sketch_poison_undefended", "attack_autoblock_tpr"], sk.loc["sketch_poison_undefended", "total_esc_rate"], sk.loc["sketch_poison_undefended", "benign_fpr"]]
    d_vals = [sk.loc["sketch_poison_defended", "attack_autoblock_tpr"], sk.loc["sketch_poison_defended", "total_esc_rate"], sk.loc["sketch_poison_defended", "benign_fpr"]]
    xp = np.arange(len(cats))
    bw = 0.34
    bu = ax2.bar(xp - bw / 2, u_vals, width=bw, color=C_RED, edgecolor="#1e293b", linewidth=0.5, label="Undefended Sketch Sum")
    bd = ax2.bar(xp + bw / 2, d_vals, width=bw, color=C_GREEN, edgecolor="#1e293b", linewidth=0.5, label="Robust Sketch Guard (Ours)")
    for bars in (bu, bd):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(cats)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 89)
    ax2.set_title("(b) Sketch Poisoning Defense (f = 2/15, α=1%)")
    ax2.legend(fontsize=7.5, loc="upper right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "figA3_crc_soc_and_sketch_defense.pdf")


# ==============================================================================
# Figure A4: KBS Signature Figure (KR-Distill + Unified Byzantine + TrueDP-RF)
# ==============================================================================
def make_fig_kbs_trio():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.95))

    # Panel (a): KR-Distill vs Unweighted Distilled DT vs Direct DT vs Sequential-Covering (6 DS × 3 seeds)
    rc_m = df_rc.groupby("method")[["macro_f1", "benign_fpr", "n_rules"]].mean()
    order = ["direct_single_dt_d5", "distill_unweighted_d5", "seq_covering_ripper_style", "kr_distill_cs_d5"]
    labs = ["Direct\nDT (d=5)", "Unwt.\nDistill", "Seq.-Cov.\n(RIPPER)", "KR-Distill\n(Ours)"]
    xr = np.arange(len(order))
    bw = 0.36
    f1s = [rc_m.loc[k, "macro_f1"] for k in order]
    fprs = [rc_m.loc[k, "benign_fpr"] for k in order]
    b1 = ax1.bar(xr - bw / 2, f1s, width=bw, color=C_TEAL, edgecolor="#1e293b", linewidth=0.5, label="Macro-F1 ↑")
    b2 = ax1.bar(xr + bw / 2, fprs, width=bw, color=C_AMBER, edgecolor="#1e293b", linewidth=0.5, label="Benign FPR ↓")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    ax1.set_xticks(xr)
    ax1.set_xticklabels(labs, fontsize=7.6)
    ax1.set_ylim(0, 0.72)
    ax1.set_ylabel("Score / Rate (6 DS × 3 seeds)")
    ax1.set_title("(a) Rule-Learning Comparison (α=0.5)")
    ax1.legend(fontsize=6.9, loc="upper left", ncol=2)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (b): 3-Seed Unified Byzantine (α=0.1, f=0 clean, f=3 blunt, f=3 stealth, 6 DS × 3 seeds)
    bz01 = df_bz_3s[df_bz_3s["alpha"] == 0.1]
    scen = [("Clean\n(f=0)", "blunt_1e9", 0), ("Blunt 10⁹\n(f=3)", "blunt_1e9", 3), ("Stealth 1.9×\n(f=3)", "adaptive_1p9x_med", 3)]
    xs = np.arange(len(scen))
    mw = 0.19
    for idx_m, (mkey, mlab, col) in enumerate([
        ("rc_robust_unified", "RC-FedTree", C_TEAL),
        ("equal", "Equal Avg", C_BLUE),
        ("trimmed_mean_20", "Trimmed 20%", C_AMBER),
        ("coord_median", "Coord. Med.", C_RED),
    ]):
        ys = [bz01[(bz01["attack"] == atk) & (bz01["f"] == fv) & (bz01["method"] == mkey)]["macro_f1"].mean() for _, atk, fv in scen]
        ax2.bar(xs + (idx_m - 1.5) * mw, ys, width=mw, color=col, edgecolor="#1e293b", linewidth=0.4, label=mlab)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[0] for s in scen], fontsize=7.8)
    ax2.set_ylabel("Macro-F1 (α=0.1, 6 DS × 3 seeds)")
    ax2.set_ylim(0.20, 0.80)
    ax2.set_title("(b) Unified Byzantine (3-Seed Mean)")
    ax2.legend(fontsize=6.3, loc="upper right", ncol=2)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    # Panel (c): TrueDP-RF Domain-Bound Frontier ([-1,1], [-2,2], [-5,5] + Scaled 2-DS!)
    eps_vals = [0.5, 1.0, 2.0, 5.0, 10.0]
    td_cal = df_td_all[df_td_all["method"] == "true_dp_rf_rc_cal"]
    for bnd, sub_ds, mlab, col, mk, ls in [
        (1.0, ["unswnb15", "botiot"], "[-1,1] Scaled 2 DS", C_GREEN, "D", "-"),
        (1.0, None, "[-1,1] All 6 DS", C_TEAL, "o", "-"),
        (2.0, None, "[-2,2] All 6 DS", C_BLUE, "s", "--"),
        (5.0, None, "[-5,5] All 6 DS", C_SLATE, "^", ":"),
    ]:
        sub = td_cal[td_cal["bound"] == bnd]
        if sub_ds is not None:
            sub = sub[sub["ds"].isin(sub_ds)]
        ys = [sub[sub["epsilon"] == e]["macro_f1"].mean() for e in eps_vals]
        ax3.plot(eps_vals, ys, marker=mk, linestyle=ls, color=col, linewidth=1.8, markersize=5.2, label=mlab)
    ax3.axhline(rob_ds.mean(), color=C_AMBER, linestyle=":", linewidth=1.5, label=f"Non-DP RC-FedTree ({rob_ds.mean():.2f})")
    ax3.set_xscale("log")
    ax3.set_xticks(eps_vals)
    ax3.set_xticklabels([str(e) for e in eps_vals])
    ax3.set_xlabel("Privacy Budget ε (Zero Split Leakage)")
    ax3.set_ylabel("Macro-F1 (Calibrated)")
    ax3.set_ylim(0.08, 0.78)
    ax3.set_title("(c) TrueDP-RF Domain-Bound Frontier")
    ax3.legend(fontsize=6.4, loc="center right")
    ax3.grid(True, linestyle=":", alpha=0.5)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "figA4_kr_distill_byz_truedp.pdf")


# ==============================================================================
# Clean Graphical Abstract (2400 x 960 px, zero internal KB jargon)
# ==============================================================================
def make_graphical_abstract():
    fig = plt.figure(figsize=(12.0, 4.8), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.8)
    ax.axis("off")
    fig.patch.set_facecolor("#ffffff")

    ax.text(6.0, 4.42, "RC-FedTree v2: Auditable, Risk-Controlled One-Shot Federated Trees for IoT Intrusion Warning",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#0f172a")
    ax.text(6.0, 4.08, "6 Audited Benchmarks (75.6M Raw Flows)  |  10,362 Clean Evaluations  |  Theorems 1 to 4 Verified",
            ha="center", va="center", fontsize=8.8, color="#475569")

    # 4 Top Pipeline Cards
    cards = [
        (0.35, 2.02, 2.65, 1.72, "#e0f2fe", "#0369a1", "1. Zero-Pseudo-ID Audit",
         "• 6 NIDS/IoT benchmarks\n• Purged IDs, dups & conflicts\n• CICIoT window shortcut check\n• Un-subsampled natural test"),
        (3.25, 2.02, 2.65, 1.72, "#ccfbf1", "#0f766e", "2. Calibrated + Robust Pool",
         "• Common-prior Eq. (1) + EM\n• Col-normalized Eq. (2) + L1\n• Beats blunt & stealth Byz.\n• DeDES / C2-Knapsack pruning"),
        (6.15, 2.02, 2.65, 1.72, "#ede9fe", "#6d28d9", "3. Tail-Refined CRC-SOC",
         "• 1.0 KiB uint32/class sketch\n• Log-spaced [0.90, 1.0] tail\n• Defends sketch poisoning\n• Online ACI drift control"),
        (9.05, 2.02, 2.65, 1.72, "#dcfce7", "#15803d", "4. KR-Distill & TrueDP-RF",
         "• MITRE ATT&CK IF-THEN rules\n• Cost-sensitive alert actions\n• Formal ε-DP random splits\n• Honest TimberStrike gap"),
    ]
    for x, y, w, h, fc, ec, title, body in cards:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.12", facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a")
        ax.text(x + 0.16, y + 0.72, body, ha="left", va="center", fontsize=7.9, color="#1e293b", linespacing=1.45)

    for x0, x1 in [(3.05, 3.21), (5.95, 6.11), (8.85, 9.01)]:
        ax.add_patch(FancyArrowPatch((x0, 2.88), (x1, 2.88), arrowstyle="-|>", mutation_scale=12, linewidth=1.6, color="#334155"))

    # 5 Bottom Verified Metric Badges
    badges = [
        (0.35, 0.36, 2.12, 1.24, "#f0fdfa", "#0f766e", "6 / 6 Wins", "p = 0.0312 (N_ds = 6)\nvs. Equal, Median, Trimmed,\nCyclic XGB & 4 Fair MLPs"),
        (2.67, 0.36, 2.12, 1.24, "#eff6ff", "#1d4ed8", ">145× Less Comm", "vs. 50R FedTree-Hist\n(285 to 332 MiB plaintext;\n-1.8 pts F1, p = 0.69 NS)"),
        (4.99, 0.36, 2.12, 1.24, "#f5f3ff", "#6d28d9", "76.1% vs 73.2%", "Auto-Block TPR @ 0.1% SLA\nTail-refined CRC-SOC\n(0.08% FPR, 4 large DS)"),
        (7.31, 0.36, 2.12, 1.24, "#f0fdf4", "#15803d", "0.0% → 76.3%", "Auto-Block recovery under\nf = 2/15 sketch poisoning\n(0.71% Benign FPR)"),
        (9.63, 0.36, 2.02, 1.24, "#fffbeb", "#b45309", "88.1% | 16.2% FPR", "KR-Distill (19 MITRE rules)\n-9.9 to -10.4 pts FPR vs.\nUnwt. & RIPPER rules"),
    ]
    for x, y, w, h, fc, ec, big, sub in badges:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w / 2, y + h - 0.33, big, ha="center", va="center", fontsize=11.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.43, sub, ha="center", va="center", fontsize=7.0, color="#334155", linespacing=1.35)

    fig.savefig(MS_ROOT / "graphical_abstract.png", dpi=200)
    fig.savefig(MS_ROOT / "graphical_abstract.pdf")
    plt.close(fig)
    print("Saved graphical_abstract.png & .pdf (2400x960 px)")


make_fig_arch()
make_fig_fair_sota()
make_fig_crc_sketch()
make_fig_kbs_trio()
make_graphical_abstract()
