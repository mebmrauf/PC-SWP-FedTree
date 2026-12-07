import json, os, warnings
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_iot_ids")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Elsevier / IEEE camera-ready typography & vector font embedding
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})
sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "paper_figures_camera_ready"
for sub in ("pdf", "eps", "png_1200dpi"):
    (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

def find_files(filename: str) -> list[Path]:
    found, seen = [], set()
    for p in sorted(ROOT.glob(f"**/{filename}")):
        if "backup" in str(p).lower():
            continue
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            found.append(p)
    return found

def load_jsonl(filename: str) -> pd.DataFrame:
    rows, seen = [], set()
    for p in find_files(filename):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                rk = rec.get("run_key")
                if rk is None or rk not in seen:
                    if rk is not None:
                        seen.add(rk)
                    rows.append(rec)
    return pd.DataFrame(rows)

def save_camera_ready(fig, name: str):
    fig.savefig(OUT_DIR / "pdf" / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "eps" / f"{name}.eps", bbox_inches="tight")
    fig.savefig(OUT_DIR / "png_1200dpi" / f"{name}.png", dpi=1200, bbox_inches="tight")
    plt.close(fig)
    sz_pdf = (OUT_DIR / "pdf" / f"{name}.pdf").stat().st_size / 1024
    sz_png = (OUT_DIR / "png_1200dpi" / f"{name}.png").stat().st_size / (1024 * 1024)
    print(f"  [OK] {name}: PDF={sz_pdf:.1f} KiB | EPS | PNG(1200dpi)={sz_png:.2f} MiB")

print("Loading local experimental JSONL outputs...")
df_tree = load_jsonl("tree_main_results.jsonl")
df_c2 = load_jsonl("c2_pareto_results.jsonl")
df_leak_tree = load_jsonl("leakage_and_temporal_trees.jsonl")
df_ann = load_jsonl("neural_ann_results.jsonl")
df_ann_abl = load_jsonl("neural_ann_ablations.jsonl")
df_snn = load_jsonl("neural_snn_results.jsonl")
df_snn_abl = load_jsonl("neural_snn_ablations.jsonl")
df_a01_tree = load_jsonl("alpha01_tree_results.jsonl")
df_a01_prune = load_jsonl("alpha01_c2_vs_random_pruning.jsonl")
df_a01_neural = load_jsonl("alpha01_neural_results.jsonl")

for nm, d in [("tree", df_tree), ("c2", df_c2), ("leak", df_leak_tree), ("ann", df_ann),
              ("ann_abl", df_ann_abl), ("snn", df_snn), ("snn_abl", df_snn_abl),
              ("a01_tree", df_a01_tree), ("a01_prune", df_a01_prune), ("a01_neural", df_a01_neural)]:
    print(f"  {nm:<10s}: {len(d):4d} rows")

# Unified federated frame
parts = []
t_fed = df_tree[df_tree["stage"] == "federated_pc_c1"].copy()
t_fed["method"] = t_fed["model_family"].str.upper() + " (" + t_fed["variant"] + ")"
parts.append(t_fed)
for df_n in (df_ann, df_snn):
    n_fed = df_n[df_n["stage"].isin(["iterative_fedprox", "oneshot_neural_ensemble"])].copy()
    n_fed["method"] = n_fed.apply(
        lambda r: f"{r['model_family'].upper()} (FedProx final)" if r["stage"] == "iterative_fedprox"
        else f"{r['model_family'].upper()} ({r['variant']})", axis=1
    )
    parts.append(n_fed)
df_fed = pd.concat(parts, ignore_index=True)
df_fed["alpha_str"] = df_fed["alpha"].astype(str)

print("\nExporting 9 Elsevier/IEEE camera-ready figures (Vector PDF + EPS + 1200 DPI PNG)...")

# FIG 1: Matched Controls (alpha = 0.5)
key_order = [
    "XGB (pc_c1_calibrated)", "XGB (equal)", "DT (pc_c1_calibrated)", "DT (equal)",
    "ANN (oneshot_c1_reliability)", "ANN (oneshot_equal)", "ANN (FedProx final)",
    "SNN (oneshot_c1_reliability)", "SNN (oneshot_equal)", "SNN (FedProx final)",
]
sub1 = df_fed[df_fed["method"].isin(key_order) & (df_fed["alpha_str"] == "0.5")]
fig, ax = plt.subplots(figsize=(11.5, 5.2))
order_p = [m for m in key_order if m in sub1["method"].unique()]
sns.barplot(data=sub1, x="dataset", y="macro_f1", hue="method", hue_order=order_p, errorbar="sd", ax=ax)
ax.set_title("Matched Controls (Clean Features, α = 0.5): Isolating Model Family vs. Aggregation Protocol")
ax.set_ylabel("Test Macro-F1 (mean ± std across 3 seeds)")
ax.set_xlabel("")
ax.set_ylim(max(0.25, sub1["macro_f1"].min() - 0.08), 1.02)
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.5)
save_camera_ready(fig, "fig1_matched_controls_family_vs_aggregation")

# FIG 2: True Cost of Federation (Bagged-15 Control)
cs = df_tree[df_tree["stage"] == "centralized_single"].copy(); cs["Group"] = "Centralized Single"
cb = df_tree[df_tree["stage"] == "centralized_bagged15"].copy(); cb["Group"] = "Centralized Bagged-15"
fe = df_tree[(df_tree["stage"] == "federated_pc_c1") & (df_tree["variant"] == "equal") & (df_tree["alpha"].astype(str) == "0.5")].copy(); fe["Group"] = "Federated Equal (α=0.5)"
fp = df_tree[(df_tree["stage"] == "federated_pc_c1") & (df_tree["variant"] == "pc_c1_calibrated") & (df_tree["alpha"].astype(str) == "0.5")].copy(); fp["Group"] = "Federated PC-C1 (α=0.5)"
df2 = pd.concat([cs, cb, fe, fp], ignore_index=True)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True)
for ax, mtype in zip(axes, ("dt", "xgb")):
    sns.barplot(data=df2[df2["model_family"] == mtype], x="dataset", y="macro_f1", hue="Group", errorbar="sd", ax=ax)
    ax.set_title(f"{mtype.upper()}: Separating Bagging Gain from True Federation Cost")
    ax.set_ylabel("Test Macro-F1" if mtype == "dt" else "")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
axes[0].legend_.remove()
axes[1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5)
fig.tight_layout()
save_camera_ready(fig, "fig2_true_cost_of_federation_bagged_control")

# FIG 3: CICIoT2023 Rare-Class Recovery
cm_files = find_files("ciciot2023_alpha05_xgb_modes.json")
cm_d = json.loads(cm_files[0].read_text(encoding="utf-8"))
modes_show = [m for m in ("equal", "sample_weighted", "c1_reliability", "pc_c1_calibrated") if m in cm_d]
cls_names = list(cm_d[modes_show[0]]["metrics"]["per_class_f1"].keys())
plot_rows = [{"Class": c, "Mode": m, "F1": cm_d[m]["metrics"]["per_class_f1"][c]} for m in modes_show for c in cls_names]
fig, ax = plt.subplots(figsize=(10.5, 4.9))
sns.barplot(data=pd.DataFrame(plot_rows), x="Class", y="F1", hue="Mode", ax=ax)
ax.set_title("CICIoT2023 Per-Class F1 under Severe Label Skew (α = 0.5): Prior-Calibrated PC-C1 Recovery", pad=30)
ax.set_ylabel("Per-Class Test F1")
ax.set_ylim(0, 1.05)
ax.tick_params(axis="x", rotation=25)
ax.legend(title="", loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True, fontsize=9.5)
save_camera_ready(fig, "fig3_ciciot2023_rare_class_recovery")

# FIG 4: C2 Edge Compression Pareto Frontier (alpha = 0.5)
sub_c2 = df_c2[(df_c2["model_family"] == "xgb") & (df_c2["alpha"].astype(str) == "0.5")]
agg_c2 = sub_c2.groupby(["budget_m", "xgb_rounds"])[["macro_f1", "model_size_mb", "total_bidir_mb_per_client", "size_reduction_pct"]].mean().reset_index()
fig, ax = plt.subplots(figsize=(8.6, 5.0))
offset_map = {25: (6, -11), 50: (5, 5), 100: (5, 4)}
for b_lim, g in agg_c2.groupby("xgb_rounds"):
    g = g.sort_values("model_size_mb")
    ax.plot(g["model_size_mb"], g["macro_f1"], marker="o", linewidth=2.2, label=f"XGB Rounds B={int(b_lim)}")
    ox, oy = offset_map.get(int(b_lim), (5, 4))
    for r in g.itertuples():
        # Fine-tune crowded M=10/M=5 region near x=2.8..3.0
        dy = oy
        dx = ox
        if int(b_lim) == 25 and int(r.budget_m) == 3:
            dx, dy = 6, -3
        elif int(b_lim) == 25 and int(r.budget_m) == 15:
            dx, dy = 5, 5
        elif int(b_lim) == 50 and int(r.budget_m) == 5:
            dx, dy = -26, 6
        ax.annotate(f"M={int(r.budget_m)}", (r.model_size_mb, r.macro_f1), textcoords="offset points", xytext=(dx, dy), fontsize=8)
ax.set_xlabel("Pruned Ensemble Size / Server-to-Client Download (MiB)")
ax.set_ylabel("Mean Test Macro-F1 across 4 Datasets (α = 0.5)")
ax.set_title("C2 Data-Free Edge Compression Pareto Frontier (PC-SWP-FedTree XGBoost)")
ax.set_xlim(0.3, 17.5)
ax.legend(title="Booster Truncation", loc="lower right")
save_camera_ready(fig, "fig4_c2_edge_compression_pareto")

# FIG 5: Identifier Leakage & Temporal Generalization
clean_05 = df_tree[(df_tree["stage"] == "federated_pc_c1") & (df_tree["model_family"] == "xgb") & (df_tree["variant"] == "pc_c1_calibrated") & (df_tree["alpha"].astype(str) == "0.5")].copy()
clean_05["Protocol"] = "Clean Stratified (No IDs)"
wid_05 = df_leak_tree[(df_leak_tree["ablation"] == "with_identifiers") & (df_leak_tree["model_family"] == "xgb") & (df_leak_tree["variant"] == "fed_pc_c1_calibrated")].copy()
wid_05["Protocol"] = "With Identifiers (Ports/ts)"
tmp_05 = df_leak_tree[(df_leak_tree["ablation"] == "temporal_clean") & (df_leak_tree["model_family"] == "xgb") & (df_leak_tree["variant"] == "fed_pc_c1_calibrated")].copy()
tmp_05["Protocol"] = "Clean Temporal / File-Grouped"
df5 = pd.concat([wid_05, clean_05, tmp_05], ignore_index=True)
fig, ax = plt.subplots(figsize=(9.5, 4.6))
sns.barplot(data=df5, x="dataset", y="macro_f1", hue="Protocol", errorbar="sd", ax=ax)
ax.set_title("Impact of Testbed Identifier Leakage & Temporal Splitting (Federated XGBoost PC-C1, α = 0.5)")
ax.set_ylabel("Test Macro-F1 (mean ± std)")
ax.set_xlabel("")
ax.set_ylim(0.4, 1.03)
save_camera_ready(fig, "fig5_leakage_and_temporal_generalization")

# FIG 6: ToN-IoT TreeSHAP Comparison
d1 = pd.read_csv(find_files("shap_toniot_with_ids.csv")[0]).head(10).iloc[::-1]
d2 = pd.read_csv(find_files("shap_toniot_clean.csv")[0]).head(10).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
axes[0].barh(d1["feature"], d1["mean_abs_shap"], color=["#d9534f" if b else "#4a7bb0" for b in d1["is_identifier"]])
axes[0].set_title("ToN-IoT Top-10 SHAP (With IDs; Red = Testbed Identifier)")
axes[0].set_xlabel("Mean |SHAP value|")
axes[1].barh(d2["feature"], d2["mean_abs_shap"], color="#4a7bb0")
axes[1].set_title("ToN-IoT Top-10 SHAP (Clean Protocol + Flow Features)")
axes[1].set_xlabel("Mean |SHAP value|")
fig.tight_layout()
save_camera_ready(fig, "fig6_toniot_shap_leakage_comparison")

# FIG 7: Neural Central-Val Oracle Gap
n_iter = pd.concat([df_ann[df_ann["stage"] == "iterative_fedprox"], df_snn[df_snn["stage"] == "iterative_fedprox"]], ignore_index=True)
sub7 = n_iter[n_iter["alpha"].astype(str) == "0.5"].groupby(["dataset", "model_family"])[["macro_f1", "best_val_round_macro_f1"]].mean().reset_index()
m7 = sub7.melt(id_vars=["dataset", "model_family"], value_vars=["best_val_round_macro_f1", "macro_f1"], var_name="Sel", value_name="Macro-F1")
m7["Series"] = m7["model_family"].str.upper() + " — " + m7["Sel"].replace({"best_val_round_macro_f1": "Best Val Round (Oracle)", "macro_f1": "Final Round (Realistic)"})
fig, ax = plt.subplots(figsize=(9.8, 4.6))
sns.barplot(data=m7, x="dataset", y="Macro-F1", hue="Series", ax=ax)
ax.set_title("Central-Validation Oracle Inflation in Iterative Neural FL (Clean Features, α = 0.5)")
ax.set_ylabel("Test Macro-F1")
ax.set_xlabel("")
ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8.5)
save_camera_ready(fig, "fig7_neural_oracle_vs_final_round")

# FIG 8: FedProx mu-Sensitivity, SNN Exclude-LIF & SNN +74% SOPs Surge
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
mu_rows = []
for fam, df_main, df_abl in [("ANN", df_ann, df_ann_abl), ("SNN", df_snn, df_snn_abl)]:
    base = df_main[(df_main["stage"] == "iterative_fedprox") & (df_main["seed"] == 42) & (df_main["alpha"].astype(str) == "0.5") & (df_main["dataset"].isin(["edgeiiot", "cicids2017"]))]
    for r in base.itertuples():
        mu_rows.append({"Family": fam, "Dataset": r.dataset, "Setting": "μ=0.01 (Default)", "Macro-F1": r.macro_f1})
    for r in df_abl[df_abl["ablation"] == "fedprox_mu_sensitivity"].itertuples():
        mu_rows.append({"Family": fam, "Dataset": r.dataset, "Setting": f"μ={r.mu:g}", "Macro-F1": r.macro_f1})
    for r in df_abl[df_abl["ablation"] == "snn_exclude_lif_averaging"].itertuples():
        mu_rows.append({"Family": fam, "Dataset": r.dataset, "Setting": "Exclude-LIF", "Macro-F1": r.macro_f1})
df_mu = pd.DataFrame(mu_rows)
order_s = [s for s in ["μ=0", "μ=0.001", "μ=0.01 (Default)", "μ=0.1", "Exclude-LIF"] if s in df_mu["Setting"].unique()]
sns.barplot(data=df_mu, x="Setting", y="Macro-F1", hue="Family", order=order_s, errorbar="sd", ax=axes[0])
axes[0].set_title("FedProx μ-Sensitivity & SNN Exclude-LIF Collapse (α = 0.5)")
axes[0].set_ylabel("Test Macro-F1 (Mean across Edge-IIoT & CICIDS2017)")
axes[0].set_xlabel("")
axes[0].tick_params(axis="x", rotation=18)

snn_sops = df_snn[df_snn["sops_per_sample"].notna() & df_snn["stage"].isin(["centralized", "iterative_fedprox"])].copy()
snn_sops["Regime"] = snn_sops["stage"].replace({"centralized": "Centralized SNN", "iterative_fedprox": "Federated FedProx SNN"})
snn_sops["SOPs_k"] = snn_sops["sops_per_sample"] / 1000.0
sns.barplot(data=snn_sops, x="dataset", y="SOPs_k", hue="Regime", errorbar="sd", ax=axes[1])
axes[1].set_title("Federation Erodes SNN Spike Sparsity (+74% SOPs/Sample)")
axes[1].set_ylabel("Synaptic Operations per Flow (kSOPs)")
axes[1].set_xlabel("")
axes[1].set_ylim(0, 162)
axes[1].legend(loc="upper left", frameon=True, fontsize=9)
axes[1].tick_params(axis="x", rotation=15)
fig.tight_layout()
save_camera_ready(fig, "fig8_neural_mu_lif_and_snn_sops_surge")

# FIG 9: Extreme Pathological Skew (alpha = 0.1) + C2 vs Random Pruning
t01 = df_a01_tree.copy()
t01["Method"] = t01["model_family"].str.upper() + " (" + t01["variant"] + ")"
n01 = df_a01_neural.copy()
n01["Method"] = n01.apply(
    lambda r: f"{r['model_family'].upper()} (FedProx final)" if "fedprox" in str(r["stage"])
    else f"{r['model_family'].upper()} ({r['variant']})", axis=1
)
df_a01_all = pd.concat([t01[["Method", "dataset", "macro_f1"]], n01[["Method", "dataset", "macro_f1"]]], ignore_index=True)
tab8 = df_a01_all.pivot_table(index="Method", columns="dataset", values="macro_f1", aggfunc="mean")
tab8["Mean_4DS"] = tab8.mean(axis=1)

fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
show_m = [
    "XGB (pc_c1_calibrated)", "DT (pc_c1_calibrated)", "XGB (equal)", "DT (equal)",
    "ANN (oneshot_c1_reliability)", "ANN (FedProx final)", "ANN (oneshot_equal)",
    "SNN (oneshot_c1_reliability)", "SNN (FedProx final)", "SNN (oneshot_equal)",
]
sub_a = tab8.loc[[m for m in show_m if m in tab8.index]].reset_index()
pal = ["#2b5c8f", "#3f8f5f", "#6e9bc5", "#7cb894", "#8e63a8", "#c27ba0", "#b69ac8", "#d9822b", "#d9534f", "#e8b384"]
axes[0].barh(sub_a["Method"].iloc[::-1], sub_a["Mean_4DS"].iloc[::-1], color=pal[:len(sub_a)][::-1])
for y_i, v in enumerate(sub_a["Mean_4DS"].iloc[::-1]):
    axes[0].text(v + 0.008, y_i, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
axes[0].set_xlim(0.30, 0.94)
axes[0].set_xlabel("Mean Test Macro-F1 across 4 Datasets (α = 0.1)")
axes[0].set_title("Pathological Skew (α = 0.1): Tree Dominance & C1 > FedProx Reversal")

sub_pr = df_a01_prune[(df_a01_prune["model_family"] == "xgb") & (df_a01_prune["xgb_rounds"] == 100)]
label_map = {
    "c2_submodular": "C2 Submodular + PC-C1 (100% Cov)",
    "random_pc_c1_calibrated": "Random Clients + PC-C1",
    "random_equal": "Random Clients + Equal Avg",
}
for sel, sty in [("c2_submodular", ("#2b5c8f", "o", "-")),
                 ("random_pc_c1_calibrated", ("#d9822b", "s", "--")),
                 ("random_equal", ("#d9534f", "^", ":"))]:
    g = sub_pr[sub_pr["selector"] == sel].groupby("budget_m")["macro_f1"].mean().reset_index()
    axes[1].plot(g["budget_m"], g["macro_f1"], color=sty[0], marker=sty[1], linestyle=sty[2], linewidth=2.2, label=label_map[sel])
p_opt = df_a01_prune[(df_a01_prune["model_family"] == "xgb") & (df_a01_prune["selector"] == "c2_submodular") & (df_a01_prune["budget_m"] == 10) & (df_a01_prune["xgb_rounds"] == 25)]["macro_f1"].mean()
axes[1].scatter([10], [p_opt], color="#2ca02c", s=90, zorder=6, label=f"C2 M=10, B=25 ({p_opt:.4f}, 1.66 MiB, -80%)")
axes[1].set_xticks([3, 5, 7, 10, 15])
axes[1].set_xlabel("Selected Client Budget M (out of K = 15)")
axes[1].set_ylabel("Mean Test Macro-F1 (4 Datasets × 3 Seeds)")
axes[1].set_title("C2 Submodular Coverage Pruning vs. Random Pruning (XGB, α = 0.1)")
axes[1].legend(loc="lower right", fontsize=8.5, frameon=True)
fig.tight_layout()
save_camera_ready(fig, "fig9_extreme_skew_alpha01_and_c2_vs_random")

print(f"\nALL 9 CAMERA-READY FIGURES SAVED TO: {OUT_DIR}")
