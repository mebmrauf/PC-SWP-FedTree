"""Draws figures/figA1_architecture.pdf at print width (7.2 in). No text is below 7 pt."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
BOXES = [
    ("#e0f2fe", "#0369a1", "1. Data audit", "10 benchmarks\n84.9M raw rows\nIDs, IPs, ports\nremoved\nDuplicates and\nlabel conflicts\nremoved"),
    ("#ccfbf1", "#0f766e", "2. One upload\nof tree models", "Local XGBoost\nReliability probe\nPrior calibration\nPooling weights\nper class\nOptional defences"),
    ("#fef3c7", "#b45309", "3. Selection by\nbyte budget", "Real model sizes\n6 selectors\n0.5 to 4 MiB\n(optional)"),
    ("#f3e8ff", "#7e22ce", "4. Certified\nthreshold", "Pooled sketch\n(Theorems 3, 4) or\none number per\ngateway, safe\nagainst f liars\n(Theorem 6)"),
    ("#dcfce7", "#15803d", "5. Certified\nrule list", "IF-THEN rules\ngrown on client\ndata\nNo trees at\nruntime\n(Theorem 5)"),
]
fig, ax = plt.subplots(figsize=(7.2, 2.25))
ax.set_xlim(0, 7.2); ax.set_ylim(0, 2.25); ax.axis("off")
W, GAP = 1.24, 0.22
for i, (face, edge, title, body) in enumerate(BOXES):
    x = 0.06 + i * (W + GAP)
    ax.add_patch(FancyBboxPatch((x, 0.42), W, 1.77, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor=face, edgecolor=edge, linewidth=1.2))
    ax.text(x + W / 2, 2.0, title, ha="center", va="center", fontsize=7.8, fontweight="bold")
    ax.text(x + W / 2, 1.13, body, ha="center", va="center", fontsize=7.2, linespacing=1.3)
    if i:
        ax.add_patch(FancyArrowPatch((x - GAP + 0.03, 1.3), (x - 0.03, 1.3), arrowstyle="-|>", mutation_scale=8, color="#334155", linewidth=1.2))
ax.text(3.6, 0.17, "Output for each flow: clear, block, or send to an analyst", ha="center", va="center", fontsize=7.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f8fafc", edgecolor="#64748b", linewidth=0.8))
fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "figA1_architecture.pdf", bbox_inches="tight", pad_inches=0.02)
