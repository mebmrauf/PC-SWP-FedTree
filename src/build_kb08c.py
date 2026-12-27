"""Builds KB08c_part3_only.ipynb (CPU, ~3 min total): DeDES vs C2-Knapsack, 95%-benign prior-shift U_0 EM, unified blunt+adaptive Byzantine."""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text()
# Extract setup & part3 from build_kb08b.py cleanly by re-running import-free extraction
b8b = (REPO / "src" / "build_kb08b.py").read_text()
setup_src = b8b.split("cell_setup = r'''\n")[1].split("\n'''")[0]
part3_src = b8b.split("cell_part3 = r'''\n")[1].split("\n'''")[0]

for s in [CORE_SRC, setup_src, part3_src]:
    ast.parse(s)

OUT_NB = REPO / "notebooks" / "KB08c_part3_only.ipynb"
nb = {
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": ["# KB08c (Path A, CPU ~3 min): Part 3 Only (`DeDES` vs `C2-Knapsack`, Severe Prior-Shift `U_0` EM, Unified Blunt & Adaptive Byzantine)\n", "\n", "Fixes the 7-class `supp` slice in `estimate_target_prior_mlls_em()`.\n"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in CORE_SRC.splitlines()]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in setup_src.splitlines()]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in part3_src.splitlines()]},
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2))
print(f"Saved valid notebook: {OUT_NB} ({len(nb['cells'])} cells)")
