"""
Compares the paper's tables with the same tables built from the superseded logs of the four added benchmarks
(KB16b, KB16d, KB17b, KB17d instead of KB18), and lists every significance decision that differs.

  python src/compare_reruns.py        # writes results/paper_tables_v5/table_rerun_*.csv
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from run_logs import KB18_REPLACES

REPO = Path(__file__).resolve().parents[1]
LOGS = REPO / "results" / "metrics_v2"
OUT = REPO / "results" / "paper_tables_v5"


def start(tmp, name, keep):
    """Starts both table generators on a private copy of the selected logs."""
    logs, out = tmp / name / "logs", tmp / name / "tables"
    logs.mkdir(parents=True)
    for p in LOGS.glob("kb1[678]*"):
        if keep(p.name) and p.suffix in (".jsonl", ".json"):
            shutil.copy(p, logs)
    jobs = []
    for i, gen in enumerate(("generate_kb16_artifacts.py", "generate_kb17_artifacts.py")):
        cmd = [sys.executable, str(REPO / "src" / gen), "--logs", str(logs), "--out", str(out / str(i))]
        jobs.append(subprocess.Popen(cmd + (["--figs", str(tmp / name / "figs")] if i == 0 else []), stdout=subprocess.DEVNULL))
    return out, jobs


def main():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        old, j1 = start(t, "superseded", lambda n: not n.startswith("kb18"))
        new, j2 = start(t, "current", lambda n: not n.startswith(tuple(KB18_REPLACES)))
        assert not any([j.wait() for j in j1 + j2]), "a table generator failed"
        rd = lambda d, f, **k: pd.read_csv(d / f, **k)
        rows, flips = [], []

        def add(what, f, key, val):
            a, b = (rd(d, f).set_index(key)[val] for d in (old, new))
            for k in b.index:
                rows.append({"quantity": what, "item": k if isinstance(k, str) else " | ".join(map(str, k)), "metric": val,
                             "superseded": a[k], "current": b[k], "change": b[k] - a[k]})

        add("main comparison", "0/table_main_by_alpha.csv", ["alpha", "method"], "macro_f1_8cls")
        nd = [rd(d, "0/table_natural_day.csv", header=[0, 1], index_col=0)[("macro_f1_8cls", "mean")] for d in (old, new)]
        rows += [{"quantity": "natural days", "item": m, "metric": "macro_f1_8cls", "superseded": nd[0][m], "current": nd[1][m],
                  "change": nd[1][m] - nd[0][m]} for m in nd[1].index]
        for c in ("benign_fpr", "auto_block_tpr", "soc_cost"):
            add("rule lists and teacher", "0/table_rules.csv", ["method", "alpha_soc"], c)
        add("capture-day calibration", "1/table_day_shift.csv", ["calibration", "alpha_soc", "method"], "benign_fpr")
        for f, key, p in (("0/table_significance.csv", ["alpha", "comparator"], "holm_p_within_alpha"),
                          ("0/table_significance_ablation.csv", ["alpha", "comparator"], "holm_p_within_alpha"),
                          ("1/table_pruning_significance.csv", None, "holm")):
            a, b = rd(old, f), rd(new, f)
            p = next(c for c in b if p in c)
            k = key or [c for c in ("K", "alpha", "budget_mb", "versus") if c in b]
            j = a.set_index(k)[[p]].join(b.set_index(k)[[p]].rename(columns={p: "new"})).dropna()
            j.columns = ["holm_p_superseded", "holm_p_current"]
            j.index = [" | ".join(map(str, i)) for i in j.index]
            flips.append(j.assign(table=Path(f).stem, decision_changed=(j.iloc[:, 0] < 0.05) != (j.iloc[:, 1] < 0.05)))
        pd.DataFrame(rows).round(5).to_csv(OUT / "table_rerun_changes.csv", index=False)
        fl = pd.concat(flips)
        fl.round(5).to_csv(OUT / "table_rerun_tests.csv", index_label="test")
        print(len(fl), "tests; changed decisions:\n", fl[fl.decision_changed].to_string())


if __name__ == "__main__":
    main()
