"""Build the KB18 notebooks: the four added benchmarks rerun on one reproducible row order.

The loader used in KB14 to KB17 removed duplicates with polars `unique` and an anti join, neither of
which keeps the row order, so each Kaggle session split these benchmarks differently. KB18 keeps the
order and stores a fingerprint of rows and splits, so results of the four notebooks can be paired.
The older builders are left unchanged because they document the notebooks that were run.
"""
from build_kb15 import SRC, sub, write_nb
import build_kb16 as k16
import build_kb17 as k17

NAMES18 = [(a, b.replace("KB16", "KB18")) for a, b in k16.NAMES4]

cell_ordered = sub(k16.cell_new4, [
    ('clean.unique(subset=num_cols + ["y"], keep="first")',
     'clean.unique(subset=num_cols + ["y"], keep="first", maintain_order=True)'),
    ('dedup.join(conflicts, on=num_cols, how="anti")',
     'dedup.join(conflicts, on=num_cols, how="anti", maintain_order="left")'),
])

# Runs after the helper cell, which defines split_60_20_20.
cell_fingerprint = r'''
import hashlib

def _sha(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]

for _ds, _o in LOADED_DS.items():
    AUDITS[_ds]["rows_sha"] = _sha(_o["X"], _o["y"])
    AUDITS[_ds]["split_sha"] = {str(s): _sha(*[np.asarray(i, dtype=np.int64) for i in split_60_20_20(_o["y"], s)]) for s in (42, 43, 44)}
    print("[FINGERPRINT]", _ds, AUDITS[_ds]["rows_sha"], AUDITS[_ds]["split_sha"])
OUT_AUDIT.write_text(json.dumps(AUDITS, indent=2))
assert len(LOADED_DS) == 4, f"expected 4 datasets, got {list(LOADED_DS)}"
'''

if __name__ == "__main__":
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    for tag, what, body, desc in (
        ("a", "trees_4_added_datasets", k16.cell_run, "KB16b on the reproducible splits. CPU."),
        ("b", "pruning_drift_latency_4_added_datasets", k17.cell_run, "KB17b on the reproducible splits. CPU."),
        ("c", "neural_4_added_datasets", k16.cell_neural, "KB16d on the reproducible splits. GPU T4 x2."),
        ("d", "fedlc_tau_4_added_datasets", k17.cell_tau, "KB17d on the reproducible splits. GPU T4 x2."),
    ):
        stem = f"kb18{tag}_{what}"
        write_nb(f"KB18{tag}_{what}.ipynb", f"# RC-FedTree KB18{tag}: {what.replace('_', ' ')}\n\n{desc}",
                 [core, k16.renamed(cell_ordered, NAMES18, stem), k16.cell_helpers + cell_fingerprint, body.replace("KB16 ", "KB18 ").replace("KB17 ", "KB18 ").replace("kb16_scores", "kb18_scores")])
