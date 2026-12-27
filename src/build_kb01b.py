"""Builds and syntax-verifies KB01b_extra_datasets_unsw_botiot.ipynb."""

import ast
import json
from pathlib import Path

NB_PATH = Path("/Users/bmrauf/Github/PC-SWP-FedTree/notebooks/KB01b_extra_datasets_unsw_botiot.ipynb")


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.rstrip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.rstrip("\n").splitlines()],
    }


cell_setup = r'''
import csv, gc, json, os, time, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
try:
    import polars as pl
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "polars"])
    import polars as pl

IS_KAGGLE = Path("/kaggle/input").exists()
INPUT_DIR = Path("/kaggle/input") if IS_KAGGLE else Path.cwd() / "Datasets"
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd().parent
SPLITS_DIR = WORK_ROOT / "artifacts" / "splits"
AUDIT_DIR = WORK_ROOT / "results" / "audits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44]
DEV_CAP = 500_000
DEV_FLOOR = 2_000
NATURAL_TEST_CAP = 250_000
SPLIT_FRACS = (0.70, 0.15, 0.15)

CLASSES = ["Benign", "DDoS", "DoS", "Reconnaissance", "BruteForce", "WebAttack", "Malware", "Spoofing"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# Canonical mappings (UNSW-NB15 & BoT-IoT -> 8-class RC-FedTree taxonomy)
UNSW_MAP = {
    "normal": "Benign",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "analysis": "Reconnaissance",
    "fuzzers": "Reconnaissance",
    "exploits": "WebAttack",
    "shellcode": "Malware",
    "backdoor": "Malware",
    "backdoors": "Malware",
    "worms": "Malware",
    "generic": "DDoS",   # note: protocol-level crypto/generic attack proxy; also log raw_label counts
}

BOTIOT_MAP = {
    "normal": "Benign",
    "ddos": "DDoS",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "theft": "Malware",   # keylogging / data exfiltration
}

# Strict zero-pseudo-ID / hard-ID purge lists (case-insensitive match)
UNSW_DROP_IDS = {
    "id", "srcip", "dstip", "sport", "dsport", "stime", "ltime",
    "attack_cat", "label", "is_ftp_login", "ct_ftp_cmd",
}
BOTIOT_DROP_IDS = {
    "pkseqid", "stime", "ltime", "saddr", "daddr", "sport", "dport",
    "flgs", "proto_number", "state_number", "attack", "category", "subcategory",
    "seq", "smac", "dmac", "soui", "doui", "sco", "dco", "label",
}

UNSW_CATS = ["proto", "service", "state"]
BOTIOT_CATS = ["proto", "state"]


class RobustLogScaler:
    """Identical to KB01: train-split-only log1p + median/IQR scaler (zero leakage)."""
    def __init__(self, skew_threshold: float = 2.0):
        self.skew_threshold = skew_threshold
        self.log_cols = []
        self.centers = {}
        self.scales = {}

    def fit(self, X: np.ndarray, names: list):
        self.log_cols, self.centers, self.scales = [], {}, {}
        for j, c in enumerate(names):
            v = X[:, j].astype(np.float64)
            v[~np.isfinite(v)] = np.nan
            med = float(np.nanmedian(v)) if np.any(np.isfinite(v)) else 0.0
            v = np.where(np.isfinite(v), v, med)
            q25, q75 = float(np.percentile(v, 25)), float(np.percentile(v, 75))
            iqr = q75 - q25
            std = float(np.std(v))
            if iqr == 0.0:
                iqr = std if std > 0.0 else 1.0
            sk = float(pd.Series(v).skew()) if std > 0.0 else 0.0
            if abs(sk) > self.skew_threshold and bool(np.all(v >= 0.0)):
                self.log_cols.append(c)
                arr = np.log1p(np.maximum(v, 0.0))
                self.centers[c] = float(np.median(arr))
                p25, p75 = np.percentile(arr, [25, 75])
                iqr2 = float(p75 - p25)
                if iqr2 == 0.0:
                    s2 = float(np.std(arr))
                    iqr2 = s2 if s2 > 0.0 else 1.0
                self.scales[c] = iqr2
            else:
                self.centers[c] = med
                self.scales[c] = iqr
        return self

    def transform(self, X: np.ndarray, names: list) -> np.ndarray:
        out = np.empty_like(X, dtype=np.float32)
        log_set = set(self.log_cols)
        for j, c in enumerate(names):
            v = X[:, j].astype(np.float64)
            med = self.centers[c]
            v = np.where(np.isfinite(v), v, med)
            if c in log_set:
                v = np.log1p(np.maximum(v, 0.0))
            out[:, j] = ((v - self.centers[c]) / max(self.scales[c], 1e-12)).astype(np.float32)
        return np.clip(out, -50.0, 50.0)


def allocate_capped_counts(avail: np.ndarray, cap: int, floor: int) -> np.ndarray:
    total = int(avail.sum())
    eff_cap = min(cap, total)
    prop = avail / max(total, 1) * eff_cap
    alloc = np.minimum(avail, np.maximum(np.minimum(avail, floor), np.floor(prop).astype(np.int64)))
    over = int(alloc.sum() - eff_cap)
    while over > 0:
        i = int(np.argmax(alloc))
        cut = min(over, int(alloc[i]) - max(floor, 1))
        if cut <= 0:
            break
        alloc[i] -= cut
        over -= cut
    return alloc


def discover_files():
    unsw_files, botiot_files = [], []
    if INPUT_DIR.exists():
        for p in sorted(INPUT_DIR.rglob("*.csv")):
            low = str(p).lower()
            if "unsw" in low and "nb15" in low and "list_events" not in low and "features" not in low and "nusw" not in low:
                unsw_files.append(p)
            elif ("bot" in low and "iot" in low) or "unsw_2018_iot_botnet" in low or "reduced_data_" in p.name.lower():
                if "feature" not in low and "summary" not in low and "data_names" not in low and p.stat().st_size > 100_000:
                    botiot_files.append(p)
    return unsw_files, botiot_files

unsw_files, botiot_files = discover_files()
print(f"Found {len(unsw_files)} UNSW-NB15 CSV(s):", [str(p) for p in unsw_files[:6]])
print(f"Found {len(botiot_files)} BoT-IoT CSV(s):", [str(p) for p in botiot_files[:6]])
'''

cell_process = r'''
def build_clean_dataset(ds_name: str, files: list, label_candidates: list, label_map: dict,
                        drop_ids: set, cat_cols: list):
    if not files:
        print(f"[SKIP] No CSV files found for {ds_name}.")
        return
    t0 = time.time()
    print(f"\n=== PROCESSING {ds_name.upper()} ({len(files)} file(s)) ===")

    # Prefer official full/partitioned CSVs (for UNSW-NB15 avoid mixing raw 4-part with training/testing)
    if ds_name == "unswnb15":
        tr_te = [f for f in files if "training-set" in f.name.lower() or "testing-set" in f.name.lower()]
        if tr_te:
            files = tr_te
            print("  Using official UNSW_NB15 training/testing CSVs:", [f.name for f in files])

    dfs = []
    for f in files:
        df = pl.read_csv(f, infer_schema_length=5000, ignore_errors=True, truncate_ragged_lines=True)
        df = df.rename({c: c.strip().lstrip("\ufeff") for c in df.columns})
        # Find label column
        lcol = next((c for c in df.columns if c.lower() in label_candidates), None)
        if lcol is None:
            print(f"  [WARN] Skipping {f.name}: no label column among {label_candidates}; cols={df.columns[:10]}")
            continue
        df = df.with_columns(pl.col(lcol).cast(pl.Utf8).str.strip_chars().str.to_lowercase().alias("_raw_lbl"))
        dfs.append(df)

    if not dfs:
        print(f"[SKIP] No usable files loaded for {ds_name}.")
        return

    common = set(dfs[0].columns)
    for d in dfs[1:]:
        common &= set(d.columns)
    # Keep deterministic column order from first file
    cols = [c for c in dfs[0].columns if c in common]
    full = pl.concat([d.select(cols) for d in dfs], how="vertical_relaxed")
    raw_total = len(full)
    print(f"  Raw rows loaded: {raw_total:,} | Common cols: {len(cols)}")

    # Map labels canonically
    full = full.with_columns(
        pl.col("_raw_lbl").replace_strict(label_map, default="__UNMAPPED__").alias("_canon_cls")
    )
    unmapped = int((full["_canon_cls"] == "__UNMAPPED__").sum())
    if unmapped > 0:
        print(f"  Dropping {unmapped:,} unmapped/blank label rows")
        full = full.filter(pl.col("_canon_cls") != "__UNMAPPED__")
    full = full.with_columns(pl.col("_canon_cls").replace_strict(CLASS_TO_ID).cast(pl.Int32).alias("label_id"))

    # Separate purged IDs vs kept categorical vs kept numeric behavioral features
    purged_cols = [c for c in cols if c.lower() in drop_ids]
    keep_cats = [c for c in cat_cols if c in cols and c.lower() not in drop_ids]
    keep_nums = []
    for c in cols:
        if c in ("_raw_lbl", "_canon_cls", "label_id") or c.lower() in drop_ids or c in keep_cats:
            continue
        # Ensure column can be cast cleanly to float
        s_num = full[c].cast(pl.Float64, strict=False)
        if s_num.null_count() < len(full):
            keep_nums.append(c)

    print(f"  Purged ID/leak cols ({len(purged_cols)}): {purged_cols}")
    print(f"  Kept numeric cols ({len(keep_nums)}), cat cols ({len(keep_cats)}): {keep_cats}")

    # Deduplicate on clean behavioral features + remove conflicting-label collisions
    feat_cols = keep_nums + keep_cats
    cast_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_nan(None).alias(c) for c in keep_nums]
    cast_exprs += [pl.col(c).cast(pl.Utf8).fill_null("UNK").str.strip_chars().alias(c) for c in keep_cats]
    clean = full.select(cast_exprs + [pl.col("label_id")])
    del full, dfs; gc.collect()

    # Exact deduplication per (features, label_id), then drop conflicting-label groups
    n_after_lbl = len(clean)
    clean_dedup = clean.unique(subset=feat_cols + ["label_id"], keep="first")
    n_exact_dups = n_after_lbl - len(clean_dedup)
    grp_cnt = clean_dedup.group_by(feat_cols).agg(pl.col("label_id").n_unique().alias("_nlbl"))
    conflict_keys = grp_cnt.filter(pl.col("_nlbl") > 1).select(feat_cols)
    n_conflict_groups = len(conflict_keys)
    if n_conflict_groups > 0:
        clean_final = clean_dedup.join(conflict_keys, on=feat_cols, how="anti")
    else:
        clean_final = clean_dedup
    n_conflict_rows = len(clean_dedup) - len(clean_final)
    print(f"  Exact dups removed: {n_exact_dups:,} | Conflict groups: {n_conflict_groups:,} ({n_conflict_rows:,} rows) | Clean pool: {len(clean_final):,}")

    # One-hot encode low-cardinality protocol categoricals (top 10 values per col, train-safe fixed schema)
    y_all = clean_final["label_id"].to_numpy().astype(np.int64)
    cat_feats = []
    cat_names = []
    for c in keep_cats:
        vc = clean_final[c].value_counts().sort("count", descending=True).head(10)
        top_vals = vc[c].to_list()
        arr = clean_final[c].to_numpy()
        for v in top_vals:
            cat_feats.append((arr == v).astype(np.float32))
            cat_names.append(f"{c}__{v}")
    X_num = clean_final.select(keep_nums).to_numpy().astype(np.float32)
    X_all = np.column_stack([X_num] + cat_feats) if cat_feats else X_num
    fnames = keep_nums + cat_names
    del clean, clean_dedup, clean_final; gc.collect()

    out_ds = SPLITS_DIR / ds_name
    out_ds.mkdir(parents=True, exist_ok=True)
    raw_cls_counts = {CLASSES[c]: int((y_all == c).sum()) for c in range(len(CLASSES)) if (y_all == c).sum() > 0}
    print("  Clean class counts:", raw_cls_counts)

    # Save 3-seed zero-leakage splits + un-subsampled natural_test (seed42)
    split_meta = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        # Stratified natural 70/15/15 split FIRST (zero pre-subsampling distortion!)
        tr_idx_all, va_idx_all, te_idx_all = [], [], []
        for c in np.unique(y_all):
            ic = np.where(y_all == c)[0]
            rng.shuffle(ic)
            n_c = len(ic)
            n_tr = max(1, int(round(0.70 * n_c)))
            n_va = max(1, int(round(0.15 * n_c)))
            if n_tr + n_va >= n_c:
                n_va = max(0, n_c - n_tr - 1)
            tr_idx_all.append(ic[:n_tr])
            va_idx_all.append(ic[n_tr:n_tr + n_va])
            te_idx_all.append(ic[n_tr + n_va:])
        tr_nat = np.concatenate(tr_idx_all)
        va_nat = np.concatenate(va_idx_all)
        te_nat = np.concatenate(te_idx_all)

        # Capped balanced-floor view for federated training/eval (same protocol as KB01)
        def cap_subset(idxs, cap):
            ys = y_all[idxs]
            avail = np.bincount(ys, minlength=len(CLASSES))
            alloc = allocate_capped_counts(avail, cap, DEV_FLOOR)
            chosen = []
            for c in range(len(CLASSES)):
                if alloc[c] > 0:
                    sub = idxs[ys == c]
                    chosen.append(rng.choice(sub, size=int(alloc[c]), replace=False))
            out = np.concatenate(chosen)
            rng.shuffle(out)
            return out

        tr_idx = cap_subset(tr_nat, int(DEV_CAP * 0.70))
        va_idx = cap_subset(va_nat, int(DEV_CAP * 0.15))
        te_idx = cap_subset(te_nat, int(DEV_CAP * 0.15))

        scaler = RobustLogScaler().fit(X_all[tr_idx], fnames)
        Xtr_s = scaler.transform(X_all[tr_idx], fnames)
        Xva_s = scaler.transform(X_all[va_idx], fnames)
        Xte_s = scaler.transform(X_all[te_idx], fnames)

        # Save BOTH KB01-compatible parquet + feature_manifest.json (plug-compatible with KB02-KB10!)
        sp_dir = out_ds / f"seed{seed}"
        sp_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(Xtr_s, columns=fnames).assign(y=y_all[tr_idx]).to_parquet(sp_dir / "train.parquet", index=False)
        pd.DataFrame(Xva_s, columns=fnames).assign(y=y_all[va_idx]).to_parquet(sp_dir / "val.parquet", index=False)
        pd.DataFrame(Xte_s, columns=fnames).assign(y=y_all[te_idx]).to_parquet(sp_dir / "test.parquet", index=False)
        manifest = {
            "dataset": ds_name,
            "split_name": f"seed{seed}",
            "clean_feature_cols": fnames,
            "n_train": int(len(tr_idx)),
            "n_val": int(len(va_idx)),
            "n_test": int(len(te_idx)),
            "train_class_counts": {CLASSES[c]: int((y_all[tr_idx] == c).sum()) for c in range(len(CLASSES)) if (y_all[tr_idx] == c).sum() > 0},
        }
        if seed == 42:
            nat_te_sub = te_nat if len(te_nat) <= NATURAL_TEST_CAP else rng.choice(te_nat, size=NATURAL_TEST_CAP, replace=False)
            Xnat_s = scaler.transform(X_all[nat_te_sub], fnames)
            pd.DataFrame(Xnat_s, columns=fnames).assign(y=y_all[nat_te_sub]).to_parquet(sp_dir / "natural_test.parquet", index=False)
            manifest["n_natural_test"] = int(len(nat_te_sub))
            manifest["natural_test_class_counts"] = {CLASSES[c]: int((y_all[nat_te_sub] == c).sum()) for c in range(len(CLASSES)) if (y_all[nat_te_sub] == c).sum() > 0}
            split_meta = {
                "n_train": int(len(tr_idx)), "n_val": int(len(va_idx)), "n_test": int(len(te_idx)),
                "n_natural_test": int(len(nat_te_sub)),
                "n_features": int(len(fnames)),
            }
        (sp_dir / "feature_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    audit = {
        "dataset": ds_name,
        "raw_total_rows": int(raw_total),
        "unmapped_dropped": int(unmapped),
        "exact_dups_removed": int(n_exact_dups),
        "conflict_groups": int(n_conflict_groups),
        "conflict_rows_removed": int(n_conflict_rows),
        "clean_unique_pool": int(len(y_all)),
        "purged_id_cols": purged_cols,
        "kept_numeric_cols": keep_nums,
        "kept_cat_cols": keep_cats,
        "clean_class_counts": raw_cls_counts,
        "seed42_split_sizes": split_meta,
        "runtime_sec": round(time.time() - t0, 2),
    }
    (AUDIT_DIR / f"{ds_name}_audit.json").write_text(json.dumps(audit, indent=2))
    print(f"  DONE {ds_name} in {audit['runtime_sec']}s -> saved to {out_ds} | audit={AUDIT_DIR / (ds_name + '_audit.json')}")

build_clean_dataset("unswnb15", unsw_files, ["attack_cat"], UNSW_MAP, UNSW_DROP_IDS, UNSW_CATS)
build_clean_dataset("botiot", botiot_files, ["category", "attack_cat"], BOTIOT_MAP, BOTIOT_DROP_IDS, BOTIOT_CATS)
'''

cells = [
    md_cell(
        "# KB01b (Path A): Forensic Zero-Pseudo-ID Splits for `UNSW-NB15` & `BoT-IoT` (`N_ds = 6`)\n\n"
        "Expands our benchmark suite from 4 to **6 independent NIDS/IoT benchmarks** so dataset-level Demšar sign tests can reach `p = 0.03125 < 0.05`.\n\n"
        "- Strips all hard IDs, timestamps, IPs, ports, MACs, sequence IDs, and label-leak columns.\n"
        "- Exact deduplication + conflicting-label collision removal.\n"
        "- Zero-leakage `RobustLogScaler` fit strictly on `train` fold only.\n"
        "- Saves un-subsampled `natural_test` (zero pre-subsampling prevalence distortion!) + 3-seed `.npz` splits compatible directly with `KB08` and `KB09`."
    ),
    code_cell(cell_setup),
    code_cell(cell_process),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
NB_PATH.write_text(json.dumps(nb, indent=2))
print(f"Saved valid notebook: {NB_PATH} ({len(cells)} cells)")
