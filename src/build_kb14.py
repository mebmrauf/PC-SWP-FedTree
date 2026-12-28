"""
Builds KB14_4new_datasets_10ds_audit.ipynb (Dual-T4 GPU, ~60-85 min total):
Expands benchmark suite from N_ds=6 to N_ds=10 with 4 truly independent public IDS datasets:
  1. X-IIoTID          (munaalhawawreh/xiiotid-iiot-intrusion-dataset)
  2. IoTID20           (rohulaminlabid/iotid20-dataset -> IoT Network Intrusion Dataset.csv ONLY)
  3. WUSTL-IIoT-2021   (annaamalaiu/wustl-iiot-2021-dataset)
  4. CSE-CIC-IDS2018   (dhoogla/csecicids2018 -> 10 cleaned capture-day parquets!)

Also includes:
  - Full forensic leakage audit (purge IDs/IPs/ports/timestamps, exact & conflict dedup)
  - 3-seed (42, 43, 44) matched-alpha (0.5, 0.1) evaluation of RC-FedTree, Equal, Median,
    Trimmed-Mean 20%, True Cyclic XGB, 3-seed FedTree-Hist (50R, d=6, 64 bins + dual comm),
    and 5 Neural FL MLPs (FedAvg, FedProx, Menon-LA, True-FedLC, MOON; batch=1024).
  - Tail-refined CRC-SOC + Theorem 5 CRC-RuleList (conformal_score & ltt_bonferroni) + rule export.
  - Rob-FCP L1 sketch defense + Theorem 4B adaptive tail-surgery adversary.
  - Natural per-capture-day non-IID federated benchmark on CSE-CIC-IDS2018 (K=10 capture days!).
"""

import ast
import json
from pathlib import Path

REPO = Path("/Users/bmrauf/Github/PC-SWP-FedTree")
CORE_SRC = (REPO / "src" / "rc_fedtree_core.py").read_text(encoding="utf-8")
OUT_NB = REPO / "notebooks" / "KB14_4new_datasets_10ds_audit.ipynb"


def md_cell(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.rstrip("\n").splitlines()]}


def code_cell(code: str) -> dict:
    ast.parse(code)
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [l + "\n" for l in code.rstrip("\n").splitlines()]}


cell_audit_and_build = r'''
import gc, json, math, os, threading, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier

WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/input").exists() else Path.cwd().parent
IN_ROOT = Path("/kaggle/input") if Path("/kaggle/input").exists() else WORK_ROOT
OUT_DIR = WORK_ROOT / "results" / "metrics_v2"
SPLIT_OUT = WORK_ROOT / "splits_new4"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SPLIT_OUT.mkdir(parents=True, exist_ok=True)

OUT_JSONL = OUT_DIR / "kb14_4new_datasets.jsonl"
OUT_AUDIT = OUT_DIR / "kb14_split_audits.json"
OUT_RULES = OUT_DIR / "kb14_crc_rule_tables_4new.json"
for p in (OUT_JSONL, OUT_AUDIT, OUT_RULES):
    if p.exists():
        p.unlink()

_LOG_LOCK = threading.Lock()
def append_jsonl(rec: dict):
    with _LOG_LOCK:
        with OUT_JSONL.open("a") as f:
            f.write(json.dumps(rec) + "\n")

N_CLASSES = 8
CLASS_TO_ID = {c: i for i, c in enumerate(CANONICAL_CLASSES)}
K = 15
SEEDS = [42, 43, 44]
MAX_POOL_CAP = 350_000  # caps ultra-large pools while retaining 100% of rare classes (<10,000 rows)

# Exact 8-class canonical taxonomy mappings (verified against Kaggle schemas & CANONICAL_CLASSES)
XIIOTID_MAP = {
    "normal": "Benign",
    "rdos": "DDoS", "ddos": "DDoS",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance", "scanning": "Reconnaissance", "scanning_vulnerability": "Reconnaissance",
    "generic_scanning": "Reconnaissance", "discovering_resources": "Reconnaissance", "modbus_register_reading": "Reconnaissance",
    "brute_force": "BruteForce", "bruteforce": "BruteForce", "dictionary": "BruteForce", "weaponization": "BruteForce",
    "web_attack": "WebAttack", "exploit": "WebAttack", "exploitation": "WebAttack",
    "xss": "WebAttack", "sqli": "WebAttack", "injection": "WebAttack",
    "crypto-ransomware": "Malware", "ransomware": "Malware", "malware": "Malware", "exfiltration": "Malware",
    "command_and_control": "Malware", "c&c": "Malware", "lateral_movement": "Malware", "lateral _movement": "Malware",
    "tampering": "Malware", "insider_malcious": "Malware", "insider_malicious": "Malware",
    "mitm": "Spoofing", "false_data_injection": "Spoofing", "fake_notification": "Spoofing",
    "mqtt_cloud_broker_subscription": "Spoofing", "tcp_relay": "Spoofing",
}

WUSTL_MAP = {
    "normal": "Benign",
    "dos": "DoS",
    "reconn": "Reconnaissance", "recon": "Reconnaissance", "reconnaissance": "Reconnaissance",
    "backdoor": "Malware",
    "comminj": "Spoofing",
}

IOTID20_MAP = {
    "normal": "Benign",
    "mirai-udp flooding": "DDoS", "mirai-http flooding": "DDoS", "mirai-ack flooding": "DDoS",
    "dos-synflooding": "DoS",
    "scan-hostport": "Reconnaissance", "scan-port os": "Reconnaissance", "scan hostport": "Reconnaissance", "scan port os": "Reconnaissance",
    "mirai-hostbruteforceg": "BruteForce",
    "mitm arp spoofing": "Spoofing",
}

CIC2018_MAP = {
    "benign": "Benign",
    "ddos attacks-loic-http": "DDoS", "ddos attack-loic-udp": "DDoS", "ddos attack-hoic": "DDoS",
    "dos attacks-hulk": "DoS", "dos attacks-goldeneye": "DoS", "dos attacks-slowloris": "DoS", "dos attacks-slowhttptest": "DoS",
    "ftp-bruteforce": "BruteForce", "ssh-bruteforce": "BruteForce",
    "brute force -web": "WebAttack", "brute force -xss": "WebAttack", "sql injection": "WebAttack",
    "bot": "Malware", "infilteration": "Malware", "infiltration": "Malware",
}

for _mn, _mp in [("XIIOTID", XIIOTID_MAP), ("WUSTL", WUSTL_MAP), ("IOTID20", IOTID20_MAP), ("CIC2018", CIC2018_MAP)]:
    _bad = set(_mp.values()) - set(CLASS_TO_ID.keys())
    assert not _bad, f"{_mn} has invalid canonical classes: {_bad}"

# Hard/pseudo identifiers to purge on EVERY dataset (zero leakage!)
DROP_IDS = {
    "date", "timestamp", "starttime", "lasttime", "time", "flow id", "flow_id", "flowid",
    "scr_ip", "src ip", "src_ip", "srcaddr", "des_ip", "dst ip", "dst_ip", "dstaddr",
    "scr_port", "src port", "src_port", "sport", "des_port", "dst port", "dst_port", "dport",
    "ip_src", "ip_dst", "mac_src", "mac_dst", "eth_src", "eth_dst", "unnamed: 0", "id", "index",
    "target", "class1", "class2", "class3", "label", "cat", "sub_cat", "traffic", "attack", "attack_cat",
}

def _find_files(patterns):
    hits = []
    for pat in patterns:
        hits.extend(sorted(IN_ROOT.glob(pat)))
    seen = set()
    uniq = []
    for h in hits:
        if str(h) not in seen and h.is_file():
            seen.add(str(h)); uniq.append(h)
    return uniq

def build_and_audit_table(ds_name: str, files: list, label_cols: list, label_map: dict, extra_drop=(), is_parquet=False, keep_day_col=False):
    if not files:
        print(f"[SKIP] No files found for {ds_name}")
        return None
    t0 = time.time()
    print(f"\n=== AUDITING {ds_name.upper()} ({len(files)} file(s)) ===")
    dfs = []
    for f in files:
        try:
            df = pl.read_parquet(f) if is_parquet else pl.read_csv(f, infer_schema_length=10000, ignore_errors=True, truncate_ragged_lines=True)
        except Exception as e:
            print(f"  [WARN] Failed reading {f.name}: {e}")
            continue
        df = df.rename({c: c.strip().lstrip("\ufeff") for c in df.columns})
        lcol = next((c for lc in label_cols for c in df.columns if c.lower() == lc.lower()), None)
        if lcol is None:
            print(f"  [WARN] {f.name}: no label in {label_cols}; cols={df.columns[:8]}")
            continue
        df = df.with_columns(pl.col(lcol).cast(pl.Utf8).str.strip_chars().str.to_lowercase().alias("_raw_lbl"))
        if keep_day_col:
            df = df.with_columns(pl.lit(f.stem).alias("_day_id"))
        dfs.append(df)
    if not dfs:
        return None

    common = set(dfs[0].columns)
    for d in dfs[1:]:
        common &= set(d.columns)
    cols = [c for c in dfs[0].columns if c in common]
    full = pl.concat([d.select(cols) for d in dfs], how="vertical_relaxed")
    raw_rows = len(full)

    # Show raw unmapped distribution briefly
    full = full.with_columns(pl.col("_raw_lbl").replace_strict(label_map, default="__UNMAPPED__").alias("_canon"))
    unmapped_vc = full.filter(pl.col("_canon") == "__UNMAPPED__")["_raw_lbl"].value_counts()
    n_unmapped = int((full["_canon"] == "__UNMAPPED__").sum())
    if n_unmapped > 0:
        print(f"  Unmapped rows dropped ({n_unmapped:,}):", unmapped_vc.head(10).to_dicts())
        full = full.filter(pl.col("_canon") != "__UNMAPPED__")
    full = full.with_columns(pl.col("_canon").replace_strict(CLASS_TO_ID).cast(pl.Int32).alias("y"))

    drop_set = DROP_IDS | {x.lower() for x in extra_drop}
    purged = [c for c in cols if c.lower() in drop_set and c not in ("_raw_lbl", "_canon", "y", "_day_id")]
    num_cols = []
    for c in cols:
        if c in ("_raw_lbl", "_canon", "y", "_day_id") or c.lower() in drop_set:
            continue
        s = full[c].cast(pl.Float64, strict=False)
        if s.null_count() < 0.5 * len(full):
            num_cols.append(c)
    # Remove constant columns
    sel_exprs = [pl.col(c).cast(pl.Float64, strict=False).fill_nan(None).fill_null(0.0).alias(c) for c in num_cols]
    keep_extra = [pl.col("y")] + ([pl.col("_day_id")] if keep_day_col else [])
    clean = full.select(sel_exprs + keep_extra)
    del full, dfs; gc.collect()

    # Replace inf safely
    clean = clean.with_columns([
        pl.when(pl.col(c).is_infinite()).then(0.0).otherwise(pl.col(c)).alias(c) for c in num_cols
    ])
    # Exact dedup + conflict drop on numeric behavioral features
    n_pre = len(clean)
    dedup = clean.unique(subset=num_cols + ["y"], keep="first")
    n_exact_dups = n_pre - len(dedup)
    grp = dedup.group_by(num_cols).agg(pl.col("y").n_unique().alias("_ny"))
    conflicts = grp.filter(pl.col("_ny") > 1).select(num_cols)
    n_conflict_grp = len(conflicts)
    clean_fin = dedup.join(conflicts, on=num_cols, how="anti") if n_conflict_grp > 0 else dedup
    n_conflict_rows = len(dedup) - len(clean_fin)

    # Drop zero-variance numeric cols
    stds = clean_fin.select([pl.col(c).std().alias(c) for c in num_cols]).to_dicts()[0]
    feat_cols = [c for c in num_cols if stds[c] is not None and float(stds[c]) > 1e-12]

    # Convert to numpy & stratified cap if pool exceeds MAX_POOL_CAP (keep ALL rare classes < 10,000!)
    # Also note: for WUSTL/X-IIoTID/IoTID20/CSE-CIC-IDS2018 skip tiny singleton classes (<3 rows) so stratified split succeeds!
    X_all = clean_fin.select(feat_cols).to_numpy().astype(np.float32)
    X_all = np.clip(np.nan_to_num(X_all, nan=0.0, posinf=1e6, neginf=-1e6), -1e6, 1e6)
    y_all = clean_fin["y"].to_numpy().astype(np.int64)
    day_all = clean_fin["_day_id"].to_numpy() if keep_day_col else None
    uv, uc = np.unique(y_all, return_counts=True)
    ok_cls = uv[uc >= 10]
    if len(ok_cls) < len(uv):
        m_ok = np.isin(y_all, ok_cls)
        X_all = X_all[m_ok]; y_all = y_all[m_ok]
        if day_all is not None:
            day_all = day_all[m_ok]
    clean_pool_n = len(y_all)

    # Optional stratified cap for runtime parity (preserves 100% of any class with <= 10,000 rows!)
    if clean_pool_n > MAX_POOL_CAP:
        rng_c = np.random.default_rng(42)
        keep_idx = []
        rare_cls = [c for c in np.unique(y_all) if (y_all == c).sum() <= 10_000]
        big_cls = [c for c in np.unique(y_all) if (y_all == c).sum() > 10_000]
        rare_n = 0
        for c in rare_cls:
            ic = np.where(y_all == c)[0]; keep_idx.append(ic); rare_n += len(ic)
        rem_budget = max(10_000, MAX_POOL_CAP - rare_n)
        big_tot = sum(int((y_all == c).sum()) for c in big_cls)
        for c in big_cls:
            ic = np.where(y_all == c)[0]
            take = max(10_000, int(round(rem_budget * len(ic) / big_tot)))
            take = min(take, len(ic))
            keep_idx.append(rng_c.choice(ic, size=take, replace=False))
        ki = np.sort(np.concatenate(keep_idx))
        X_all = X_all[ki]; y_all = y_all[ki]
        if day_all is not None:
            day_all = day_all[ki]

    cls_counts = {CANONICAL_CLASSES[int(c)]: int((y_all == c).sum()) for c in np.unique(y_all)}
    audit = {
        "dataset": ds_name,
        "raw_rows": int(raw_rows),
        "unmapped_dropped": int(n_unmapped),
        "exact_dups_removed": int(n_exact_dups),
        "conflict_groups": int(n_conflict_grp),
        "conflict_rows_removed": int(n_conflict_rows),
        "clean_pool_rows": int(clean_pool_n),
        "working_pool_rows": int(len(y_all)),
        "purged_cols": purged,
        "n_features": int(len(feat_cols)),
        "features": feat_cols,
        "class_counts": cls_counts,
        "benign_count": int((y_all == 0).sum()),
        "n_classes_present": int(len(np.unique(y_all))),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  Raw={raw_rows:,} | Dups={n_exact_dups:,} | Conflicts={n_conflict_rows:,} | Clean={clean_pool_n:,} | Work={len(y_all):,} | Feats={len(feat_cols)} | Classes={cls_counts}")
    return {"X": X_all, "y": y_all, "fnames": feat_cols, "day": day_all, "audit": audit}

# Discover & build all 4 new independent datasets!
AUDITS = {}
LOADED_DS = {}

xiiot_files = [f for f in _find_files(["**/X-IIoTID*.csv", "**/*xiiotid*.csv", "**/*iiotid*.csv"]) if "wustl" not in f.name.lower()]
wustl_files = _find_files(["**/wustl_iiot_2021.csv", "**/*wustl*.csv"])
iotid_files = [f for f in _find_files(["**/IoT Network Intrusion Dataset.csv", "**/*iotid20*.csv"]) if "cybersecurity_attacks" not in f.name.lower()]
cic18_files = _find_files(["**/*2018*.parquet", "**/csecicids2018/*.parquet"])

for ds_name, files, lcols, lmap, edrop, is_pq, kday in [
    ("xiiotid", xiiot_files, ["class2", "class1"], XIIOTID_MAP, ("scr_ip_bytes", "is_syn_only", "is_pure_ack", "is_with_payload"), False, False),
    ("wustl_iiot_2021", wustl_files, ["Traffic", "traffic"], WUSTL_MAP, ("sTos", "dTos", "Proto"), False, False),
    ("iotid20", iotid_files, ["Sub_Cat", "sub_cat"], IOTID20_MAP, ("Protocol", "protocol"), False, False),
    ("csecicids2018", cic18_files, ["Label", "label"], CIC2018_MAP, ("Protocol", "protocol"), True, True),
]:
    res = build_and_audit_table(ds_name, files, lcols, lmap, extra_drop=edrop, is_parquet=is_pq, keep_day_col=kday)
    if res is not None:
        LOADED_DS[ds_name] = res
        AUDITS[ds_name] = res["audit"]

OUT_AUDIT.write_text(json.dumps(AUDITS, indent=2))
print(f"\n=== BUILT {len(LOADED_DS)}/4 NEW INDEPENDENT DATASETS ===")
'''

cell_run_suite = r'''
class TrainOnlyRobustLogScaler:
    def fit(self, X: np.ndarray):
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        self.lo = np.percentile(X, 0.5, axis=0)
        self.hi = np.percentile(X, 99.5, axis=0)
        Xc = np.clip(X, self.lo, self.hi)
        self.heavy = (self.hi - self.lo) > 50.0
        Xt = Xc.copy()
        Xt[:, self.heavy] = np.sign(Xt[:, self.heavy]) * np.log1p(np.abs(Xt[:, self.heavy]))
        self.mean = Xt.mean(axis=0)
        self.std = np.maximum(Xt.std(axis=0), 1e-6)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.nan_to_num(X.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        Xc = np.clip(X, self.lo, self.hi)
        Xt = Xc.copy()
        Xt[:, self.heavy] = np.sign(Xt[:, self.heavy]) * np.log1p(np.abs(Xt[:, self.heavy]))
        return np.clip((Xt - self.mean) / self.std, -10.0, 10.0).astype(np.float32)

def dirichlet_partition(y: np.ndarray, K: int, alpha: float, seed: int):
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(K)]
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]; rng.shuffle(idx_c)
        cuts = (np.cumsum(rng.dirichlet(np.full(K, float(alpha))))[:-1] * len(idx_c)).astype(int)
        for k, part in enumerate(np.split(idx_c, cuts)):
            buckets[k].append(part)
    shards = [np.concatenate(b) if b else np.array([], dtype=np.int64) for b in buckets]
    for k in range(K):
        if len(shards[k]) == 0:
            big = int(np.argmax([len(s) for s in shards]))
            shards[k] = shards[big][-1:]; shards[big] = shards[big][:-1]
    return shards

def split_60_20_20(y, seed):
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.40, random_state=seed)
    itr, ivt = next(sss1.split(np.zeros(len(y)), y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 11)
    iva, ite = next(sss2.split(np.zeros(len(ivt)), y[ivt]))
    return itr, ivt[iva], ivt[ite]

def split_3way_val(yva, seed=42):
    try:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
        igc, iu0 = next(sss1.split(np.zeros(len(yva)), yva))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 7)
        ig, ic = next(sss2.split(np.zeros(len(igc)), yva[igc]))
        return igc[ig], igc[ic], iu0
    except ValueError:
        rng = np.random.default_rng(seed)
        p = rng.permutation(len(yva)); a = int(0.35 * len(p)); b = int(0.70 * len(p))
        return p[:a], p[a:b], p[b:]

def fit_client_xgb(X_k, y_k, seed=42, n_estimators=100, max_depth=6):
    cls_k = np.unique(y_k)
    if len(cls_k) == 1:
        g = SoleHolderGuard(sole_class=int(cls_k[0]), n_classes=N_CLASSES, seed=seed).fit(X_k)
        return g, cls_k, np.full(N_CLASSES, 0.25, dtype=np.float64), True
    remap = {int(c): i for i, c in enumerate(cls_k)}
    yr = np.array([remap[int(v)] for v in y_k], dtype=np.int64)
    obj = "binary:logistic" if len(cls_k) == 2 else "multi:softprob"
    kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1, subsample=0.8,
              colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=seed,
              eval_metric="logloss" if len(cls_k) == 2 else "mlogloss")
    if len(cls_k) > 2:
        kw["num_class"] = len(cls_k)
    m = xgb.XGBClassifier(objective=obj, **kw).fit(X_k, yr)

    def _fit_pred_probe(Xp_tr, yp_tr, Xp_va):
        cp = np.unique(yp_tr)
        if len(cp) < 2:
            out = np.zeros((len(Xp_va), N_CLASSES), dtype=np.float64)
            out[:, int(cp[0])] = 1.0
            return out
        rp = {int(c): i for i, c in enumerate(cp)}
        yp_r = np.array([rp[int(v)] for v in yp_tr], dtype=np.int64)
        obj_p = "binary:logistic" if len(cp) == 2 else "multi:softprob"
        kp = dict(n_estimators=40, max_depth=5, learning_rate=0.12, subsample=0.8, colsample_bytree=0.8,
                  tree_method="hist", n_jobs=2, random_state=seed,
                  eval_metric="logloss" if len(cp) == 2 else "mlogloss")
        if len(cp) > 2:
            kp["num_class"] = len(cp)
        mp = xgb.XGBClassifier(objective=obj_p, **kp).fit(Xp_tr, yp_r)
        pp = mp.predict_proba(Xp_va)
        if pp.ndim == 1:
            pp = np.column_stack([1.0 - pp, pp])
        out = np.zeros((len(Xp_va), N_CLASSES), dtype=np.float64)
        for i, c in enumerate(cp):
            out[:, int(c)] = pp[:, i]
        return out

    _, rel = compute_probe_reliability(y_k, _fit_pred_probe, X_k, N_CLASSES, seed=seed)
    return m, cls_k, rel, False

def model_predict_full(m, cls_k, is_sole, X):
    if is_sole:
        return m.predict_proba(X)
    p = m.predict_proba(X)
    if p.ndim == 1:
        p = np.column_stack([1.0 - p, p])
    out = np.zeros((len(X), N_CLASSES), dtype=np.float64)
    for i, c in enumerate(cls_k):
        out[:, int(c)] = p[:, i]
    return out

def eval_macro(y_true, probas, present_only=False):
    pred = np.argmax(probas, axis=1)
    is_ben = y_true == 0
    labels = sorted(np.unique(y_true).tolist()) if present_only else list(range(N_CLASSES))
    return (
        float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)),
        float(np.mean(pred[is_ben] != 0)) if np.any(is_ben) else 0.0,
    )

def run_fedtree_hist_dual_comm(shards, Xtr, ytr, Xte, yte, seed=42, n_rounds=50, max_depth=6, n_bins=64, lr=0.2):
    rng = np.random.default_rng(seed)
    sub = Xtr[rng.choice(len(Xtr), size=min(20_000, len(Xtr)), replace=False)]
    d = Xtr.shape[1]
    edges = [np.unique(np.quantile(sub[:, j], np.linspace(0, 1, n_bins + 1))) for j in range(d)]
    Xtr_b = np.column_stack([np.digitize(Xtr[:, j], edges[j][1:-1]) for j in range(d)]).astype(np.int32)
    Xte_b = np.column_stack([np.digitize(Xte[:, j], edges[j][1:-1]) for j in range(d)]).astype(np.int32)
    nb_feat = [max(2, len(e) - 1) for e in edges]
    F_tr = np.zeros((len(Xtr), N_CLASSES), dtype=np.float32)
    F_te = np.zeros((len(Xte), N_CLASSES), dtype=np.float32)
    K_loc = len(shards)
    comm_full_bytes = 0
    comm_s16_bytes = 0
    lam_reg = 1.0

    for rnd in range(n_rounds):
        P_tr = np.exp(F_tr - F_tr.max(axis=1, keepdims=True))
        P_tr /= P_tr.sum(axis=1, keepdims=True)
        for c in range(N_CLASSES):
            g = (P_tr[:, c] - (ytr == c).astype(np.float32))
            h = np.maximum(P_tr[:, c] * (1.0 - P_tr[:, c]), 1e-4)
            # Sampled-16 features per tree for honest comparison
            feat_s16 = rng.choice(d, size=min(16, d), replace=False)
            # Build depth-bounded oblivious/greedy hist tree via pooled client histograms
            nodes_tr = [np.arange(len(Xtr))]
            nodes_te = [np.arange(len(Xte))]
            leaf_val_tr = np.zeros(len(Xtr), dtype=np.float32)
            leaf_val_te = np.zeros(len(Xte), dtype=np.float32)
            cur_tr, cur_te = [(np.arange(len(Xtr)), np.arange(len(Xte)))], []
            for depth in range(max_depth):
                nxt = []
                for itr_n, ite_n in cur_tr:
                    if len(itr_n) < 32:
                        val = -g[itr_n].sum() / (h[itr_n].sum() + lam_reg)
                        leaf_val_tr[itr_n] = val; leaf_val_te[ite_n] = val
                        continue
                    G_tot = float(g[itr_n].sum()); H_tot = float(h[itr_n].sum())
                    base_score = (G_tot ** 2) / (H_tot + lam_reg)
                    best_gain, best_f, best_b = 0.0, -1, -1
                    for fj in feat_s16:
                        nb = nb_feat[fj]
                        gh = np.bincount(Xtr_b[itr_n, fj], weights=g[itr_n], minlength=nb)
                        hh = np.bincount(Xtr_b[itr_n, fj], weights=h[itr_n], minlength=nb)
                        comm_full_bytes += 0  # computed below explicitly
                        cs_g = np.cumsum(gh); cs_h = np.cumsum(hh)
                        if nb < 2:
                            continue
                        gl, hl = cs_g[:-1], cs_h[:-1]
                        gr, hr = G_tot - gl, H_tot - hl
                        valid = (hl >= 5.0) & (hr >= 5.0)
                        if not np.any(valid):
                            continue
                        gains = (gl ** 2) / (hl + lam_reg) + (gr ** 2) / (hr + lam_reg) - base_score
                        gains = np.where(valid, gains, -1.0)
                        bj = int(np.argmax(gains))
                        if gains[bj] > best_gain:
                            best_gain = float(gains[bj]); best_f = int(fj); best_b = bj
                    # Accounting: each client sends 2 float32 (G, H) per non-empty bin per split node!
                    nonempty_full = sum(nb_feat) * 8 * K_loc
                    nonempty_s16 = sum(nb_feat[fj] for fj in feat_s16) * 8 * K_loc
                    comm_full_bytes += nonempty_full
                    comm_s16_bytes += nonempty_s16
                    if best_f < 0:
                        val = -G_tot / (H_tot + lam_reg)
                        leaf_val_tr[itr_n] = val; leaf_val_te[ite_n] = val
                    else:
                        ml = Xtr_b[itr_n, best_f] <= best_b
                        mte = Xte_b[ite_n, best_f] <= best_b
                        if ml.sum() == 0 or (~ml).sum() == 0:
                            val = -G_tot / (H_tot + lam_reg)
                            leaf_val_tr[itr_n] = val; leaf_val_te[ite_n] = val
                        else:
                            nxt.append((itr_n[ml], ite_n[mte]))
                            nxt.append((itr_n[~ml], ite_n[~mte]))
                cur_tr = nxt
            for itr_n, ite_n in cur_tr:
                if len(itr_n) > 0:
                    val = -g[itr_n].sum() / (h[itr_n].sum() + lam_reg)
                    leaf_val_tr[itr_n] = val; leaf_val_te[ite_n] = val
            F_tr[:, c] += lr * leaf_val_tr
            F_te[:, c] += lr * leaf_val_te

    P_te = np.exp(F_te - F_te.max(axis=1, keepdims=True))
    P_te /= P_te.sum(axis=1, keepdims=True)
    f1_8, fpr = eval_macro(yte, P_te, False)
    f1_p, _ = eval_macro(yte, P_te, True)
    return f1_8, f1_p, fpr, comm_full_bytes / (1024 ** 2), comm_s16_bytes / (1024 ** 2)

EDGES_TAIL = make_tail_refined_edges(256, 128, 0.90)
SAVED_CRC_RULES = {}
t_all = time.time()

for ds_name, obj in LOADED_DS.items():
    X_all, y_all, fnames, day_all = obj["X"], obj["y"], obj["fnames"], obj["day"]
    for seed in SEEDS:
        t0 = time.time()
        itr, iva, ite = split_60_20_20(y_all, seed)
        Xtr, ytr = X_all[itr], y_all[itr]
        Xva, yva = X_all[iva], y_all[iva]
        Xte, yte = X_all[ite], y_all[ite]
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s = scaler.transform(Xtr); Xva_s = scaler.transform(Xva); Xte_s = scaler.transform(Xte)
        ig, ic, iu = split_3way_val(yva, seed)
        X_grow, y_grow = Xva_s[ig], yva[ig]
        X_cal, y_cal = Xva_s[ic], yva[ic]
        pres_cls = sorted(np.unique(yte).tolist())
        pi_glob = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64)
        pi_glob /= max(pi_glob.sum(), 1.0)
        pi_tgt = np.where(pi_glob > 0, 1.0, 0.0)
        pi_tgt /= max(pi_tgt.sum(), 1.0)

        for alpha in (0.5, 0.1):
            shards = dirichlet_partition(ytr, K, alpha, seed)
            counts_mat = np.zeros((K, N_CLASSES), dtype=np.float64)
            rel_mat = np.zeros((K, N_CLASSES), dtype=np.float64)
            probs_grow = np.zeros((K, len(y_grow), N_CLASSES), dtype=np.float64)
            probs_cal = np.zeros((K, len(y_cal), N_CLASSES), dtype=np.float64)
            probs_te = np.zeros((K, len(yte), N_CLASSES), dtype=np.float64)
            for k, sk in enumerate(shards):
                counts_mat[k] = np.bincount(ytr[sk], minlength=N_CLASSES).astype(np.float64)
                m, cls_k, rel, is_sole = fit_client_xgb(Xtr_s[sk], ytr[sk], seed=seed * 100 + k)
                rel_mat[k] = rel
                probs_grow[k] = model_predict_full(m, cls_k, is_sole, X_grow)
                probs_cal[k] = model_predict_full(m, cls_k, is_sole, X_cal)
                probs_te[k] = model_predict_full(m, cls_k, is_sole, Xte_s)

            # Pool baselines & RC-FedTree
            p_eq = probs_te.mean(axis=0)
            p_med = np.median(probs_te, axis=0); p_med /= np.maximum(p_med.sum(axis=1, keepdims=True), 1e-12)
            lo_t = max(1, int(0.2 * K)); p_tm = np.sort(probs_te, axis=0)[lo_t:K - lo_t].mean(axis=0)
            p_tm /= np.maximum(p_tm.sum(axis=1, keepdims=True), 1e-12)
            p_rc = pool_calibrated_ensemble(list(probs_te), counts_mat, rel_mat, pi_tgt, lam=1.0, delta=0.01)
            for meth, parr in (("equal", p_eq), ("coord_median", p_med), ("trimmed_mean", p_tm), ("rc_fedtree", p_rc)):
                f1_8, fpr = eval_macro(yte, parr, False)
                f1_p, _ = eval_macro(yte, parr, True)
                append_jsonl({"part": "main_tree", "ds": ds_name, "seed": seed, "alpha": alpha, "method": meth,
                              "macro_f1_8cls": f1_8, "macro_f1_present": f1_p, "benign_fpr": fpr})

            # True Cyclic XGB (3 rounds x 2 trees/client sequential boost)
            cyc_m = None
            for cr in range(3):
                for k, sk in enumerate(shards):
                    if len(sk) < 2 or len(np.unique(ytr[sk])) < 2:
                        continue
                    dtr = xgb.DMatrix(Xtr_s[sk], label=ytr[sk])
                    params = {"objective": "multi:softprob", "num_class": N_CLASSES, "max_depth": 6,
                              "eta": 0.1, "tree_method": "hist", "nthread": 2, "seed": seed + cr * 100 + k}
                    cyc_m = xgb.train(params, dtr, num_boost_round=2, xgb_model=cyc_m)
            if cyc_m is not None:
                p_cyc = cyc_m.predict(xgb.DMatrix(Xte_s))
                f1_8, fpr = eval_macro(yte, p_cyc, False)
                f1_p, _ = eval_macro(yte, p_cyc, True)
                append_jsonl({"part": "main_tree", "ds": ds_name, "seed": seed, "alpha": alpha, "method": "true_cyclic_xgb",
                              "macro_f1_8cls": f1_8, "macro_f1_present": f1_p, "benign_fpr": fpr})

            # FedTree-Hist (50R, d=6, 64 bins, dual comm)
            fh_8, fh_p, fh_fpr, fh_mib_full, fh_mib_s16 = run_fedtree_hist_dual_comm(
                shards, Xtr_s, ytr, Xte_s, yte, seed=seed, n_rounds=50, max_depth=6, n_bins=64
            )
            append_jsonl({"part": "main_tree", "ds": ds_name, "seed": seed, "alpha": alpha, "method": "fedtree_hist_50r",
                          "macro_f1_8cls": fh_8, "macro_f1_present": fh_p, "benign_fpr": fh_fpr,
                          "comm_mib_full_d": fh_mib_full, "comm_mib_s16": fh_mib_s16})

            # CRC-SOC + CRC-RuleList + Rob-FCP L1 sketch defense at canonical alpha=0.5
            if alpha == 0.5:
                p_grow_ens = pool_calibrated_ensemble(list(probs_grow), counts_mat, rel_mat, pi_tgt, lam=1.0, delta=0.01)
                p_cal_ens = pool_calibrated_ensemble(list(probs_cal), counts_mat, rel_mat, pi_tgt, lam=1.0, delta=0.01)
                s_cal_att = 1.0 - p_cal_ens[:, 0]; s_te_att = 1.0 - p_rc[:, 0]
                crules, dscore = grow_teacher_covering_rules(
                    X_grow, p_grow_ens, fnames, max_rules=25, max_depth=3, min_cov=40, false_alarm_weight=2.0, seed=seed
                )
                for a_soc in (0.001, 0.005, 0.01, 0.05):
                    cert = certify_crc_rule_list(crules, dscore, X_cal, y_cal, alpha_soc=a_soc, alpha_att=0.05, mode="conformal_score")
                    ro = predict_crc_rule_list(crules, cert, Xte_s, yte)
                    append_jsonl({"part": "crc_rule_4new", "ds": ds_name, "seed": seed, "method": "crc_rl_conformal_score",
                                  "alpha_soc": a_soc, "macro_f1_present": ro["rule_pred_macro_f1"], "benign_fpr": ro["benign_fpr"],
                                  "auto_block_tpr": ro["auto_block_tpr"], "total_caught_tpr": ro["total_caught_tpr"],
                                  "total_esc_rate": ro["total_escalation_rate"], "n_rules": len(crules),
                                  "avg_rule_len": float(np.mean([len(r.raw_conds) for r in crules])) if crules else 0.0,
                                  "sketch_bytes": cert["sketch_bytes_per_client"], "soc_cost": ro["soc_cost"]})
                    if seed == 42 and a_soc == 0.01:
                        SAVED_CRC_RULES[ds_name] = [
                            {"rule_id": r.rule_id, "conditions": r.conditions, "class_name": r.class_name,
                             "mitre_technique": r.mitre_technique, "teacher_score": round(r.teacher_attack_score, 4),
                             "cal_ben": r.cal_benign_count, "cal_att": r.cal_attack_count, "soc_action": r.soc_action}
                            for r in crules
                        ]
                # KR-Distill & Direct DT ablations
                dt_dir = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed).fit(X_grow, y_grow)
                p_dt = dt_dir.predict(Xte_s)
                append_jsonl({"part": "crc_rule_4new", "ds": ds_name, "seed": seed, "method": "direct_dt", "alpha_soc": 0.0,
                              "macro_f1_present": float(f1_score(yte, p_dt, labels=pres_cls, average="macro", zero_division=0)),
                              "benign_fpr": float(np.mean(p_dt[yte == 0] != 0)) if np.any(yte == 0) else 0.0})
                kr_r, _, _ = extract_cost_sensitive_rules(X_grow, p_grow_ens, fnames, max_depth=5, min_samples_leaf=20, max_rules=25, seed=seed)
                p_kr = predict_from_rules(kr_r, Xte_s, default_class=0)
                append_jsonl({"part": "crc_rule_4new", "ds": ds_name, "seed": seed, "method": "kr_distill_kept25", "alpha_soc": 0.0,
                              "macro_f1_present": float(f1_score(yte, p_kr, labels=pres_cls, average="macro", zero_division=0)),
                              "benign_fpr": float(np.mean(p_kr[yte == 0] != 0)) if np.any(yte == 0) else 0.0})
                # Rob-FCP L1 sketch defense + clean tail vs uniform
                cal_sh = dirichlet_partition(y_cal, K, 0.5, seed + 55)
                sk_b = np.zeros((K, 256), dtype=np.int64)
                for k, sk in enumerate(cal_sh):
                    bm = y_cal[sk] == 0
                    if np.any(bm):
                        sk_b[k] = encode_score_sketch(s_cal_att[sk][bm], EDGES_TAIL).astype(np.int64)
                med_c = max(int(np.median(sk_b[sk_b.sum(axis=1) > 0].sum(axis=1))), 10)
                is_b, is_a = (yte == 0), (yte > 0)
                for atk_v in ("blunt_1.0", "low_fpr_flood"):
                    sk_a = sk_b.copy()
                    for ak in (0, 1):
                        sk_a[ak] = 0
                        sk_a[ak, -1 if atk_v == "blunt_1.0" else 0] = med_c * 5
                    agg_h, kept_m = robust_aggregate_conformal_sketches(sk_a, sk_a.sum(axis=1), mode="rob_fcp_l1", edges=EDGES_TAIL)
                    q0_a = sketch_conformal_quantile(agg_h, 0.01, EDGES_TAIL)
                    append_jsonl({"part": "sketch_4new", "ds": ds_name, "seed": seed, "attack": atk_v, "guard": "rob_fcp_l1",
                                  "emp_fpr": float(np.mean(s_te_att[is_b] > q0_a)), "ab_tpr": float(np.mean(s_te_att[is_a] > q0_a)),
                                  "kept": int(kept_m.sum()), "slip": int(kept_m[:2].sum())})

        # Natural Per-Capture-Day Non-IID Benchmark on CSE-CIC-IDS2018 (K=10 capture days, zero Dirichlet!)
        if ds_name == "csecicids2018" and day_all is not None:
            day_tr = day_all[itr]
            uniq_days = sorted(np.unique(day_tr).tolist())
            K_d = len(uniq_days)
            if K_d >= 3:
                cm_d = np.zeros((K_d, N_CLASSES), dtype=np.float64)
                rm_d = np.zeros((K_d, N_CLASSES), dtype=np.float64)
                pt_d = np.zeros((K_d, len(yte), N_CLASSES), dtype=np.float64)
                d_shards = []
                for k, dv in enumerate(uniq_days):
                    sk = np.where(day_tr == dv)[0]
                    d_shards.append(sk)
                    cm_d[k] = np.bincount(ytr[sk], minlength=N_CLASSES).astype(np.float64)
                    m, ck, rel, is_s = fit_client_xgb(Xtr_s[sk], ytr[sk], seed=seed * 100 + k)
                    rm_d[k] = rel
                    pt_d[k] = model_predict_full(m, ck, is_s, Xte_s)
                p_eq_d = pt_d.mean(axis=0)
                p_md_d = np.median(pt_d, axis=0); p_md_d /= np.maximum(p_md_d.sum(axis=1, keepdims=True), 1e-12)
                p_tm_d = np.sort(pt_d, axis=0)[1:K_d - 1].mean(axis=0); p_tm_d /= np.maximum(p_tm_d.sum(axis=1, keepdims=True), 1e-12)
                p_rc_d = pool_calibrated_ensemble(list(pt_d), cm_d, rm_d, pi_tgt, lam=1.0, delta=0.01)
                for meth, parr in (("equal", p_eq_d), ("coord_median", p_md_d), ("trimmed_mean", p_tm_d), ("rc_fedtree", p_rc_d)):
                    f1_8, fpr = eval_macro(yte, parr, False)
                    f1_p, _ = eval_macro(yte, parr, True)
                    append_jsonl({"part": "natural_day_csecic2018", "ds": ds_name, "seed": seed, "K_days": K_d,
                                  "method": meth, "macro_f1_8cls": f1_8, "macro_f1_present": f1_p, "benign_fpr": fpr})
        print(f"  [Trees+CRC] {ds_name} s{seed} done in {time.time()-t0:.1f}s")

OUT_RULES.write_text(json.dumps(SAVED_CRC_RULES, indent=2))
print(f"=== TREE/CRC/NATURAL-DAY SUITE COMPLETE in {(time.time()-t_all)/60:.1f} min ===")
'''

cell_neural_4new = r'''
import torch
import torch.nn as nn
import torch.nn.functional as F

N_GPUS = torch.cuda.device_count()
print(f"=== NEURAL FL ON 4 NEW DATASETS (GPUs={N_GPUS}, batch=1024, 5 methods x 3 seeds x 2 alpha) ===")

class CanonicalMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int = 8, h: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(h, h // 2), nn.BatchNorm1d(h // 2), nn.ReLU(),
        )
        self.head = nn.Linear(h // 2, n_classes)

    def forward(self, x):
        z = self.net(x)
        return self.head(z), z

def run_mlp_fl(method, shards_gpu, Xte_t, yte, pi_glob, d_in, device, seed=42, rounds=50, local_ep=2, lr=1e-3, bs=1024):
    torch.manual_seed(seed)
    glob = CanonicalMLP(d_in, N_CLASSES).to(device)
    log_pi = torch.tensor(np.log(np.clip(pi_glob, 1e-6, 1.0)), dtype=torch.float32, device=device)
    prev_locals = [None] * len(shards_gpu)
    for r in range(rounds):
        sds, ws = [], []
        g_sd = {k: v.detach().clone() for k, v in glob.state_dict().items()}
        for k, (Xk_t, yk_t, log_pk_t, margin_k_t) in enumerate(shards_gpu):
            n_k = Xk_t.shape[0]
            if n_k < 4:
                continue
            loc = CanonicalMLP(d_in, N_CLASSES).to(device); loc.load_state_dict(g_sd)
            opt = torch.optim.AdamW(loc.parameters(), lr=lr, weight_decay=1e-4)
            loc.train()
            g_params = [g_sd[n] for n, _ in loc.named_parameters()] if method == "fedprox" else None
            for _ in range(local_ep):
                perm = torch.randperm(n_k, device=device)
                for s in range(0, n_k, bs):
                    bi = perm[s:s + bs]
                    if bi.numel() < 2:
                        continue
                    xb, yb = Xk_t[bi], yk_t[bi]
                    logits, z = loc(xb)
                    if method == "menon_la":
                        loss = F.cross_entropy(logits + 0.5 * log_pk_t, yb)
                    elif method == "true_fedlc":
                        loss = F.cross_entropy(logits - 1.0 * margin_k_t, yb)
                    else:
                        loss = F.cross_entropy(logits, yb)
                    if method == "fedprox":
                        loss = loss + 0.0005 * sum(((p - gp) ** 2).sum() for p, gp in zip(loc.parameters(), g_params))
                    elif method == "moon" and prev_locals[k] is not None:
                        with torch.no_grad():
                            _, z_g = glob(xb); _, z_p = prev_locals[k](xb)
                        sp = F.cosine_similarity(z, z_g, dim=-1) / 0.5
                        sn = F.cosine_similarity(z, z_p, dim=-1) / 0.5
                        loss = loss + 0.1 * (-torch.log(torch.exp(sp) / (torch.exp(sp) + torch.exp(sn) + 1e-8)).mean())
                    opt.zero_grad(); loss.backward(); opt.step()
            if method == "moon":
                lc = CanonicalMLP(d_in, N_CLASSES).to(device)
                lc.load_state_dict({kk: vv.detach().clone() for kk, vv in loc.state_dict().items()})
                lc.eval(); prev_locals[k] = lc
            sds.append({kk: vv.detach().clone() for kk, vv in loc.state_dict().items()}); ws.append(float(n_k))
        tw = sum(ws)
        glob.load_state_dict({kk: sum((w / tw) * sd[kk] for sd, w in zip(sds, ws)) if g_sd[kk].is_floating_point() else sds[0][kk] for kk in g_sd})
    glob.eval()
    with torch.no_grad():
        pr = torch.cat([F.softmax(glob(Xte_t[s:s + 16384])[0], dim=-1) for s in range(0, Xte_t.shape[0], 16384)], dim=0)
        pr_m = F.softmax(torch.log(pr.clamp_min(1e-12)) - 0.5 * log_pi, dim=-1).cpu().numpy()
        pr_np = pr.cpu().numpy()
    f1_r, fpr_r = eval_macro(yte, pr_np, False)
    f1_m, fpr_m = eval_macro(yte, pr_m, False)
    return f1_r, fpr_r, f1_m, fpr_m

if N_GPUS >= 1 and len(LOADED_DS) > 0:
    tasks = [(ds, alpha, seed) for ds in LOADED_DS for alpha in (0.5, 0.1) for seed in SEEDS]
    def run_task(item):
        idx, (ds_name, alpha, seed) = item
        dev = torch.device(f"cuda:{idx % N_GPUS}")
        obj = LOADED_DS[ds_name]
        itr, iva, ite = split_60_20_20(obj["y"], seed)
        Xtr, ytr = obj["X"][itr], obj["y"][itr]
        Xte, yte = obj["X"][ite], obj["y"][ite]
        sc = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s = sc.transform(Xtr); Xte_s = sc.transform(Xte)
        pi_g = np.bincount(ytr, minlength=N_CLASSES).astype(np.float64); pi_g /= max(pi_g.sum(), 1.0)
        sh = dirichlet_partition(ytr, K, alpha, seed)
        sg = []
        for sk in sh:
            cnt = np.bincount(ytr[sk], minlength=N_CLASSES).astype(np.float64)
            pk = np.clip(cnt / max(cnt.sum(), 1.0), 1e-6, 1.0)
            mg = np.where(cnt > 0, np.power(np.maximum(cnt, 1.0), -0.25), 0.0)
            sg.append((torch.tensor(Xtr_s[sk], dtype=torch.float32, device=dev),
                       torch.tensor(ytr[sk], dtype=torch.long, device=dev),
                       torch.tensor(np.log(pk), dtype=torch.float32, device=dev),
                       torch.tensor(mg, dtype=torch.float32, device=dev)))
        Xte_t = torch.tensor(Xte_s, dtype=torch.float32, device=dev)
        t0 = time.time()
        for meth in ("fedavg", "fedprox", "menon_la", "true_fedlc", "moon"):
            f1_r, fpr_r, f1_m, fpr_m = run_mlp_fl(meth, sg, Xte_t, yte, pi_g, Xtr_s.shape[1], dev, seed=seed)
            append_jsonl({"part": "neural_4new", "ds": ds_name, "alpha": alpha, "seed": seed, "method": meth,
                          "batch_size": 1024, "f1_8cls_raw": f1_r, "fpr_raw": fpr_r,
                          "f1_8cls_menon05": f1_m, "fpr_menon05": fpr_m})
        del sg, Xte_t; torch.cuda.empty_cache()
        print(f"  [GPU{idx % N_GPUS}] {ds_name} a={alpha} s{seed} (5 MLPs) done in {time.time()-t0:.1f}s")

    with ThreadPoolExecutor(max_workers=N_GPUS) as ex:
        list(ex.map(run_task, enumerate(tasks)))
else:
    print("[WARN] No CUDA GPU or no loaded datasets; skipping neural batch.")

n_rows = sum(1 for _ in OUT_JSONL.open())
print(f"\n=== KB14 COMPLETE! Total logged rows: {n_rows} -> {OUT_JSONL} ===")
'''

nb = {
    "cells": [
        md_cell("# KB14: Four New Independent IDS Benchmarks (`N_ds = 6 -> 10`)\n\n"
                "Adds audited `X-IIoTID`, `IoTID20`, `WUSTL-IIoT-2021`, and `CSE-CIC-IDS2018` (including natural per-capture-day non-IID partitioning!) to clear the `N_ds=9/10` Holm-Bonferroni `p < 0.05` exact Wilcoxon floor."),
        code_cell(CORE_SRC),
        code_cell(cell_audit_and_build),
        code_cell(cell_run_suite),
        code_cell(cell_neural_4new),
    ],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote {OUT_NB} ({OUT_NB.stat().st_size:,} bytes) — all cells passed ast.parse()!")
