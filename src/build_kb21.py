"""
Build the KB21 notebooks: FedKT (Li et al., IJCAI 2021), a published one-shot method that supports trees.

  KB21a_fedkt_6_original_datasets_part1.ipynb   edgeiiot, cicids2017, toniot_network
  KB21b_fedkt_6_original_datasets_part2.ipynb   ciciot2023, unswnb15, botiot
  KB21c_fedkt_4_added_datasets_part1.ipynb      xiiotid, iotid20
  KB21d_fedkt_4_added_datasets_part2.ipynb      wustl_iiot_2021, csecicids2018 (with the capture-day clients)

The method is in src/fedkt.py. Rows, scaler, client partitions and seeds are those of the paper; the notebooks
stop if a partition differs from the logged one. The split into four keeps each run below the Kaggle limit.

FedKT needs public rows without labels, which RC-FedTree does not. We give it our whole hold-out set (labels
hidden). These rows follow the test distribution exactly, which favours FedKT. Fixed before the run:
  * headline row "fedkt": the published defaults s = 2, t = 5, with our XGBoost settings;
  * "fedkt_s1": one student per party;
  * "fedkt_public30": students and final model see only the 30% of hold-out rows that RC-FedTree uses as burn-in;
  * "fedkt_server_vote": the vote of the students without the final model;
  * "fedkt_val": the best of these four by macro-F1 on the true labels of the hold-out rows, scored once on test rows;
  * "public_rows_with_labels": XGBoost trained on the same public rows with true labels. It is no federated
    method. It shows how much the public rows alone are worth.
"""
import json

import build_kb16 as k16
from build_kb15 import SRC, write_nb
from build_kb18 import cell_fingerprint, cell_ordered
from build_kb19 import cell_check_rows, expected_partitions, expected_rows

PARTS = {
    "a": ("kb21a_fedkt_6_original_datasets_part1", ["edgeiiot", "cicids2017", "toniot_network"]),
    "b": ("kb21b_fedkt_6_original_datasets_part2", ["ciciot2023", "unswnb15", "botiot"]),
    "c": ("kb21c_fedkt_4_added_datasets_part1", ["xiiotid", "iotid20"]),
    "d": ("kb21d_fedkt_4_added_datasets_part2", ["wustl_iiot_2021", "csecicids2018"]),
}

cell_run = r'''
import hashlib

S_PART, T_SUB = 2, 5          # published defaults
N_XGB_ROUNDS = globals().get("N_XGB_ROUNDS", 100)
N_THREADS = os.cpu_count() or 4
TIME_LIMIT_H = globals().get("TIME_LIMIT_H", 11.0)   # Kaggle stops a session after 12 hours

def score_row(y, p, **kw):
    f8, fpr = eval_macro(y, p, False)
    append_jsonl({"part": "fedkt", **kw, "macro_f1_8cls": f8, "macro_f1_present": eval_macro(y, p, True)[0], "benign_fpr": fpr})

def one_hot(labels):
    return np.eye(N_CLASSES)[labels]

def final_model(X_pub, labels, seed):
    return TreeModel(N_CLASSES, seed * 10_000 + 9999, N_XGB_ROUNDS, n_jobs=N_THREADS).fit(X_pub, labels)

def run_cell(ds, seed, alpha, shards, Xtr_s, ytr, Xva_s, yva, Xte_s, yte):
    t0 = time.time()
    key = dict(ds=ds, seed=seed, alpha=alpha, n_clients=len(shards),
               partition=hashlib.sha1(b"".join(np.asarray(s, dtype=np.int64).tobytes() for s in shards)).hexdigest()[:12])
    if alpha != "natural_day" and EXPECTED_PARTITIONS is not None:
        assert EXPECTED_PARTITIONS[f"{ds}|{seed}|{alpha}"] == key["partition"], f"{key}: partition differs from the logged one"
    kw = dict(n_rounds=N_XGB_ROUNDS, n_threads=N_THREADS)
    # yva never enters training below; it only selects "fedkt_val" and trains the labelled reference.
    teach = train_teacher_votes(Xtr_s, ytr, shards, Xva_s, N_CLASSES, seed, S_PART, T_SUB, **kw)
    t_teach = time.time() - t0
    out = []

    def add(method, p_va, p_te, labels, rows, **info):
        val = eval_macro(yva, p_va, False)[0]
        info = dict(val_f1_8cls=val, n_public=len(rows), public_label_acc=float(np.mean(labels == yva[rows])),
                    classes_in_labels=int(len(np.unique(labels))), **info)
        score_row(yte, p_te, **key, method=method, **info)
        out.append((val, method, p_te, info))

    every = np.arange(len(yva))
    burn_in = np.where(np.random.default_rng([seed, 2]).choice(3, size=len(yva), p=(0.35, 0.35, 0.30)) == 2)[0]
    for rows, tag in ((every, ""), (burn_in, "_public30")):
        X_pub = Xva_s[rows]
        students = train_students(teach[:, :, rows], X_pub, N_CLASSES, seed, **kw)
        if not tag:
            with ThreadPoolExecutor(N_THREADS) as ex:
                flat = list(ex.map(lambda m: (m.predict(Xva_s), m.predict(Xte_s)), [m for party in students for m in party]))
            s_va, s_te = ([[flat[k * S_PART + j][w] for j in range(S_PART)] for k in range(len(shards))] for w in (0, 1))
            labels, info = server_labels(s_va, N_CLASSES)
            add("fedkt_server_vote", one_hot(labels), one_hot(server_labels(s_te, N_CLASSES)[0]), labels, rows, **info)
            l1, i1 = server_labels([p[:1] for p in s_va], N_CLASSES)
            m = final_model(X_pub, l1, seed)
            add("fedkt_s1", m.predict_proba(Xva_s), m.predict_proba(Xte_s), l1, rows, **i1)
        else:
            labels, info = server_labels([[m.predict(X_pub) for m in party] for party in students], N_CLASSES)
        m = final_model(X_pub, labels, seed)
        add("fedkt" + tag, m.predict_proba(Xva_s), m.predict_proba(Xte_s), labels, rows, **info)
    _, chosen, p, info = max(out, key=lambda o: o[0])
    score_row(yte, p, **key, method="fedkt_val", chosen=chosen, **info)
    score_row(yte, final_model(Xva_s, yva, seed).predict_proba(Xte_s), **key, method="public_rows_with_labels", n_public=len(yva))
    print(f"  {ds} s{seed} alpha={alpha}: best {chosen}, teachers {t_teach / 60:.1f} min, cell {(time.time() - t0) / 60:.1f} min", flush=True)

t_all, done, skipped, longest = time.time(), 0, [], 0.0
for seed in SEEDS:            # all benchmarks of a seed first, so an interrupted run still holds whole seeds
    for ds in DATASETS:
        Xtr, ytr, Xva, yva, Xte, yte, fnames, day_tr = get_data(ds, seed)
        scaler = TrainOnlyRobustLogScaler().fit(Xtr)
        Xtr_s, Xva_s, Xte_s = (scaler.transform(X) for X in (Xtr, Xva, Xte))
        parts = {a: dirichlet_partition(ytr, K, a, seed) for a in (0.5, 0.1)}
        if day_tr is not None:
            parts["natural_day"] = [np.where(day_tr == d)[0] for d in sorted(np.unique(day_tr).tolist())]
        for alpha, shards in parts.items():
            if (time.time() - t_all + 1.2 * longest) / 3600 > TIME_LIMIT_H:
                skipped.append((ds, seed, alpha))
                continue
            t0 = time.time()
            run_cell(ds, seed, alpha, shards, Xtr_s, ytr, Xva_s, yva, Xte_s, yte)
            longest = max(longest, time.time() - t0)
            done += 1

res = pd.read_json(OUT_JSONL, lines=True, dtype={"alpha": object})
res["alpha"] = res.alpha.astype(str)
assert len(res) == 6 * done and np.isfinite(res[["macro_f1_8cls", "macro_f1_present", "benign_fpr"]].to_numpy()).all()
print(res.groupby(["alpha", "method"])[["macro_f1_8cls", "macro_f1_present", "benign_fpr", "public_label_acc", "no_vote_frac"]].mean().round(4).to_string())
if skipped:
    print(f"!!! INCOMPLETE: time limit reached, {len(skipped)} cells not run: {skipped}")
print(f"=== KB21 {'INCOMPLETE' if skipped else 'COMPLETE'}: {len(res)} rows in {(time.time() - t_all) / 60:.1f} min -> {OUT_JSONL} ===")
'''


def notebook_cells(tag):
    core = (SRC / "rc_fedtree_core.py").read_text(encoding="utf-8")
    method = (SRC / "fedkt.py").read_text(encoding="utf-8")
    stem, datasets = PARTS[tag]
    if tag in "ab":
        logged = expected_partitions("kb16a_trees_6_original_datasets.jsonl")
        base = k16.renamed(k16.cell_legacy, [(a, b.replace("KB16", "KB21")) for a, b in k16.NAMES], stem)
        helpers = k16.cell_helpers
        check = 'assert len(DATASETS) == 6, f"expected 6 datasets, got {DATASETS}"\n'
    else:
        logged = expected_partitions("kb18a_trees_4_added_datasets.jsonl")
        base = k16.renamed(cell_ordered, k16.NAMES4, stem)
        helpers = k16.cell_helpers + cell_fingerprint
        check = f"EXPECTED_ROWS = {json.dumps(expected_rows('kb18a_trees_4_added_datasets_split_audits.json'), indent=1)}\n" + cell_check_rows
    logged = {k: v for k, v in logged.items() if k.split("|")[0] in datasets}
    assert len(logged) == 6 * len(datasets)
    check += f"DATASETS = {json.dumps(datasets)}\nEXPECTED_PARTITIONS = {json.dumps(logged, indent=1)}\n"
    return stem, [core, method, base, helpers, check, cell_run]


if __name__ == "__main__":
    for tag, (_, datasets) in PARTS.items():
        stem, cells = notebook_cells(tag)
        write_nb("KB21" + stem[4:] + ".ipynb", f"# RC-FedTree KB21{tag}: {stem[6:].replace('_', ' ')}\n\nFedKT on {', '.join(datasets)}. CPU.", cells)
