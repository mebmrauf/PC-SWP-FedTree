"""
Checks added after the main tables: how the cost result depends on the assumed costs, the stricter
per-rule (LTT) list by attack share, benign escalation, precision on matched runs, the capped-client
assumption of Theorem 4, one joint Holm correction with FedRand, and forest sizes.

  python src/generate_cost_scope_checks.py      # writes results/paper_tables_v5/table_{cost_sensitivity,...}.csv

It uses the KB16a, KB16c, KB17a, KB17c, KB18a-d and KB19a-b logs and trains nothing.
"""
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from per_alpha_significance import holm, wilcoxon_hl

REPO = Path(__file__).resolve().parents[1]
LOGS, OUT = REPO / "results" / "metrics_v2", REPO / "results" / "paper_tables_v5"
TREES = ("kb16a_trees_6_original_datasets", "kb18a_trees_4_added_datasets")
RULES = {"crc_rl_federated_conformal_score": "certified", "crc_rl_federated_ltt_bonferroni": "ltt",
         "cost_aware_federated": "cost_aware", "hybrid_split_alpha": "hybrid", "teacher_crc_soc": "teacher"}
BASE = (10.0, 25.0, 1.0, 0.5)  # false block, missed attack, benign escalation, attack escalation
SHARES = (0.001, 0.01, 0.05, 0.25, 0.5)


def read(*names):
    d = pd.concat([pd.read_json(LOGS / f"{n}.jsonl", lines=True, dtype={"alpha": object}) for n in names], ignore_index=True)
    return d.assign(alpha=d.alpha.astype(str))


def error_rates(trees):
    r = trees[(trees.part == "rules") & (trees.alpha_soc == 0.01) & trees.method.isin(RULES)].copy()
    assert r.groupby("method").size().eq(30).all()
    r["policy"] = r.method.map(RULES)
    r["benign_escalated"] = r.cost_per_benign - BASE[0] * r.benign_fpr
    r["missed"] = 1 - r.total_caught_tpr
    r["attack_escalated"] = (r.cost_per_attack - BASE[1] * r.missed) / BASE[3]
    assert r[["benign_escalated", "missed", "attack_escalated"]].stack().between(-1e-9, 1 + 1e-9).all()
    return r


def unit_costs(r, costs):
    fb, ma, eb, ea = costs
    return fb * r.benign_fpr + eb * r.benign_escalated, ma * r.missed + ea * r.attack_escalated


def useful_range(benign, attack, costs):
    """Attack shares between which a policy is cheaper than clearing and than escalating every flow."""
    _, ma, eb, ea = costs
    low = benign / (benign + ma - attack)
    high = (eb - benign) / ((eb - benign) + (attack - ea)) if attack > ea else 1.0
    return low, high


def main():
    trees = read(*TREES)
    r = error_rates(trees)
    save = lambda d, name: (d.to_csv(OUT / f"{name}.csv", float_format="%.8g"), print(f"\n== {name}\n{d.round(4).to_string()}"))

    rows = []
    for label, c in (("paper", BASE), ("missed attack 5", (10, 5, 1, .5)), ("missed attack 10", (10, 10, 1, .5)), ("missed attack 50", (10, 50, 1, .5)),
                     ("missed attack 100", (10, 100, 1, .5)), ("false block 5", (5, 25, 1, .5)), ("false block 50", (50, 25, 1, .5)), ("false block 100", (100, 25, 1, .5)),
                     ("attack escalation 1", (10, 25, 1, 1))):
        b, a = unit_costs(r, c)
        g = pd.DataFrame({"p": r.policy, "b": b, "a": a}).groupby("p").mean()
        rows.append({"costs": label} | {f"{p}_{e}": v for p in ("certified", "ltt", "teacher") for e, v in zip(("from", "to"), useful_range(g.b[p], g.a[p], c))})
    save(pd.DataFrame(rows).set_index("costs"), "table_cost_sensitivity")

    per = r.groupby(["policy", "ds"])[["cost_per_benign", "cost_per_attack"]].mean()
    rows = []
    for p in RULES.values():
        for s in SHARES:
            c = lambda q: (1 - s) * per.loc[q].cost_per_benign + s * per.loc[q].cost_per_attack
            v, best = c(p), min(25 * s, (1 - s) + .5 * s)
            rows.append({"policy": p, "share": s, "cost": v.mean(), "cheaper_than_both": int((v < best - 1e-12).sum()),
                         "cheaper_than_certified": int((v < c("certified") - 1e-12).sum())})
    save(pd.DataFrame(rows).pivot(index="policy", columns="share", values=["cost", "cheaper_than_both", "cheaper_than_certified"]), "table_cost_by_share_with_ltt")
    m = per.groupby("policy").mean()
    cross = lambda p, q: (m.cost_per_benign[q] - m.cost_per_benign[p]) / ((m.cost_per_benign[q] - m.cost_per_benign[p]) + (m.cost_per_attack[p] - m.cost_per_attack[q]))
    print("\ncrossover ltt/certified", cross("ltt", "certified"), "cost_aware/teacher", cross("teacher", "cost_aware"))
    e = r.groupby("policy").agg(benign_escalated=("benign_escalated", "mean"), worst_run=("benign_escalated", "max"),
                                missed=("missed", "mean"), worst_missed=("missed", "max"), runs_missing_over_5pct=("missed", lambda s: int((s > .05).sum())))
    save(e, "table_benign_escalation")
    save(r.pivot_table(index="ds", columns="policy", values="benign_escalated"), "table_benign_escalation_per_dataset")
    allr = trees[(trees.part == "rules")].copy()
    allr["benign_escalated"] = allr.cost_per_benign - 10 * allr.benign_fpr
    save(allr.groupby(["method", "alpha_soc"]).benign_escalated.mean().to_frame(), "table_benign_escalation_all_rows")

    t = read("kb17a_pruning_drift_latency_6_original_datasets", "kb18b_pruning_drift_latency_4_added_datasets")
    p = t[t.part == "tail_sketch"].pivot_table(index=["alpha_soc", "ds", "seed"], columns="sketch", values="precision_at_0.1pct", dropna=False)
    ok = p.dropna()
    o = ok.groupby(level=[0, 1]).mean().groupby(level=0).mean().join(ok.groupby(level=0).size().rename("matched_runs"))
    save(o.join(p.groupby(level=[0, 1]).mean().groupby(level=0).mean().add_suffix("_all_defined")), "table_tail_sketch_matched_precision")

    rows = []
    for tag in TREES:
        with zipfile.ZipFile(LOGS / f"{tag}_scores.zip") as z:
            for n in sorted(x for x in z.namelist() if x.endswith(".npz")):
                d = np.load(io.BytesIO(z.read(n)))
                k = np.bincount(d["cal_client"], minlength=15).astype(float)
                f = k.copy()
                f[:2] = np.floor(3 * np.median(k[k > 0]))  # clients 0 and 1 attack with the largest uncapped count
                rows.append({"run": Path(n).stem, "attack_share": float((d["y_test"] > 0).mean()), "capped_no_attack": int((k > 3 * np.median(k[k > 0])).sum()),
                             "capped_with_attackers": int((f[2:] > 3 * np.median(f[f > 0])).sum())})
    c = pd.DataFrame(rows).set_index("run")
    assert len(c) == 30
    save(c, "table_theorem4_capped_clients")
    print("runs with a capped honest client:", int((c.capped_no_attack > 0).sum()), int((c.capped_with_attackers > 0).sum()), "attack share", c.attack_share.mean())

    neural = read("kb16c_neural_6_original_datasets", "kb18c_neural_4_added_datasets")
    lc = read("kb17c_fedlc_tau_6_original_datasets", "kb18d_fedlc_tau_4_added_datasets")
    fr = read("kb19a_fedrand_6_original_datasets", "kb19b_fedrand_4_added_datasets")
    rows = []
    for a in ("0.5", "0.1"):
        mean = lambda d, col="macro_f1_8cls": d[d.alpha == a].groupby(["ds", "method"])[col].mean().unstack()
        x = mean(trees[trees.part == "main_tree"])
        base = x["rc_fedtree"]
        x = x[["equal", "coord_median", "trimmed_mean", "true_cyclic_xgb", "fedtree_hist_50r"]].join(mean(neural, "f1_8cls_raw").drop(columns="true_fedlc"))
        s = lc[lc.alpha == a].sort_values(["val_f1_present", "tau"], ascending=[False, True]).drop_duplicates(["ds", "seed"])
        x["fedlc_tuned"] = s.groupby("ds").f1_8cls_raw.mean()
        keep = fr.method.isin(["fedrand", "fedrand_val", "rf_equal_soft", "rf_rc_pooling"]) | ((fr.method == "fedrand_published_protocol") & (fr.trees_per_client == 100))
        x = x.join(mean(fr[keep]))
        pv = np.array([wilcoxon_hl((base - x[q]).to_numpy())[0] for q in x])
        rows += [{"alpha": a, "method": q, "p": u, "joint_holm_p": h} for q, u, h in zip(x, pv, holm(pv))]
    j = pd.DataFrame(rows).set_index(["alpha", "method"])
    assert len(j) == 30
    save(j, "table_joint_holm_with_fedrand")
    f = fr[(fr.method.isin(["fedrand", "fedrand_val"]) | ((fr.method == "fedrand_setting") & (fr.strategy == "ensemble_of_ensemble") & (fr.trees_per_client == 100)))]
    save(f.groupby(["alpha", "method"])[["global_trees", "nodes_total", "nodes_max_client"]].mean(), "table_forest_sizes")


if __name__ == "__main__":
    main()
