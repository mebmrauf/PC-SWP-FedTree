"""
FedRand (Babalola et al., TrustCom 2025, doi 10.1109/TrustCom66490.2025.00135).

Our own implementation, written from the accepted manuscript (Section III, Algorithm 1) and checked
against the behaviour of the authors' notebook (github.com/omodolapovictorb/FedRand, commit c42f8d1).
That repository carries no licence, so no code is copied.

The method: every client trains a local random forest (Gini, unlimited depth). The trees of each client
are sorted, by default by "purity" (mean node impurity, lowest first, no validation data needed). A
strategy then selects trees from each client, and the server joins them into one global forest that
predicts by majority vote. The published evaluation uses 50 clients with 3, 5 or 10 trees, 20 rounds,
1 to 7 participating clients per round, and recommends purity with "weightedBestandRandomWeak".

What differs from the authors' notebook, and why:
  * Class labels. Trees inside a scikit-learn forest predict positions in the client's own class list. The
    notebook adds these up as if they were global labels, which is wrong when a client lacks a class. We
    map every vote to its global label, which can only help FedRand under label skew.
  * One round. With all clients present, one round collects every client's contribution. The notebook
    retrains with a fixed seed, so later rounds return the same trees; "multi_round_selection" keeps this.
"""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from sklearn.ensemble import RandomForestClassifier

FEDRAND_STRATEGIES = (
    "weighted_best_and_random_weak",  # recommended by the paper
    "weighted_best",
    "weighted_random",
    "top_fraction_per_client",
    "best_tree_per_client",
    "ensemble_of_ensemble",
)


def fit_client_forest(X, y, n_trees, seed, n_jobs=-1):
    """Local forest with the settings of the authors' notebook: Gini, unlimited depth, bootstrap."""
    return RandomForestClassifier(n_estimators=n_trees, criterion="gini", max_depth=None, random_state=seed, n_jobs=n_jobs).fit(X, y)


def tree_impurity(tree):
    """Eq. (1) without the minus sign: unweighted mean impurity over all nodes."""
    return float(np.mean(tree.tree_.impurity))


def forest_votes(forest, X, n_classes, n_threads=4):
    """Hard votes of every tree as global labels (n_trees, n), and the forest's mean probabilities (n, C)."""
    X = np.ascontiguousarray(X, dtype=np.float32)
    cls = np.asarray(forest.classes_, dtype=np.int64)
    votes = np.zeros((len(forest.estimators_), len(X)), dtype=np.uint8)
    proba = np.zeros((len(X), n_classes), dtype=np.float64)

    def one(t):
        return t, forest.estimators_[t].predict_proba(X, check_input=False)

    with ThreadPoolExecutor(n_threads) as ex:
        for lo in range(0, len(votes), 4 * n_threads):  # small batches keep few probability arrays alive
            for t, p in ex.map(one, range(lo, min(lo + 4 * n_threads, len(votes)))):
                votes[t] = cls[np.argmax(p, axis=1)]
                proba[:, cls] += p
    return votes, proba / len(votes)


def select_trees(impurity, sizes, strategy, rng):
    """
    Algorithm 1 for one round. impurity: one array per participating client, in training order.
    sizes: training rows of the same clients. Returns (client position, tree index) pairs.
    """
    total, out = float(sum(sizes)), []
    for k, (imp, n_k) in enumerate(zip(impurity, sizes)):
        T = len(imp)
        order = np.argsort(np.asarray(imp), kind="stable").tolist()
        share = math.ceil(T * (n_k / total))  # Eq. (9), rounded up as in the notebook
        if strategy == "ensemble_of_ensemble":
            pick = order
        elif strategy == "best_tree_per_client":
            pick = order[:1]
        elif strategy == "top_fraction_per_client":
            pick = order[:math.ceil(T / len(sizes))]
        elif strategy == "weighted_best":
            pick = order[:max(1, share)]
        elif strategy == "weighted_random":
            pick = rng.permutation(order)[:share].tolist()
        elif strategy == "weighted_best_and_random_weak":
            half = max(1, math.ceil(0.5 * share))
            pick = order[:half] + rng.permutation(order[half:])[:half].astype(int).tolist()
        else:
            raise ValueError(strategy)
        out += [(k, int(t)) for t in pick]
    return out


def multi_round_selection(impurity, sizes, strategy, rng, n_rounds=20, participation=0.10):
    """Published protocol: a random subset of clients per round, and the server joins all selections."""
    K, out = len(sizes), []
    for _ in range(n_rounds):
        part = rng.choice(K, size=math.ceil(K * participation), replace=False)
        sel = select_trees([impurity[k] for k in part], [sizes[k] for k in part], strategy, rng)
        out += [(int(part[i]), t) for i, t in sel]
    return out


def vote_shares(votes, selection, n_classes):
    """Vote share per class; its argmax is the majority vote, with ties going to the lowest label."""
    n = votes[0].shape[1]
    out = np.zeros((n, n_classes), dtype=np.float64)
    mult = {}
    for key in selection:
        mult[key] = mult.get(key, 0) + 1
    rows = np.arange(n)
    for (k, t), m in mult.items():
        out[rows, votes[k][t]] += m
    return out / len(selection)


def _self_test():
    rng = np.random.default_rng(0)
    imp = [np.array([0.3, 0.1, 0.2, 0.4]), np.array([0.5, 0.0, 0.6, 0.7])]
    sel = lambda s, sizes=(300, 100): select_trees(imp, sizes, s, np.random.default_rng(1))
    assert sel("best_tree_per_client") == [(0, 1), (1, 1)]
    assert sel("top_fraction_per_client") == [(0, 1), (0, 2), (1, 1), (1, 0)]
    assert sel("weighted_best") == [(0, 1), (0, 2), (0, 0), (1, 1)]
    assert len(sel("ensemble_of_ensemble")) == 8
    a = sel("weighted_best_and_random_weak")  # client 0: ceil(3/2)=2 best, then both others; client 1: 1 + 1
    assert a[:2] == [(0, 1), (0, 2)] and {t for k, t in a[2:4]} == {0, 3} and a[4] == (1, 1) and a[5][1] != 1 and len(a) == 6
    assert len(sel("weighted_random")) == 4 and len(set(sel("weighted_random"))) == 4

    # Clients with different class sets: global labels, and sklearn's own majority on a single forest.
    X = rng.normal(size=(1200, 5)).astype(np.float32)
    y = np.digitize(X[:, 0], [-0.7, 0.0, 0.7]) * 2  # labels 0, 2, 4, 6
    lo = y <= 2
    f0, f1 = fit_client_forest(X[lo], y[lo], 10, 1), fit_client_forest(X[~lo], y[~lo], 10, 2)
    v0, p0 = forest_votes(f0, X, 8)
    v1, p1 = forest_votes(f1, X, 8)
    assert set(np.unique(v0)) == {0, 2} and set(np.unique(v1)) == {4, 6}
    assert np.allclose(p0[:, [0, 2]], f0.predict_proba(X)) and np.allclose(p1[:, [4, 6]], f1.predict_proba(X))
    every = [(k, t) for k in range(2) for t in range(10)]
    s = vote_shares([v0, v1], every, 8)
    ref = np.array([np.bincount(c, minlength=8) for c in np.vstack([v0, v1]).T]) / 20
    assert np.allclose(s, ref) and np.allclose(s.sum(axis=1), 1.0)
    assert np.allclose(vote_shares([v0, v1], every + [(0, 0)] * 2, 8)[:, 4] * 22, s[:, 4] * 20)  # repeated trees count

    # A forest of 3 trees equals the first 3 trees of a larger one, so one fit serves all sizes.
    small = fit_client_forest(X, y, 3, 7)
    big = fit_client_forest(X, y, 10, 7)
    for t in range(3):
        assert np.array_equal(small.estimators_[t].tree_.threshold, big.estimators_[t].tree_.threshold)
    # A client with one class still votes, for that class only.
    v, p = forest_votes(fit_client_forest(X[:50], np.full(50, 5), 3, 0), X, 8)
    assert (v == 5).all() and np.allclose(p[:, 5], 1.0)
    m = multi_round_selection([np.arange(3.0)] * 15, [10] * 15, "weighted_best_and_random_weak", np.random.default_rng(0))
    assert len(m) == 20 * 2 * 2  # 2 of 15 clients per round, one best and one weak tree each
    print("FEDRAND SELF-TESTS PASSED")


if __name__ == "__main__":
    _self_test()
