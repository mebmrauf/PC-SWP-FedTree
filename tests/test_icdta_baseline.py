import os, sys
import numpy as np
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from icdta_baseline import grow_global_tree, icdta_fit, merge_rules, predict_tree, tree_rules


def data(n, seed, d=12, C=5):
    r = np.random.default_rng(seed); y = r.integers(0, C, n)
    return r.normal(size=(n, d)) + 2.5 * np.eye(C, d)[y], y


def test_rules_reproduce_their_tree():
    X, y = data(2000, 0); t = DecisionTreeClassifier(max_depth=5, random_state=0).fit(X, y)
    lo, hi, pr = tree_rules(t, 8); Z = X.astype(np.float32).astype(np.float64)
    hit = ((Z[:, None] > lo) & (Z[:, None] <= hi)).all(-1)
    assert (hit.sum(1) == 1).all() and np.allclose(pr[hit.argmax(1)][:, :5], t.predict_proba(X))


def test_literal_and_default_merge():
    i = np.inf; e = np.eye(2)
    A = (np.array([[-i, -i]]), np.array([[32.5, i]]), e[:1])          # x0 <= 32.5
    B = (np.array([[35.0, -i], [-i, 1.0]]), np.array([[i, i], [40.0, i]]), e[[1, 1]])   # x0 > 35 | x0 <= 40 and x1 > 1
    for literal, bound in ((True, 40.0), (False, 32.5)):
        (lo, hi, pr), n = merge_rules(A, B, 100, literal)
        rows = {(tuple(a), tuple(b), tuple(c)) for a, b, c in zip(lo, hi, pr)}
        assert n == 2 and rows == {((-i, 1.0), (bound, i), (1.0, 1.0)), ((35.0, -i), (i, i), (0.0, 1.0))}


def test_one_tree_alone_is_recovered():
    X, y = data(3000, 1); t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X, y)
    g = grow_global_tree(tree_rules(t, 5), 8)
    assert np.mean(predict_tree(g, X, 5).argmax(1) == t.predict(X)) > 0.999


def score(n_clients, literal):
    X, y = data(6000, 2); Xt, yt = data(2000, 3); shards = np.array_split(np.arange(6000), n_clients)
    out, info = icdta_fit(X, y, shards, 8, 0, variants=((5000, literal),))
    local = np.mean([f1_score(yt, DecisionTreeClassifier(max_depth=5, random_state=0).fit(X[s], y[s]).predict(Xt), average="macro") for s in shards])
    f = f1_score(yt, predict_tree(out[5000, literal], Xt, 8).argmax(1), average="macro")
    print(n_clients, "clients, literal", literal, "F1", round(f, 3), "mean local tree", round(local, 3), {k: v for k, v in info.items() if k.startswith("cap")})
    return f, local


def test_iid_clients_learn():
    f, local = score(15, False)
    assert f > 0.85 * local


def test_literal_bound_collapses_once_trees_are_merged():
    X, y = data(6000, 2); Xt, yt = data(2000, 3); f = {}
    trees = [DecisionTreeClassifier(max_depth=5, random_state=0).fit(X[s], y[s]) for s in np.array_split(np.arange(6000), 2)]
    for literal in (True, False):      # two trees, no filter, nothing cut
        R, n = merge_rules(tree_rules(trees[0], 5), tree_rules(trees[1], 5), 10**6, literal)
        f[literal] = f1_score(yt, predict_tree(grow_global_tree(R, 5), Xt, 5).argmax(1), average="macro")
    print("two merged trees, literal", round(f[True], 3), "tighter", round(f[False], 3), "| 15 clients, literal", round(score(15, True)[0], 3))
    assert f[True] < 0.5 * f[False]      # the reason for the changed default
