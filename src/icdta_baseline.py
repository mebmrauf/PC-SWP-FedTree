"""
ICDTA4FL-CART: client decision tree aggregation (Argente-Garrido et al., arXiv:2404.02510), our reimplementation.
No public code was found. One training round, four client-server messages, one global decision tree.

From the paper: local CART trees with max_depth 5 and gini; every client scores every other client's tree; the
server keeps trees whose mean score is at least the mean over trees; one rule per leaf with a class-probability
vector; rules of different trees are merged by a Cartesian product, probability vectors are added, rules with
disjoint intervals are not merged; the global tree is
split on the rules by class entropy, with the depth of the local trees; a node stops when all its rules agree on
the class, or when no split reduces the number of rules in a child.
Changed by us, in the baseline's favour: on a shared feature the paper keeps the less restrictive bound. A merged
rule then covers flows that one of its two parents does not, and on synthetic data the score collapsed even when
only two trees were merged and no rule was cut (tests/test_icdta_baseline.py). The default here keeps the more restrictive bound; literal=True follows the paper.
Our choices where the paper is silent:
  - the filter score is macro-F1 over the classes that the scoring client holds (the paper reports accuracy and F1)
  - a rule that matches nothing in the other tree is kept unmerged
  - entropy weights are rule counts, and a rule whose interval spans a split goes to both children
  - a leaf predicts the largest entry of the summed probability vectors
  - identical rules are joined, and after each merge only the max_rules rules with the most confident class
    (largest share, then largest mass) are kept, because the product grows exponentially with the clients
"""
from typing import Dict, List, Sequence, Tuple
import numpy as np
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

Rules = Tuple[np.ndarray, np.ndarray, np.ndarray]   # lower bounds (x > lo), upper bounds (x <= hi), class vectors


def tree_rules(t: DecisionTreeClassifier, n_classes: int) -> Rules:
    tr, d = t.tree_, t.n_features_in_
    lo, hi, pr = [], [], []
    stack = [(0, np.full(d, -np.inf), np.full(d, np.inf))]
    while stack:
        i, a, b = stack.pop()
        if tr.children_left[i] < 0:
            v = np.zeros(n_classes); w = tr.value[i][0]; v[t.classes_.astype(int)] = w / w.sum()
            lo.append(a); hi.append(b); pr.append(v)
            continue
        f, c = tr.feature[i], tr.threshold[i]
        b2 = b.copy(); b2[f] = min(b[f], c); a2 = a.copy(); a2[f] = max(a[f], c)
        stack += [(tr.children_left[i], a, b2), (tr.children_right[i], a2, b)]
    return np.array(lo), np.array(hi), np.array(pr)


def _join(a: np.ndarray, b: np.ndarray, lower: bool, literal: bool) -> np.ndarray:
    """One bound of the merged rule. Infinite means no bound: then the other rule's bound stays."""
    if not literal:
        return np.maximum(a, b) if lower else np.minimum(a, b)
    looser = np.minimum(a, b) if lower else np.maximum(a, b)
    return np.where(np.isinf(a), b, np.where(np.isinf(b), a, looser))


def merge_rules(A: Rules, B: Rules, max_rules: int, literal: bool = False) -> Tuple[Rules, int]:
    parts, hitB = [], np.zeros(len(B[0]), dtype=bool)
    for i in range(0, len(A[0]), 256):
        la, ha, pa = (x[i:i + 256] for x in A)
        ok = np.ones((len(la), len(B[0])), dtype=bool)
        used = np.where(np.isfinite(la).any(0) | np.isfinite(ha).any(0))[0]
        for f in used:
            ok &= np.maximum(la[:, None, f], B[0][None, :, f]) < np.minimum(ha[:, None, f], B[1][None, :, f])
        p, q = np.nonzero(ok); hitB[q] = True
        parts.append((_join(la[p], B[0][q], True, literal), _join(ha[p], B[1][q], False, literal), pa[p] + B[2][q]))
        alone = ~ok.any(axis=1)
        parts.append((la[alone], ha[alone], pa[alone]))
    parts.append(tuple(x[~hitB] for x in B))
    lo, hi, pr = (np.concatenate(x) for x in zip(*parts))
    key = np.ascontiguousarray(np.concatenate([lo, hi], axis=1))
    _, first, inv = np.unique(key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel(), return_index=True, return_inverse=True)
    s = np.zeros((len(first), pr.shape[1])); np.add.at(s, inv.ravel(), pr)
    lo, hi, n = lo[first], hi[first], len(first)
    top = s.max(axis=1); share = np.round(top / s.sum(axis=1), 12)
    order = np.lexsort((-top, -share))[:max_rules]
    return (lo[order], hi[order], s[order]), n


def _entropy(c: np.ndarray) -> np.ndarray:
    p = c / np.maximum(c.sum(axis=-1, keepdims=True), 1e-12)
    return -(p * np.log2(np.where(p > 0, p, 1.0))).sum(axis=-1)


def grow_global_tree(R: Rules, max_depth: int):
    lo, hi, pr = R
    cls = pr.argmax(axis=1); C = pr.shape[1]; one = np.eye(C)[cls]

    def node(idx, depth):
        vec = pr[idx].sum(axis=0)
        if depth == 0 or len(np.unique(cls[idx])) == 1:
            return vec / vec.sum()
        best = None
        for f in range(lo.shape[1]):
            l, h = lo[idx, f], hi[idx, f]
            cuts = np.unique(np.concatenate([l[np.isfinite(l)], h[np.isfinite(h)]]))
            if not len(cuts):
                continue
            # left child: rules with lo < cut; right child: rules with hi > cut
            ol, oh = np.argsort(l), np.argsort(h)
            zero = np.zeros((1, C))
            left = np.concatenate([zero, np.cumsum(one[idx][ol], axis=0)])[np.searchsorted(l[ol], cuts, "left")]
            upto = np.concatenate([zero, np.cumsum(one[idx][oh], axis=0)])[np.searchsorted(h[oh], cuts, "right")]
            right = one[idx].sum(axis=0) - upto
            nl, nr = left.sum(axis=1), right.sum(axis=1)
            ok = (nl > 0) & (nr > 0) & (np.minimum(nl, nr) < len(idx))
            if not ok.any():
                continue
            e = np.where(ok, (nl * _entropy(left) + nr * _entropy(right)) / np.maximum(nl + nr, 1), np.inf)
            j = int(e.argmin())
            if best is None or e[j] < best[0] - 1e-12:
                best = (e[j], f, cuts[j])
        if best is None:
            return vec / vec.sum()
        _, f, c = best
        return (f, c, node(idx[lo[idx, f] < c], depth - 1), node(idx[hi[idx, f] > c], depth - 1))

    return node(np.arange(len(lo)), max_depth)


def predict_tree(tree, X: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(X), n_classes))

    def go(t, rows):
        if not len(rows):
            return
        if isinstance(t, np.ndarray):
            out[rows] = t
            return
        f, c, a, b = t
        m = X[rows, f] <= c
        go(a, rows[m]); go(b, rows[~m])

    go(tree, np.arange(len(X)))
    return out


def n_leaves(t) -> int:
    return 1 if isinstance(t, np.ndarray) else n_leaves(t[2]) + n_leaves(t[3])


def icdta_fit(X: np.ndarray, y: np.ndarray, shards: Sequence[np.ndarray], n_classes: int, seed: int, max_depth: int = 5,
              variants: Sequence[Tuple[int, bool]] = ((5000, False),)) -> Tuple[Dict[Tuple[int, bool], object], Dict[str, object]]:
    """Returns {(max_rules, literal): global tree} and run information. X is only read through the clients' own rows."""
    trees: List[DecisionTreeClassifier] = [DecisionTreeClassifier(max_depth=max_depth, criterion="gini", random_state=seed).fit(X[s], y[s]) for s in shards]
    K = len(shards); S = np.full((K, K), np.nan)
    for k, s in enumerate(shards):
        for i, t in enumerate(trees):
            if i != k:
                S[k, i] = f1_score(y[s], t.predict(X[s]), labels=np.unique(y[s]), average="macro", zero_division=0)
    score = np.nanmean(S, axis=0)
    keep = np.where(score >= score.mean() - 1e-12)[0]
    info: Dict[str, object] = {"kept_trees": int(len(keep)), "filter_scores": [round(float(v), 4) for v in score]}
    out = {}
    for cap, literal in variants:
        R = tree_rules(trees[keep[0]], n_classes); cut = 0; largest = len(R[0])
        for i in keep[1:]:
            R, n = merge_rules(R, tree_rules(trees[i], n_classes), cap, literal)
            cut += n > cap; largest = max(largest, n)
        out[cap, literal] = grow_global_tree(R, max_depth)
        info[f"cap{cap}{'_literal' if literal else ''}"] = {"rules": int(len(R[0])), "largest_before_cut": int(largest), "merges_cut": int(cut), "leaves": n_leaves(out[cap, literal])}
    return out, info
