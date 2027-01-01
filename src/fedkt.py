"""
FedKT (Li, He, Song: Practical One-Shot Federated Learning for Cross-Silo Setting, IJCAI 2021,
doi 10.24963/ijcai.2021/205), without differential privacy (the paper's level L0), for tree models.

Our own implementation, written from Algorithm 1 and checked against the authors' code
(github.com/QinbinLi/FedKT, commit 0bb9a89, file trees.py); no code is copied.

The method needs a public set without labels that every party and the server can read:
  1. Each party makes s random partitions of its rows, each of t disjoint subsets, and trains one
     teacher per subset. The t teachers vote on the public rows; a student is trained on the winners.
  2. The server receives the s students of every party. A party counts on a public row only if its
     s students agree ("consistent voting"). The server trains the final model on the winning labels.
Published defaults: s = 2, t = 5, tree depth 6. Ties and rows without any vote go to the lowest label,
as in the authors' code. We run it with XGBoost, one of its published learners and the learner of our clients.

What differs from the authors' code, and why:
  * Votes are tallied over all classes; their tree version is written for two.
  * A subset may lack classes, or hold a single one, under label skew. Labels are mapped to the classes
    present, and a model of one class predicts that class. Empty subsets of very small parties are skipped.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import xgboost as xgb


class TreeModel:
    """XGBoost with the settings of our client models, returning probabilities over all global classes."""

    def __init__(self, n_classes, seed, n_rounds=100, n_jobs=1):
        self.n_classes, self.seed, self.n_rounds, self.n_jobs = n_classes, seed, n_rounds, n_jobs

    def fit(self, X, y):
        self.classes = np.unique(y)
        C = len(self.classes)
        if C == 1:
            self.model = None
            return self
        yr = np.searchsorted(self.classes, y)
        kw = dict(objective="binary:logistic") if C == 2 else dict(objective="multi:softprob", num_class=C)
        self.model = xgb.XGBClassifier(n_estimators=self.n_rounds, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                                       tree_method="hist", n_jobs=self.n_jobs, random_state=self.seed, **kw)
        self.model.fit(X, yr)
        return self

    def predict_proba(self, X):
        out = np.zeros((len(X), self.n_classes))
        out[:, self.classes] = 1.0 if self.model is None else self.model.predict_proba(X)
        return out

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)


def split_party(n, s, t, rng):
    """s partitions of the rows 0..n-1, each of t disjoint subsets; empty subsets are dropped."""
    return [[p for p in np.array_split(rng.permutation(n), t) if len(p)] for _ in range(s)]


def count_votes(preds, n_classes):
    """Votes per row and class. preds: one array of labels per voter."""
    v = np.zeros((len(preds[0]), n_classes), dtype=np.int32)
    rows = np.arange(len(v))
    for p in preds:
        v[rows, p] += 1
    return v


def consistent_votes(student_preds, n_classes):
    """student_preds[party][j]: labels from student j. A party gives s votes if its students agree, else none."""
    v = np.zeros((len(student_preds[0][0]), n_classes), dtype=np.int32)
    for party in student_preds:
        agree = np.all([p == party[0] for p in party], axis=0)
        v[np.where(agree)[0], party[0][agree]] += len(party)
    return v


def train_teacher_votes(X, y, shards, X_query, n_classes, seed, s=2, t=5, n_rounds=100, n_threads=4):
    """Winning label of each party's teachers on X_query: array (party, partition, row)."""
    jobs = []
    for k, sk in enumerate(shards):
        for j, parts in enumerate(split_party(len(sk), s, t, np.random.default_rng([seed, k, 21]))):
            jobs += [(k, j, i, np.asarray(sk)[p]) for i, p in enumerate(parts)]

    def one(job):
        k, j, i, idx = job
        return TreeModel(n_classes, seed * 10_000 + k * 100 + j * 10 + i, n_rounds).fit(X[idx], y[idx]).predict(X_query)

    jobs_by_size = sorted(range(len(jobs)), key=lambda q: -len(jobs[q][3]))  # long jobs first keeps all threads busy
    with ThreadPoolExecutor(n_threads) as ex:
        preds = dict(zip(jobs_by_size, ex.map(one, [jobs[q] for q in jobs_by_size])))
    out = np.zeros((len(shards), s, len(X_query)), dtype=np.int64)
    for k in range(len(shards)):
        for j in range(s):
            out[k, j] = np.argmax(count_votes([preds[q] for q, b in enumerate(jobs) if b[:2] == (k, j)], n_classes), axis=1)
    return out


def train_students(teacher_labels, X_pub, n_classes, seed, n_rounds=100, n_threads=4):
    """One student per party and partition, trained on the public rows with the teachers' labels."""
    K, s, _ = teacher_labels.shape

    def one(kj):
        k, j = kj
        return TreeModel(n_classes, seed * 10_000 + 5000 + k * 10 + j, n_rounds).fit(X_pub, teacher_labels[k, j])

    with ThreadPoolExecutor(n_threads) as ex:
        m = list(ex.map(one, [(k, j) for k in range(K) for j in range(s)]))
    return [m[k * s:(k + 1) * s] for k in range(K)]


def server_labels(student_preds, n_classes):
    """Labels for the final model, and how often the vote was empty or tied."""
    v = consistent_votes(student_preds, n_classes)
    top = np.sort(v, axis=1)[:, -2:]
    info = {"no_vote_frac": float(np.mean(top[:, 1] == 0)), "tie_frac": float(np.mean((top[:, 1] == top[:, 0]) & (top[:, 1] > 0)))}
    return np.argmax(v, axis=1), info


def _self_test():
    rng = np.random.default_rng(0)
    for n in (1, 3, 23):
        parts = split_party(n, 2, 5, rng)
        assert len(parts) == 2
        for p in parts:
            assert len(p) == min(n, 5) and np.array_equal(np.sort(np.concatenate(p)), np.arange(n))
    assert count_votes([np.array([0, 2]), np.array([1, 2])], 3).tolist() == [[1, 1, 0], [0, 0, 2]]
    a = [[np.array([1, 1, 0]), np.array([1, 2, 0])], [np.array([2, 2, 1]), np.array([2, 1, 1])]]
    assert consistent_votes(a, 3).tolist() == [[0, 2, 2], [0, 0, 0], [2, 2, 0]]
    lab, info = server_labels(a, 3)
    assert lab.tolist() == [1, 0, 0] and np.isclose(info["no_vote_frac"], 1 / 3) and np.isclose(info["tie_frac"], 2 / 3)

    X = rng.normal(size=(6000, 5)).astype(np.float32)
    y = np.digitize(X[:, 0], [-0.7, 0.0, 0.7]) * 2  # labels 0, 2, 4, 6 of 8
    tr, pub, te = np.arange(3000), np.arange(3000, 4500), np.arange(4500, 6000)
    one = TreeModel(8, 0, 5).fit(X[:20], np.full(20, 3))
    assert (one.predict(X) == 3).all()
    two = TreeModel(8, 0, 5).fit(X[y >= 4], y[y >= 4])
    assert set(np.unique(two.predict(X))) == {4, 6} and np.allclose(two.predict_proba(X).sum(axis=1), 1.0)
    shards = [tr[y[tr] <= 2], tr[y[tr] >= 2], tr[y[tr] == 4], tr[:1500], tr[1500:], tr[:2]]
    kw = dict(n_rounds=10)
    lab = train_teacher_votes(X, y, shards, X[pub], 8, 1, **kw)
    assert lab.shape == (6, 2, 1500) and np.array_equal(lab, train_teacher_votes(X, y, shards, X[pub], 8, 1, n_threads=1, **kw))
    assert set(np.unique(lab[0])) <= {0, 2} and (lab[2] == 4).all()
    st = train_students(lab, X[pub], 8, 1, **kw)
    final, _ = server_labels([[m.predict(X[pub]) for m in p] for p in st], 8)
    acc = (TreeModel(8, 9, 10).fit(X[pub], final).predict(X[te]) == y[te]).mean()
    assert acc > 0.8, acc
    print("FEDKT SELF-TESTS PASSED")


if __name__ == "__main__":
    _self_test()
