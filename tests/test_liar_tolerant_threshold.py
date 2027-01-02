import os, sys
from itertools import combinations
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from liar_tolerant_threshold import local_message, make_plan, server_threshold

SIZES = [3, 10, 24, 99, 209, 236, 433, 819, 834, 1208, 1641, 1864, 3803, 4685, 6058]


def honest(plan, n, draws, rng):
    return np.array([rng.beta(l, m - l + 1, draws) if l <= m else np.ones(draws) for l, m in zip(plan.local_rank, n)])


def test_bound_and_floor_hold_for_every_pair_of_liars():
    rng = np.random.default_rng(1)
    for n in (SIZES, [200] * 15, [1000] * 8):
        p = make_plan(n, 0.01, 2); Q = honest(p, n, 20000, rng)
        for A in combinations(np.flatnonzero(p.use), 2):
            for v in (0.0, 1.0):
                X = Q.copy(); X[list(A)] = v
                e = 1 - np.sort(X[p.use], axis=0)[p.server_rank - 1]
                se = 4 * e.std() / len(e) ** 0.5
                assert p.fpr_floor - se <= e.mean() <= 0.01 + se


def test_any_report_lies_between_the_two_extremes():
    rng = np.random.default_rng(2); p = make_plan(SIZES, 0.01, 2)
    q = honest(p, SIZES, 1, rng)[:, 0]; A = np.flatnonzero(p.use)[:2]
    t = lambda v: server_threshold(p, np.where(np.isin(np.arange(len(q)), A), v, q))
    for v in rng.random(200):
        assert t(0.0) <= t(v) <= t(1.0)


def test_no_plan_means_never_block():
    assert make_plan([5] * 15, 0.01, 2) is None
    assert server_threshold(None, [0.2] * 15) == 1.0


def test_order_statistic():
    assert local_message(np.array([0.3, 0.1, 0.2]), 2) == 0.2
    assert local_message(np.array([0.3]), 2) == 1.0
