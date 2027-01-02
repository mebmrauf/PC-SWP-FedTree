import os, sys
from itertools import combinations
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from liar_tolerant_threshold import bounds, local_message, make_plan, partial_conjunction_plan, server_threshold

SIZES = [3, 10, 24, 99, 209, 236, 433, 819, 834, 1208, 1641, 1864, 3803, 4685, 6058]


def honest(plan, n, draws, rng):
    return np.array([rng.beta(l, m - l + 1, draws) if l <= m else np.ones(draws) for l, m in zip(plan.local_rank, n)])


def rate(plan, X):
    e = 1 - np.sort(X[plan.use], axis=0)[plan.server_rank - 1]
    return e.mean(), 4 * e.std() / len(e) ** 0.5


def test_bound_and_floor_hold_for_every_fixed_pair_of_liars():
    rng = np.random.default_rng(1)
    for make in (make_plan, partial_conjunction_plan):
        for n in (SIZES, [200] * 15, [1000] * 8):
            p = make(n, 0.01, 2); Q = honest(p, n, 20000, rng)
            for A in combinations(np.flatnonzero(p.use), 2):
                for v in (0.0, 1.0):
                    X = Q.copy(); X[list(A)] = v
                    e, se = rate(p, X)
                    assert p.fpr_floor - se <= e <= p.fpr_bound + se


def test_bound_and_floor_hold_for_liars_picked_after_seeing_the_scores():
    rng = np.random.default_rng(3)
    for f in (1, 2):
        for n in (SIZES, [200] * 15):
            p = make_plan(n, 0.01, f); Q = np.sort(honest(p, n, 200000, rng)[p.use], axis=0)
            hi = 1 - Q[p.server_rank - 1 - f]; lo = 1 - Q[p.server_rank - 1 + f]      # corrupt the f largest, or the f smallest
            se = 4 * hi.std() / len(hi) ** 0.5
            assert abs(hi.mean() - p.fpr_bound) <= se + 3e-4 and p.fpr_bound <= 0.01
            assert abs(lo.mean() - p.fpr_floor) <= se + 3e-4


def test_false_sizes_stated_in_advance_keep_bound_and_floor():
    rng = np.random.default_rng(4); n = np.array(SIZES)
    for liars in ([13, 14], [0, 14], [5, 9]):
        for claim in (1, 100, 10 ** 6):
            z = n.copy(); z[liars] = claim
            p = make_plan(z, 0.01, 2); Q = honest(p, np.where(np.isin(np.arange(15), liars), 10 ** 7, n), 20000, rng)
            for v in (0.0, 1.0):
                X = Q.copy(); X[liars] = v
                e, se = rate(p, X)
                assert p.fpr_floor - se <= e <= 0.01 + se


def test_any_report_lies_between_the_two_extremes():
    rng = np.random.default_rng(2); p = make_plan(SIZES, 0.01, 2)
    q = honest(p, SIZES, 1, rng)[:, 0]; A = np.flatnonzero(p.use)[:2]
    t = lambda v: server_threshold(p, np.where(np.isin(np.arange(len(q)), A), v, q))
    for v in rng.random(200):
        assert t(0.0) <= t(v) <= t(1.0)


def test_floor_is_larger_than_that_of_the_partial_conjunction_rule():
    for n in (SIZES, [200] * 15, [1000] * 15, [5000] * 15):
        for f in (1, 2):
            assert make_plan(n, 0.01, f).fpr_floor > partial_conjunction_plan(n, 0.01, f).fpr_floor


def test_plan_reports_its_own_bounds():
    p = make_plan(SIZES, 0.01, 2)
    hi, lo = bounds(p.local_rank[p.use], np.array(SIZES)[p.use], p.server_rank, 2)
    assert abs(hi - p.fpr_bound) < 1e-9 and abs(lo - p.fpr_floor) < 1e-9


def test_no_plan_means_never_block():
    assert make_plan([5] * 15, 0.01, 2) is None
    assert server_threshold(None, [0.2] * 15) == 1.0


def test_order_statistic():
    assert local_message(np.array([0.3, 0.1, 0.2]), 2) == 0.2
    assert local_message(np.array([0.3]), 2) == 1.0
