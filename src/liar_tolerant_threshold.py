"""
One-shot federated threshold with a two-sided finite-sample guarantee against f lying gateways.

Each gateway j sends one number: the l_j-th smallest of its n_j benign calibration scores. The server
takes the k-th smallest of the numbers it receives. The ranks depend on the stated sizes only and are
chosen so that, for ANY f gateways sending ANY numbers, also when they are picked after all scores are seen,
  (i)  the expected benign false-block rate is at most alpha, and
  (ii) subject to (i), the guaranteed floor of that rate, when the liars push the threshold up, is largest.

Why it holds. Let W_(1) <= ... <= W_(m) be the sorted numbers that the m used gateways would send if all
were honest, and T the k-th smallest received number. Changing at most f entries moves an order statistic by
at most f places, so W_(k-f) <= T <= W_(k+f), whichever entries were changed and whenever they were picked.
On the uniform scale an honest number is Beta(l_j, n_j-l_j+1), so the law of W_(r) is Poisson-binomial.

Assumptions: benign scores are i.i.d. across gateways (those of a gateway before it is corrupted included) and
independent of the test flow; at most f liars; ranks and stated sizes are fixed before any score is seen. A
gateway that states a false size, or whose data follow another law, must be fixed before the scores are seen: its
honest number is then replaced by an imaginary independent one of the same Beta law. Ties only make (i)
conservative. Liars who state false sizes cannot break (i) or (ii), but they change the sizes from which the
floor is computed, and can so lower the floor itself.

The construction extends the quantile-of-quantiles of Humbert et al. (ICML 2023), which has no guarantee
against malicious clients. Proposition G.2 of Dubey et al. (arXiv:2609.33037) gives a rule of the same form that
is valid against liars under any dependence; partial_conjunction_plan implements it.
"""
from functools import lru_cache
from typing import NamedTuple, Optional, Sequence
import numpy as np
from scipy.stats import beta, binom

_U = np.unique(np.concatenate([np.linspace(0, 1, 401), 1 - np.geomspace(1e-7, 1, 2500)]))
_DU = np.diff(_U)


class Plan(NamedTuple):
    use: np.ndarray          # gateways whose numbers are used
    local_rank: np.ndarray   # l_j; l_j > n_j means that the gateway sends 1.0
    server_rank: int         # k, 1-based, among the used gateways
    fpr_bound: float         # largest expected false-block rate under any f liars
    fpr_floor: float         # smallest expected rate that f liars can force


@lru_cache(maxsize=200_000)
def _cdf(rank: int, n: int) -> np.ndarray:
    return beta.cdf(_U, rank, n - rank + 1) if 0 < rank <= n else np.zeros_like(_U)


def _add(P: np.ndarray, f: np.ndarray) -> np.ndarray:
    """P[r] = P(exactly r numbers are <= u); add one gateway with CDF f."""
    Q = np.zeros((len(P) + 1, P.shape[1]))
    Q[:-1] = P * (1 - f); Q[1:] += P * f
    return Q


def _expected_fpr(tail: np.ndarray, upper: bool) -> float:
    """E[1 - T] = integral of P(T <= u), rounded up or down."""
    # the integrand is nondecreasing, so right ends never give too little and left ends never too much
    return float((tail[1:] if upper else tail[:-1]) @ _DU)


def bounds(ranks: Sequence[int], sizes: Sequence[int], k: int, f: int) -> tuple:
    """(largest, smallest) expected false-block rate of 'k-th smallest number' when any f gateways lie."""
    P = np.ones((1, len(_U)))
    for l, n in zip(ranks, sizes):
        P = _add(P, _cdf(int(l), int(n)))
    hi = 1.0 if k - f < 1 else _expected_fpr(P[k - f:].sum(axis=0), True)
    lo = 0.0 if k + f > len(P) - 1 else _expected_fpr(P[k + f:].sum(axis=0), False)
    return hi, lo


def _rank_choices(n: np.ndarray, alpha: float):
    """Candidate local ranks. A gateway's number lies below a common cut u0 with probability just above p:
    l_j is the largest l with P(Binomial(n_j, u0) >= l) > p. Small gateways then still send a usable number."""
    for u0 in 1 - np.geomspace(alpha / 20, 2 * alpha, 16):
        for p in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9):
            yield np.maximum(1, binom.isf(p, n, u0)).astype(int)


def make_plan(sizes: Sequence[int], alpha: float, f: int) -> Optional[Plan]:
    """Ranks from sizes alone. None when no rule has an upper bound <= alpha and a floor > 0; then nothing is blocked."""
    n = np.asarray(sizes, dtype=int)
    order = [j for j in np.argsort(-n, kind="stable") if n[j] > 0]
    best, seen = None, set()
    for l in _rank_choices(n, alpha):
        if l.tobytes() in seen:
            continue
        seen.add(l.tobytes())
        P = np.ones((1, len(_U)))
        for i, j in enumerate(order):
            P = _add(P, _cdf(int(l[j]), int(n[j])))
            m = i + 1
            if m < 2 * f + 1 or (m < len(order) and n[order[m]] == n[j]):
                continue                          # too few gateways, or a tie in size: use all gateways of this size
            tail = np.cumsum(P[::-1], axis=0)[::-1]    # tail[r] = P(at least r numbers are <= u)
            hi = tail[:, 1:] @ _DU
            ok = np.flatnonzero(hi[1:m - 2 * f + 1] <= alpha)
            if len(ok):                           # the smallest admissible k has the largest floor
                k = int(ok[0]) + 1 + f
                lo = _expected_fpr(tail[k + f], False)
                if lo > 0 and (best is None or (lo, hi[k - f]) > (best.fpr_floor, best.fpr_bound)):
                    best = Plan(n >= n[j], l, k, float(hi[k - f]), lo)
    return best


def partial_conjunction_plan(sizes: Sequence[int], alpha: float, f: int) -> Optional[Plan]:
    """Proposition G.2 of Dubey et al. for one common score, written as ranks.

    With honest p-values p_j = (1 + #{scores >= s}) / (n_j + 1), a flow is blocked when the (f+h)-th smallest
    p-value is at most t = alpha h / (K - f), i.e. when s exceeds the (f+h)-th smallest of the local
    ceil((n_j+1)(1-t))-th order statistics. The proposition leaves h open; we take the h with the largest floor.
    """
    n = np.asarray(sizes, dtype=int); use = n > 0; K = int(use.sum()); best = None
    for h in range(1, K - f + 1):
        l = np.ceil((n + 1) * (1 - alpha * h / (K - f)) - 1e-9).astype(int)
        hi, lo = bounds(l[use], n[use], f + h, f)
        if best is None or (lo, hi) > (best.fpr_floor, best.fpr_bound):
            best = Plan(use, l, f + h, hi, lo)
    return best


def local_message(scores: np.ndarray, rank: int) -> float:
    return float(np.sort(scores)[rank - 1]) if 0 < rank <= len(scores) else 1.0


def server_threshold(plan: Optional[Plan], messages: Sequence[float]) -> float:
    """Block a flow when its score is strictly above the returned value."""
    if plan is None:
        return 1.0
    return float(np.sort(np.asarray(messages, dtype=float)[plan.use])[plan.server_rank - 1])
