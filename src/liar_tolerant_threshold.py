"""
One-shot federated threshold with a two-sided finite-sample guarantee against f lying gateways.

Each gateway j sends one number: the l_j-th smallest of its n_j benign calibration scores. The server
takes the k-th smallest of the numbers it receives. The ranks depend on the sizes n_j only and are
chosen so that, for ANY f gateways sending ANY numbers,
  (i)  the expected benign false-block rate is at most alpha, and
  (ii) subject to (i), the rate that is left when the liars push the threshold up is largest.

Why it holds. Let T be the k-th smallest received number. With f arbitrary entries among m,
T is at least the (k-f)-th and at most the k-th smallest of the m-f honest entries. For i.i.d. continuous
scores an honest entry is, on the uniform scale, Beta(l_j, n_j-l_j+1), so the law of an honest order
statistic is Poisson-binomial. Which gateways lie is unknown: P(at least r of a set are <= u) is
increasing in every gateway's CDF, so at each u dropping the f largest (smallest) CDF values bounds it
from below (above) over all choices of liars.

Assumptions: honest benign scores are i.i.d. and independent across gateways and of the test flow;
at most f liars; the sizes are fixed before any score is seen. Ties only make (i) conservative.
The construction extends the quantile-of-quantiles of Humbert et al. (ICML 2023), which has no
guarantee against malicious clients.
"""
from typing import NamedTuple, Optional, Sequence
import numpy as np
from scipy.stats import beta

_U = np.unique(np.concatenate([np.linspace(0, 1, 401), 1 - np.geomspace(1e-7, 1, 2500)]))


class Plan(NamedTuple):
    use: np.ndarray          # gateways whose numbers are used
    local_rank: np.ndarray   # l_j; l_j > n_j means that the gateway sends 1.0
    server_rank: int         # k, 1-based, among the used gateways
    fpr_bound: float         # largest expected false-block rate under any f liars
    fpr_floor: float         # smallest expected rate that f liars can force


def _expected_fpr(F: np.ndarray, r: int, upper: bool) -> float:
    """E[1 - T] for T = r-th smallest of independent variables with CDF rows F, rounded up or down."""
    P = np.zeros((len(F) + 1, F.shape[1])); P[0] = 1.0
    for f in F:
        P[1:] = P[1:] * (1 - f) + P[:-1] * f
        P[0] *= 1 - f
    cdf = P[r:].sum(axis=0)                       # P(T <= u); E[1 - T] is its integral
    # the integrand is nondecreasing, so right ends never give too little and left ends never too much
    return float(((cdf[1:] if upper else cdf[:-1]) * np.diff(_U)).sum())


def _levels(alpha: float) -> np.ndarray:
    return np.unique(np.concatenate([np.linspace(0.5, 1 - 2 * alpha, 17), 1 - np.geomspace(alpha / 100, 2 * alpha, 19)]))


def make_plan(sizes: Sequence[int], alpha: float, f: int) -> Optional[Plan]:
    """Ranks from sizes alone. None when no rule meets alpha, and then nothing may be blocked."""
    n = np.asarray(sizes, dtype=int)
    cuts = np.unique(n[n > 0]); cuts = cuts[:max(1, len(cuts) - 2 * f)]
    best = None
    for lev in _levels(alpha):
        l = np.ceil(lev * (n + 1) - 1e-9).astype(int)
        F = np.array([beta.cdf(_U, a, b - a + 1) if 0 < a <= b else np.zeros_like(_U) for a, b in zip(l, n)])
        for c in cuts:
            use = n >= c
            G = np.sort(F[use], axis=0); m = len(G)
            for k in range(f + 1, m - f + 1):     # both honest order statistics must exist
                hi = _expected_fpr(G[f:], k - f, True)
                if hi <= alpha:
                    lo = _expected_fpr(G[:m - f], k, False)
                    # hi == 0: the rule could never block. Equal floors: prefer the rule that uses more of alpha.
                    if hi > 0 and (best is None or (lo, hi) > (best.fpr_floor, best.fpr_bound)):
                        best = Plan(use, l, k, hi, lo)
                    break
    return best


def local_message(scores: np.ndarray, rank: int) -> float:
    return float(np.sort(scores)[rank - 1]) if 0 < rank <= len(scores) else 1.0


def server_threshold(plan: Optional[Plan], messages: Sequence[float]) -> float:
    """Block a flow when its score is strictly above the returned value."""
    if plan is None:
        return 1.0
    return float(np.sort(np.asarray(messages, dtype=float)[plan.use])[plan.server_rank - 1])
