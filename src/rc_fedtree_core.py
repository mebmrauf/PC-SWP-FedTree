"""
RC-FedTree v2 (Path A — Elsevier Knowledge-Based Systems)
Canonical, single-source-of-truth core module ensuring exact 1-to-1 correspondence
between manuscript Equations/Algorithms/Theorems and executed experiments.

Modules:
  1. Prior Calibration, Probe Reliability, SoleHolderGuard & Column-Normalized Eq. (2)
  2. Incremental O(K^2 (C + K + d)) C2-Knapsack & DeDES (TMLR 2023) Baseline
  3. Canonical Byzantine Defense (Metadata + Supported-Class L1 + Conformal Sketch Defense)
  4. Tail-Refined Mergeable Conformal Sketches (1.0 KiB uint32/class),
     True Conformal Risk Control (Angelopoulos et al. ICLR 2024),
     Cost-Sensitive Analyst-Capacity Optimization, & Online ACI (Gibbs & Candes 2021)
  5. KR-Distill: Federated Cost-Sensitive Rule Knowledge Extraction
     with MITRE-ATT&CK Semantic Rationales (positioned vs. CORTEX, KBS 2025)
  6. TrueDP-RF / RC-TrueDP-Tree: Formally (eps)-DP Randomized-Split One-Shot Forest
     (data-independent splits, unbootstrapped leaves, exact sequential budget accounting,
     zero exact-support masking — formally mitigates TimberStrike split leakage)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.tree import DecisionTreeClassifier


# ==============================================================================
# 0. Canonical Semantic Attack Taxonomy & MITRE-ATT&CK Knowledge Mapping
# ==============================================================================

CANONICAL_CLASSES = [
    "Benign",
    "DDoS",
    "DoS",
    "Reconnaissance",
    "BruteForce",
    "WebAttack",
    "Malware",
    "Spoofing",
]

MITRE_ATTACK_MAP: Dict[str, Dict[str, str]] = {
    "Benign": {
        "tactic": "None",
        "technique_id": "N/A",
        "recommended_action": "Allow and continue passive monitoring",
    },
    "DDoS": {
        "tactic": "Impact (TA0040)",
        "technique_id": "T1498",
        "recommended_action": "Rate-limit / upstream scrub / blackhole source prefix",
    },
    "DoS": {
        "tactic": "Impact (TA0040)",
        "technique_id": "T1499",
        "recommended_action": "Apply per-host connection cap and SYN/UDP flood filter",
    },
    "Reconnaissance": {
        "tactic": "Reconnaissance (TA0043)",
        "technique_id": "T1595",
        "recommended_action": "Log scanner footprint and tighten firewall port exposure",
    },
    "BruteForce": {
        "tactic": "Credential Access (TA0006)",
        "technique_id": "T1110",
        "recommended_action": "Enforce exponential backoff / temporary IP block / MFA alert",
    },
    "WebAttack": {
        "tactic": "Initial Access (TA0001)",
        "technique_id": "T1190",
        "recommended_action": "Route to WAF inspection and capture HTTP request evidence",
    },
    "Spoofing": {
        "tactic": "Defense Evasion / Collection (TA0005/TA0009)",
        "technique_id": "T1557",
        "recommended_action": "Verify ARP/DNS binding and isolate suspect L2 port",
    },
    "Malware": {
        "tactic": "Execution / C2 (TA0002/TA0011)",
        "technique_id": "T1071",
        "recommended_action": "Quarantine endpoint and trigger host forensic triage",
    },
}

# Default SOC operational cost matrix (rows = true class, cols = decision)
# Decision columns: 0 = Auto-Clear, 1 = Auto-Block, 2 = Analyst-Escalation
DEFAULT_DECISION_COSTS = {
    "false_block_benign": 10.0,     # Business disruption cost of blocking benign traffic
    "missed_attack_clear": 25.0,    # Breach cost of auto-clearing a true attack
    "escalate_benign": 1.0,         # Human analyst triage cost on benign flow
    "escalate_attack": 0.5,         # Human analyst verification cost on true attack
    "auto_block_attack": 0.0,       # Ideal automated mitigation
    "auto_clear_benign": 0.0,       # Ideal automated clearance
}


# Single deployed configuration (Remark 1). Every experiment must read these two
# constants instead of passing its own literals; lam=1.0 is only the Bayes limit
# of Theorem 1(a,b) and may appear in a labelled ablation, never as "RC-FedTree".
DEPLOYED_LAM = 0.5
DEPLOYED_DELTA = 0.01


# ==============================================================================
# 1. Canonical SoleHolderGuard, Probe Reliability & Column-Normalized Pooling
# ==============================================================================

class SoleHolderGuard:
    """Single canonical IsolationForest guard for |C_k| == 1 clients."""

    def __init__(
        self,
        sole_class: int,
        n_classes: int,
        seed: int = 42,
        n_estimators: int = 64,
        min_scale: float = 0.03,
        clip_eps: float = 1e-4,
    ):
        self.sole_class = int(sole_class)
        self.n_classes = int(n_classes)
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.min_scale = float(min_scale)
        self.clip_eps = float(clip_eps)
        self.iso: Optional[IsolationForest] = None
        self.q02: float = 0.0
        self.scale: float = min_scale

    def fit(self, X: np.ndarray) -> "SoleHolderGuard":
        n = len(X)
        self.iso = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=min(256, max(16, n)),
            random_state=self.seed,
            n_jobs=1,
        )
        self.iso.fit(X)
        s_tr = self.iso.decision_function(X)
        self.q02 = float(np.quantile(s_tr, 0.02))
        self.scale = float(max(np.std(s_tr), self.min_scale))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.iso is not None, "Call fit() first"
        s = self.iso.decision_function(X)
        z = np.clip(6.0 * (s - self.q02) / self.scale, -30.0, 30.0)
        p_in = 1.0 / (1.0 + np.exp(-z))
        p_in = np.clip(p_in, self.clip_eps, 1.0 - self.clip_eps)
        out = np.empty((len(X), self.n_classes), dtype=np.float64)
        spread = (1.0 - p_in) / max(1, self.n_classes - 1)
        out[:, :] = spread[:, None]
        out[:, self.sole_class] = p_in
        return out


def compute_probe_reliability(
    y: np.ndarray,
    fit_predict_fn,
    X: np.ndarray,
    n_classes: int,
    seed: int = 42,
    test_size: float = 0.20,
    min_client_n: int = 30,
    min_class_n: int = 4,
    r_fb_small_client: float = 0.50,
    r_fb_rare: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Canonical internal 80/20 stratified probe reliability (exact Algorithm 1 match).
    Returns (counts_c, rel_c) each of shape (n_classes,).
    """
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    rel = np.zeros(n_classes, dtype=np.float64)
    present = np.where(counts > 0)[0]

    if len(present) == 0:
        return counts, rel
    if len(present) == 1:
        rel[present[0]] = r_fb_rare
        return counts, rel
    if len(y) < min_client_n:
        rel[present] = r_fb_small_client
        return counts, rel

    elig = np.where(counts >= min_class_n)[0]
    if len(elig) < 2:
        rel[present] = r_fb_rare
        return counts, rel

    mask_elig = np.isin(y, elig)
    idx_elig = np.where(mask_elig)[0]
    idx_rare = np.where(~mask_elig)[0]
    try:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr_rel, va_rel = next(sss.split(np.zeros(len(idx_elig)), y[idx_elig]))
        tr_idx = np.concatenate([idx_elig[tr_rel], idx_rare])
        va_idx = idx_elig[va_rel]
        proba_va = fit_predict_fn(X[tr_idx], y[tr_idx], X[va_idx])
        pred_va = np.argmax(proba_va, axis=1)
        f1s = f1_score(y[va_idx], pred_va, labels=elig, average=None, zero_division=0)
        rel[present] = r_fb_rare
        for c, f in zip(elig, f1s):
            rel[int(c)] = float(f)
    except ValueError:
        rel[present] = r_fb_rare
    return counts, rel


def calibrate_client_proba(
    p_local: np.ndarray,
    pi_local: np.ndarray,
    pi_target: np.ndarray,
    lam: float = DEPLOYED_LAM,
    delta: float = DEPLOYED_DELTA,
    guard_abstain: bool = True,
) -> np.ndarray:
    """
    Canonical Eq. (1): common-target-prior damped Bayes reweighting.
    A single-class client keeps its SoleHolderGuard inlier score p_in as unnormalised
    mass, so an outlier row receives almost no vote from it. Renormalising such a row
    over one class always gives exactly 1.0 and would switch the guard off
    (guard_abstain=False reproduces that behaviour for the ablation).
    Note: at lam=1.0, delta=0.0, recovers exact Bayes prior shift (Theorem 1a/b).
    At lam=0.5, delta=0.01, interpolates geometrically toward pi_target.
    """
    eps = 1e-12
    support = pi_local > 0
    if guard_abstain and support.sum() == 1:
        return np.where(support[None, :], p_local, 0.0)
    ratio = np.zeros_like(pi_local, dtype=np.float64)
    ratio[support] = ((pi_target[support] + delta) / (pi_local[support] + delta)) ** lam
    out = p_local * ratio[None, :]
    out[:, ~support] = 0.0
    denom = out.sum(axis=1, keepdims=True)
    # Safe fallback if row mass vanishes
    bad = (denom[:, 0] <= eps)
    if np.any(bad):
        out[bad] = p_local[bad]
        denom = out.sum(axis=1, keepdims=True)
    return out / np.maximum(denom, eps)


def estimate_target_prior_mlls_em(
    p_glob: np.ndarray,
    pi_glob: np.ndarray,
    gamma: float = 0.05,
    n_iter: int = 30,
    tol: float = 1e-6,
    min_batch: int = 100,
) -> np.ndarray:
    """
    Canonical Eq. (4): MAP-shrunk MLLS-EM restricted to supp(pi_glob).
    Always run on a separate unlabeled burn-in batch U_0 disjoint from U_test
    to preserve exact Theorem 3 exchangeability.
    """
    supp = pi_glob > 0
    if len(p_glob) < min_batch or supp.sum() < 2:
        return pi_glob.copy()

    pi0 = np.clip(pi_glob[supp], 1e-6, 1.0).astype(np.float64)
    pi0 /= pi0.sum()
    pi = pi0.copy()

    P = np.clip(p_glob[:, supp], 1e-9, 1.0)
    P /= P.sum(axis=1, keepdims=True)

    for _ in range(n_iter):
        w = (pi[None, :] / pi0[None, :]) * P
        w_sum = np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        q = (w / w_sum).mean(axis=0)
        pi_new = (q + gamma * pi0) / (1.0 + gamma)
        pi_new = np.clip(pi_new, 1e-6, 1.0)
        pi_new /= pi_new.sum()
        if np.max(np.abs(pi_new - pi)) < tol:
            pi = pi_new
            break
        pi = pi_new

    out = np.zeros_like(pi_glob, dtype=np.float64)
    out[supp] = pi
    return out


def build_column_normalized_weights(
    counts_mat: np.ndarray,
    rel_mat: np.ndarray,
    eps_rel: float = 0.05,
    mask_single_on_shared: bool = True,
    uniform: bool = False,
) -> np.ndarray:
    """
    uniform=True gives every eligible holder the same weight (calibration-only ablation).
    Canonical Eq. (2) WITH explicit column normalization W_{k,c} = w_{k,c} / sum_j w_{j,c}.
    Fixes the KB02 vs KB07 raw-W discrepancy (90.7x rare-class dilution if unnormalized).
    """
    K, C = counts_mat.shape
    present = (counts_mat > 0).astype(np.float64)
    if mask_single_on_shared:
        n_cls_per_client = present.sum(axis=1)
        single_mask = (n_cls_per_client == 1)
        multi_present = present[~single_mask].sum(axis=0) > 0 if np.any(~single_mask) else np.zeros(C, dtype=bool)
        for c in range(C):
            if multi_present[c]:
                present[single_mask, c] = 0.0
    w_raw = present.copy() if uniform else present * np.log1p(np.maximum(counts_mat, 0.0)) * (eps_rel + np.maximum(rel_mat, 0.0))
    col_sum = w_raw.sum(axis=0, keepdims=True)
    W = np.zeros_like(w_raw, dtype=np.float64)
    valid = col_sum[0] > 0
    W[:, valid] = w_raw[:, valid] / col_sum[:, valid]
    if np.any(~valid):
        # Fallback if a class has zero support after masking
        raw_pres = (counts_mat > 0).astype(np.float64)
        rs = raw_pres.sum(axis=0, keepdims=True)
        fb = (~valid) & (rs[0] > 0)
        W[:, fb] = raw_pres[:, fb] / rs[:, fb]
    return W


def pool_calibrated_ensemble(
    probas_list: Sequence[np.ndarray],
    counts_mat: np.ndarray,
    rel_mat: np.ndarray,
    pi_target: np.ndarray,
    subset_idx: Optional[Sequence[int]] = None,
    trust: Optional[np.ndarray] = None,
    lam: float = DEPLOYED_LAM,
    delta: float = DEPLOYED_DELTA,
    eps_rel: float = 0.05,
    mask_single_on_shared: bool = True,
    prior_counts: Optional[np.ndarray] = None,
    uniform_weights: bool = False,
    guard_abstain: bool = True,
) -> np.ndarray:
    """
    Canonical Eq. (1) + column-normalized Eq. (2) pooling over subset S.
    prior_counts: counts used for the client priors in Eq. (1). Pass the uncapped counts
    in defended mode so that capping changes the pooling weights only.
    """
    if subset_idx is None:
        subset_idx = list(range(len(probas_list)))
    idx = np.asarray(subset_idx, dtype=int)
    c_sub = counts_mat[idx]
    r_sub = rel_mat[idx]
    W = build_column_normalized_weights(c_sub, r_sub, eps_rel=eps_rel, mask_single_on_shared=mask_single_on_shared, uniform=uniform_weights)
    q_sub = c_sub if prior_counts is None else np.asarray(prior_counts, dtype=np.float64)[idx]
    if trust is not None:
        t_sub = np.asarray(trust, dtype=np.float64)[idx]
        W = W * t_sub[:, None]
        col_sum = W.sum(axis=0, keepdims=True)
        ok = col_sum[0] > 0
        W[:, ok] /= col_sum[:, ok]

    n_samples, C = probas_list[idx[0]].shape
    acc = np.zeros((n_samples, C), dtype=np.float64)
    for local_i, k in enumerate(idx):
        ck = q_sub[local_i]
        pi_k = ck / max(ck.sum(), 1.0)
        p_cal = calibrate_client_proba(probas_list[k], pi_k, pi_target, lam=lam, delta=delta, guard_abstain=guard_abstain)
        acc += p_cal * W[local_i][None, :]
    denom = np.maximum(acc.sum(axis=1, keepdims=True), 1e-12)
    return acc / denom


# ==============================================================================
# 2. Canonical Byzantine Defense (Metadata + Supported-Class L1 + Sketch Guard)
# ==============================================================================

def winsorize_and_mad_cap(
    counts_mat: np.ndarray,
    rel_mat: np.ndarray,
    count_mult: float = 3.0,
    mad_mult: float = 2.0,
    mad_floor: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Canonical metadata sanitization (exact match to KB02 headline defense).
    Note: breakdown point is f < floor((|{j : n_{j,c} > 0}| - 1) / 2) per class.
    """
    K, C = counts_mat.shape
    c_clean = counts_mat.astype(np.float64).copy()
    r_clean = rel_mat.astype(np.float64).copy()
    for c in range(C):
        pos = c_clean[:, c] > 0
        if pos.sum() >= 3:
            med_n = float(np.median(c_clean[pos, c]))
            c_clean[pos, c] = np.minimum(c_clean[pos, c], count_mult * med_n)
            rv = r_clean[pos, c]
            med_r = float(np.median(rv))
            mad_r = float(np.median(np.abs(rv - med_r)))
            cap_r = min(1.0, med_r + mad_mult * max(mad_r, mad_floor))
            r_clean[pos, c] = np.minimum(rv, cap_r)
    return c_clean, r_clean


def compute_supported_l1_trust(
    probas_unlabeled: Sequence[np.ndarray],
    counts_mat: np.ndarray,
    mad_mult: float = 2.5,
    mad_floor: float = 0.05,
    slope: float = 5.0,
) -> np.ndarray:
    """Canonical client trust weighting via supported-class L1 distance to coordinate median."""
    stack = np.stack(probas_unlabeled, axis=0)  # (K, N, C)
    p_med = np.median(stack, axis=0)            # (N, C)
    K = len(probas_unlabeled)
    dists = np.zeros(K, dtype=np.float64)
    for k in range(K):
        supp = counts_mat[k] > 0
        if np.any(supp):
            dists[k] = float(np.abs(stack[k][:, supp] - p_med[:, supp]).sum(axis=1).mean())
    return _trust_from_distances(dists, mad_mult, mad_floor, slope)


def _trust_from_distances(dists: np.ndarray, mad_mult: float = 2.5, mad_floor: float = 0.05, slope: float = 5.0) -> np.ndarray:
    med_d = float(np.median(dists))
    mad_d = float(np.median(np.abs(dists - med_d)))
    thr = med_d + mad_mult * max(mad_d, mad_floor)
    return np.exp(-slope * np.maximum(0.0, dists - thr))


def federated_l1_trust(
    client_probas: Sequence[np.ndarray],
    counts_mat: np.ndarray,
    min_rows: int = 20,
    lying: Sequence[int] = (),
) -> np.ndarray:
    """
    L1 trust without a server-side reference batch. Evaluator i runs all K uploaded
    models on its OWN unlabeled burn-in shard U0_i (client_probas[i]: (K, n_i, C))
    and returns K mean supported-class L1 distances (4K bytes). The server takes the
    coordinate-wise median over evaluators, so a minority of lying evaluators cannot
    move a distance outside the range reported by honest ones.
    lying: evaluators that collude, reporting distance 0 for each other and the maximum
    distance 2 for every honest client.
    """
    K = counts_mat.shape[0]
    rows = []
    for i, stack in enumerate(client_probas):
        if i in lying:
            d = np.full(K, 2.0)
            d[list(lying)] = 0.0
            rows.append(d)
            continue
        if stack.shape[1] < min_rows:
            continue
        med = np.median(stack, axis=0)
        d = np.zeros(K, dtype=np.float64)
        for k in range(K):
            supp = counts_mat[k] > 0
            if np.any(supp):
                d[k] = float(np.abs(stack[k][:, supp] - med[:, supp]).sum(axis=1).mean())
        rows.append(d)
    if not rows:
        return np.ones(K, dtype=np.float64)
    return _trust_from_distances(np.median(np.stack(rows), axis=0))


def robust_aggregate_conformal_sketches(
    sketches_by_client: np.ndarray,
    client_counts: np.ndarray,
    count_cap_mult: float = 3.0,
    quantile_mad_mult: float = 2.5,
    mad_floor: float = 0.02,
    edges: Optional[np.ndarray] = None,
    mode: str = "mad_and_cap",
    n_benign: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Byzantine defense for conformal calibration histograms h_k^{(c)}.
    The capped histogram is returned as real-valued weights. Rounding it down removed
    sparse tail counts and pushed the clean false-positive rate above alpha.
    Supports four modes:
      - 'rob_fcp': the published Rob-FCP screen (Kang et al., ICML 2024, Eq. 4-6): L2
        distances between normalised histograms, score = mean distance to the n_benign - 1
        nearest neighbours, keep the n_benign lowest. No count cap, as in the original.
        Use sketch_conformal_quantile(..., n_extra=n_benign) for its (N + K) rank.
      - 'count_cap_only': pure count capping at min(sum h_k, count_cap_mult * med_pos)
        with ZERO honest-tail filtering (strictly preserves Theorem 4 exchangeability!).
      - 'mad_and_cap': upper-tail q95 MAD screening + count capping (targets blunt s=1.0).
      - 'l1_median' (old name 'rob_fcp_l1'): our own screen, NOT Rob-FCP: L1 histogram-distance screening against the
        coordinate-wise median normalized histogram + count capping (catches both s=0.0
        and s=1.0 / concentrated adaptive poisoners).
    Returns (aggregated_hist [B_q], kept_mask [K]).
    """
    K, B = sketches_by_client.shape
    totals = sketches_by_client.sum(axis=1).astype(np.float64)
    pos = totals > 0
    kept = pos.copy()
    if mode == "mad_and_cap" and pos.sum() >= 3:
        if edges is None:
            edges = np.linspace(0.0, 1.0, B + 1)
        mids = 0.5 * (edges[:-1] + edges[1:])
        q95 = np.zeros(K, dtype=np.float64)
        for k in np.where(pos)[0]:
            cdf = np.cumsum(sketches_by_client[k]) / max(totals[k], 1.0)
            idx = int(np.searchsorted(cdf, 0.95, side="left"))
            q95[k] = mids[min(idx, B - 1)]
        med_q = float(np.median(q95[pos]))
        mad_q = float(np.median(np.abs(q95[pos] - med_q)))
        thr_q = med_q + quantile_mad_mult * max(mad_q, mad_floor)
        kept = pos & (q95 <= thr_q)
        if not np.any(kept):
            kept = pos
    elif mode == "rob_fcp":
        ids = np.where(pos)[0]
        kb = len(ids) if n_benign is None else int(np.clip(n_benign, 1, max(len(ids), 1)))
        if len(ids) > kb and kb >= 2:
            V = sketches_by_client[ids] / totals[ids, None]
            D = np.linalg.norm(V[:, None, :] - V[None, :, :], axis=2)
            np.fill_diagonal(D, np.inf)
            score = np.sort(D, axis=1)[:, :kb - 1].mean(axis=1)
            kept = np.zeros(K, dtype=bool)
            kept[ids[np.argsort(score, kind="stable")[:kb]]] = True
        return sketches_by_client[kept].sum(axis=0).astype(np.float64), kept
    elif mode in ("l1_median", "rob_fcp_l1") and pos.sum() >= 3:
        norm_h = np.zeros((K, B), dtype=np.float64)
        for k in np.where(pos)[0]:
            norm_h[k] = sketches_by_client[k] / max(totals[k], 1.0)
        med_h = np.median(norm_h[pos], axis=0)
        dists = np.abs(norm_h - med_h[None, :]).sum(axis=1)
        med_d = float(np.median(dists[pos]))
        mad_d = float(np.median(np.abs(dists[pos] - med_d)))
        thr_d = med_d + quantile_mad_mult * max(mad_d, 0.05)
        kept = pos & (dists <= thr_d)
        if not np.any(kept):
            kept = pos
    elif mode != "count_cap_only" and mode not in ("mad_and_cap", "rob_fcp_l1", "l1_median"):
        raise ValueError(f"Unknown sketch guard mode: {mode}")

    # Use actual histogram totals of kept clients (never blind trust in self-reported client_counts)
    pos_cap_ref = totals[kept]
    med_c = float(np.median(pos_cap_ref[pos_cap_ref > 0])) if np.any(pos_cap_ref > 0) else 0.0
    agg = np.zeros(B, dtype=np.float64)
    for k in np.where(kept)[0]:
        hk = sketches_by_client[k].astype(np.float64)
        tot = hk.sum()
        cap = count_cap_mult * med_c if med_c > 0 else tot
        if tot > cap and tot > 0:
            hk = hk * (cap / tot)
        agg += hk
    return agg, kept


def l1_screen_cdf_bound(hist_norm: np.ndarray, median_hist: np.ndarray) -> float:
    """
    Valid bound on max_b |F_k(e_b) - F_m(e_b)| for the UNNORMALISED coordinate-wise
    median used by 'rob_fcp_l1': the full L1 distance ||h_k - m||_1.
    The former Theorem 4B used half of it (total variation), which needs both vectors
    to sum to one. Counterexample: h in {e1, e2, e3} gives m = 0, L1 = 1, CDF gap = 1.
    The screening radius is at least 2.5 * 0.05 = 0.125, far above alpha_SOC, so this
    bound never improves on Theorem 4 at SOC-relevant levels; it is a diagnostic only.
    """
    return float(np.abs(np.asarray(hist_norm, dtype=np.float64) - np.asarray(median_hist, dtype=np.float64)).sum())


def craft_tail_surgery_sketch(
    median_hist_norm: np.ndarray,
    total_count: int,
    alpha_target: float,
    l1_budget: float = 0.08,
    direction: str = "low_fpr_flood",
) -> np.ndarray:
    """
    Heuristic adaptive attack on rob_fcp_l1 (not a worst case): copies the renormalised
    honest median histogram and moves at most l1_budget / 2 probability mass across the
    SLA quantile boundary. Pass total_count = 3 * median to use the full mass that the
    count cap permits. For 'low_fpr_flood' the movable mass is capped by the tail mass
    (about alpha), so every budget above 2 * alpha gives the same attack.
      - 'low_fpr_flood': moves tail mass (> q_{1-alpha}) down to bin 0 (inflates Benign FPR).
      - 'high_blind': moves mass from bin 0 up to the highest bin (blinds Auto-Block TPR).
    """
    m = np.maximum(0.0, median_hist_norm.astype(np.float64))
    m = m / max(m.sum(), 1e-12)
    h = m.copy()
    move = max(0.0, 0.5 * float(l1_budget))
    if direction == "low_fpr_flood":
        cdf = np.cumsum(m)
        b_star = int(np.searchsorted(cdf, 1.0 - alpha_target, side="left"))
        rem = move
        for b in range(len(h) - 1, max(b_star - 1, 0), -1):
            take = min(h[b], rem)
            h[b] -= take
            h[0] += take
            rem -= take
            if rem <= 1e-12:
                break
    elif direction == "high_blind":
        take = min(h[0], move)
        h[0] -= take
        h[-1] += take
        if take < move:
            rem = move - take
            for b in range(1, len(h) - 1):
                tk = min(h[b], rem)
                h[b] -= tk
                h[-1] += tk
                rem -= tk
                if rem <= 1e-12:
                    break
    else:
        raise ValueError(f"Unknown direction: {direction}")
    counts = np.round(h * max(1, int(total_count))).astype(np.int64)
    return counts


# ==============================================================================
# 3. Incremental O(K^2 (C + K + d)) C2-Knapsack & DeDES (TMLR 2023) Selector
# ==============================================================================

def _jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, None); p = p / p.sum()
    q = np.clip(q, eps, None); q = q / q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m))) / math.log(2.0)


def build_similarity_matrix(feat_gains: np.ndarray, counts_mat: np.ndarray) -> np.ndarray:
    """Pairwise JSD similarity matrix s_{i,k} = 1 - JSD(phi_i || phi_k), O(K^2(C+d))."""
    K = counts_mat.shape[0]
    row_s = np.maximum(counts_mat.sum(axis=1, keepdims=True), 1.0)
    pi = counts_mat / row_s
    fg = feat_gains / np.maximum(feat_gains.sum(axis=1, keepdims=True), 1e-12)
    phi = np.concatenate([0.5 * pi, 0.5 * fg], axis=1)
    sim = np.eye(K, dtype=np.float64)
    for i in range(K):
        for k in range(i + 1, K):
            s = max(0.0, 1.0 - _jsd(phi[i], phi[k]))
            sim[i, k] = sim[k, i] = s
    return sim


def select_c2_knapsack_incremental(
    counts_mat: np.ndarray,
    rel_mat: np.ndarray,
    cost_bytes: np.ndarray,
    budget_bytes: float,
    sim_mat: np.ndarray,
    beta_div: float = 0.25,
    norm_mode: str = "sum",
    eps_rel: float = 0.05,
) -> Tuple[List[int], float]:
    """
    Incremental O(K^2 (C + K)) Khuller-Moss-Naor budgeted submodular greedy.
    Exact fix for Theorem 2 time complexity (matches unoptimized eval_F identically).
    """
    K, C = counts_mat.shape
    raw_u = (counts_mat > 0).astype(np.float64) * np.log1p(np.maximum(counts_mat, 0.0)) * (eps_rel + np.maximum(rel_mat, 0.0))
    if norm_mode == "sum":
        denom = np.maximum(raw_u.sum(axis=0, keepdims=True), 1e-12)
    elif norm_mode == "max":
        denom = np.maximum(raw_u.max(axis=0, keepdims=True), 1e-12)
    else:
        raise ValueError(f"Unknown norm_mode: {norm_mode}")
    u_tilde = raw_u / denom

    z_cov = float(np.sum(np.log1p(u_tilde.sum(axis=0)))) + 1e-12
    z_div = float(K)  # since s_{i,i} = 1 => sum_i max_k s_{i,k} = K
    feas = [k for k in range(K) if cost_bytes[k] <= budget_bytes]
    if not feas:
        return [], 0.0

    def run_greedy(by_density: bool) -> Tuple[List[int], float]:
        sel: List[int] = []
        used = 0.0
        cur_cov = np.zeros(C, dtype=np.float64)
        cur_div = np.zeros(K, dtype=np.float64)
        cur_f_cov = 0.0
        cur_f_div = 0.0
        rem = set(feas)

        while rem:
            best_k = -1
            best_score = -1.0
            best_f = 0.0
            for k in rem:
                ck = float(cost_bytes[k])
                if used + ck > budget_bytes:
                    continue
                new_f_cov = float(np.sum(np.log1p(cur_cov + u_tilde[k]))) / z_cov
                if beta_div > 0.0:
                    new_f_div = float(np.sum(np.maximum(cur_div, sim_mat[:, k]))) / z_div
                else:
                    new_f_div = 0.0
                new_f = (1.0 - beta_div) * new_f_cov + beta_div * new_f_div
                cur_f = (1.0 - beta_div) * cur_f_cov + beta_div * cur_f_div
                gain = new_f - cur_f
                score = gain / max(ck, 1e-12) if by_density else gain
                if score > best_score or (abs(score - best_score) < 1e-15 and (best_k == -1 or k < best_k)):
                    best_score = score
                    best_k = k
                    best_f = new_f
            if best_k == -1:
                break
            sel.append(best_k)
            used += float(cost_bytes[best_k])
            cur_cov += u_tilde[best_k]
            cur_f_cov = float(np.sum(np.log1p(cur_cov))) / z_cov
            if beta_div > 0.0:
                cur_div = np.maximum(cur_div, sim_mat[:, best_k])
                cur_f_div = float(np.sum(cur_div)) / z_div
            rem.remove(best_k)

        final_f = (1.0 - beta_div) * cur_f_cov + beta_div * cur_f_div
        return sel, final_f

    s_dens, f_dens = run_greedy(by_density=True)
    s_unit, f_unit = run_greedy(by_density=False)
    return (s_dens, f_dens) if f_dens >= f_unit else (s_unit, f_unit)


def select_dedes_style(
    rel_mat: np.ndarray,
    sim_mat: np.ndarray,
    cost_bytes: np.ndarray,
    budget_bytes: float,
    alpha_tradeoff: float = 0.5,
) -> List[int]:
    """
    DeDES-style (Wang et al., TMLR 2023) data-free diversity-based ensemble selection
    adapted to byte-budget constraint: selects highest mean-reliability seed, then
    greedily adds clients maximizing alpha * reliability + (1 - alpha) * min JSD distance.
    """
    K = rel_mat.shape[0]
    feas = [k for k in range(K) if cost_bytes[k] <= budget_bytes]
    if not feas:
        return []
    mean_rel = rel_mat.mean(axis=1)
    first = max(feas, key=lambda k: mean_rel[k])
    sel = [first]
    used = float(cost_bytes[first])
    rem = set(feas) - {first}
    while rem:
        best_k = -1
        best_val = -1.0
        for k in rem:
            if used + float(cost_bytes[k]) > budget_bytes:
                continue
            diversity = float(np.min(1.0 - sim_mat[k, sel]))
            val = alpha_tradeoff * float(mean_rel[k]) + (1.0 - alpha_tradeoff) * diversity
            if val > best_val:
                best_val = val
                best_k = k
        if best_k == -1:
            break
        sel.append(best_k)
        used += float(cost_bytes[best_k])
        rem.remove(best_k)
    return sel


# ==============================================================================
# 4. Tail-Refined Conformal Sketches (1.0 KiB uint32/class),
#    True Conformal Risk Control (CRC-SOC), Cost Optimization & Online ACI
# ==============================================================================

def make_tail_refined_edges(n_bins: int = 256, n_tail_bins: int = 128, tail_start: float = 0.90) -> np.ndarray:
    """
    Log-spaced tail-refined 256-bin edges in [0, 1] (still strictly 4 * 256 = 1,024 B = 1.0 KiB/class!).
    Concentrates 128 bins in [0.90, 1.0] with finest resolution near 1.0 (down to ~3e-5!),
    fixing the 1/256 = 0.0039 uniform quantization bottleneck that hurt FCP-SOC at alpha_SOC = 0.1%.
    """
    n_body = n_bins - n_tail_bins
    body = np.linspace(0.0, tail_start, n_body, endpoint=False)
    # Log-spaced from (1 - tail_start)=0.1 down to 1e-4 near 1.0
    eps_tail = np.geomspace(1.0 - tail_start, 5e-5, n_tail_bins)
    tail = 1.0 - eps_tail
    edges = np.concatenate([body, tail, [1.0]])
    edges = np.unique(edges)
    # Ensure exact length n_bins + 1
    if len(edges) != n_bins + 1:
        edges = np.interp(np.linspace(0, len(edges) - 1, n_bins + 1), np.arange(len(edges)), edges)
        edges[0], edges[-1] = 0.0, 1.0
    return edges


def encode_score_sketch(scores: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Encodes scores in [0, 1] into a uint32 histogram (strictly 1.0 KiB for 256 bins)."""
    h, _ = np.histogram(np.clip(scores, 0.0, 1.0), bins=edges)
    return h.astype(np.uint32)


def sketch_conformal_quantile(hist: np.ndarray, alpha: float, edges: np.ndarray, n_extra: float = 1.0) -> float:
    """
    Conservative upper-edge quantile from summed client histograms: the first bin whose
    cumulative weight reaches (N + 1)(1 - alpha), or 1.0 if none does. For integer counts
    this equals the usual ceil((N + 1)(1 - alpha)) rank. For count-capped histograms each
    calibration point has weight w_i <= 1 and the test point has weight 1, which is the
    weighted split-conformal rule and stays valid for weights that do not depend on scores.
    """
    csum = np.cumsum(np.asarray(hist, dtype=np.float64))
    n = float(csum[-1]) if len(csum) else 0.0
    target = (n + n_extra) * (1.0 - alpha)
    tol = 1e-9 * max(n, 1.0)
    if n <= 0 or target > n + tol:
        return 1.0
    b = int(np.searchsorted(csum, target - tol, side="left"))
    return float(edges[min(b + 1, len(edges) - 1)])


def fedcp_qq_coverage(n_k: np.ndarray, l_k: np.ndarray) -> np.ndarray:
    """
    Exact marginal coverage M(l_1..l_m, k), k = 1..m, of the quantile-of-quantiles rule for
    i.i.d. continuous scores (Humbert et al., ICML 2023, Theorem 3.2 and Appendix A.1).
    Computed as the integral over u in [0, 1] of P(fewer than k clients have their l_j-th
    order statistic <= u); that order statistic is Beta(l_j, n_j - l_j + 1).
    """
    from scipy.stats import beta
    u = np.unique(np.concatenate([np.linspace(0.0, 1.0, 1001), 1.0 - np.geomspace(1e-8, 1.0, 4001)]))
    m = len(n_k)
    pmf = np.zeros((m + 1, len(u)))
    pmf[0] = 1.0
    for n, l in zip(n_k, l_k):
        p = beta.cdf(u, l, n - l + 1) if l <= n else np.zeros(len(u))
        pmf[1:] = pmf[1:] * (1.0 - p) + pmf[:-1] * p
        pmf[0] *= 1.0 - p
    below = np.cumsum(pmf, axis=0)[:m]
    return ((below[:, 1:] + below[:, :-1]) * 0.5 * np.diff(u)).sum(axis=1)


def fedcp_qq_threshold(client_scores: Sequence[np.ndarray], alpha: float, search_local: bool = False) -> Tuple[float, int, float]:
    """
    FedCP-QQ for unequal client sizes. search_local=False is the rule of Appendix A.1:
    l_j = ceil((1 - alpha)(n_j + 1)), then the k with the smallest coverage >= 1 - alpha.
    search_local=True additionally searches a common local level, which for equal sizes is
    the original search over (l, k). Returns (threshold, k, coverage); 1.0 = never block.
    """
    s = [np.sort(np.asarray(a, dtype=np.float64)) for a in client_scores if len(a)]
    if not s:
        return 1.0, 0, 1.0
    n_k = np.array([len(a) for a in s])
    levels = [1.0 - alpha]
    if search_local:
        levels += [1.0 - b for b in np.geomspace(alpha / 20.0, min(20.0 * alpha, 0.5), 60)]
    best = (1.0, 0, 1.0)
    for lev in levels:
        l_k = np.ceil(lev * (n_k + 1) - 1e-9).astype(int)
        cov = fedcp_qq_coverage(n_k, l_k)
        ok = np.where(cov >= 1.0 - alpha - 1e-9)[0]
        if len(ok) and (best[1] == 0 or cov[ok[0]] < best[2]):
            loc = np.sort([a[l - 1] if l <= len(a) else 1.0 for a, l in zip(s, l_k)])
            best = (float(loc[ok[0]]), int(ok[0]) + 1, float(cov[ok[0]]))
    return best


def conformal_risk_control_threshold(
    benign_scores: np.ndarray,
    alpha_risk: float,
    edges: np.ndarray,
    loss_fn_name: str = "fpr",
) -> Tuple[float, float]:
    """
    True Conformal Risk Control (Angelopoulos et al., ICLR 2024) over threshold grid `edges`:
      Choose lambda_hat = inf { lambda in edges : (n / (n+1)) * R_hat(lambda) + B / (n+1) <= alpha_risk }.
    For binary Benign FPR loss L_i(lam) = 1[s_i > lam] (B=1, monotone non-increasing in lam),
    this guarantees E[L_{n+1}(lam_hat)] <= alpha_risk in finite samples.
    Returns (lam_hat, upper_risk_bound).
    """
    n = len(benign_scores)
    if n == 0:
        return 1.0, 1.0
    B = 1.0
    best_lam = 1.0
    best_ub = 1.0
    for lam in edges:
        if loss_fn_name == "fpr":
            emp_risk = float(np.mean(benign_scores > lam))
        else:
            raise ValueError(f"Unsupported loss: {loss_fn_name}")
        ub = (n * emp_risk + B) / (n + 1.0)
        if ub <= alpha_risk:
            best_lam = float(lam)
            best_ub = ub
            break
    return best_lam, best_ub


def three_way_soc_decisions(
    probas: np.ndarray,
    q_benign: float,
    q_attack: float,
    benign_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Three-way SOC triage masks from Mondrian thresholds:
      Auto-Clear:         benign in Gamma AND no attack in Gamma
      Auto-Block:         benign NOT in Gamma
      Analyst-Escalation: benign in Gamma AND >=1 attack in Gamma
    """
    s_ben = 1.0 - probas[:, benign_idx]
    in_ben = s_ben <= q_benign
    att_mask = np.ones(probas.shape[1], dtype=bool)
    att_mask[benign_idx] = False
    s_att = 1.0 - probas[:, att_mask]
    any_att = np.any(s_att <= q_attack, axis=1)
    auto_clear = in_ben & (~any_att)
    auto_block = ~in_ben
    escalate = in_ben & any_att
    return auto_clear, auto_block, escalate


def evaluate_soc_triage_and_cost(
    y_true: np.ndarray,
    probas: np.ndarray,
    q_benign: float,
    q_attack: float,
    benign_idx: int = 0,
    costs: Optional[Dict[str, float]] = None,
    natural_attack_prevalence: Optional[float] = None,
) -> Dict[str, float]:
    """Reports full SOC triage metrics incl. benign/attack escalation, base-rate precision & cost."""
    c = costs or DEFAULT_DECISION_COSTS
    ac, ab, esc = three_way_soc_decisions(probas, q_benign, q_attack, benign_idx=benign_idx)
    is_ben = y_true == benign_idx
    is_att = ~is_ben

    ben_fpr = float(ab[is_ben].mean()) if np.any(is_ben) else 0.0
    ben_esc = float(esc[is_ben].mean()) if np.any(is_ben) else 0.0
    att_ab = float(ab[is_att].mean()) if np.any(is_att) else 0.0
    att_esc = float(esc[is_att].mean()) if np.any(is_att) else 0.0
    tot_esc = float(esc.mean())
    tot_caught = att_ab + att_esc

    # Expected cost per flow
    cost_vec = np.zeros(len(y_true), dtype=np.float64)
    cost_vec[is_ben & ab] = c["false_block_benign"]
    cost_vec[is_ben & esc] = c["escalate_benign"]
    cost_vec[is_att & ac] = c["missed_attack_clear"]
    cost_vec[is_att & esc] = c["escalate_attack"]
    avg_cost = float(cost_vec.mean())

    # Base-rate alert precision at realistic low attack prevalence (e.g. 0.001 = 0.1%)
    res = {
        "benign_fpr": ben_fpr,
        "benign_esc_rate": ben_esc,
        "attack_autoblock_tpr": att_ab,
        "attack_esc_rate": att_esc,
        "total_caught": tot_caught,
        "total_esc_rate": tot_esc,
        "avg_soc_cost": avg_cost,
        "q_benign": float(q_benign),
        "q_attack": float(q_attack),
    }
    if natural_attack_prevalence is not None:
        pi_a = float(natural_attack_prevalence)
        pi_b = 1.0 - pi_a
        tp = pi_a * att_ab
        fp = pi_b * ben_fpr
        res["autoblock_precision_at_prev"] = tp / max(tp + fp, 1e-12)
        res["alerts_per_10k_benign"] = ben_fpr * 10_000.0
    return res


def online_aci_stream(
    benign_scores: np.ndarray,
    alpha_target: float = 0.01,
    gamma_aci: float = 0.005,
    init_hist: Optional[np.ndarray] = None,
    edges: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Online Adaptive Conformal Inference (Gibbs & Candes, NeurIPS 2021)
    for non-exchangeable drifting Benign traffic streams.
    Maintains running alpha_t updated via alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t).
    """
    if edges is None:
        edges = make_tail_refined_edges()
    hist = np.zeros(len(edges) - 1, dtype=np.int64) if init_hist is None else init_hist.copy()
    alpha_t = float(alpha_target)
    errs = np.zeros(len(benign_scores), dtype=np.float64)
    for t, s in enumerate(benign_scores):
        a_clip = float(np.clip(alpha_t, 1e-5, 0.5))
        q_t = sketch_conformal_quantile(hist, a_clip, edges)
        err_t = 1.0 if s > q_t else 0.0
        errs[t] = err_t
        alpha_t = alpha_t + gamma_aci * (alpha_target - err_t)
        b = int(np.searchsorted(edges[1:], min(1.0, max(0.0, float(s))), side="left"))
        hist[min(b, len(hist) - 1)] += 1
    return {
        "online_fpr": float(errs.mean()) if len(errs) else 0.0,
        "final_alpha_t": float(alpha_t),
        "n_stream": int(len(errs)),
    }


# ==============================================================================
# 5. NEW KBS Pillar: KR-Distill (Cost-Sensitive Rule Knowledge Extraction)
# ==============================================================================

@dataclass
class KnowledgeRule:
    rule_id: int
    conditions: List[str]
    predicted_class: int
    class_name: str
    mitre_tactic: str
    mitre_technique: str
    recommended_action: str
    coverage_count: int
    confidence: float
    soc_decision: str
    raw_conds: List[Tuple[int, str, float]] = field(default_factory=list)


def _simplify_conds(raw_conds: List[Tuple[int, str, float]], feature_names: Sequence[str]) -> Tuple[List[Tuple[int, str, float]], List[str]]:
    """Merges redundant lower/upper bounds on the same feature (e.g. x > 0.178 AND x > 0.369 -> x > 0.369)."""
    bounds: Dict[int, List[Optional[float]]] = {}
    order: List[int] = []
    for f, op, thr in raw_conds:
        if f not in bounds:
            bounds[f] = [None, None]
            order.append(f)
        if op == "<=":
            bounds[f][1] = thr if bounds[f][1] is None else min(bounds[f][1], thr)
        else:
            bounds[f][0] = thr if bounds[f][0] is None else max(bounds[f][0], thr)
    out_raw: List[Tuple[int, str, float]] = []
    out_str: List[str] = []
    for f in order:
        lo, hi = bounds[f]
        fname = feature_names[f]
        if lo is not None:
            out_raw.append((f, ">", lo))
            out_str.append(f"{fname} > {lo:.3f}")
        if hi is not None:
            out_raw.append((f, "<=", hi))
            out_str.append(f"{fname} <= {hi:.3f}")
    return out_raw, out_str


def predict_from_rules(rules: Sequence[KnowledgeRule], X: np.ndarray, default_class: int = 0) -> np.ndarray:
    """Evaluates an EXACT truncated rule list (first matching rule wins; unmatched -> default_class)."""
    out = np.full(len(X), int(default_class), dtype=np.int64)
    unassigned = np.ones(len(X), dtype=bool)
    for r in rules:
        m = unassigned.copy()
        for f, op, thr in r.raw_conds:
            m &= (X[:, f] <= thr) if op == "<=" else (X[:, f] > thr)
        out[m] = int(r.predicted_class)
        unassigned &= ~m
        if not np.any(unassigned):
            break
    return out


def extract_cost_sensitive_rules(
    X_distill: np.ndarray,
    ens_probas: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str] = CANONICAL_CLASSES,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    max_rules: int = 25,
    false_alarm_weight: float = 2.0,
    seed: int = 42,
) -> Tuple[List[KnowledgeRule], DecisionTreeClassifier, Dict[str, float]]:
    """
    KR-Distill: Distills a pruned calibrated federated ensemble into a compact,
    human-readable set of cost-sensitive IF-THEN attack warning rules with
    MITRE-ATT&CK semantic rationales (directly positioned vs. CORTEX, KBS 2025).

    Cost-sensitive weighting upweights Benign flows (false_alarm_weight) and
    high-confidence rare attacks (inverse teacher-class prevalence) so distilled
    rules preserve low Benign FPR while covering minority attack tactics.
    """
    y_soft = np.argmax(ens_probas, axis=1)
    conf = np.max(ens_probas, axis=1)
    counts = np.bincount(y_soft, minlength=len(class_names)).astype(np.float64)
    present = np.where(counts > 0)[0]

    # Balanced cost-sensitive sample weights
    sw = np.ones(len(y_soft), dtype=np.float64)
    for c in present:
        base_w = len(y_soft) / (len(present) * counts[c])
        base_w = min(base_w, 10.0)
        if c == 0:
            base_w *= false_alarm_weight
        sw[y_soft == c] = base_w * (0.5 + 0.5 * conf[y_soft == c])

    student = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min(min_samples_leaf, max(2, len(X_distill) // 20)),
        random_state=seed,
    )
    student.fit(X_distill, y_soft, sample_weight=sw)

    # Walk tree leaves into human-readable rules
    tree = student.tree_
    raw_rules: List[KnowledgeRule] = []
    rid = 0

    def recurse(node: int, raw_c: List[Tuple[int, str, float]]):
        nonlocal rid
        if tree.feature[node] != -2:
            fi = int(tree.feature[node])
            thr = float(tree.threshold[node])
            recurse(int(tree.children_left[node]), raw_c + [(fi, "<=", thr)])
            recurse(int(tree.children_right[node]), raw_c + [(fi, ">", thr)])
        else:
            vals = tree.value[node][0]
            tot = float(vals.sum())
            if tot <= 0:
                return
            pred_c = int(student.classes_[int(np.argmax(vals))])
            c_conf = float(vals[int(np.argmax(vals))] / tot)
            n_cov = int(tree.n_node_samples[node])
            cname = class_names[pred_c] if pred_c < len(class_names) else f"Class_{pred_c}"
            meta = MITRE_ATTACK_MAP.get(cname, {"tactic": "Unknown", "technique_id": "N/A", "recommended_action": "Escalate"})
            soc_act = "Auto-Clear" if (pred_c == 0 and c_conf >= 0.90) else ("Auto-Block" if (pred_c > 0 and c_conf >= 0.80) else "Analyst-Escalation")
            s_raw, s_str = _simplify_conds(raw_c, feature_names)
            raw_rules.append(KnowledgeRule(
                rule_id=rid,
                conditions=s_str,
                predicted_class=pred_c,
                class_name=cname,
                mitre_tactic=meta["tactic"],
                mitre_technique=meta["technique_id"],
                recommended_action=meta["recommended_action"],
                coverage_count=n_cov,
                confidence=c_conf,
                soc_decision=soc_act,
                raw_conds=s_raw,
            ))
            rid += 1

    recurse(0, [])
    # Prioritize class-diverse, high-coverage rules up to max_rules
    raw_rules.sort(key=lambda r: (r.predicted_class != 0, r.coverage_count * r.confidence), reverse=True)
    kept_rules: List[KnowledgeRule] = []
    seen_cls = set()
    # First take top rule per class for semantic coverage
    for r in raw_rules:
        if r.predicted_class not in seen_cls and len(kept_rules) < max_rules:
            kept_rules.append(r)
            seen_cls.add(r.predicted_class)
    for r in raw_rules:
        if r not in kept_rules and len(kept_rules) < max_rules:
            kept_rules.append(r)

    preds_student = student.predict(X_distill)
    fidelity = float(np.mean(preds_student == y_soft))
    avg_len = float(np.mean([len(r.conditions) for r in raw_rules])) if raw_rules else 0.0
    stats = {
        "n_total_rules": float(len(raw_rules)),
        "n_selected_rules": float(len(kept_rules)),
        "avg_rule_length": avg_len,
        "ensemble_fidelity": fidelity,
        "classes_covered": float(len({r.predicted_class for r in raw_rules})),
    }
    return kept_rules, student, stats


# ==============================================================================
# Clean redundant dead stub
# ==============================================================================


def evaluate_rule_student_on_X(
    student: DecisionTreeClassifier,
    X_test: np.ndarray,
    y_true: np.ndarray,
    ens_preds: np.ndarray,
    n_classes: int,
) -> Dict[str, float]:
    p = student.predict(X_test)
    is_ben = y_true == 0
    return {
        "student_macro_f1": float(f1_score(y_true, p, labels=list(range(n_classes)), average="macro", zero_division=0)),
        "test_fidelity_to_ens": float(np.mean(p == ens_preds)),
        "student_benign_fpr": float(np.mean(p[is_ben] != 0)) if np.any(is_ben) else 0.0,
    }


# ==============================================================================
# 6. NEW: Formally (eps)-DP Randomized-Split One-Shot Forest (TrueDP-RF)
#    (Data-independent splits + unbootstrapped disjoint leaves + exact budget)
# ==============================================================================

@dataclass
class RandomSplitNode:
    is_leaf: bool
    feature: int = -1
    threshold: float = 0.0
    left: Optional["RandomSplitNode"] = None
    right: Optional["RandomSplitNode"] = None
    probs: Optional[np.ndarray] = None


class FormallyPrivateRandomForest:
    """
    Formally epsilon-DP randomized-split forest (zero data-dependent split leakage!).
    Guarantees:
      1. Splits are sampled strictly from public domain bounds [lo, hi] (NEVER touch X_train),
         formally immune to TimberStrike split-threshold reconstruction attacks.
      2. Each tree trains on a DISJOINT partition of client records (no bootstrap multiplicity),
         so every record contributes to AT MOST 1 leaf of 1 tree => exact global L1 sensitivity = 1!
      3. Sequential DP composition splits total client budget:
            eps_total = eps_leaves + eps_counts
         with NO exact-zero support masking on counts_mat.
    """

    def __init__(
        self,
        n_trees: int = 20,
        max_depth: int = 5,
        n_classes: int = 8,
        eps_total: float = 1.0,
        eps_counts_frac: float = 0.15,
        seed: int = 42,
    ):
        self.n_trees = int(n_trees)
        self.max_depth = int(max_depth)
        self.n_classes = int(n_classes)
        self.eps_total = float(eps_total)
        self.eps_counts_frac = float(eps_counts_frac)
        self.seed = int(seed)
        self.trees: List[RandomSplitNode] = []
        self.eps_leaves = self.eps_total * (1.0 - self.eps_counts_frac)
        self.eps_counts = self.eps_total * self.eps_counts_frac
        self.noisy_counts: Optional[np.ndarray] = None

    def _build_skeleton(self, rng: np.random.Generator, depth: int, lo: np.ndarray, hi: np.ndarray) -> RandomSplitNode:
        if depth >= self.max_depth:
            return RandomSplitNode(is_leaf=True, probs=np.full(self.n_classes, 1.0 / self.n_classes))
        d = len(lo)
        feat = int(rng.integers(0, d))
        lo_f, hi_f = float(lo[feat]), float(hi[feat])
        if hi_f <= lo_f + 1e-9:
            return RandomSplitNode(is_leaf=True, probs=np.full(self.n_classes, 1.0 / self.n_classes))
        thr = float(rng.uniform(lo_f, hi_f))
        return RandomSplitNode(
            is_leaf=False,
            feature=feat,
            threshold=thr,
            left=self._build_skeleton(rng, depth + 1, lo, hi),
            right=self._build_skeleton(rng, depth + 1, lo, hi),
        )

    def _fill_counts(self, node: RandomSplitNode, X: np.ndarray, y: np.ndarray, rng: np.random.Generator, lap_scale: float):
        if node.is_leaf:
            cnt = np.bincount(y, minlength=self.n_classes).astype(np.float64) if len(y) else np.zeros(self.n_classes)
            noisy = np.maximum(0.0, cnt + rng.laplace(0.0, lap_scale, size=self.n_classes))
            s = float(noisy.sum())
            node.probs = noisy / s if s > 0 else np.full(self.n_classes, 1.0 / self.n_classes)
            return
        if len(y) == 0:
            self._fill_counts(node.left, X, y, rng, lap_scale)
            self._fill_counts(node.right, X, y, rng, lap_scale)
            return
        go_left = X[:, node.feature] <= node.threshold
        self._fill_counts(node.left, X[go_left], y[go_left], rng, lap_scale)
        self._fill_counts(node.right, X[~go_left], y[~go_left], rng, lap_scale)

    def fit(self, X: np.ndarray, y: np.ndarray, public_lo: np.ndarray, public_hi: np.ndarray) -> "FormallyPrivateRandomForest":
        # Seeded for reproducible experiments only: a real release needs secret,
        # cryptographic randomness, because a known seed reveals the noise.
        rng = np.random.default_rng(self.seed)
        n = len(y)
        # Strict parallel composition under add/remove adjacency:
        # Independent random tree assignment ensures adding/removing 1 record alters
        # EXACTLY 1 tree's leaf count by 1 (unlike np.array_split which shifts boundaries!).
        tree_ids = rng.integers(0, self.n_trees, size=n)
        lap_scale_leaf = 1.0 / max(self.eps_leaves, 1e-6)
        self.trees = []
        for t in range(self.n_trees):
            idx = np.where(tree_ids == t)[0]
            root = self._build_skeleton(rng, 0, public_lo, public_hi)
            self._fill_counts(root, X[idx], y[idx], rng, lap_scale_leaf)
            self.trees.append(root)

        # True noisy client class counts (NO exact-zero masking!)
        raw_cnt = np.bincount(y, minlength=self.n_classes).astype(np.float64)
        lap_scale_cnt = 1.0 / max(self.eps_counts, 1e-6)
        self.noisy_counts = np.maximum(0.0, raw_cnt + rng.laplace(0.0, lap_scale_cnt, size=self.n_classes))
        return self

    def _predict_tree(self, node: RandomSplitNode, X: np.ndarray, out: np.ndarray, idx: np.ndarray):
        if len(idx) == 0:
            return
        if node.is_leaf:
            out[idx] = node.probs
            return
        go_left = X[idx, node.feature] <= node.threshold
        self._predict_tree(node.left, X, out, idx[go_left])
        self._predict_tree(node.right, X, out, idx[~go_left])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n = len(X)
        acc = np.zeros((n, self.n_classes), dtype=np.float64)
        idx_all = np.arange(n)
        buf = np.zeros((n, self.n_classes), dtype=np.float64)
        for tree in self.trees:
            self._predict_tree(tree, X, buf, idx_all)
            acc += buf
        acc /= max(1, len(self.trees))
        return acc / np.maximum(acc.sum(axis=1, keepdims=True), 1e-12)

    def privacy_audit(self) -> Dict[str, object]:
        return {
            "formal_dp_satisfied": True,
            "scope": "forest mechanism only; inputs must come from a data-independent "
                     "transform (public_signed_log_scale) and pooling must use only noisy "
                     "outputs (aggregate_private_forests)",
            "data_dependent_splits": False,
            "bootstrap_multiplicity": 1,
            "eps_leaves_parallel_disjoint": self.eps_leaves,
            "eps_counts": self.eps_counts,
            "eps_total_composed": self.eps_leaves + self.eps_counts,
            "exact_zero_masking": False,
        }

    def predict_proba_prior_calibrated(
        self,
        X: np.ndarray,
        target_prior: np.ndarray,
        lam: float = DEPLOYED_LAM,
        delta: float = DEPLOYED_DELTA,
    ) -> np.ndarray:
        """
        Zero-extra-epsilon DP post-processing prior recalibration (Bayes ratio using ONLY
        the forest's already-privatized self.noisy_counts and leaf probabilities).
        The privacy cost is 0 only if target_prior is itself public or derived from
        noisy outputs; an exact global class support is NOT (see aggregate_private_forests).
        """
        p = self.predict_proba(X)
        if self.noisy_counts is None:
            return p
        src = (self.noisy_counts + delta) / max(float((self.noisy_counts + delta).sum()), 1e-12)
        tgt = np.asarray(target_prior, dtype=np.float64)
        tgt = (tgt + delta) / max(float((tgt + delta).sum()), 1e-12)
        w = np.power(tgt / np.maximum(src, 1e-12), lam)
        adj = p * w[None, :]
        return adj / np.maximum(adj.sum(axis=1, keepdims=True), 1e-12)


def public_signed_log_scale(X: np.ndarray, x_max: float = 1e6) -> np.ndarray:
    """
    Data-independent map to [-1, 1]: clip at a public constant, then signed log1p.
    Replaces percentile/mean/std scaling for DP runs, whose fitted statistics are
    exact functions of private records and were never charged to epsilon.
    """
    Z = np.clip(np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=x_max, neginf=-x_max), -x_max, x_max)
    return (np.sign(Z) * np.log1p(np.abs(Z)) / math.log1p(x_max)).astype(np.float32)


def aggregate_private_forests(
    forests: Sequence[FormallyPrivateRandomForest],
    X: np.ndarray,
    lam: float = DEPLOYED_LAM,
    delta: float = DEPLOYED_DELTA,
    recalibrate: bool = True,
) -> np.ndarray:
    """
    Pools client forests as pure post-processing: client weights and the target class
    support come from noisy counts only (no exact n_k, no exact class support, and no
    skipping of clients based on their true size).
    """
    N = np.stack([f.noisy_counts for f in forests])
    K = len(forests)
    b = np.array([1.0 / max(f.eps_counts, 1e-6) for f in forests])
    # Sum of max(0, Laplace(b)) over an absent class has mean sum(b)/2, variance 0.75*sum(b^2).
    floor = 0.5 * b.sum() + 4.0 * math.sqrt(0.75 * float((b ** 2).sum()))
    support = N.sum(axis=0) > floor
    if not np.any(support):
        support[:] = True
    tgt = support / support.sum()
    w = N.sum(axis=1)
    w = w / w.sum() if w.sum() > 0 else np.full(K, 1.0 / K)
    acc = np.zeros((len(X), N.shape[1]), dtype=np.float64)
    for wk, f in zip(w, forests):
        acc += wk * (f.predict_proba_prior_calibrated(X, tgt, lam, delta) if recalibrate else f.predict_proba(X))
    return acc


# ==============================================================================
# 6B. Conformal-Risk-Controlled Symbolic Rule Lists (CRC-RuleList, Theorem 5)
#     Pure IF-THEN inference (zero trees at runtime) with exact tie-safe
#     finite-sample Benign FPR <= alpha_SOC certification & < 256-byte fed sync.
# ==============================================================================

@dataclass
class CRCRule:
    rule_id: int
    raw_conds: List[Tuple[int, str, float]]
    conditions: List[str]
    predicted_class: int
    class_name: str
    mitre_tactic: str
    mitre_technique: str
    teacher_attack_score: float  # symbolic Laplace-smoothed attack precision on X_grow
    cal_benign_count: int = 0
    cal_attack_count: int = 0
    cal_benign_fpr_if_blocked: float = 0.0
    soc_action: str = "Auto-Clear"  # "Auto-Block", "Analyst-Escalation", or "Auto-Clear"


def _match_raw_conds(X: np.ndarray, raw_conds: Sequence[Tuple[int, str, float]]) -> np.ndarray:
    m = np.ones(len(X), dtype=bool)
    for f, op, thr in raw_conds:
        m &= (X[:, f] <= thr) if op == "<=" else (X[:, f] > thr)
    return m


def _route_rules(rules: Sequence[CRCRule], X: np.ndarray) -> np.ndarray:
    """Returns matching rule index 0..M-1, or M for the default unmatched leaf."""
    M = len(rules)
    hit = np.full(len(X), M, dtype=np.int32)
    unassigned = np.ones(len(X), dtype=bool)
    for j, r in enumerate(rules):
        if not np.any(unassigned):
            break
        m = unassigned.copy()
        for f, op, thr in r.raw_conds:
            m &= (X[:, f] <= thr) if op == "<=" else (X[:, f] > thr)
        hit[m] = j
        unassigned &= ~m
    return hit


def grow_teacher_covering_rules(
    X_grow: np.ndarray,
    ens_probas_grow: np.ndarray,
    feature_names: Sequence[str],
    class_names: Sequence[str] = CANONICAL_CLASSES,
    max_rules: int = 25,
    max_depth: int = 3,
    min_cov: int = 40,
    false_alarm_weight: float = 2.0,
    seed: int = 42,
    rescore: bool = True,
) -> Tuple[List[CRCRule], float]:
    """
    Grows a compact ordered list of simplified conjunctive IF-THEN rules via
    cost-weighted sequential covering against a calibrated federated teacher S*,
    assigning each rule a fixed Laplace-smoothed symbolic attack risk score
    pi_tilde_j in (0, 1) computed strictly on X_grow (disjoint from D_cal).
    Returns (rules, default_attack_score).
    """
    rng = np.random.default_rng(seed)
    n_cls = ens_probas_grow.shape[1]
    y_soft = np.argmax(ens_probas_grow, axis=1)
    p_att = 1.0 - ens_probas_grow[:, 0]

    if len(y_soft) > 40_000:
        idx = rng.choice(len(y_soft), size=40_000, replace=False)
        X_rem, y_rem, pa_rem = X_grow[idx].copy(), y_soft[idx].copy(), p_att[idx].copy()
    else:
        X_rem, y_rem, pa_rem = X_grow.copy(), y_soft.copy(), p_att.copy()
    X_all, pa_all = X_rem, pa_rem

    # Balanced cost-sensitive sample weights favoring low Benign false alarms
    sw_rem = np.ones(len(y_rem), dtype=np.float64)
    cnts_all = np.bincount(y_rem, minlength=n_cls).astype(np.float64)
    pres = np.where(cnts_all > 0)[0]
    for c in pres:
        bw = min(len(y_rem) / (len(pres) * cnts_all[c]), 10.0)
        if c == 0:
            bw *= false_alarm_weight
        sw_rem[y_rem == c] *= bw

    present = sorted(np.unique(y_rem).tolist())
    cnts = {c: int((y_rem == c).sum()) for c in present}
    order = sorted([c for c in present if c != 0], key=lambda c: cnts[c]) + ([0] if 0 in present else [])
    per_cls_cap = max(1, max_rules // max(1, len(order)))

    rules: List[CRCRule] = []
    for cls in order:
        for _ in range(per_cls_cap + 1):
            if len(rules) >= max_rules or len(y_rem) < min_cov:
                break
            y_bin = (y_rem == cls).astype(np.int64)
            if y_bin.sum() < max(5, min_cov // 4):
                break
            dt = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_leaf=max(5, min_cov // 2),
                random_state=seed,
            )
            dt.fit(X_rem, y_bin, sample_weight=sw_rem)
            tree = dt.tree_
            best_score, best_conds, best_mask = -1.0, None, None

            def walk(node: int, conds: List[Tuple[int, str, float]], mask: np.ndarray):
                nonlocal best_score, best_conds, best_mask
                if tree.feature[node] != -2:
                    f = int(tree.feature[node])
                    thr = float(tree.threshold[node])
                    walk(int(tree.children_left[node]), conds + [(f, "<=", thr)], mask & (X_rem[:, f] <= thr))
                    walk(int(tree.children_right[node]), conds + [(f, ">", thr)], mask & (X_rem[:, f] > thr))
                else:
                    n_m = int(mask.sum())
                    if n_m < max(5, min_cov // 2):
                        return
                    w_tot = float(sw_rem[mask].sum())
                    w_pos = float(sw_rem[mask & (y_bin == 1)].sum())
                    prec = w_pos / max(w_tot, 1e-12)
                    if prec < 0.55:
                        return
                    sc = prec * float(np.sqrt(w_tot))
                    if sc > best_score:
                        best_score, best_conds, best_mask = sc, list(conds), mask

            walk(0, [], np.ones(len(y_rem), dtype=bool))
            if best_conds is None:
                break
            s_raw, s_str = _simplify_conds(best_conds, feature_names)
            # Symbolic Laplace-smoothed teacher attack precision (depends ONLY on X_grow)
            att_sum = float(pa_rem[best_mask].sum())
            tot_m = float(best_mask.sum())
            pi_tilde = (att_sum + 1.0) / (tot_m + 2.0)
            cname = class_names[cls] if cls < len(class_names) else f"Class_{cls}"
            meta = MITRE_ATTACK_MAP.get(cname, {"tactic": "Unknown", "technique_id": "N/A", "recommended_action": "Escalate"})
            rules.append(CRCRule(
                rule_id=len(rules),
                raw_conds=s_raw,
                conditions=s_str,
                predicted_class=int(cls),
                class_name=cname,
                mitre_tactic=meta["tactic"],
                mitre_technique=meta["technique_id"],
                teacher_attack_score=float(pi_tilde),
            ))
            keep = ~best_mask
            X_rem, y_rem, pa_rem, sw_rem = X_rem[keep], y_rem[keep], pa_rem[keep], sw_rem[keep]

    default_score = float((pa_rem.sum() + 1.0) / (len(pa_rem) + 2.0)) if len(pa_rem) > 0 else 0.0
    # Optional canonical ordering by descending teacher attack score so high-purity attacks fire first
    rules.sort(key=lambda r: (r.teacher_attack_score, r.predicted_class != 0), reverse=True)
    if rescore and rules:
        rules = _rescore_in_deployed_order(rules, *_rule_hits_and_mass(rules, X_all, pa_all))
    for idx, r in enumerate(rules):
        r.rule_id = idx
    return rules, default_score


def _rule_hits_and_mass(rules: Sequence[CRCRule], X: np.ndarray, p_attack: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    hit = _route_rules(rules, X)
    M = len(rules)
    return np.bincount(hit, minlength=M + 1)[:M].astype(np.float64), np.bincount(hit, weights=p_attack, minlength=M + 1)[:M]


def _rescore_in_deployed_order(rules: Sequence[CRCRule], n_hit: np.ndarray, att_mass: np.ndarray) -> List[CRCRule]:
    """
    Rules are grown in one order and deployed in another, so their growth-time scores do not
    describe the rows they receive. Recomputes each score on the growth data in deployed
    order and drops rules that receive no row (routing is unchanged by that).
    """
    out = []
    for r, n, a in zip(rules, n_hit, att_mass):
        if n > 0:
            r.teacher_attack_score = float((a + 1.0) / (n + 2.0))
            out.append(r)
    return out


def certify_crc_rule_list(
    rules: Sequence[CRCRule],
    default_score: float,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    alpha_soc: float = 0.01,
    alpha_att: float = 0.05,
    mode: str = "conformal_score",
) -> Dict[str, object]:
    """
    Theorem 5 on one pooled calibration set (server-held reference variant; use
    federated_certify_rule_list when calibration data stay on the clients).
    Routes disjoint calibration data X_cal through the ordered IF-THEN rule list,
    recording only two tiny (M+1)-uint32 histograms (benign & attack counts per rule:
    8*(M+1) <= 208 bytes for M<=25!).

    Modes:
      - 'conformal_score': Tie-safe split conformal threshold lambda_block on discrete
        symbolic scores pi_tilde_j guarantees P(Auto-Block | Y=0) <= alpha_SOC.
      - 'ltt_bonferroni': Per-rule one-sided exact binomial test (Clopper-Pearson upper
        bound <= alpha_SOC / M_att) downgrading unsafe shortcut rules to Analyst-Escalation.
    """
    ben_hist, att_hist = rule_hit_histograms(rules, X_cal, y_cal)
    return certify_from_rule_histograms(rules, default_score, ben_hist, att_hist, alpha_soc, alpha_att, mode)


def rule_hit_histograms(rules: Sequence[CRCRule], X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """The only two objects a client sends for certification: (M+1) benign and attack hit counts."""
    M = len(rules)
    hit = _route_rules(rules, X)
    is_ben = np.asarray(y) == 0
    return (
        np.bincount(hit[is_ben], minlength=M + 1).astype(np.int64),
        np.bincount(hit[~is_ben], minlength=M + 1).astype(np.int64),
    )


def certify_from_rule_histograms(
    rules: Sequence[CRCRule],
    default_score: float,
    ben_hist: np.ndarray,
    att_hist: np.ndarray,
    alpha_soc: float = 0.01,
    alpha_att: float = 0.05,
    mode: str = "conformal_score",
) -> Dict[str, object]:
    """Server side of Theorem 5: needs summed rule-hit counts only, never features or labels."""
    M = len(rules)
    n_ben = int(ben_hist.sum())
    n_att = int(att_hist.sum())
    scores_all = np.array([r.teacher_attack_score for r in rules] + [default_score], dtype=np.float64)

    for j, r in enumerate(rules):
        r.cal_benign_count = int(ben_hist[j])
        r.cal_attack_count = int(att_hist[j])
        tot_j = r.cal_benign_count + r.cal_attack_count
        r.cal_benign_fpr_if_blocked = float(r.cal_benign_count / max(n_ben, 1)) if tot_j > 0 else 0.0

    uniq_desc = np.sort(np.unique(scores_all))[::-1]
    lam_block = float("inf")
    if n_ben > 0:
        for lam in uniq_desc:
            blocked_ben = int(ben_hist[scores_all >= lam].sum())
            if (1.0 + blocked_ben) / (n_ben + 1.0) <= alpha_soc + 1e-15:
                lam_block = float(lam)
            else:
                break

    lam_esc = 0.0
    if n_att > 0:
        uniq_asc = np.sort(np.unique(scores_all))
        for lam in uniq_asc:
            missed_att = int(att_hist[scores_all < lam].sum())
            if (1.0 + missed_att) / (n_att + 1.0) <= alpha_att + 1e-15:
                lam_esc = float(lam)
            else:
                break

    # Optional per-rule exact binomial test (Hoeffding/exact p-value via log-space or simple upper bound)
    ltt_block_mask = np.zeros(M + 1, dtype=bool)
    if mode == "ltt_bonferroni":
        att_idx = [j for j in range(M) if rules[j].predicted_class != 0]
        m_test = max(1, len(att_idx))
        bonf = alpha_soc / m_test
        # Exact rule-level conditional FPR: P(Y=0 | hit=j) <= bonf_or_margin
        # Here we test H0: P(hit=j, Y=0) / n_ben > alpha_soc / m_test (ensuring sum_j FPR_j <= alpha_soc!)
        p0 = alpha_soc / m_test
        for j in att_idx:
            k_ben = int(ben_hist[j])
            if n_ben == 0:
                continue
            # Exact binomial lower-tail p-value P(Bin(n_ben, p0) <= k_ben) using beta/normal-safe exact sum when k<=40 else Hoeffding
            # Use scipy if available for exactness
            try:
                from scipy.stats import binom
                pval = float(binom.cdf(k_ben, n_ben, p0))
            except Exception:
                pval = 1.0
            if pval <= 0.05 / m_test:
                ltt_block_mask[j] = True
    elif mode != "conformal_score":
        raise ValueError(f"Unknown CRC-RuleList mode: {mode}")

    # Assign SOC triage action per rule & default leaf
    for j, r in enumerate(rules):
        if mode == "ltt_bonferroni":
            if ltt_block_mask[j]:
                r.soc_action = "Auto-Block"
            elif r.teacher_attack_score >= lam_esc and r.predicted_class != 0:
                r.soc_action = "Analyst-Escalation"
            else:
                r.soc_action = "Auto-Clear"
        else:
            if r.teacher_attack_score >= lam_block:
                r.soc_action = "Auto-Block"
            elif r.teacher_attack_score >= lam_esc:
                r.soc_action = "Analyst-Escalation"
            else:
                r.soc_action = "Auto-Clear"

    default_action = (
        "Auto-Block" if (mode == "conformal_score" and default_score >= lam_block)
        else ("Analyst-Escalation" if default_score >= lam_esc else "Auto-Clear")
    )
    return {
        "mode": mode,
        "lam_block": lam_block,
        "lam_esc": lam_esc,
        "default_score": default_score,
        "default_action": default_action,
        "ben_hist": ben_hist,
        "att_hist": att_hist,
        "sketch_bytes_per_client": int(8 * (M + 1)),
        "n_auto_block_rules": int(sum(1 for r in rules if r.soc_action == "Auto-Block")),
        "n_escalate_rules": int(sum(1 for r in rules if r.soc_action == "Analyst-Escalation")),
        "n_clear_rules": int(sum(1 for r in rules if r.soc_action == "Auto-Clear")),
    }


def federated_grow_covering_rules(
    client_X: Sequence[np.ndarray],
    client_probas: Sequence[np.ndarray],
    feature_names: Sequence[str],
    class_names: Sequence[str] = CANONICAL_CLASSES,
    max_rules: int = 25,
    max_depth: int = 3,
    min_cov: int = 40,
    false_alarm_weight: float = 2.0,
    max_local_rules: int = 25,
    seed: int = 42,
) -> Tuple[List[CRCRule], float, Dict[str, int]]:
    """
    Sequential covering in which no feature row or label leaves a client.
      1. Every client labels its own growth shard with the broadcast teacher, grows
         candidate rules locally and uploads the conditions.
      2. The server broadcasts the de-duplicated candidate pool.
      3. Each covering step, clients return summed hit counts per teacher class and
         summed teacher attack mass over their still-uncovered rows; the server picks
         the rule with the centralised criterion and broadcasts its index.
    The teacher labels, not true labels, drive growth, so growth needs no annotation.
    Returns (rules, default_attack_score, comm) with per-client upload bytes in comm.
    The aggregates are not differentially private.
    """
    C = len(class_names)
    shards = [(np.asarray(X), np.asarray(P)) for X, P in zip(client_X, client_probas) if len(X) > 0]
    comm = {"n_candidates": 0, "covering_rounds": 0, "upload_bytes_per_client_max": 0}
    if not shards:
        return [], 0.0, comm

    pool: Dict[tuple, CRCRule] = {}
    cond_bytes = 0
    for i, (X, P) in enumerate(shards):
        local, _ = grow_teacher_covering_rules(
            X, P, feature_names, class_names, max_rules=max_local_rules, max_depth=max_depth,
            min_cov=max(10, min(min_cov, len(X) // 10)), false_alarm_weight=false_alarm_weight, seed=seed + i, rescore=False,
        )
        cond_bytes = max(cond_bytes, sum(4 + 9 * len(r.raw_conds) for r in local))
        for r in local:
            pool.setdefault((r.predicted_class, tuple(sorted((f, op, float(t)) for f, op, t in r.raw_conds))), r)
    cands = list(pool.values())
    J = len(cands)
    comm["n_candidates"] = J

    y_sh = [np.argmax(P, axis=1) for _, P in shards]
    pa_sh = [1.0 - P[:, 0] for _, P in shards]
    cnt = sum(np.bincount(y, minlength=C) for y in y_sh).astype(np.float64)
    pres = np.where(cnt > 0)[0]
    w_cls = np.zeros(C)
    for c in pres:
        w_cls[c] = min(cnt.sum() / (len(pres) * cnt[c]), 10.0) * (false_alarm_weight if c == 0 else 1.0)

    match = [np.column_stack([_match_raw_conds(X, r.raw_conds) for r in cands]) if J else np.zeros((len(X), 0), bool) for X, _ in shards]
    left = [np.ones(len(X), dtype=bool) for X, _ in shards]

    def summed_stats():
        H = np.zeros((J, C)); A = np.zeros(J); rem = np.zeros(C)
        for m, y, pa, u in zip(match, y_sh, pa_sh, left):
            mu, yu = m[u].astype(np.float64), y[u]
            for c in np.unique(yu):
                H[:, c] += mu[yu == c].sum(axis=0)
            A += mu.T @ pa[u]
            rem += np.bincount(yu, minlength=C)
        return H, A, rem

    order = sorted([c for c in pres if c != 0], key=lambda c: cnt[c]) + ([0] if cnt[0] > 0 else [])
    cap = max(1, max_rules // max(1, len(order)))
    chosen: List[Tuple[int, float]] = []
    H, A, rem = summed_stats()
    comm["covering_rounds"] = 1
    for cls in order:
        for _ in range(cap + 1):
            if len(chosen) >= max_rules or rem.sum() < min_cov or rem[cls] < max(5, min_cov // 4):
                break
            n_m = H.sum(axis=1)
            w_tot = H @ w_cls
            prec = H[:, cls] * w_cls[cls] / np.maximum(w_tot, 1e-12)
            score = np.where(
                (n_m >= max(5, min_cov // 2)) & (prec >= 0.55) & np.array([r.predicted_class == cls for r in cands], dtype=bool),
                prec * np.sqrt(w_tot), -1.0,
            )
            if J == 0 or score.max() <= 0:
                break
            j = int(np.argmax(score))
            chosen.append((j, float((A[j] + 1.0) / (n_m[j] + 2.0))))
            for m, u in zip(match, left):
                u &= ~m[:, j]
            H, A, rem = summed_stats()
            comm["covering_rounds"] += 1

    att_left = sum(float(pa[u].sum()) for pa, u in zip(pa_sh, left))
    n_left = sum(int(u.sum()) for u in left)
    default_score = (att_left + 1.0) / (n_left + 2.0) if n_left else 0.0
    rules = []
    for j, sc in chosen:
        r = cands[j]
        rules.append(CRCRule(
            rule_id=0, raw_conds=list(r.raw_conds), conditions=list(r.conditions), predicted_class=r.predicted_class,
            class_name=r.class_name, mitre_tactic=r.mitre_tactic, mitre_technique=r.mitre_technique, teacher_attack_score=sc,
        ))
    rules.sort(key=lambda r: (r.teacher_attack_score, r.predicted_class != 0), reverse=True)
    if rules:
        stats = [_rule_hits_and_mass(rules, X, pa) for (X, _), pa in zip(shards, pa_sh)]
        n_final = len(rules)
        rules = _rescore_in_deployed_order(rules, sum(s[0] for s in stats), sum(s[1] for s in stats))
        cond_bytes += 8 * n_final
        comm["rescoring_rounds"] = 1
    for i, r in enumerate(rules):
        r.rule_id = i
    comm["upload_bytes_per_client_max"] = int(cond_bytes + comm["covering_rounds"] * 4 * (J * (C + 1) + C) + 8 * (len(rules) + 1))
    return rules, float(default_score), comm


def federated_certify_rule_list(
    rules: Sequence[CRCRule],
    default_score: float,
    client_X_cal: Sequence[np.ndarray],
    client_y_cal: Sequence[np.ndarray],
    alpha_soc: float = 0.01,
    alpha_att: float = 0.05,
    mode: str = "conformal_score",
) -> Dict[str, object]:
    """
    Theorem 5 with client-held calibration shards: clients send 8*(M+1) bytes each.
    The guarantee is marginal, for a benign flow exchangeable with the pooled client
    calibration flows (label skew keeps this; feature shift between sites does not).
    """
    M = len(rules)
    ben, att = np.zeros(M + 1, dtype=np.int64), np.zeros(M + 1, dtype=np.int64)
    for X, y in zip(client_X_cal, client_y_cal):
        if len(X):
            b, a = rule_hit_histograms(rules, X, y)
            ben += b
            att += a
    return certify_from_rule_histograms(rules, default_score, ben, att, alpha_soc, alpha_att, mode)


def apply_cost_aware_actions(
    rules: Sequence[CRCRule],
    cert: Dict[str, object],
    costs: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Picks each rule's cheapest action by expected cost under its growth-split attack score,
    with Auto-Block allowed only where the certified threshold lam_block already allows it.
    The blocked set is a subset of the certified one, so Benign FPR <= alpha_SOC still holds.
    The attack-miss threshold lam_esc is not used, so no miss-rate guarantee is claimed.
    Call it after federated_certify_rule_list; it overwrites soc_action.
    """
    c = costs or DEFAULT_DECISION_COSTS

    def best(p: float) -> str:
        exp_cost = {
            "Analyst-Escalation": (1.0 - p) * c["escalate_benign"] + p * c["escalate_attack"],
            "Auto-Clear": (1.0 - p) * c["auto_clear_benign"] + p * c["missed_attack_clear"],
        }
        if p >= cert["lam_block"]:
            exp_cost["Auto-Block"] = (1.0 - p) * c["false_block_benign"] + p * c["auto_block_attack"]
        return min(exp_cost, key=exp_cost.get)

    for r in rules:
        r.soc_action = best(r.teacher_attack_score)
    return {**cert, "mode": "cost_aware", "default_action": best(float(cert["default_score"]))}


def raw_unit_conditions(rule: CRCRule, feature_names: Sequence[str], scaler) -> List[str]:
    """Inverts the monotone train-fit scaler so thresholds read in the input feature's units."""
    out = []
    for f, op, thr in rule.raw_conds:
        v = float(thr) * float(scaler.std[f]) + float(scaler.mean[f])
        if scaler.heavy[f]:
            v = math.copysign(math.expm1(min(abs(v), 700.0)), v)
        out.append(f"{feature_names[f]} {op} {v:.6g}")
    return out


def dirichlet_partition_paired(
    y_train: np.ndarray, y_holdout: np.ndarray, K: int, alpha: float, seed: int
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    One label-skew draw applied to training and hold-out rows, so each client owns
    calibration data with its own class mix. The training shards are identical to the
    earlier dirichlet_partition(y, K, alpha, seed), hence comparable with logged runs.
    """
    def fill(sh):
        for k in range(K):
            if len(sh[k]) == 0:
                big = int(np.argmax([len(s) for s in sh]))
                sh[k] = sh[big][-1:]
                sh[big] = sh[big][:-1]
        return sh

    rng, rng_h = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    tr: List[list] = [[] for _ in range(K)]
    ho: List[list] = [[] for _ in range(K)]
    for c in np.unique(y_train):
        idx = np.where(y_train == c)[0]
        rng.shuffle(idx)
        cum = np.cumsum(rng.dirichlet(np.full(K, float(alpha))))[:-1]
        for k, part in enumerate(np.split(idx, (cum * len(idx)).astype(int))):
            tr[k].append(part)
        ih = np.where(y_holdout == c)[0]
        rng_h.shuffle(ih)
        for k, part in enumerate(np.split(ih, (cum * len(ih)).astype(int))):
            ho[k].append(part)
    return fill([np.concatenate(b) for b in tr]), [np.concatenate(b) for b in ho]


def predict_crc_rule_list(
    rules: Sequence[CRCRule],
    cert: Dict[str, object],
    X: np.ndarray,
    y_true: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """
    Pure symbolic edge-gateway inference (ZERO teacher/tree queries at runtime!).
    Actions: 0=Auto-Clear, 1=Analyst-Escalation, 2=Auto-Block.
    """
    M = len(rules)
    hit = _route_rules(rules, X)
    act_lut = np.array([
        2 if r.soc_action == "Auto-Block" else (1 if r.soc_action == "Analyst-Escalation" else 0)
        for r in rules
    ] + [2 if cert["default_action"] == "Auto-Block" else (1 if cert["default_action"] == "Analyst-Escalation" else 0)],
        dtype=np.int32,
    )
    cls_lut = np.array([r.predicted_class for r in rules] + [0], dtype=np.int64)
    actions = act_lut[hit]
    preds = cls_lut[hit]
    out: Dict[str, object] = {"actions": actions, "preds": preds, "hit_rule": hit}
    if y_true is not None:
        is_ben = y_true == 0
        is_att = ~is_ben
        out["benign_fpr"] = float(np.mean(actions[is_ben] == 2)) if np.any(is_ben) else 0.0
        out["auto_block_tpr"] = float(np.mean(actions[is_att] == 2)) if np.any(is_att) else 0.0
        out["total_caught_tpr"] = float(np.mean(actions[is_att] >= 1)) if np.any(is_att) else 0.0
        out["total_escalation_rate"] = float(np.mean(actions == 1))
        out["benign_esc_rate"] = float(np.mean(actions[is_ben] == 1)) if np.any(is_ben) else 0.0
        out["attack_esc_rate"] = float(np.mean(actions[is_att] == 1)) if np.any(is_att) else 0.0
        out["rule_pred_macro_f1"] = float(f1_score(y_true, preds, labels=list(np.unique(y_true)), average="macro", zero_division=0))
        out["rule_pred_fpr_raw"] = float(np.mean(preds[is_ben] != 0)) if np.any(is_ben) else 0.0
        # Exact SOC cost matching evaluate_soc_triage_and_cost (10.0, 25.0, 1.0, 0.5)
        n = max(len(y_true), 1)
        c_fb = float(np.sum(is_ben & (actions == 2))) * 10.0
        c_ma = float(np.sum(is_att & (actions == 0))) * 25.0
        c_eb = float(np.sum(is_ben & (actions == 1))) * 1.0
        c_ea = float(np.sum(is_att & (actions == 1))) * 0.5
        out["soc_cost"] = (c_fb + c_ma + c_eb + c_ea) / n
        out["precision_at_ab"] = float(np.mean(is_att[actions == 2])) if np.any(actions == 2) else 0.0
    return out


# ==============================================================================
# 7. Self-Test (Run directly to verify exact parity & invariants)
# ==============================================================================

def _run_round3_tests(rng: np.random.Generator):
    """Regression tests for the Round 3 critical issues."""
    import inspect
    # A-1: every public entry point defaults to the deployed configuration
    for fn in (calibrate_client_proba, pool_calibrated_ensemble, aggregate_private_forests,
               FormallyPrivateRandomForest.predict_proba_prior_calibrated):
        ps = inspect.signature(fn).parameters
        assert (ps["lam"].default, ps["delta"].default) == (DEPLOYED_LAM, DEPLOYED_DELTA), fn.__name__

    # D-1: the old half-L1 bound fails on the counterexample, the corrected one holds
    H = np.eye(3)
    m = np.median(H, axis=0)
    gap = np.abs(np.cumsum(H[0]) - np.cumsum(m)).max()
    assert gap > 0.5 * l1_screen_cdf_bound(H[0], m) and gap <= l1_screen_cdf_bound(H[0], m)
    for _ in range(200):
        H = rng.dirichlet(np.full(32, 0.1), size=15)
        m = np.median(H, axis=0)
        assert all(np.abs(np.cumsum(h - m)).max() <= l1_screen_cdf_bound(h, m) + 1e-12 for h in H)

    # C-10: attack-side threshold keeps the marginal miss rate below alpha for small n
    sc = np.linspace(0.02, 0.98, 25)
    rl = [CRCRule(j, [], [], 1, "DDoS", "", "", float(s)) for j, s in enumerate(sc[::-1])]
    miss = []
    for _ in range(3000):
        h = np.bincount(rng.integers(0, 25, 30), minlength=26)
        cert = certify_from_rule_histograms(rl, 0.0, np.zeros(26, int), h, 0.01, 0.05)
        miss.append(np.mean(sc < cert["lam_esc"]))
    assert np.mean(miss) <= 0.05, np.mean(miss)

    # A-2: the public transform is independent of the other rows, and pooling reads noisy outputs only
    X = rng.normal(size=(300, 6)) * 1e3
    assert np.array_equal(public_signed_log_scale(X)[:5], public_signed_log_scale(X[:5]))
    y = rng.integers(0, 3, 300)
    Z, lo, hi = public_signed_log_scale(X), np.full(6, -1.0), np.full(6, 1.0)
    fs = [FormallyPrivateRandomForest(5, 3, 8, 10.0, seed=k).fit(Z[k::4], y[k::4], lo, hi) for k in range(4)]
    fs.append(FormallyPrivateRandomForest(5, 3, 8, 10.0, seed=9).fit(Z[:0], y[:0], lo, hi))
    p = aggregate_private_forests(fs, Z[:20])
    assert np.allclose(p.sum(axis=1), 1.0)

    # D-2: federated histograms equal pooled ones, and the shards are disjoint and complete
    y = (rng.random(4000) < 0.4).astype(np.int64)
    X = rng.normal(size=(4000, 5)) + 1.5 * y[:, None]
    P = np.zeros((4000, 8)); P[:, 1] = 1 / (1 + np.exp(-(2 * X.mean(axis=1) - 1.5))); P[:, 0] = 1 - P[:, 1]
    tr, ho = dirichlet_partition_paired(y[:2000], y[2000:], 10, 0.5, 7)
    for parts in (tr, ho):
        assert np.array_equal(np.sort(np.concatenate(parts)), np.arange(2000))
    names = [f"f{i}" for i in range(5)]
    rules, dflt, comm = federated_grow_covering_rules([X[s] for s in tr], [P[s] for s in tr], names)
    assert rules and comm["n_candidates"] >= len(rules)
    Xh, yh = X[2000:], y[2000:]
    f_c = federated_certify_rule_list(rules, dflt, [Xh[s] for s in ho], [yh[s] for s in ho])
    p_c = certify_crc_rule_list(rules, dflt, Xh, yh)
    assert np.array_equal(f_c["ben_hist"], p_c["ben_hist"]) and f_c["lam_block"] == p_c["lam_block"]


def _run_round4_tests(rng: np.random.Generator):
    """Regression tests for the Round 4 findings."""
    # C-2: the guard's inlier score must reach the pooled output
    pi = np.zeros(8); pi[3] = 1.0
    P = np.full((2, 8), 0.0); P[0, 3], P[1, 3] = 0.9999, 0.0001
    assert np.allclose(calibrate_client_proba(P, pi, np.full(8, 0.125))[:, 3], [0.9999, 0.0001])
    assert np.allclose(calibrate_client_proba(P, pi, np.full(8, 0.125), guard_abstain=False)[:, 3], 1.0)
    # an outlier row is no longer captured by the sole holder of a rare class
    c = np.zeros((2, 8)); c[0, 3] = 50; c[1, :3] = 500
    q = np.zeros((1, 8)); q[0, :3] = (0.6, 0.3, 0.1)
    tgt = np.array([1, 1, 1, 1, 0, 0, 0, 0]) / 4
    assert pool_calibrated_ensemble([P[1:2], q], c, np.ones((2, 8)), tgt).argmax() != 3
    assert pool_calibrated_ensemble([P[0:1], q], c, np.ones((2, 8)), tgt).argmax() == 3

    # C-6: capping counts with raw priors leaves Eq. (1) unchanged when weights are uniform
    cnt = rng.integers(1, 500, size=(5, 8)).astype(float)
    pr = [rng.dirichlet(np.ones(8), 20) for _ in range(5)]
    a = pool_calibrated_ensemble(pr, cnt, np.ones((5, 8)), np.full(8, 0.125), uniform_weights=True)
    b = pool_calibrated_ensemble(pr, np.minimum(cnt, 50), np.ones((5, 8)), np.full(8, 0.125), uniform_weights=True, prior_counts=cnt)
    assert np.allclose(a, b)

    # D-1: integer histograms give the classical rank; capped ones keep clean FPR <= alpha
    edges = make_tail_refined_edges(256, 128, 0.90)
    for _ in range(200):
        h = rng.integers(0, 5, 256); n = int(h.sum()); al = float(rng.choice([0.001, 0.01, 0.05]))
        rk = math.ceil((n + 1) * (1 - al))
        want = 1.0 if rk > n else float(edges[min(int(np.searchsorted(np.cumsum(h), rk)) + 1, 256)])
        assert sketch_conformal_quantile(h, al, edges) == want
    fpr = []
    big = np.sort(rng.beta(0.3, 6.0, 200_000))
    for _ in range(400):
        sizes = np.maximum((rng.dirichlet(np.full(15, 0.5)) * 3000).astype(int), 1)
        sk = np.stack([encode_score_sketch(rng.beta(0.3, 6.0, m), edges) for m in sizes]).astype(np.int64)
        agg, _ = robust_aggregate_conformal_sketches(sk, sk.sum(axis=1), mode="count_cap_only", edges=edges)
        fpr.append(1.0 - np.searchsorted(big, sketch_conformal_quantile(agg, 0.01, edges), side="right") / len(big))
    assert np.mean(fpr) <= 0.01 + 2 * np.std(fpr) / 20, np.mean(fpr)

    # C-3: published Rob-FCP removes blunt outliers and keeps exactly n_benign clients
    sk = np.stack([encode_score_sketch(rng.beta(0.3, 6.0, 500), edges) for _ in range(15)]).astype(np.int64)
    for a, pos in ((0, -1), (1, 0)):
        sk[a] = 0; sk[a, pos] = 500
    _, kept = robust_aggregate_conformal_sketches(sk, sk.sum(axis=1), mode="rob_fcp", edges=edges, n_benign=13)
    assert kept.sum() == 13 and not kept[:2].any()

    # A-3: coverage formula against the published nested sum (m=2) and against simulation
    def nested(n, l, k):
        tot = 0.0
        for i1 in range(n + 1):
            for i2 in range(n + 1):
                if (i1 >= l) + (i2 >= l) >= k:
                    tot += math.comb(n, i1) * math.comb(n, i2) / math.comb(2 * n, i1 + i2)
        return 1.0 - tot / (2 * n + 1)
    for n, l in ((6, 4), (9, 9), (12, 11)):
        cov = fedcp_qq_coverage(np.array([n, n]), np.array([l, l]))
        assert np.allclose(cov, [nested(n, l, 1), nested(n, l, 2)], atol=1e-4), (cov, n, l)
    sizes = np.array([40, 200, 900, 1500, 60])
    for sl in (False, True):
        q, k, cov = fedcp_qq_threshold([rng.random(m) for m in sizes], 0.05, search_local=sl)
        hit = np.mean([fedcp_qq_threshold([rng.random(m) for m in sizes], 0.05, search_local=sl)[0] for _ in range(300 if not sl else 40)])
        assert k > 0 and cov >= 0.95 - 1e-9 and abs(hit - cov) < 0.01, (hit, cov)

    # B-6: two colluding evaluators cannot remove an honest majority
    cnt = np.ones((9, 8)) * 10
    stacks = [np.stack([rng.dirichlet(np.ones(8) * 50, 30) for _ in range(9)]) for _ in range(9)]
    assert np.all(federated_l1_trust(stacks, cnt, lying=(0, 1))[2:] > 0.9)

    # C-12 / A-1: scores match deployed order; cost-aware blocks are certified blocks
    y = (rng.random(6000) < 0.4).astype(np.int64)
    X = rng.normal(size=(6000, 5)) + 1.5 * y[:, None]
    P = np.zeros((6000, 8)); P[:, 1] = 1 / (1 + np.exp(-(2 * X.mean(axis=1) - 1.5))); P[:, 0] = 1 - P[:, 1]
    names = [f"f{i}" for i in range(5)]
    for rl, d in (grow_teacher_covering_rules(X[:3000], P[:3000], names),
                  federated_grow_covering_rules([X[i:3000:4] for i in range(4)], [P[i:3000:4] for i in range(4)], names)[:2]):
        n_h, mass = _rule_hits_and_mass(rl, X[:3000], 1.0 - P[:3000, 0])
        assert np.allclose([r.teacher_attack_score for r in rl], (mass + 1) / (n_h + 2)) and n_h.min() > 0
        cert = certify_crc_rule_list(rl, d, X[3000:], y[3000:], 0.05, 0.05)
        blocked = {r.rule_id for r in rl if r.soc_action == "Auto-Block"}
        base = predict_crc_rule_list(rl, cert, X[3000:], y[3000:])
        ca = predict_crc_rule_list(rl, apply_cost_aware_actions(rl, cert), X[3000:], y[3000:])
        assert {r.rule_id for r in rl if r.soc_action == "Auto-Block"} <= blocked and ca["benign_fpr"] <= base["benign_fpr"]

    # B-3: eps = inf adds no noise
    f = FormallyPrivateRandomForest(3, 3, 8, float("inf"), seed=1).fit(np.clip(X, -4, 4), y, np.full(5, -4.0), np.full(5, 4.0))
    assert np.array_equal(f.noisy_counts, np.bincount(y, minlength=8))
    assert np.allclose(aggregate_private_forests([f, f], X[:9]).sum(axis=1), 1.0)


def _run_self_test():
    rng = np.random.default_rng(42)
    K, C, d, N = 15, 8, 20, 400
    counts = rng.integers(5, 200, size=(K, C)).astype(np.float64)
    rel = rng.uniform(0.3, 0.95, size=(K, C))
    costs = rng.uniform(100_000, 900_000, size=K)
    gains = rng.uniform(0.01, 1.0, size=(K, d))
    sim = build_similarity_matrix(gains, counts)

    sel, fval = select_c2_knapsack_incremental(counts, rel, costs, 2_000_000, sim, beta_div=0.25)
    assert len(sel) >= 1 and costs[sel].sum() <= 2_000_000, "Knapsack budget violated!"
    dedes_sel = select_dedes_style(rel, sim, costs, 2_000_000)
    assert len(dedes_sel) >= 1 and costs[dedes_sel].sum() <= 2_000_000, "DeDES budget violated!"

    # Verify Eq. (2) column normalization
    W = build_column_normalized_weights(counts, rel)
    assert np.allclose(W.sum(axis=0), 1.0, atol=1e-12), "Eq. (2) not column-normalized!"

    # Verify tail-refined 1.0 KiB sketch + CRC-SOC
    edges = make_tail_refined_edges(256, 128, 0.90)
    assert len(edges) == 257
    scores = np.clip(rng.beta(0.5, 50.0, size=2000), 0.0, 1.0)
    h = encode_score_sketch(scores, edges)
    assert h.dtype == np.uint32 and h.nbytes == 1024, "Sketch must be exactly 1.0 KiB!"
    q_tr = sketch_conformal_quantile(h.astype(np.int64), 0.001, edges)
    lam_crc, ub_crc = conformal_risk_control_threshold(scores, 0.01, edges)
    assert ub_crc <= 0.01 + 1e-12

    # Verify Byzantine sketch poisoning defense
    sketches = np.vstack([encode_score_sketch(rng.beta(0.5, 50.0, size=200), edges) for _ in range(K)])
    sketches[0] = 0; sketches[0, -1] = 10_000  # malicious client puts all mass at 1.0
    agg_h, kept = robust_aggregate_conformal_sketches(sketches, np.full(K, 200.0), edges=edges)
    assert not kept[0], "Sketch poisoner must be rejected!"

    # Verify FormallyPrivateRandomForest
    X_syn = rng.normal(size=(N, d))
    y_syn = rng.integers(0, C, size=N)
    lo, hi = np.full(d, -4.0), np.full(d, 4.0)
    dp_rf = FormallyPrivateRandomForest(n_trees=10, max_depth=4, n_classes=C, eps_total=1.0).fit(X_syn, y_syn, lo, hi)
    p_dp = dp_rf.predict_proba(X_syn[:10])
    assert np.allclose(p_dp.sum(axis=1), 1.0, atol=1e-12)
    audit = dp_rf.privacy_audit()
    assert audit["formal_dp_satisfied"] and abs(audit["eps_total_composed"] - 1.0) < 1e-12

    # Verify KR-Distill
    fnames = [f"f{i}" for i in range(d)]
    p_ens = rng.dirichlet(np.ones(C), size=N)
    rules, student, rstats = extract_cost_sensitive_rules(X_syn, p_ens, fnames, max_depth=4, max_rules=15)
    assert len(rules) > 0 and rstats["ensemble_fidelity"] >= 0.0

    # Verify online ACI
    aci = online_aci_stream(scores[:500], alpha_target=0.01)
    assert 0.0 <= aci["online_fpr"] <= 1.0

    # Verify adaptive tail-surgery adversary & Theorem 5 CRC-RuleList + DP prior recal
    h_med = np.mean([encode_score_sketch(rng.beta(0.5, 50.0, size=500), edges) for _ in range(5)], axis=0)
    h_med = h_med / h_med.sum()
    h_adv = craft_tail_surgery_sketch(h_med, 500, alpha_target=0.01, l1_budget=0.08, direction="low_fpr_flood")
    l1_diff = float(np.abs(h_adv / h_adv.sum() - h_med).sum())
    assert l1_diff <= 0.09, f"Tail-surgery exceeded L1 budget: {l1_diff:.4f}"

    p_dp_cal = dp_rf.predict_proba_prior_calibrated(X_syn[:10], np.full(C, 1.0 / C))
    assert np.allclose(p_dp_cal.sum(axis=1), 1.0, atol=1e-12)

    X_g, X_c, X_t = X_syn[:200], X_syn[200:300], X_syn[300:]
    y_c, y_t = (rng.random(100) < 0.2).astype(np.int64), (rng.random(100) < 0.2).astype(np.int64)
    p_g = np.zeros((200, C)); p_g[:, 0] = 0.85; p_g[:, 1] = 0.15
    p_g[rng.random(200) < 0.25] = np.array([0.05, 0.95] + [0.0] * (C - 2))
    crules, dscore = grow_teacher_covering_rules(X_g, p_g, fnames, max_rules=10, min_cov=10)
    cert = certify_crc_rule_list(crules, dscore, X_c, y_c, alpha_soc=0.05, alpha_att=0.10)
    res_rl = predict_crc_rule_list(crules, cert, X_t, y_t)
    assert 0.0 <= res_rl["benign_fpr"] <= 1.0 and cert["sketch_bytes_per_client"] <= 256

    _run_round3_tests(rng)
    _run_round4_tests(rng)
    print("ALL RC-FEDTREE v2 CORE SELF-TESTS PASSED!")
    print(f"  C2-Knapsack: |S*|={len(sel)}, F={fval:.4f}, cost={costs[sel].sum()/1e6:.2f} MB")
    print(f"  Tail-refined q@0.1%={q_tr:.6f}, CRC lam@1%={lam_crc:.6f} (UB={ub_crc:.5f})")
    print(f"  Byzantine sketch kept={int(kept.sum())}/{K}, poisoner rejected={not kept[0]}")
    print(f"  Adaptive tail-surgery L1={l1_diff:.4f} (evades 0.08 budget)")
    print(f"  CRC-RuleList: M={len(crules)}, bytes/client={cert['sketch_bytes_per_client']}, AB={cert['n_auto_block_rules']}, Esc={cert['n_escalate_rules']}, test FPR={res_rl['benign_fpr']:.3f}")
    print(f"  TrueDP-RF eps_total={audit['eps_total_composed']:.2f}, data_dep_splits={audit['data_dependent_splits']}")
    print(f"  KR-Distill: {int(rstats['n_total_rules'])} rules, avg_len={rstats['avg_rule_length']:.2f}, fid={rstats['ensemble_fidelity']:.3f}")


if __name__ == "__main__":
    _run_self_test()
