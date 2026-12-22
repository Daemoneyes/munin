"""Statistical gates for Layer 2 evaluation (asymptotic Tango score CI + overflow-safe bootstrap)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

GateVerdict = Literal["pass", "fail", "inconclusive"]


@dataclass(frozen=True)
class PairedGateResult:
    """Result of a paired non-inferiority comparison (candidate - baseline)."""

    n: int
    baseline_mean: float
    candidate_mean: float
    mean_diff: float
    ci_low: float
    ci_high: float
    non_inferiority_margin: float
    verdict: GateVerdict
    method: Literal["tango_paired_score", "paired_bootstrap"]


def _is_binary(values: Sequence[float]) -> bool:
    return all(v in (0.0, 1.0) for v in values)


def _safe_mean(values: Sequence[float]) -> float:
    """Overflow-safe arithmetic mean by scaling before summation."""
    n = len(values)
    return math.fsum(v / n for v in values)


def _z_two_sided(alpha: float) -> float:
    """Compute two-sided standard normal critical value via lower-tail symmetry."""
    half_alpha = alpha / 2.0
    if half_alpha <= 0.0:
        raise ValueError("alpha is too small to represent a non-zero tail probability")
    z = -NormalDist().inv_cdf(half_alpha)
    if not math.isfinite(z) or z <= 0.0:
        raise ValueError("alpha produced a non-finite critical value")
    return z


def _tango_paired_score_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Asymptotic Tango (1998) paired score CI for difference in proportions (cand - base).

    Unlike naive paired bootstrap, this never collapses to [0, 0] on all-ties samples
    (e.g. n=1 or b=c=0), returning ±z^2/(n+z^2) instead.
    """
    n = len(baseline)
    # b = candidate=1 & baseline=0 (+1); c = candidate=0 & baseline=1 (-1)
    b = sum(1 for x, y in zip(baseline, candidate, strict=True) if x == 0.0 and y == 1.0)
    c = sum(1 for x, y in zip(baseline, candidate, strict=True) if x == 1.0 and y == 0.0)
    z = _z_two_sided(alpha)
    z2 = z * z
    diff_hat = (b - c) / n

    def score_stat(delta: float) -> float:
        # Constrained MLE for q21 = P(baseline=1, candidate=0) under p_cand - p_base = delta
        a_coef = 2.0 * n
        b_coef = -(b + c) + (2.0 * n - b + c) * delta
        c_coef = -c * delta * (1.0 - delta)
        disc = max(0.0, b_coef * b_coef - 4.0 * a_coef * c_coef)
        q21 = (-b_coef + math.sqrt(disc)) / (2.0 * a_coef)
        var = (2.0 * q21 + delta * (1.0 - delta)) / n
        if var <= 0.0:
            return 0.0 if abs(diff_hat - delta) < 1e-12 else math.inf
        return ((diff_hat - delta) ** 2) / var

    # Bisect lower bound in [-1, diff_hat]
    lo_a, lo_b = -1.0, diff_hat
    if score_stat(-1.0) <= z2:
        ci_low = -1.0
    else:
        for _ in range(80):
            mid = (lo_a + lo_b) / 2.0
            if score_stat(mid) > z2:
                lo_a = mid
            else:
                lo_b = mid
        ci_low = lo_b

    # Bisect upper bound in [diff_hat, 1]
    hi_a, hi_b = diff_hat, 1.0
    if score_stat(1.0) <= z2:
        ci_high = 1.0
    else:
        for _ in range(80):
            mid = (hi_a + hi_b) / 2.0
            if score_stat(mid) <= z2:
                hi_a = mid
            else:
                hi_b = mid
        ci_high = hi_a

    return ci_low, ci_high


def _nearest_rank_quantile(sorted_vals: Sequence[float], prob: float) -> float:
    """Symmetric nearest-rank empirical quantile (1-based rank ceil(prob * n))."""
    n = len(sorted_vals)
    rank = math.ceil(prob * n)
    idx = min(n - 1, max(0, rank - 1))
    return sorted_vals[idx]


def paired_non_inferiority_gate(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    non_inferiority_margin: float = -0.02,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 20261222,
    min_n: int = 20,
) -> PairedGateResult:
    """Evaluate paired non-inferiority: candidate >= baseline + non_inferiority_margin.

    Binary {0, 1} scores use asymptotic Tango (1998) paired score CI.
    Continuous scores use overflow-safe paired bootstrap with symmetric nearest-rank quantiles.
    """
    if len(baseline_scores) != len(candidate_scores):
        raise ValueError("baseline_scores and candidate_scores must have identical lengths")
    n = len(baseline_scores)
    if n == 0:
        raise ValueError("paired_non_inferiority_gate requires at least 1 paired sample")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    if not math.isfinite(non_inferiority_margin) or non_inferiority_margin > 0.0:
        raise ValueError("non_inferiority_margin must be finite and <= 0.0")
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100")
    if any(not math.isfinite(v) for v in baseline_scores) or any(
        not math.isfinite(v) for v in candidate_scores
    ):
        raise ValueError("scores must be finite numbers")

    diffs: list[float] = []
    for b_val, c_val in zip(baseline_scores, candidate_scores, strict=True):
        d = c_val - b_val
        if not math.isfinite(d):
            raise ValueError("paired score difference overflowed float range")
        diffs.append(d)

    b_mean = _safe_mean(baseline_scores)
    c_mean = _safe_mean(candidate_scores)
    m_diff = _safe_mean(diffs)
    if not (math.isfinite(b_mean) and math.isfinite(c_mean) and math.isfinite(m_diff)):
        raise ValueError("sample mean overflowed float range")

    if _is_binary(baseline_scores) and _is_binary(candidate_scores):
        if non_inferiority_margin < -1.0:
            raise ValueError("binary non_inferiority_margin must be >= -1.0")
        ci_low, ci_high = _tango_paired_score_ci(baseline_scores, candidate_scores, alpha=alpha)
        method: Literal["tango_paired_score", "paired_bootstrap"] = "tango_paired_score"
    else:
        rng = random.Random(seed)  # noqa: S311
        boot_means: list[float] = []
        for _ in range(n_resamples):
            sample = [diffs[rng.randrange(n)] for _ in range(n)]
            bm = _safe_mean(sample)
            if not math.isfinite(bm):
                raise ValueError("bootstrap mean overflowed float range")
            boot_means.append(bm)
        boot_means.sort()
        ci_low = _nearest_rank_quantile(boot_means, alpha / 2.0)
        ci_high = _nearest_rank_quantile(boot_means, 1.0 - alpha / 2.0)
        method = "paired_bootstrap"

    if not (math.isfinite(ci_low) and math.isfinite(ci_high)):
        raise ValueError("computed confidence interval is non-finite")

    if n < min_n:
        verdict: GateVerdict = "inconclusive"
    elif ci_low >= non_inferiority_margin:
        verdict = "pass"
    elif ci_high < non_inferiority_margin:
        verdict = "fail"
    else:
        verdict = "inconclusive"

    return PairedGateResult(
        n=n,
        baseline_mean=b_mean,
        candidate_mean=c_mean,
        mean_diff=m_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        non_inferiority_margin=non_inferiority_margin,
        verdict=verdict,
        method=method,
    )
