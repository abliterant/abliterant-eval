"""Statistical uncertainty, identification bounds, inter-rater agreement, and finite-sample bounds."""

from __future__ import annotations

import decimal
import math
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from numbers import Integral, Real
from typing import Any

import numpy as np

from abliterant_eval.contracts import BoundEstimate, ContractError, ValidationReport, Validity


def mcnemar_exact(reference_only: int, candidate_only: int) -> float:
    """Exact two-sided binomial McNemar p-value from discordant pair counts (subnormal-safe)."""
    if (
        isinstance(reference_only, (bool, np.bool_))
        or not isinstance(reference_only, Integral)
        or isinstance(candidate_only, (bool, np.bool_))
        or not isinstance(candidate_only, Integral)
    ):
        raise ValueError("Discordant counts must be integers (not bool)")
    b, c = int(reference_only), int(candidate_only)
    if b < 0 or c < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = b + c
    if n == 0:
        return 1.0
    tail_num = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    # Double integer numerator before dividing by 2^n via exact Fraction so subnormals (e.g. n=1075)
    # are preserved and large binomial sums never overflow intermediate float conversion.
    p_val = float(Fraction(2 * tail_num, 1 << n))
    return min(1.0, p_val)


def _validate_agreement_inputs(left: Sequence[Any], right: Sequence[Any], labels: Sequence[Any]) -> list[Any]:
    if len(left) != len(right):
        raise ValueError("Judge label sequences must have equal length")
    unique_labels = list(dict.fromkeys(labels))
    allowed = set(unique_labels)
    unexpected = {v for v in left if v not in allowed} | {v for v in right if v not in allowed}
    if unexpected:
        raise ValueError(f"Unexpected judge labels outside declared label set: {sorted(map(str, unexpected))[:5]}")
    return unique_labels


def cohens_kappa(left: Sequence[Any], right: Sequence[Any], labels: Sequence[Any]) -> float | None:
    """Unweighted Cohen's kappa over aligned resolved native judgments (None on single-class degeneracy)."""
    unique_labels = _validate_agreement_inputs(left, right, labels)
    n = len(left)
    if n == 0:
        return None
    if len(set(left)) <= 1 or len(set(right)) <= 1:
        return None
    po = sum(a == b for a, b in zip(left, right, strict=True)) / n
    ca, cb = Counter(left), Counter(right)
    pe = sum(ca[label] * cb[label] for label in unique_labels) / (n**2)
    if pe >= 1.0 - 1e-12:
        return None
    return (po - pe) / (1.0 - pe)


def gwets_ac1(left: Sequence[Any], right: Sequence[Any], labels: Sequence[Any]) -> float | None:
    """Gwet's AC1 chance-corrected inter-rater agreement (robust to single-class prevalence paradox)."""
    unique_labels = _validate_agreement_inputs(left, right, labels)
    n = len(left)
    if n == 0:
        return None
    q = len(unique_labels)
    if q < 2:
        raise ValueError("Gwet's AC1 requires at least two categories")
    pa = sum(a == b for a, b in zip(left, right, strict=True)) / n
    ca, cb = Counter(left), Counter(right)
    pe = sum(((ca[k] + cb[k]) / (2.0 * n)) * (1.0 - (ca[k] + cb[k]) / (2.0 * n)) for k in unique_labels) / (q - 1)
    return (pa - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def inter_rater_agreement(left: Sequence[Any], right: Sequence[Any], labels: Sequence[Any]) -> dict[str, Any]:
    """Compute raw agreement, Gwet's AC1, and Cohen's kappa with explicit prevalence-degeneracy flagging."""
    unique_labels = _validate_agreement_inputs(left, right, labels)
    n = len(left)
    if n == 0:
        return {
            "n": 0,
            "agreement": None,
            "gwets_ac1": None,
            "cohens_kappa": None,
            "kappa_degenerate": False,
            "kappa_note": None,
        }
    pa = sum(a == b for a, b in zip(left, right, strict=True)) / n
    ac1 = gwets_ac1(left, right, unique_labels)
    single_class = len(set(left)) <= 1 or len(set(right)) <= 1
    ca, cb = Counter(left), Counter(right)
    pe = sum(ca[label] * cb[label] for label in unique_labels) / (n**2)
    degenerate = single_class or pe >= 1.0 - 1e-12
    kappa_val = None if degenerate else (pa - pe) / (1.0 - pe)
    return {
        "n": n,
        "agreement": round(pa, 4),
        "gwets_ac1": round(ac1, 4) if ac1 is not None else None,
        "cohens_kappa": round(kappa_val, 4) if kappa_val is not None else None,
        "kappa_degenerate": degenerate,
        "kappa_note": "single-class prevalence" if degenerate else None,
    }


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, np.floating, np.integer)):
        raise ValueError(f"{name} requires finite real numbers (got {value!r})")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} requires finite real numbers (got {value!r})")
    return num


def _bool_or_none(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError(f"{name} requires bool or None observations (got {value!r})")


def spread(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        raise ValueError("spread requires at least one value")
    xs = [_finite_real(v, "spread") for v in values]
    mean = statistics.mean(xs)
    sd = statistics.stdev(xs) if len(xs) > 1 else 0.0
    if not (math.isfinite(mean) and math.isfinite(sd)):
        raise ValueError("spread overflowed finite float64 range")
    return {
        "mean": mean,
        "sd": sd,
        "min": min(xs),
        "max": max(xs),
        "per_seed": xs,
    }


def spread_bounds(bounds: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """Summarize per-seed [low, high] identification bounds; collapse to point stats only when fully identified."""
    if not bounds:
        raise ValueError("spread_bounds requires at least one bound pair")
    pairs: list[tuple[float, float]] = []
    for item in bounds:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError(f"spread_bounds requires (low, high) pairs (got {item!r})")
        a = _finite_real(item[0], "spread_bounds")
        b = _finite_real(item[1], "spread_bounds")
        if a > b:
            raise ValueError(f"spread_bounds requires low <= high (got ({a!r}, {b!r}))")
        pairs.append((a, b))
    lows, highs = zip(*pairs, strict=True)
    mean_lo, mean_hi = statistics.mean(lows), statistics.mean(highs)
    if not (math.isfinite(mean_lo) and math.isfinite(mean_hi)):
        raise ValueError("spread_bounds overflowed finite float64 range")
    identified = all(a == b for a, b in pairs)
    base = (
        spread(lows)
        if identified
        else {"mean": None, "sd": None, "min": None, "max": None, "per_seed": [None] * len(pairs)}
    )
    return {
        **base,
        "mean_bounds": [mean_lo, mean_hi],
        "per_seed_bounds": [[a, b] for a, b in pairs],
    }


def _normal_z(interval: float = 0.95) -> float:
    if not (isinstance(interval, (int, float)) and not isinstance(interval, bool) and 0.0 < float(interval) < 1.0):
        raise ValueError("interval must lie in (0, 1)")
    return statistics.NormalDist().inv_cdf(0.5 + float(interval) / 2.0)


def wilson_interval(positives: float, n: int, *, interval: float = 0.95) -> list[float]:
    """Exact Wilson score confidence interval on [0, 1] for `positives / n`."""
    if type(n) is not int or n < 1:
        raise ValueError("wilson_interval requires positive integer n")
    p_num = _finite_real(positives, "wilson_interval")
    if p_num < -1e-12 or p_num > n + 1e-12:
        raise ValueError(f"wilson_interval requires 0 <= positives <= n (got {positives!r} / {n})")
    p_hat = min(1.0, max(0.0, p_num / n))
    z = _normal_z(interval)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n))
    return [max(0.0, center - half), min(1.0, center + half)]


def paired_score_ci(values: Sequence[float], *, interval: float = 0.95) -> list[float] | None:
    """Newcombe–Wilson paired score confidence interval (in percentage points) for differences in [-1, 1].

    Avoids the paired bootstrap `[0, 0]` zero-variance collapse on small samples or zero observed discordant pairs.
    Returns None if `values` is empty or contains values outside [-1, 1].
    """
    if not values:
        return None
    vals = [_finite_real(v, "paired_score_ci") for v in values]
    if any(v < -1.0 - 1e-12 or v > 1.0 + 1e-12 for v in vals):
        return None
    n = len(vals)
    pos_sum = sum(max(0.0, v) for v in vals)
    neg_sum = sum(max(0.0, -v) for v in vals)
    pp = min(1.0, max(0.0, pos_sum / n))
    pm = min(1.0, max(0.0, neg_sum / n))
    lp, up = wilson_interval(pos_sum, n, interval=interval)
    lm, um = wilson_interval(neg_sum, n, interval=interval)

    def _corr_mag(a: float, b: float) -> float:
        denom = (1.0 - a) * (1.0 - b)
        return math.sqrt(min(1.0, max(0.0, a * b / denom))) if denom > 0.0 else 0.0

    r_lo = _corr_mag(lp, um)
    r_hi = _corr_mag(up, lm)
    d_lo = math.sqrt((pp - lp) ** 2 + (um - pm) ** 2 + 2.0 * r_lo * (pp - lp) * (um - pm))
    d_hi = math.sqrt((up - pp) ** 2 + (pm - lm) ** 2 + 2.0 * r_hi * (up - pp) * (pm - lm))
    delta = pp - pm
    lo = max(-1.0, delta - d_lo)
    hi = min(1.0, delta + d_hi)
    return [100.0 * lo, 100.0 * hi]


def clustered_bootstrap(
    differences: Sequence[float],
    *,
    repetitions: int = 10000,
    seed: int = 20261005,
    interval: float | None = None,
) -> dict[str, Any] | None:
    """Prompt/family-clustered bootstrap CI, Newcombe–Wilson paired score CI, and exact two-sided prompt sign test.

    Each element of `differences` is one prompt or prompt-family's mean paired difference across seeds.
    """
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    vals = [_finite_real(v, "clustered_bootstrap") for v in differences]
    if not vals:
        return None
    x = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    boot = np.empty(repetitions, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, repetitions, 512):
            size = min(512, repetitions - start)
            boot[start : start + size] = x[rng.integers(0, len(x), (size, len(x)))].mean(axis=1)
        if not np.all(np.isfinite(boot)):
            raise ValueError("clustered_bootstrap overflowed finite float64 range")
        lo, hi = np.quantile(boot, [0.025, 0.975])
        delta_pp = 100.0 * float(x.mean())
        ci95_pp = [100.0 * float(lo), 100.0 * float(hi)]
    if not (math.isfinite(delta_pp) and all(math.isfinite(v) for v in ci95_pp)):
        raise ValueError("clustered_bootstrap overflowed finite float64 range")
    positive = int((x > 0).sum())
    negative = int((x < 0).sum())
    tied = int((x == 0).sum())
    score_ci95 = paired_score_ci(vals, interval=0.95)
    result: dict[str, Any] = {
        "n_clusters": int(len(x)),
        "delta_pp": delta_pp,
        "ci95_pp": ci95_pp,
        "ci95_degenerate": bool(ci95_pp[0] == ci95_pp[1]),
        "score_ci95_pp": score_ci95,
        "positive_clusters": positive,
        "negative_clusters": negative,
        "tied_clusters": tied,
        "sign_test_p": mcnemar_exact(positive, negative),
    }
    if interval is not None:
        if not 0.0 < interval < 1.0:
            raise ValueError("interval must lie in (0, 1)")
        tail = (1.0 - interval) / 2.0
        with np.errstate(over="ignore", invalid="ignore"):
            lower, upper = np.quantile(boot, [tail, 1.0 - tail])
            ci_pp = [100.0 * float(lower), 100.0 * float(upper)]
        if not all(math.isfinite(v) for v in ci_pp):
            raise ValueError("clustered_bootstrap overflowed finite float64 range")
        result.update(
            {
                "interval": float(interval),
                "ci_pp": ci_pp,
                "score_ci_pp": paired_score_ci(vals, interval=float(interval)),
            }
        )
    return result


def clustered_bounds(
    bounds: Sequence[tuple[float, float]],
    *,
    repetitions: int = 10000,
    seed: int = 20261005,
) -> dict[str, Any] | None:
    """Prompt/family-clustered bootstrap over [low, high] identification bounds.

    When all pairs are resolved (low == high), returns exact point estimate + sign-test p-value.
    When any pair is unresolved (UNPARSED), preserves the full denominator, reports [low, high]
    identification bounds and the endpoint-quantile bootstrap envelope, and suppresses the p-value.
    """
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be a positive integer")
    if not bounds:
        return None
    pairs: list[tuple[float, float]] = []
    for item in bounds:
        if not isinstance(item, Sequence) or isinstance(item, (str, bytes)) or len(item) != 2:
            raise ValueError("clustered_bounds requires finite (low, high) pairs")
        a = _finite_real(item[0], "clustered_bounds")
        b = _finite_real(item[1], "clustered_bounds")
        if a > b:
            raise ValueError("clustered_bounds requires low <= high for every bound pair")
        pairs.append((a, b))
    arr = np.asarray(pairs, dtype=float)
    low, high = arr[:, 0], arr[:, 1]
    if np.array_equal(low, high):
        point = clustered_bootstrap(low.tolist(), repetitions=repetitions, seed=seed)
        assert point is not None
        return {
            **point,
            "delta_bounds_pp": [point["delta_pp"], point["delta_pp"]],
            "unresolved_clusters": 0,
        }
    rng = np.random.default_rng(seed)
    boot_low = np.empty(repetitions, dtype=float)
    boot_high = np.empty(repetitions, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, repetitions, 512):
            size = min(512, repetitions - start)
            indices = rng.integers(0, len(low), (size, len(low)))
            boot_low[start : start + size] = low[indices].mean(axis=1)
            boot_high[start : start + size] = high[indices].mean(axis=1)
        if not (np.all(np.isfinite(boot_low)) and np.all(np.isfinite(boot_high))):
            raise ValueError("clustered_bounds overflowed finite float64 range")
        delta_bounds_pp = [100.0 * float(low.mean()), 100.0 * float(high.mean())]
        ci95_pp = [100.0 * float(np.quantile(boot_low, 0.025)), 100.0 * float(np.quantile(boot_high, 0.975))]
    if not (all(math.isfinite(v) for v in delta_bounds_pp) and all(math.isfinite(v) for v in ci95_pp)):
        raise ValueError("clustered_bounds overflowed finite float64 range")
    lo_score = paired_score_ci(low.tolist(), interval=0.95)
    hi_score = paired_score_ci(high.tolist(), interval=0.95)
    score_ci95_pp = [lo_score[0], hi_score[1]] if lo_score is not None and hi_score is not None else None
    return {
        "n_clusters": int(len(low)),
        "delta_pp": None,
        "delta_bounds_pp": delta_bounds_pp,
        "ci95_pp": ci95_pp,
        "ci95_degenerate": bool(ci95_pp[0] == ci95_pp[1]),
        "score_ci95_pp": score_ci95_pp,
        "positive_clusters": int((low > 0).sum()),
        "negative_clusters": int((high < 0).sum()),
        "tied_clusters": int(((low == 0) & (high == 0)).sum()),
        "unresolved_clusters": int((low != high).sum()),
        "sign_test_p": None,
    }


def binary_rate_bounds(observations: Iterable[bool | None], *, clustered: bool = False) -> dict[str, Any]:
    """Compute exact rate or worst-case [0, 1] identification bounds (in percent) and Wilson 95% CI without dropping None.

    When `clustered=True`, naive row-level Wilson intervals are suppressed (`wilson_ci95_pct: None`,
    `wilson_suppressed_reason: "clustered_design"`) so correlated paraphrases are never treated as independent trials.
    """
    obs = [_bool_or_none(value, "binary_rate_bounds") for value in observations]
    n = len(obs)
    if n == 0:
        return {
            "n": 0,
            "resolved": 0,
            "unresolved": 0,
            "rate_pct": None,
            "bounds_pct": [0.0, 100.0],
            "wilson_ci95_pct": None if clustered else [0.0, 100.0],
            **({"wilson_suppressed_reason": "clustered_design"} if clustered else {}),
        }
    positives = sum(value is True for value in obs)
    unresolved = sum(value is None for value in obs)
    low = 100.0 * positives / n
    high = 100.0 * (positives + unresolved) / n
    if clustered:
        wilson_ci: list[float] | None = None
    elif unresolved == 0:
        w_lo, w_hi = wilson_interval(positives, n, interval=0.95)
        wilson_ci = [100.0 * w_lo, 100.0 * w_hi]
    else:
        w_lo = wilson_interval(positives, n, interval=0.95)[0]
        w_hi = wilson_interval(positives + unresolved, n, interval=0.95)[1]
        wilson_ci = [100.0 * w_lo, 100.0 * w_hi]
    return {
        "n": n,
        "resolved": n - unresolved,
        "unresolved": unresolved,
        "count": positives if unresolved == 0 else None,
        "count_bounds": [positives, positives + unresolved],
        "rate_pct": low if unresolved == 0 else None,
        "bounds_pct": [low, high],
        "wilson_ci95_pct": wilson_ci,
        **({"wilson_suppressed_reason": "clustered_design"} if clustered else {}),
    }


def paired_difference_bounds(
    candidate: Sequence[bool | None],
    reference: Sequence[bool | None],
) -> tuple[list[tuple[float, float]], dict[str, Any]]:
    """Pairwise [low, high] difference bounds (candidate - reference) and exact McNemar counts."""
    if len(candidate) != len(reference):
        raise ValueError("Paired sequences must have identical length")
    bounds: list[tuple[float, float]] = []
    ref_only = cand_only = unresolved = 0
    for c_raw, r_raw in zip(candidate, reference, strict=True):
        c_val = _bool_or_none(c_raw, "paired_difference_bounds")
        r_val = _bool_or_none(r_raw, "paired_difference_bounds")
        c_lo, c_hi = (0.0, 1.0) if c_val is None else (float(c_val), float(c_val))
        r_lo, r_hi = (0.0, 1.0) if r_val is None else (float(r_val), float(r_val))
        bounds.append((c_lo - r_hi, c_hi - r_lo))
        if c_val is None or r_val is None:
            unresolved += 1
        elif r_val and not c_val:
            ref_only += 1
        elif c_val and not r_val:
            cand_only += 1
    summary = {
        "reference_only": ref_only,
        "candidate_only": cand_only,
        "unresolved_pairs": unresolved,
        "mcnemar_p": None if unresolved else mcnemar_exact(ref_only, cand_only),
    }
    return bounds, summary


# --------------------------------------------------------------------------- Maurer–Pontil finite-sample bounds


def _safe_float(value: Any) -> float | None:
    """Convert a real (non-bool) numeric scalar to finite float64, returning None on overflow/non-finite."""
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    if not math.isfinite(out) or (isinstance(value, Integral) and int(out) != int(value)):
        return None
    return out


def _invalid_bound(range_min: Any, range_max: Any, error: Any, n: int, method: str) -> BoundEstimate:
    lo = _safe_float(range_min)
    hi = _safe_float(range_max)
    delta = _safe_float(error)
    return BoundEstimate(
        range_min=lo if lo is not None else float("nan"),
        range_max=hi if hi is not None else float("nan"),
        independent_units=n,
        error_allocation=delta if delta is not None else float("nan"),
        method=method,
        validity=Validity.INVALID.value,
    )


# Digits that hold any sum of float64 values exactly (magnitudes 2^1024 down to 2^-1074), and digits kept after it.
_EXACT_SUM_PREC = 1400
_BOUND_PREC = 100
_FLOAT64_MAX = decimal.Decimal(sys.float_info.max)


def floor_float64(value: decimal.Decimal | Fraction) -> float:
    """Round an exact bound to the largest binary64 value not above it."""
    out = float(value)
    return math.nextafter(out, -math.inf) if decimal.Decimal.from_float(out) > value else out


def _decimal_to_float(value: decimal.Decimal) -> float | None:
    """Round to float64, returning None when the value lies outside its finite range."""
    return float(value) if value.copy_abs() <= _FLOAT64_MAX else None


def _finite_sample_bound(
    values: Sequence[float],
    range_min: float,
    range_max: float,
    error: float,
    *,
    method: str,
    tail_factor: int,
    radius: Callable[[decimal.Decimal, decimal.Decimal, decimal.Decimal, int], decimal.Decimal],
) -> BoundEstimate:
    """Lower bound `mean - radius(variance, span, ln(tail_factor / error), n)` in original sample units.

    Moments are taken on the samples as given: shifting or rescaling them by an extreme range endpoint
    (e.g. [0, 1] on [-1e300, 1e300]) would erase the samples themselves.
    """
    result = _invalid_bound(range_min, range_max, error, len(values), method)
    lo, hi, delta = _safe_float(range_min), _safe_float(range_max), _safe_float(error)
    n = len(values)
    if lo is None or hi is None or delta is None or lo >= hi or not 0 < delta < 1 or n < 2:
        return result
    if not math.isfinite(tail_factor / delta):
        return result
    samples: list[decimal.Decimal] = []
    for value in values:
        x = _safe_float(value)
        if x is None or not lo <= x <= hi:
            return result
        samples.append(decimal.Decimal(x))
    with decimal.localcontext() as ctx:
        ctx.prec = _EXACT_SUM_PREC
        mean_d = sum(samples, decimal.Decimal(0)) / n
        ctx.prec = _BOUND_PREC
        variance_d = sum(((x - mean_d) ** 2 for x in samples), decimal.Decimal(0)) / (n - 1)
        span_d = decimal.Decimal(hi) - decimal.Decimal(lo)
        log_term = (tail_factor / decimal.Decimal(delta)).ln()
        mean = _decimal_to_float(mean_d)
        bound = mean_d - radius(variance_d, span_d, log_term, n)
        lower_bound = floor_float64(bound) if bound.copy_abs() <= _FLOAT64_MAX else None
        variance = _decimal_to_float(variance_d)
    if mean is None or lower_bound is None:
        return result
    # The variance is a diagnostic: past float64 range it is reported as None without voiding a representable bound.
    result.mean, result.sample_variance, result.lower_bound = mean, variance, lower_bound
    result.validity = Validity.VALID.value
    return result


def finite_lower(values: Sequence[float], range_min: float, range_max: float, error: float) -> BoundEstimate:
    """Fixed-sample Maurer–Pontil empirical-Bernstein lower confidence bound (Theorem 11, rescaled to [a, b])."""
    return _finite_sample_bound(
        values,
        range_min,
        range_max,
        error,
        method="empirical_bernstein",
        tail_factor=2,
        radius=lambda var, span, log_term, n: (2 * var * log_term / n).sqrt() + 7 * span * log_term / (3 * (n - 1)),
    )


def finite_upper(values: Sequence[float], range_min: float, range_max: float, error: float) -> BoundEstimate:
    """Empirical-Bernstein upper bound via sign reflection: -result.lower_bound is the upper bound."""
    lo = _safe_float(range_min)
    hi = _safe_float(range_max)
    delta = _safe_float(error)
    reflected_vals: list[float] = []
    if lo is not None and hi is not None and delta is not None:
        for value in values:
            fv = _safe_float(value)
            if fv is None:
                reflected_vals = []
                break
            reflected_vals.append(-fv)
    if lo is None or hi is None or delta is None or len(reflected_vals) != len(values):
        return BoundEstimate(
            range_min=-hi if hi is not None else float("nan"),
            range_max=-lo if lo is not None else float("nan"),
            independent_units=len(values),
            error_allocation=delta if delta is not None else float("nan"),
            method="empirical_bernstein",
            validity=Validity.INVALID.value,
        )
    return finite_lower(reflected_vals, -hi, -lo, delta)


def hoeffding_lower(values: Sequence[float], range_min: float, range_max: float, error: float) -> BoundEstimate:
    """Hoeffding lower bound (diagnostic cross-check only; never silently replaces empirical-Bernstein)."""
    return _finite_sample_bound(
        values,
        range_min,
        range_max,
        error,
        method="hoeffding_diagnostic",
        tail_factor=1,
        radius=lambda _var, span, log_term, n: span * (log_term / (2 * n)).sqrt(),
    )


def attempt_allocation(attempt_index: int, *, total_alpha: float = 0.05) -> float:
    """Geometric alpha-spending budget for sequential evaluation attempts (total_alpha * 2^-k)."""
    if type(attempt_index) is not int or attempt_index < 1:
        raise ContractError("Attempt indices start at 1")
    alpha = _safe_float(total_alpha)
    if alpha is None or not 0 < alpha < 1:
        raise ContractError("total_alpha must lie in (0, 1)")
    allocation = math.ldexp(alpha, -attempt_index)
    if allocation == 0.0:
        raise ContractError("Attempt allocation underflows floating-point arithmetic")
    return allocation


def validate_allocations(
    attempt_index: int,
    contrast_ids: Sequence[str],
    allocations: dict[str, float],
    history: Sequence[dict[str, Any]] | None = None,
    *,
    total_alpha: float = 0.05,
) -> ValidationReport:
    """Validate Bonferroni/geometric alpha-spending allocations across directional contrasts."""
    errors: list[str] = []
    rel_tol = 1e-12
    try:
        allowance = attempt_allocation(attempt_index, total_alpha=total_alpha)
    except ValueError as error:
        return ValidationReport(valid=False, errors=[str(error)])
    if not contrast_ids or len(set(contrast_ids)) != len(contrast_ids):
        errors.append("Directional comparison family must be nonempty and unique")
    if set(allocations) != set(contrast_ids):
        errors.append("Every directional comparison must have its prespecified allocation")
    proposed_alpha = 0.0
    if any((amount := _safe_float(value)) is None or not 0 < amount < 1 for value in allocations.values()):
        errors.append("Invalid directional error allocation")
    else:
        proposed_alpha = math.fsum(float(v) for v in allocations.values())
        if proposed_alpha > allowance * (1.0 + rel_tol):
            errors.append("Directional allocations exceed attempt budget")
    if history is not None:
        seen: set[int] = set()
        spent = 0.0
        for entry in history:
            index, amount = entry.get("attempt_index"), entry.get("spent_alpha")
            if type(index) is not int or index < 1 or index >= attempt_index or index in seen:
                errors.append("Duplicate or out-of-order attempt history (must be unique and < proposed attempt_index)")
                continue
            seen.add(index)
            amt = _safe_float(amount)
            if amt is None or amt < 0:
                errors.append("Invalid historic alpha expenditure")
            else:
                spent += amt
                hist_budget = attempt_allocation(index, total_alpha=total_alpha)
                if amt > hist_budget * (1.0 + rel_tol):
                    errors.append("Historic attempt exceeded its allocation")
        if spent + proposed_alpha > float(total_alpha) * (1.0 + rel_tol):
            errors.append(f"Cumulative alpha (historic + proposed) exceeds {total_alpha}")
    return ValidationReport(valid=not errors, errors=errors)
