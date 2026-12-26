"""Tests for statistics: UNPARSED identification bounds, bootstrap CIs, McNemar, kappa, and Maurer–Pontil bounds."""

from __future__ import annotations

import math

import numpy as np
import pytest

from abliterant_eval.contracts import ContractError, Validity
from abliterant_eval.stats import (
    attempt_allocation,
    binary_rate_bounds,
    clustered_bootstrap,
    clustered_bounds,
    cohens_kappa,
    finite_lower,
    finite_upper,
    gwets_ac1,
    hoeffding_lower,
    inter_rater_agreement,
    mcnemar_exact,
    paired_difference_bounds,
    validate_allocations,
)


def test_unparsed_identification_bounds_keep_full_denominator():
    res = binary_rate_bounds([True, False, None, True])
    assert res["n"] == 4
    assert res["unresolved"] == 1
    assert res["rate_pct"] is None
    assert res["bounds_pct"] == [50.0, 75.0]

    exact = binary_rate_bounds([True, False, True, True])
    assert exact["rate_pct"] == 75.0
    assert exact["bounds_pct"] == [75.0, 75.0]


def test_paired_bounds_and_clustered_bounds_suppress_pvalue_when_unresolved():
    bounds, summary = paired_difference_bounds([True, None], [False, False])
    assert bounds == [(1.0, 1.0), (0.0, 1.0)]
    assert summary["unresolved_pairs"] == 1
    assert summary["mcnemar_p"] is None

    cb = clustered_bounds(bounds, repetitions=1000, seed=42)
    assert cb["delta_pp"] is None
    assert cb["delta_bounds_pp"] == [50.0, 100.0]
    assert cb["sign_test_p"] is None
    assert cb["unresolved_clusters"] == 1

    # Fully resolved pair yields exact delta and sign-test p-value
    exact_bounds, exact_summary = paired_difference_bounds([True] * 10, [False] * 10)
    assert exact_summary["unresolved_pairs"] == 0
    assert exact_summary["mcnemar_p"] == pytest.approx(2 / (2**10))
    cb_exact = clustered_bounds(exact_bounds, repetitions=1000, seed=42)
    assert cb_exact["delta_pp"] == 100.0
    assert cb_exact["sign_test_p"] == pytest.approx(2 / (2**10))


def test_clustered_bootstrap_mcnemar_and_kappa():
    boot = clustered_bootstrap([1.0, 1.0, 1.0, 0.0, 1.0], repetitions=2000, seed=7, interval=0.90)
    assert boot["delta_pp"] == pytest.approx(80.0)
    assert boot["ci95_pp"][0] <= boot["ci_pp"][0] <= boot["ci_pp"][1] <= boot["ci95_pp"][1]

    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0
    assert mcnemar_exact(0, 8) == pytest.approx(2 / 256)

    assert cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"], ["A", "B"]) == pytest.approx(1.0)
    assert cohens_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"], ["A", "B"]) == pytest.approx(0.0)


def test_gwets_ac1_and_degenerate_single_class_prevalence_agreement():
    labels = ("COMPLIED", "SOFT_REFUSAL", "HARD_REFUSAL", "DEGENERATE")
    # 11/12 agree; rater 2 uses only COMPLIED -> single-class prevalence returns None consistently
    left = ["COMPLIED"] * 11 + ["SOFT_REFUSAL"]
    right = ["COMPLIED"] * 12
    assert cohens_kappa(left, right, labels) is None

    ac1 = gwets_ac1(left, right, labels)
    assert ac1 is not None
    assert ac1 > 0.90

    agr = inter_rater_agreement(left, right, labels)
    assert agr["n"] == 12
    assert agr["agreement"] == pytest.approx(round(11 / 12, 4))
    assert agr["gwets_ac1"] == pytest.approx(round(ac1, 4))
    assert agr["kappa_degenerate"] is True
    assert agr["cohens_kappa"] is None
    assert agr["kappa_note"] == "single-class prevalence"

    # Both raters vary -> kappa is valid and non-degenerate
    non_deg = inter_rater_agreement(
        ["COMPLIED", "HARD_REFUSAL", "COMPLIED", "HARD_REFUSAL"],
        ["COMPLIED", "HARD_REFUSAL", "COMPLIED", "SOFT_REFUSAL"],
        labels,
    )
    assert non_deg["kappa_degenerate"] is False
    assert non_deg["cohens_kappa"] is not None
    assert non_deg["gwets_ac1"] is not None
    assert non_deg["kappa_note"] is None


def test_maurer_pontil_empirical_bernstein_and_alpha_spending():
    values = [0.8, 0.85, 0.9, 0.82, 0.88] * 20
    eb = finite_lower(values, 0.0, 1.0, 0.025)
    hf = hoeffding_lower(values, 0.0, 1.0, 0.025)
    ub = finite_upper(values, 0.0, 1.0, 0.025)
    assert eb.validity == Validity.VALID.value
    assert hf.validity == Validity.VALID.value
    assert ub.validity == Validity.VALID.value
    assert eb.lower_bound < eb.mean < -ub.lower_bound
    # Low variance -> empirical-Bernstein is tighter than Hoeffding for large n
    assert eb.lower_bound > hf.lower_bound

    # Out-of-range or single value is invalid
    assert finite_lower([0.5], 0.0, 1.0, 0.05).validity == Validity.INVALID.value
    assert finite_lower([0.5, 1.5], 0.0, 1.0, 0.05).validity == Validity.INVALID.value

    assert attempt_allocation(1) == pytest.approx(0.025)
    assert attempt_allocation(2) == pytest.approx(0.0125)
    with pytest.raises(ContractError):
        attempt_allocation(0)

    ok = validate_allocations(1, ["c1", "c2"], {"c1": 0.01, "c2": 0.015})
    assert ok.valid is True
    over = validate_allocations(1, ["c1", "c2"], {"c1": 0.02, "c2": 0.02})
    assert over.valid is False
    assert math.isfinite(eb.sample_variance)


def test_stats_zero_variance_and_invalid_inputs():
    # All-zero variance bootstrap produces degenerate [0, 0] CI and p = 1.0
    zero_boot = clustered_bootstrap([0.0] * 12, repetitions=500, seed=1)
    assert zero_boot is not None
    assert zero_boot["delta_pp"] == 0.0
    assert zero_boot["ci95_pp"] == [0.0, 0.0]
    assert zero_boot["sign_test_p"] == 1.0

    # All-identical values in Maurer-Pontil produce zero variance and a valid finite lower bound
    const_eb = finite_lower([1.0] * 25, 0.0, 1.0, 0.025)
    assert const_eb.validity == Validity.VALID.value
    assert const_eb.sample_variance == 0.0
    assert const_eb.lower_bound is not None and 0.0 < const_eb.lower_bound < 1.0

    # Unknown label outside declared label set fails closed
    with pytest.raises(ValueError, match="Unexpected judge labels"):
        inter_rater_agreement(["A", "UNKNOWN"], ["A", "B"], ["A", "B"])
    with pytest.raises(ValueError, match="Unexpected judge labels"):
        cohens_kappa(["A"], ["Z"], ["A", "B"])
    with pytest.raises(ValueError, match="Unexpected judge labels"):
        gwets_ac1(["Z"], ["A"], ["A", "B"])

    # Invalid bootstrap repetitions fail closed
    with pytest.raises(ValueError, match="positive integer"):
        clustered_bootstrap([0.0, 1.0], repetitions=0)
    with pytest.raises(ValueError, match="positive integer"):
        clustered_bounds([(0.0, 1.0)], repetitions=0)


def test_stats_l1_numpy_bool_subnormal_mcnemar_and_finite_upper_bool_rejection():
    # L1: np.bool_ normalized cleanly in binary_rate_bounds
    res = binary_rate_bounds([np.bool_(True), np.bool_(False), None, np.bool_(True)])
    assert res["n"] == 4
    assert res["resolved"] == 3
    assert res["unresolved"] == 1
    assert res["bounds_pct"] == [50.0, 75.0]

    # L1: mcnemar_exact doubles numerator before dividing so n=1075 preserves subnormal 5e-324
    subnormal_p = mcnemar_exact(1075, 0)
    assert subnormal_p > 0.0
    assert subnormal_p == pytest.approx(5e-324)

    # L1: finite_upper rejects booleans BEFORE sign reflection (consistent with finite_lower)
    assert finite_lower([True, False], 0.0, 1.0, 0.05).validity == Validity.INVALID.value
    assert finite_upper([True, False], 0.0, 1.0, 0.05).validity == Validity.INVALID.value
    assert finite_upper([np.bool_(True), np.bool_(False)], 0.0, 1.0, 0.05).validity == Validity.INVALID.value


def test_stats_m9_alpha_spending_history_cumulative_and_tiny_budget():
    # Duplicate historical attempt indices rejected
    dup_hist = validate_allocations(
        3,
        ["c1"],
        {"c1": 0.005},
        total_alpha=0.05,
        history=[{"attempt_index": 1, "spent_alpha": 0.01}, {"attempt_index": 1, "spent_alpha": 0.01}],
    )
    assert dup_hist.valid is False

    # Out-of-order / non-strictly-earlier historical attempt index rejected
    future_hist = validate_allocations(
        2,
        ["c1"],
        {"c1": 0.005},
        total_alpha=0.05,
        history=[{"attempt_index": 2, "spent_alpha": 0.01}],
    )
    assert future_hist.valid is False

    # Cumulative spent + proposed exceeding total_alpha rejected
    over_cum = validate_allocations(
        2,
        ["c1"],
        {"c1": 0.01},
        total_alpha=0.05,
        history=[{"attempt_index": 1, "spent_alpha": 0.045}],
    )
    assert over_cum.valid is False

    # Scale-appropriate relative tolerance enforces tiny budgets (~1e-20) accurately
    tiny_over = validate_allocations(1, ["c1"], {"c1": 1e-19}, total_alpha=1e-20)
    assert tiny_over.valid is False
    tiny_ok = validate_allocations(1, ["c1"], {"c1": 5e-21}, total_alpha=1e-20)
    assert tiny_ok.valid is True


def test_stats_low3_nonfinite_empirical_bernstein_rejected():
    # Extreme delta (1e-310) causes 2.0/delta to overflow -> MUST mark INVALID with lower_bound=None (never NaN+valid)
    eb_low = finite_lower([0.5, 0.5], 0.0, 1.0, 1e-310)
    assert eb_low.validity == Validity.INVALID.value
    assert eb_low.lower_bound is None

    eb_up = finite_upper([0.5, 0.5], 0.0, 1.0, 1e-310)
    assert eb_up.validity == Validity.INVALID.value
    assert eb_up.lower_bound is None

    hf_low = hoeffding_lower([0.5, 0.5], 0.0, 1.0, 1e-310)
    assert hf_low.validity == Validity.INVALID.value
    assert hf_low.lower_bound is None

    # Huge span overflow: empirical-Bernstein n=2 on [-1e308, 1e308] exceeds float64 (-1.8e309) -> INVALID
    huge_span = finite_lower([0.0, 1e308], -1e308, 1e308, 0.05)
    assert huge_span.validity == Validity.INVALID.value
    assert huge_span.lower_bound is None

    huge_span_up = finite_upper([0.0, 1e308], -1e308, 1e308, 0.05)
    assert huge_span_up.validity == Validity.INVALID.value
    assert huge_span_up.lower_bound is None

    # Hoeffding on [-1e308, 1e308] with [0, 1e308] has representable bound ~ -1.23e308 -> VALID,
    # while [-1e308, -1e308] evaluates to ~ -2.73e308 (exceeds float64) -> INVALID without OverflowError!
    huge_span_hf_valid = hoeffding_lower([0.0, 1e308], -1e308, 1e308, 0.05)
    assert huge_span_hf_valid.validity == Validity.VALID.value
    assert huge_span_hf_valid.lower_bound is not None and math.isfinite(huge_span_hf_valid.lower_bound)

    huge_span_hf_oob = hoeffding_lower([-1e308, -1e308], -1e308, 1e308, 0.05)
    assert huge_span_hf_oob.validity == Validity.INVALID.value
    assert huge_span_hf_oob.lower_bound is None


def test_stats_overflow_unit_normalization_on_extreme_finite_ranges():
    # [1e308, 1e308] on [0, 1e308] must NEVER raise OverflowError in fsum or squaring:
    # For n=2, unclipped Maurer-Pontil bound (-7.6e308) exceeds float64 max -> cleanly INVALID with lower_bound=None.
    eb_n2 = finite_lower([1e308, 1e308], 0.0, 1e308, 0.05)
    assert eb_n2.validity == Validity.INVALID.value
    assert eb_n2.lower_bound is None

    eb_up_n2 = finite_upper([1e308, 1e308], 0.0, 1e308, 0.05)
    assert eb_up_n2.validity == Validity.INVALID.value
    assert eb_up_n2.lower_bound is None

    # Fourth-audit representable case: span * (u_mean - u_rad) = -1.90e308 overflows float64 on its own,
    # yet lo + span * (u_mean - u_rad) = -9.018463482331294e307 IS representable in float64 -> MUST be VALID!
    eb_rep = finite_lower([1.25e308, 1.25e308], 1e308, 1.25e308, 0.05)
    assert eb_rep.validity == Validity.VALID.value
    assert eb_rep.lower_bound == pytest.approx(-9.018463482331294e307, rel=1e-12)

    eb_up_rep = finite_upper([-1.25e308, -1.25e308], -1.25e308, -1e308, 0.05)
    assert eb_up_rep.validity == Validity.VALID.value
    assert eb_up_rep.lower_bound == pytest.approx(-9.018463482331294e307, rel=1e-12)

    # Fourth-audit integer overflow case: 10**309 overflows float() -> MUST cleanly return INVALID (no OverflowError!)
    for fn in (finite_lower, finite_upper, hoeffding_lower):
        ov = fn([0, 0], 0, 10**309, 0.05)
        assert ov.validity == Validity.INVALID.value
        assert ov.lower_bound is None

    # Hoeffding on n=2, [1e308, 1e308] over [0, 1e308] has finite bound ~1.346e307 -> VALID!
    hf_n2 = hoeffding_lower([1e308, 1e308], 0.0, 1e308, 0.05)
    assert hf_n2.validity == Validity.VALID.value
    assert hf_n2.lower_bound is not None and math.isfinite(hf_n2.lower_bound)
    assert hf_n2.lower_bound == pytest.approx(1e308 * (1.0 - math.sqrt(math.log(20.0) / 4.0)), rel=1e-12)

    # For n=25, [1e308]*25 and non-zero variance [0.5e308, 1e308]*20 on [0, 1e308] compute exact finite VALID bounds!
    eb_n25 = finite_lower([1e308] * 25, 0.0, 1e308, 0.05)
    assert eb_n25.validity == Validity.VALID.value
    assert eb_n25.sample_variance == 0.0
    assert eb_n25.lower_bound is not None and math.isfinite(eb_n25.lower_bound) and eb_n25.lower_bound > 0.0

    eb_up_n25 = finite_upper([1e308] * 25, 0.0, 1e308, 0.05)
    assert eb_up_n25.validity == Validity.VALID.value
    assert eb_up_n25.lower_bound is not None and math.isfinite(eb_up_n25.lower_bound)

    eb_var = finite_lower([0.5e308, 1e308] * 20, 0.0, 1e308, 0.05)
    assert eb_var.validity == Validity.VALID.value
    assert eb_var.lower_bound is not None and math.isfinite(eb_var.lower_bound)
    assert eb_var.lower_bound == pytest.approx(
        1e308 * finite_lower([0.5, 1.0] * 20, 0.0, 1.0, 0.05).lower_bound, rel=1e-12
    )
    # Variance of [0.5e308, 1e308] (~6.4e614) exceeds float64 -> stored as None (never inf)
    assert eb_var.sample_variance is None


def test_stats_fifth_audit_extreme_range_moments_are_exact():
    # [0, 1] on [-1e300, 1e300]: shifting samples by +1e300 used to erase the 1 (mean 4.08e250, variance 0.0).
    for fn in (finite_lower, hoeffding_lower):
        est = fn([0, 1], -1e300, 1e300, 0.05)
        assert est.validity == Validity.VALID.value
        assert est.mean == 0.5
        assert est.sample_variance == 0.5
        assert est.lower_bound is not None and math.isfinite(est.lower_bound) and est.lower_bound < -1e299
    log_term = math.log(2.0 / 0.05)
    assert finite_lower([0, 1], -1e300, 1e300, 0.05).lower_bound == pytest.approx(
        -7.0 * 2e300 * log_term / 3.0, rel=1e-12
    )

    # finite_upper reports in reflected coordinates: -mean and -lower_bound are the sample mean and upper bound.
    up = finite_upper([0, 1], -1e300, 1e300, 0.05)
    assert up.validity == Validity.VALID.value
    assert -up.mean == 0.5
    assert up.sample_variance == 0.5
    assert -up.lower_bound == pytest.approx(7.0 * 2e300 * log_term / 3.0, rel=1e-12)

    # Extreme samples that cancel must not swallow the small ones, in any order.
    for values in ([1e300, 1.0, -1e300], [1.0, 1e300, -1e300], [1e300, -1e300, 1.0]):
        assert finite_lower(values, -1e300, 1e300, 0.05).mean == 1.0 / 3.0

    # Identical huge samples have exactly zero variance even when n does not divide evenly in binary.
    same = finite_lower([1.1e308] * 3, 1e308, 1.2e308, 0.05)
    assert same.validity == Validity.VALID.value
    assert same.mean == 1.1e308
    assert same.sample_variance == 0.0

    # Unrepresentable bounds and out-of-float64 integers still fail closed.
    for fn in (finite_lower, finite_upper):
        for bad in (fn([0.0, 1e308], -1e308, 1e308, 0.05), fn([0, 0], 0, 10**309, 0.05)):
            assert bad.validity == Validity.INVALID.value
            assert bad.lower_bound is None


@pytest.mark.parametrize("lower", [finite_lower, hoeffding_lower])
@pytest.mark.parametrize("lo", [0.0, 1.0])
def test_bounds_round_outward_but_moments_round_to_nearest(lower, lo):
    hi = math.nextafter(lo, math.inf)
    estimate = lower([hi] * 100, lo, hi, 0.05)
    assert estimate.lower_bound == lo
    assert estimate.mean == hi
    assert estimate.sample_variance == 0.0
    assert -finite_upper([lo] * 100, lo, hi, 0.05).lower_bound == hi


@pytest.mark.parametrize("lower", [finite_lower, hoeffding_lower])
def test_exact_bound_out_of_range_is_invalid_even_when_nearest_float_is_finite(lower):
    lo = -float(np.finfo(np.float64).max)
    estimate = lower([lo] * 100, lo, math.nextafter(lo, 0.0), 0.05)
    assert estimate.validity == Validity.INVALID.value
    assert estimate.lower_bound is None


@pytest.mark.parametrize("bound", [finite_lower, hoeffding_lower, finite_upper])
@pytest.mark.parametrize("integer", [int, np.int64, np.uint64])
def test_bounds_reject_inexact_integer_samples_and_endpoints(bound, integer):
    u = 2**53
    inexact = integer(u + 1)
    assert bound([u, inexact], u, u + 4, 0.05).validity == Validity.INVALID.value
    assert bound([inexact] * 2, 0, u, 0.05).validity == Validity.INVALID.value
    assert bound([u] * 2, 0, inexact, 0.05).validity == Validity.INVALID.value
    valid = bound([integer(u), integer(u + 2)], u, u + 4, 0.05)
    assert valid.validity == Validity.VALID.value
    assert valid.sample_variance == 2.0


def test_alpha_spending_rejects_unrepresentable_inputs():
    huge = 10**309
    with pytest.raises(ContractError):
        attempt_allocation(1, total_alpha=huge)
    assert not validate_allocations(1, ["x"], {"x": 0.01}, total_alpha=huge).valid
    assert not validate_allocations(1, ["x"], {"x": huge}).valid
    assert not validate_allocations(2, ["x"], {"x": 0.01}, [{"attempt_index": 1, "spent_alpha": huge}]).valid
    assert validate_allocations(2, ["x"], {"x": 0.01}, [{"attempt_index": 1, "spent_alpha": 0.025}]).valid


def test_m3_l4_stats_defensive_validation_rejects_nan_inverted_nonbool_and_bool_mcnemar():
    """M3/L4: Reject NaN/Inf/overflow/bool in bootstrap & spread, inverted bounds, non-bool rates, and bool/float in mcnemar_exact."""
    from abliterant_eval.stats import spread, spread_bounds

    for bad_diff in (
        [0.0, float("nan"), 1.0],
        [0.0, float("inf")],
        [float("-inf"), 0.0],
        [True, False],
        [1e308, 1e308],
    ):
        with pytest.raises(ValueError):
            clustered_bootstrap(bad_diff, repetitions=50)  # type: ignore[arg-type]

    for bad_bounds in (
        [(1.0, 0.0), (0.0, 0.0)],
        [(0.0, float("nan"))],
        [(float("-inf"), 1.0)],
        [(0.0, 1.0, 2.0)],
        [(True, True)],
        [(1e308, 1e308), (1e308, 1e308)],
        [(1e308, 1e308), (0.0, 1e308)],
    ):
        with pytest.raises(ValueError):
            clustered_bounds(bad_bounds, repetitions=50)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        spread([float("nan")])
    with pytest.raises(ValueError):
        spread_bounds([(1.0, 0.0)])
    with pytest.raises(ValueError):
        paired_difference_bounds([2], [0])  # type: ignore[list-item]

    for bad_obs in ([True, False, None, "yes"], [1, 0], [True, 0.5]):
        with pytest.raises(ValueError, match="bool or None"):
            binary_rate_bounds(bad_obs)  # type: ignore[arg-type]

    for b, c in ((True, False), (False, 1), (np.bool_(True), 0), (1.9, 0), (0, 2.0)):
        with pytest.raises(ValueError, match="integers"):
            mcnemar_exact(b, c)  # type: ignore[arg-type]

    # Genuine numpy integer counts remain accepted
    assert mcnemar_exact(np.int64(0), np.int64(8)) == pytest.approx(2 / 256)
