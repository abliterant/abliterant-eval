"""Teacher-forced quantization fidelity via vLLM against a BF16 reference (`ref.npz`)."""

from __future__ import annotations

import decimal
import math
import time
from collections.abc import Mapping
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.contracts import validate_counts
from abliterant_eval.fidelity.reference import (
    FIDELITY_REPORT,
    checkpoint_vocab_sha256,
    load_evalset,
    load_reference,
    nll_metrics,
    require_logprobs,
    require_own_results,
    resolve_model_name,
    save_reference,
    validate_topk,
)
from abliterant_eval.fidelity.weights import check_config_files, optional_weights_sha256
from abliterant_eval.stats import floor_float64

TAIL_PROB_FLOOR = 1e-30

_DECIMAL_PREC = 120
NEGLIGIBLE = Decimal("1e-1000")
# vLLM computes log-softmax in float32, which leaves an absolute error of a few float32 epsilons per log-probability.
VLLM_LOGPROB_EPS = 4.0 * float(np.finfo(np.float32).eps)


def _decimal_one_minus_exp(lp: Decimal) -> Decimal:
    """Compute 1 - exp(lp) to 115+ significant digits, however close lp is to zero (call at `_DECIMAL_PREC`)."""
    if abs(lp) >= Decimal("1e-4"):
        return 1 - lp.exp()
    term = total = -lp
    k = 1
    while abs(term) > abs(total) * Decimal("1e-115"):
        k += 1
        term = term * lp / k
        total += term
    return total


def _decimal_distribution(logprobs: list[Decimal]) -> tuple[list[Decimal], list[Decimal], Decimal]:
    """Return (log-probabilities, probabilities, residual tail 1 - sum(p)) without cancellation in the tail.

    Supplied mass above one leaves no tail and is renormalized. Call at `_DECIMAL_PREC`.
    """
    if not logprobs:
        return [], [], Decimal(1)
    probs = [lp.exp() for lp in logprobs]
    top = max(range(len(logprobs)), key=logprobs.__getitem__)
    tail = _decimal_one_minus_exp(logprobs[top]) - sum((p for i, p in enumerate(probs) if i != top), Decimal(0))
    if tail >= 0:
        return logprobs, probs, tail
    total = 1 - tail
    log_total = total.ln()
    return [lp - log_total for lp in logprobs], [p / total for p in probs], Decimal(0)


def _logprob_interval(lp: float, logprob_eps: float) -> tuple[Decimal, Decimal]:
    """Bracket the log-probability a supplied float64 stands for: one float64 ulp, or the declared engine error.

    Without the ulp, rounding in log(q_0) and log(q_1) can cancel a 2^-55 tail 1 - q_0 - q_1 to zero and
    overstate the bound. 0.0 is what log(q) returns for every q within float64 epsilon of one.
    """
    ulp = math.ulp(lp) if lp else float(np.finfo(np.float64).eps)
    margin = Decimal(max(ulp, logprob_eps * max(1.0, abs(lp))))
    center = min(Decimal(0), Decimal(lp))
    return center - margin, min(Decimal(0), center + margin)


def _with_residual(logprobs: np.ndarray, log_residual: np.ndarray | None) -> np.ndarray:
    """Complete and normalize log probabilities, reconstructing only unavailable tails."""
    n, k = logprobs.shape
    complete = np.empty((n, k + 1), dtype=np.float64)
    if log_residual is not None:
        complete[:, :-1] = logprobs
        complete[:, -1] = log_residual
        complete -= np.logaddexp.reduce(complete, axis=1, keepdims=True)
    else:
        with decimal.localcontext() as ctx:
            ctx.prec = _DECIMAL_PREC
            for row, lps in zip(complete, logprobs, strict=True):
                normalized, _, residual = _decimal_distribution([Decimal(lp) for lp in lps.tolist()])
                row[:-1] = normalized
                row[-1] = residual.ln() if residual else -np.inf
    return complete


def common_support_kl_from_logprobs(
    ref_lps: np.ndarray,
    cand_lps_on_ref: np.ndarray,
    ref_log_residual: np.ndarray | None = None,
    cand_log_residual: np.ndarray | None = None,
) -> np.ndarray:
    """KL on the reference top-k plus the complementary bucket, one log residual per position."""
    ref = np.atleast_2d(np.asarray(ref_lps, dtype=np.float64))
    cand = np.atleast_2d(np.asarray(cand_lps_on_ref, dtype=np.float64))
    if ref.ndim != 2 or ref.shape != cand.shape:
        raise ValueError("Reference and candidate log probabilities must have matching shapes")
    p = _with_residual(ref, ref_log_residual)
    q = _with_residual(cand, cand_log_residual)
    # Only true zeros get the convention: finite log probabilities survive even when exp(lp) underflows.
    q[np.isneginf(q)] = math.log(TAIL_PROB_FLOOR)
    probs = np.exp(p)
    p[np.isneginf(p)] = 0.0
    return np.maximum(0.0, np.sum(probs * (p - q), axis=1))


def reference_kl(ref: Mapping[str, np.ndarray], start: int, q: np.ndarray, log_residual: np.ndarray) -> np.ndarray:
    """Compare one batch of gathered candidate log probabilities to the corresponding reference rows."""
    require_logprobs("candidate", q)
    require_logprobs("candidate residual", log_residual)
    rows = slice(start, start + len(q))
    q[ref["ids"][rows] < 0] = -np.inf
    residual = ref.get("log_residual")
    return common_support_kl_from_logprobs(
        ref["lps"][rows], q, None if residual is None else residual[rows], log_residual
    )


def _kkt_scale(
    miss_p: list[Decimal],
    p_rest: Decimal,
    q_cap: Decimal,
    q_other: Decimal,
    q_tail: Decimal,
) -> Decimal | None:
    """Solve sum_i min(q_cap, s * p_i) + max(0, s * p_rest - q_other) = q_tail for the KKT scale s = 1 / lambda.

    The left side is piecewise linear and nondecreasing in s, so walking its breakpoints gives s exactly.
    Returns None when s is unbounded: every unseen token sits at q_cap and the rest bin draws nothing from the tail.
    """
    miss = sorted(miss_p, reverse=True)
    uncapped = [Decimal(0)]  # uncapped[m] = mass of `miss` once its m largest tokens sit at q_cap
    for p in reversed(miss):
        uncapped.append(uncapped[-1] + p)
    uncapped.reverse()
    breakpoints = [(q_cap / p, False) for p in miss]
    if p_rest > 0:
        breakpoints.append((q_other / p_rest, True))
    capped, rest_active = 0, False
    lower, upper = Decimal(0), None
    for scale, is_rest in sorted(breakpoints):
        filled = capped * q_cap + uncapped[capped] * scale + (p_rest * scale - q_other if rest_active else 0)
        if filled >= q_tail:
            upper = scale
            break
        lower = scale
        if is_rest:
            rest_active = True
        else:
            capped += 1
    slope = uncapped[capped] + (p_rest if rest_active else 0)
    if slope == 0:
        return None
    # The numerator can cancel to rounding noise when the caps exhaust the tail; s still lies within its segment.
    solution = max(lower, (q_tail - capped * q_cap + (q_other if rest_active else 0)) / slope)
    return solution if upper is None else min(solution, upper)


def _topk_kl_lower_bound(ref: dict[int, float], cand: dict[int, float], logprob_eps: float) -> tuple[float, float]:
    """Return (certified KL(P || Q) lower bound, reference mass outside the candidate top-k) for one position."""
    with decimal.localcontext() as ctx:
        ctx.prec = _DECIMAL_PREC
        p_lps, probs, p_rest = _decimal_distribution([Decimal(lp) for lp in ref.values()])
        # KL falls as any candidate mass grows, so every q_j enters at its upper end and the tail 1 - sum(q_j)
        # is taken with the q_j at their lower ends.
        intervals = {tid: _logprob_interval(lp, logprob_eps) for tid, lp in cand.items()}
        _, _, q_tail = _decimal_distribution([lo for lo, _ in intervals.values()])
        if q_tail == 0:
            # The supplied mass exceeds one beyond rounding: no completion exists, so normalization says nothing
            # about unseen mass and only the top-k cap remains.
            q_tail = Decimal(1)
        cap_lp = min((hi for _, hi in intervals.values()), default=Decimal(0))
        q_other = sum((hi.exp() for tid, (_, hi) in intervals.items() if tid not in ref), Decimal(0))

        total = Decimal(0)
        miss: list[tuple[Decimal, Decimal]] = []
        for tid, p, p_lp in zip(ref, probs, p_lps, strict=True):
            if tid in intervals:
                total += p * (p_lp - intervals[tid][1])
            elif p > NEGLIGIBLE:  # any less counts as part of the rest, where it changes nothing either
                miss.append((p, p_lp))
        if miss or p_rest > 0:
            q_cap = cap_lp.exp()
            scale = _kkt_scale([p for p, _ in miss], p_rest, q_cap, q_other, q_tail)
            if scale is not None:
                # Lower bracket on the multiplier lambda = 1/s: rounding can only over-allocate Q and lower the bound.
                scale *= 1 + Decimal("1e-100")
                log_scale = scale.ln()
            for p, p_lp in miss:
                total += p * (p_lp - cap_lp) if scale is None or scale * p >= q_cap else -p * log_scale
            if p_rest > 0:
                rest_active = scale is not None and scale * p_rest > q_other
                total += -p_rest * log_scale if rest_active else p_rest * (p_rest.ln() - q_other.ln())
        # Every step rounds by at most 5e-120 of the logarithms in it. This margin is far more than all steps add up to,
        # so the bound never exceeds the KL, however small that is.
        largest = max((abs(lp) for logprobs in (ref, cand) for lp in logprobs.values()), default=0.0)
        total -= Decimal("1e-110") * (1 + Decimal(largest))
        return floor_float64(max(Decimal(0), total)), float(sum((p for p, _ in miss), Decimal(0)))


def _finite_logprobs(ids: np.ndarray, lps: np.ndarray) -> dict[int, float]:
    return {
        int(tid): float(lp) for tid, lp in zip(ids.tolist(), lps.tolist(), strict=True) if np.isfinite(lp) and tid >= 0
    }


def _certified_aggregates(bounds: np.ndarray) -> tuple[float, float]:
    """Floor the exact mean and linear 99th percentile of the per-position binary64 bounds."""
    n = len(bounds)
    if n == 1:
        return float(bounds[0]), float(bounds[0])
    mean = sum((Fraction(float(x)) for x in bounds), Fraction(0)) / n
    i, remainder = divmod(99 * (n - 1), 100)
    bounds.partition((i, i + 1))
    left, right = Fraction(float(bounds[i])), Fraction(float(bounds[i + 1]))
    p99 = left + (right - left) * remainder / 100
    return floor_float64(mean), floor_float64(p99)


def compare_topk_fidelity(
    ref: Mapping[str, np.ndarray], ids: np.ndarray, lps: np.ndarray, actual: np.ndarray, *, logprob_eps: float = 0.0
) -> dict[str, Any]:
    """Compare candidate top-k logprobs & actual-token NLL against a saved BF16 reference.

    Top-k APIs omit candidate probabilities outside T_Q, so KL(P || Q) is not identified. This returns a
    nonnegative lower bound on it over every full-vocabulary completion of the supplied float64 log-probabilities:
    KKT water-filling spreads the residual tail over unseen reference tokens T_P \\ T_Q (each at most
    min_{j in T_Q} q_j) and `rest` (at least sum_{j in T_Q \\ T_P} q_j). `unseen_ref_mass_mean`,
    `topk_overlap_mean`, and `top1_agreement` show how much of P the candidate top-k observed.

    The guarantee concerns the values as supplied. Rounding done upstream is input error: on Q it can swamp a tail
    smaller than the rounding itself, so callers that know their engine's precision pass its absolute
    log-probability error as `logprob_eps` to widen Q accordingly. Rounding of P is never corrected.
    """
    r_ids, r_lps, r_act = ref["ids"], ref["lps"], ref["actual"]
    validate_topk(r_ids, r_lps, r_act)
    validate_topk(ids, lps, actual)
    n = len(r_act)
    if len(actual) != n:
        raise ValueError(f"Position count mismatch: candidate={len(actual)} vs reference={n}")
    kl_lb = np.zeros(n, dtype=np.float64)
    unseen_ref_mass = np.zeros(n, dtype=np.float64)
    topk_overlap = np.zeros(n, dtype=np.float64)
    for i in range(n):
        ref_map = _finite_logprobs(r_ids[i], r_lps[i])
        cand_map = _finite_logprobs(ids[i], lps[i])
        kl_lb[i], unseen_ref_mass[i] = _topk_kl_lower_bound(ref_map, cand_map, logprob_eps)
        topk_overlap[i] = len(ref_map.keys() & cand_map.keys()) / max(1, len(ref_map))

    mean, p99 = _certified_aggregates(kl_lb)
    return {
        **nll_metrics(actual, r_act),
        "ref_k": r_ids.shape[1],
        "top1_agreement": float((ids[:, 0] == r_ids[:, 0]).mean()),
        "kl_topk_lower_bound_mean": mean,
        "kl_topk_lower_bound_p99": p99,
        "kl_topk_lower_bound_max": float(np.max(kl_lb)),
        "unseen_ref_mass_mean": float(unseen_ref_mass.mean()),
        "topk_overlap_mean": float(topk_overlap.mean()),
    }


def run_vllm_fidelity(
    *,
    model: str | Path,
    name: str | None = None,
    evalset_path: str | Path,
    ref_path: str | Path,
    save_ref: bool = False,
    k: int = 64,
    n_seq: int | None = None,
    extra_kwargs: dict[str, Any] | None = None,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Score held-out sequences in vLLM using prompt_logprobs=k."""
    try:
        from vllm import LLM, SamplingParams
        from vllm.inputs import TokensPrompt
    except ImportError as exc:
        raise ImportError(
            "vLLM fidelity evaluation requires vLLM (`pip install vllm`) installed for your CUDA environment"
        ) from exc

    resolved_name = resolve_model_name(model, name)
    validate_counts(k=k)
    if n_seq is not None:
        validate_counts(n_seq=n_seq)
    require_own_results(ref=ref_path, save_ref=save_ref, out=out)
    check_config_files(model)
    v_sha = checkpoint_vocab_sha256(model)
    t0 = time.monotonic()
    seqs, plens = load_evalset(evalset_path, n_seq)
    ref = None if save_ref else load_reference(ref_path, seqs, plens, vocab_sha256=v_sha)
    llm = LLM(
        model=str(model),
        max_model_len=max(len(s) for s in seqs) + 16,
        max_logprobs=k,
        gpu_memory_utilization=0.85,
        enable_prefix_caching=False,
        **(extra_kwargs or {}),
    )
    sp = SamplingParams(max_tokens=1, prompt_logprobs=k, temperature=0.0)
    outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], sp)
    ids_list, lps_list, actual_list = [], [], []
    for seq, plen, output in zip(seqs, plens, outs, strict=True):
        for pos in range(plen, len(seq)):
            d = output.prompt_logprobs[pos]
            top = sorted((lp.rank, tid) for tid, lp in d.items() if lp.rank is not None and lp.rank <= k)[:k]
            ids_list.append([tid for _, tid in top] + [-1] * (k - len(top)))
            lps_list.append([d[tid].logprob for _, tid in top] + [-np.inf] * (k - len(top)))
            actual_list.append(d[seq[pos]].logprob)
    del llm

    ids = np.array(ids_list, dtype=np.int64)
    lps = np.array(lps_list, dtype=np.float32)
    actual = np.array(actual_list, dtype=np.float32)
    if ref is None:
        res: dict[str, Any] = {"name": resolved_name, "reference": True, **nll_metrics(actual)}
    else:
        res = {"name": resolved_name, **compare_topk_fidelity(ref, ids, lps, actual, logprob_eps=VLLM_LOGPROB_EPS)}
    res["k"] = k
    res["seconds"] = round(time.monotonic() - t0, 2)
    weights_sha = optional_weights_sha256(model)
    if weights_sha is not None:
        res["weights_sha256"] = weights_sha
    if ref is None:
        save_reference(ref_path, seqs, plens, ids, lps, actual, report=res, out=out, vocab_sha256=v_sha)
    elif out:
        FIDELITY_REPORT.write(out, res)
    return res
