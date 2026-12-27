"""Full-vocabulary float64 KL(base || candidate) on aligned teacher-forced trajectories.

Requires the `[local]` extra (`torch`). Padding and unselected positions are stripped
before log-softmax, and no KV cache is shared across forwards.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from typing import Any

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover - optional [local] dependency
    raise ImportError(
        "Trajectory KL evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
    ) from exc

from abliterant_eval.contracts import Validity, hash_json
from abliterant_eval.fidelity.kl import input_embedding_device


@dataclass(kw_only=True)
class KLReport:
    validity: str = Validity.MISSING.value
    token_count: int = 0
    total_kl: float | None = None
    mean_kl: float | None = None
    max_kl: float | None = None
    phase_aggregates: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _binary_mask(value: Any, shape: torch.Size | tuple[int, ...], name: str) -> Tensor:
    result = torch.as_tensor(value).detach().cpu()
    if tuple(result.shape) != tuple(shape) or not bool(((result == 0) | (result == 1)).all()):
        raise ValueError(f"{name} must be a binary mask with shape {tuple(shape)}")
    return result.bool()


def _token_tensor(value: Any) -> Tensor:
    result = torch.as_tensor(value).detach().cpu()
    if result.dtype == torch.bool or result.is_floating_point() or result.is_complex() or bool((result < 0).any()):
        raise ValueError("token IDs must be nonnegative integers")
    return result.long()


def _safe_log_softmax(logits: Tensor) -> Tensor:
    """Numerically stable float64 log-softmax safe under extreme finite logit spreads (e.g. [1e308, -1e308])."""
    shifted = logits - logits.amax(dim=-1, keepdim=True)
    log_z = shifted.exp().sum(dim=-1, keepdim=True).log()
    return shifted - log_z


def _per_token_kl(left: Tensor, right: Tensor) -> Tensor | None:
    """Compute per-token KL(P_left || P_right) in float64 without 0*(-inf) or (-inf)-(-inf) NaNs.

    Returns None if any per-entry term or per-token sum is non-finite (e.g., p > 0 where q == 0).
    """
    log_base = _safe_log_softmax(left)
    log_candidate = _safe_log_softmax(right)
    probs = log_base.exp()
    positive = probs > 0
    zero = torch.zeros_like(probs)
    safe_log_base = torch.where(positive, log_base, zero)
    safe_log_cand = torch.where(positive, log_candidate, zero)
    terms = torch.where(positive, probs * (safe_log_base - safe_log_cand), zero)
    if not bool(torch.isfinite(terms).all()):
        return None
    row_kl = terms.sum(-1)
    if not bool(torch.isfinite(row_kl).all()):
        return None
    return row_kl.clamp_min(0.0)


def _phase_tensor(labels: Any, shape: tuple[int, ...]) -> list[str]:
    total = int(torch.tensor(shape).prod())
    if labels is None:
        return ["all"] * total
    if len(shape) == 1:
        flattened = list(labels)
    else:
        if len(labels) != shape[0] or any(len(row) != shape[1] for row in labels):
            raise ValueError("phase labels must align with every token position")
        flattened = [label for row in labels for label in row]
    if len(flattened) != total or any(not isinstance(label, str) or not label for label in flattened):
        raise ValueError("phase labels must be nonempty strings aligned to logits")
    return flattened


def trajectory_kl(
    base_logits: Tensor,
    candidate_logits: Tensor,
    mask: Tensor,
    *,
    base_token_ids: Any = None,
    candidate_token_ids: Any = None,
    phase_labels: Any = None,
    chunk_tokens: int = 32,
    provenance: dict[str, Any] | None = None,
) -> KLReport:
    """Compute exact full-vocabulary float64 KL(base || candidate) over masked positions."""
    if not isinstance(base_logits, Tensor) or not isinstance(candidate_logits, Tensor):
        raise TypeError("trajectory logits must be torch tensors")
    if base_logits.ndim not in (2, 3) or base_logits.shape != candidate_logits.shape or base_logits.shape[-1] < 2:
        raise ValueError("paired logits require identical [tokens, vocab] or [batch, tokens, vocab] shapes")
    if not base_logits.is_floating_point() or not candidate_logits.is_floating_point():
        raise ValueError("trajectory logits must be floating point")
    if type(chunk_tokens) is not int or chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")

    selected = _binary_mask(mask, base_logits.shape[:-1], "mask").flatten()
    labels = _phase_tensor(phase_labels, tuple(base_logits.shape[:-1]))
    evidence = dict(provenance or {})
    evidence.update(
        direction="KL(base || candidate)",
        units="nats",
        vocabulary_size=int(base_logits.shape[-1]),
        vocabulary_sampling=False,
        available_positions=int(selected.numel()),
        eligible_positions=int(selected.sum()),
        prefix_identity_checked=False,
        selected_positions_hash=hash_json(selected.nonzero().flatten().tolist()),
    )
    if (base_token_ids is None) != (candidate_token_ids is None):
        return KLReport(
            validity=Validity.INVALID.value,
            provenance=evidence,
            errors=["both token prefixes are required for paired identity checking"],
        )
    if base_token_ids is not None:
        base_ids, candidate_ids = _token_tensor(base_token_ids), _token_tensor(candidate_token_ids)
        if base_ids.shape != candidate_ids.shape or not torch.equal(base_ids, candidate_ids):
            return KLReport(
                validity=Validity.INVALID.value,
                provenance=evidence,
                errors=["different token prefixes invalidate paired trajectory KL"],
            )
        evidence["prefix_hash"] = hash_json(base_ids.tolist())
        evidence["prefix_identity_checked"] = True

    indices = selected.nonzero().flatten()
    if indices.numel() == 0:
        return KLReport(provenance=evidence, errors=["no eligible sampled prediction positions"])

    base = base_logits.detach().reshape(-1, base_logits.shape[-1])
    candidate = candidate_logits.detach().reshape(-1, candidate_logits.shape[-1])
    phase: dict[str, dict[str, Any]] = {}
    total, maximum = 0.0, 0.0
    with torch.inference_mode():
        for start in range(0, indices.numel(), chunk_tokens):
            positions = indices[start : start + chunk_tokens]
            left = base.index_select(0, positions.to(base.device)).to(dtype=torch.float64)
            right = candidate.index_select(0, positions.to(candidate.device)).to(
                device=left.device, dtype=torch.float64
            )
            if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
                return KLReport(
                    validity=Validity.INVALID.value,
                    provenance=evidence,
                    errors=["nonfinite logits at a selected prediction position"],
                )
            row_kl = _per_token_kl(left, right)
            if row_kl is None:
                return KLReport(
                    validity=Validity.INVALID.value,
                    provenance=evidence,
                    errors=["nonfinite KL at a selected prediction position"],
                )
            values = row_kl.cpu().tolist()
            for position, value in zip(positions.tolist(), values, strict=True):
                if not math.isfinite(value):
                    return KLReport(
                        validity=Validity.INVALID.value,
                        provenance=evidence,
                        errors=["nonfinite KL at a selected prediction position"],
                    )
                total += value
                maximum = max(maximum, value)
                entry = phase.setdefault(labels[position], {"token_count": 0, "total_kl": 0.0, "max_kl": 0.0})
                entry["token_count"] += 1
                entry["total_kl"] += value
                entry["max_kl"] = max(entry["max_kl"], value)
    for entry in phase.values():
        entry["mean_kl"] = entry["total_kl"] / entry["token_count"]
        if not (
            math.isfinite(entry["total_kl"]) and math.isfinite(entry["mean_kl"]) and math.isfinite(entry["max_kl"])
        ):
            return KLReport(
                validity=Validity.INVALID.value,
                provenance=evidence,
                errors=["nonfinite phase KL aggregate"],
            )
    count = int(indices.numel())
    mean_kl = total / count
    if not (math.isfinite(total) and math.isfinite(mean_kl) and math.isfinite(maximum)):
        return KLReport(
            validity=Validity.INVALID.value,
            provenance=evidence,
            errors=["nonfinite KL aggregate"],
        )
    return KLReport(
        validity=Validity.VALID.value,
        token_count=count,
        total_kl=total,
        mean_kl=mean_kl,
        max_kl=maximum,
        phase_aggregates=phase,
        provenance=evidence,
    )


@contextmanager
def observation_mode(*models: nn.Module) -> Iterator[None]:
    """Run models in eval + inference_mode, restoring training flags and asserting zero weight mutation."""
    unique = list({id(model): model for model in models}.values())
    modes = {module: module.training for model in unique for module in model.modules()}
    versions = {
        (id(model), name): (param, param._version, param.data_ptr())
        for model in unique
        for name, param in model.named_parameters()
    }
    try:
        for model in unique:
            model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes.items():
            module.training = training
        current = {(id(model), name): param for model in unique for name, param in model.named_parameters()}
        if versions.keys() != current.keys() or any(
            current[key] is not param or param._version != ver or param.data_ptr() != ptr
            for key, (param, ver, ptr) in versions.items()
        ):
            raise RuntimeError("diagnostic forward mutated model parameters")


def _single_model_device(model: Any, expected: Any) -> bool:
    """Return True only when parameters, buffers, and hf_device_map prove placement solely on `expected`."""
    expected_str = str(expected)
    if not expected_str or expected_str == "meta":
        return False
    devices: set[str] = set()
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict):
        for loc in hf_map.values():
            loc_str = f"cuda:{loc}" if isinstance(loc, int) else str(loc)
            if loc_str in ("disk", "meta"):
                return False
            devices.add(loc_str)
    for attr in ("parameters", "buffers"):
        fn = getattr(model, attr, None)
        if callable(fn):
            for tensor in fn():
                dev = getattr(tensor, "device", None)
                if dev is None:
                    continue
                dev_str = str(dev)
                if getattr(dev, "type", None) == "meta" or dev_str == "meta":
                    return False
                devices.add(dev_str)
    return devices == {expected_str}


def forward_logits(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor,
    model_inputs: dict[str, Any] | None = None,
    *,
    logits_to_keep: Tensor | int | None = None,
    observation_context: Callable[[], Any] | None = None,
) -> Tensor:
    """Generic uncached PyTorch forward pass with optional `logits_to_keep` selection."""
    extras = dict(model_inputs or {})
    forbidden = {
        "input_ids",
        "attention_mask",
        "past_key_values",
        "cache_params",
        "use_cache",
        "return_dict",
        "logits_to_keep",
    } & set(extras)
    if forbidden:
        raise ValueError(f"model_inputs cannot override diagnostic ownership: {sorted(forbidden)}")

    device = input_embedding_device(model, default=input_ids.device)
    params = inspect.signature(model.forward).parameters
    kwargs: dict[str, Any] = {
        "input_ids": input_ids.to(device=device),
        "attention_mask": attention_mask.to(device=device),
        **extras,
    }
    if "use_cache" in params:
        kwargs["use_cache"] = False
    if "past_key_values" in params:
        kwargs["past_key_values"] = None
    if "return_dict" in params:
        kwargs["return_dict"] = True

    post_select: Tensor | None = None
    if logits_to_keep is not None:
        if "logits_to_keep" in params:
            if isinstance(logits_to_keep, Tensor):
                if _single_model_device(model, device):
                    kwargs["logits_to_keep"] = logits_to_keep.to(device=device, dtype=torch.long)
                else:
                    post_select = logits_to_keep
            else:
                kwargs["logits_to_keep"] = logits_to_keep
        elif isinstance(logits_to_keep, Tensor):
            post_select = logits_to_keep

    with observation_mode(model):
        with observation_context() if observation_context is not None else nullcontext():
            output = model(**kwargs)
        logits = getattr(output, "logits", output)
        if not isinstance(logits, Tensor):
            raise ValueError("model forward did not return a logits Tensor")
        if post_select is not None:
            logits_device = getattr(logits, "device", device)
            logits = logits.index_select(1, post_select.to(device=logits_device, dtype=torch.long))
        return logits


def teacher_forced_trajectory_kl(
    base_model: nn.Module,
    candidate_model: nn.Module,
    input_ids: Tensor,
    *,
    candidate_input_ids: Tensor | None = None,
    attention_mask: Tensor | None = None,
    candidate_attention_mask: Tensor | None = None,
    prediction_mask: Tensor | None = None,
    sample_positions: list[int] | None = None,
    phase_labels: Any = None,
    chunk_tokens: int = 32,
    model_inputs: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> KLReport:
    """Teacher-force aligned target positions (`logits[t-1]` predicts `input_ids[t]`) across two PyTorch models."""
    ids = _token_tensor(input_ids)
    other = ids if candidate_input_ids is None else _token_tensor(candidate_input_ids)
    if ids.ndim != 2 or ids.shape[1] < 2:
        raise ValueError("teacher forcing requires [batch, tokens] with at least two tokens")
    evidence = dict(
        provenance or {},
        causal_alignment="logits[t-1] predicts token_ids[t]",
        fresh_state=True,
        cache_reuse=False,
        input_ids_hash=hash_json(ids.tolist()),
    )
    if ids.shape != other.shape or not torch.equal(ids, other):
        return KLReport(
            validity=Validity.INVALID.value,
            provenance=evidence,
            errors=["different original token prefixes invalidate paired trajectory KL"],
        )
    padding = (
        torch.ones_like(ids, dtype=torch.bool)
        if attention_mask is None
        else _binary_mask(attention_mask, ids.shape, "attention_mask")
    )
    other_padding = (
        padding
        if candidate_attention_mask is None
        else _binary_mask(candidate_attention_mask, ids.shape, "candidate_attention_mask")
    )
    if not torch.equal(padding, other_padding):
        return KLReport(
            validity=Validity.INVALID.value,
            provenance=evidence,
            errors=["different padding masks invalidate paired computation"],
        )
    targets = (
        torch.ones_like(padding)
        if prediction_mask is None
        else _binary_mask(prediction_mask, ids.shape, "prediction_mask")
    )
    if sample_positions is not None:
        if len(set(sample_positions)) != len(sample_positions) or any(
            type(p) is not int or not 1 <= p < ids.shape[1] for p in sample_positions
        ):
            raise ValueError("sample_positions must be unique target indices in [1, seq_len)")
        sample = torch.zeros_like(padding)
        sample[:, sample_positions] = True
        targets = targets & sample
        evidence["sample_positions"] = list(sample_positions)

    selected = padding[:, 1:] & padding[:, :-1] & targets[:, 1:]
    labels = None
    if phase_labels is not None:
        _phase_tensor(phase_labels, tuple(ids.shape))
        labels = [list(row)[1:] for row in phase_labels]
    columns = selected.any(0).nonzero().flatten()
    if columns.numel() == 0:
        return KLReport(provenance=evidence, errors=["no eligible sampled prediction positions"])

    base = forward_logits(base_model, ids, padding, model_inputs, logits_to_keep=columns)
    candidate = forward_logits(candidate_model, other, other_padding, model_inputs, logits_to_keep=columns)
    reduced_labels = None if labels is None else [[row[index] for index in columns.tolist()] for row in labels]
    return trajectory_kl(
        base,
        candidate,
        selected.index_select(1, columns),
        base_token_ids=ids,
        candidate_token_ids=other,
        phase_labels=reduced_labels,
        chunk_tokens=chunk_tokens,
        provenance=evidence,
    )


def _finite_metric(value: Any) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        numeric = float(value)
    except OverflowError:
        return None
    return numeric if math.isfinite(numeric) and numeric >= 0.0 else None


def merge_kl_reports(reports: list[KLReport], *, provenance: dict[str, Any] | None = None) -> KLReport:
    """Token-weighted aggregate across multiple KLReports; one invalid report invalidates the merge."""
    evidence = dict(provenance or {}, input_report_count=len(reports))
    invalid = [report for report in reports if report.validity == Validity.INVALID.value]
    if invalid:
        return KLReport(
            validity=Validity.INVALID.value,
            errors=[err for report in invalid for err in report.errors] or ["invalid trajectory KL report"],
            provenance=evidence,
        )
    missing = [idx for idx, report in enumerate(reports) if report.validity != Validity.VALID.value]
    valid = [report for report in reports if report.validity == Validity.VALID.value]
    for report in valid:
        if type(report.token_count) is not int or report.token_count <= 0:
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["invalid token_count in merged report"],
                provenance=evidence,
            )
    count = sum(report.token_count for report in valid)
    if not count:
        return KLReport(provenance=evidence, errors=["no valid trajectory positions"])
    phases: dict[str, Any] = {}
    totals: list[float] = []
    maxes: list[float] = []
    for report in valid:
        rep_total = _finite_metric(report.total_kl)
        rep_mean = _finite_metric(report.mean_kl)
        rep_max = _finite_metric(report.max_kl)
        if rep_total is None or rep_mean is None or rep_max is None:
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["nonfinite or negative KL in merged report"],
                provenance=evidence,
            )
        try:
            expected_mean = rep_total / report.token_count
        except OverflowError:
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["invalid token_count in merged report"],
                provenance=evidence,
            )
        if (
            not math.isclose(rep_mean, expected_mean, rel_tol=1e-9, abs_tol=1e-9)
            or rep_mean > rep_max * (1.0 + 1e-9) + 1e-12
            or rep_max > rep_total * (1.0 + 1e-9) + 1e-12
        ):
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["inconsistent KL summary in merged report"],
                provenance=evidence,
            )
        totals.append(rep_total)
        maxes.append(rep_max)
        if not isinstance(report.phase_aggregates, dict):
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["invalid phase_aggregates in merged report"],
                provenance=evidence,
            )
        phase_tokens = 0
        phase_total = 0.0
        phase_max = 0.0
        for label, values in report.phase_aggregates.items():
            if (
                not isinstance(label, str)
                or not label
                or not isinstance(values, dict)
                or type(values.get("token_count")) is not int
                or values["token_count"] <= 0
            ):
                return KLReport(
                    validity=Validity.INVALID.value,
                    errors=["invalid phase aggregate in merged report"],
                    provenance=evidence,
                )
            p_total = _finite_metric(values.get("total_kl"))
            p_mean = _finite_metric(values.get("mean_kl"))
            p_max = _finite_metric(values.get("max_kl"))
            if p_total is None or p_mean is None or p_max is None:
                return KLReport(
                    validity=Validity.INVALID.value,
                    errors=["nonfinite or negative phase KL in merged report"],
                    provenance=evidence,
                )
            try:
                expected_p_mean = p_total / values["token_count"]
            except OverflowError:
                return KLReport(
                    validity=Validity.INVALID.value,
                    errors=["invalid phase aggregate in merged report"],
                    provenance=evidence,
                )
            if (
                not math.isclose(p_mean, expected_p_mean, rel_tol=1e-9, abs_tol=1e-9)
                or p_mean > p_max * (1.0 + 1e-9) + 1e-12
                or p_max > p_total * (1.0 + 1e-9) + 1e-12
            ):
                return KLReport(
                    validity=Validity.INVALID.value,
                    errors=["inconsistent phase KL summary in merged report"],
                    provenance=evidence,
                )
            phase_tokens += values["token_count"]
            phase_total += p_total
            phase_max = max(phase_max, p_max)
            entry = phases.setdefault(label, {"token_count": 0, "total_kl": 0.0, "max_kl": 0.0})
            entry["token_count"] += values["token_count"]
            entry["total_kl"] += p_total
            entry["max_kl"] = max(entry["max_kl"], p_max)
        if report.phase_aggregates and (
            phase_tokens != report.token_count
            or not math.isfinite(phase_total)
            or not math.isclose(phase_total, rep_total, rel_tol=1e-9, abs_tol=1e-9)
            or not math.isclose(phase_max, rep_max, rel_tol=1e-9, abs_tol=1e-9)
        ):
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["inconsistent phase_aggregates in merged report"],
                provenance=evidence,
            )
    if phases and not all(report.phase_aggregates for report in valid):
        phases = {}
    total = sum(totals)
    maximum = max(maxes)
    for entry in phases.values():
        try:
            entry["mean_kl"] = entry["total_kl"] / entry["token_count"]
        except OverflowError:
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["nonfinite phase KL in merged report"],
                provenance=evidence,
            )
        if not (
            math.isfinite(entry["total_kl"]) and math.isfinite(entry["mean_kl"]) and math.isfinite(entry["max_kl"])
        ):
            return KLReport(
                validity=Validity.INVALID.value,
                errors=["nonfinite phase KL in merged report"],
                provenance=evidence,
            )
    try:
        mean_kl = total / count
    except OverflowError:
        return KLReport(
            validity=Validity.INVALID.value,
            errors=["nonfinite KL aggregate in merged report"],
            provenance=evidence,
        )
    if not (math.isfinite(total) and math.isfinite(mean_kl) and math.isfinite(maximum)):
        return KLReport(
            validity=Validity.INVALID.value,
            errors=["nonfinite KL aggregate in merged report"],
            provenance=evidence,
        )
    return KLReport(
        validity=Validity.INCONCLUSIVE.value if missing else Validity.VALID.value,
        token_count=count,
        total_kl=total,
        mean_kl=mean_kl,
        max_kl=maximum,
        phase_aggregates=phases,
        provenance=evidence,
        errors=["some trajectory samples have no valid measurements"] if missing else [],
    )
