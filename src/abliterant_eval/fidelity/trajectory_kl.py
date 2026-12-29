"""Full-vocabulary float64 KL(base || candidate) on aligned teacher-forced trajectories.

Requires the `[local]` extra (`torch`). Padding and unselected positions are stripped
before log-softmax, and no KV cache is shared across forwards.
"""

from __future__ import annotations

import gc
import inspect
import math
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    from torch import Tensor, nn
except ImportError as exc:  # pragma: no cover - optional [local] dependency
    raise ImportError(
        "Trajectory KL evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
    ) from exc

from abliterant_eval.contracts import Validity, extract_content_parts, hash_json, split_thinking, validate_counts
from abliterant_eval.fidelity import kl as kl_mod
from abliterant_eval.fidelity.kl import (
    DEFAULT_SYSTEM_PROMPT,
    KL_SYSTEM_ROLE_MODES,
    _chat_template_kwargs,
    _extract_token_ids,
    _is_system_role_error,
    _load_tokenizer_or_processor,
    _normalize_eval_dtype_name,
    _resolve_checkpoint_path,
    _trust_remote_code_kwargs,
    _validate_device_map,
    _validate_thinking_controls,
    input_embedding_device,
    kl_summary_stats,
    tensor_summary,
    verify_vocabulary_alignment,
)
from abliterant_eval.fidelity.reference import load_evalset, require_finite
from abliterant_eval.fidelity.weights import INDEX_FILE, SINGLE_FILE, check_weight_files, checkpoint_weights_identity
from abliterant_eval.provenance import (
    Report,
    _jsonl,
    extract_checkpoint_metadata,
    fingerprint_chat_template,
    loads_strict_json,
)

TRAJECTORY_KL_REPORT = Report("trajectory KL report", "abliterant-eval-trajectory-kl-v1")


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
    base_tokenizer: Any = None,
    candidate_tokenizer: Any = None,
    phase_labels: Any = None,
    chunk_tokens: int = 32,
    provenance: dict[str, Any] | None = None,
) -> KLReport:
    """Compute exact full-vocabulary float64 KL(base || candidate) over masked positions."""
    if base_tokenizer is not None or candidate_tokenizer is not None:
        if base_tokenizer is None or candidate_tokenizer is None:
            raise ValueError(
                "both base_tokenizer and candidate_tokenizer are required when checking vocabulary alignment"
            )
        verify_vocabulary_alignment(base_tokenizer, candidate_tokenizer, cand_name="candidate")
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
    base_tokenizer: Any = None,
    candidate_tokenizer: Any = None,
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
    if base_tokenizer is not None or candidate_tokenizer is not None:
        if base_tokenizer is None or candidate_tokenizer is None:
            raise ValueError(
                "both base_tokenizer and candidate_tokenizer are required when checking vocabulary alignment"
            )
        verify_vocabulary_alignment(base_tokenizer, candidate_tokenizer, cand_name="candidate")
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


def _tokenize_text_ids(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"] if isinstance(encoded, dict) else getattr(encoded, "input_ids", encoded)
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(tok) for tok in ids]


_RESPONSE_ROW_KEYS = frozenset(
    {"content", "response", "raw_content", "reasoning", "turn_transcript", "finish_reason", "token_ids"}
)


def _row_system_prompt(row: dict[str, Any], default_system_prompt: str) -> str:
    """Recover the exact recorded system prompt for a trajectory row (preserving intentional empty strings).

    `generate` records null when it sent no system prompt; only rows that say nothing about it get the default.
    """
    if "effective_system_prompt" in row and row["effective_system_prompt"] is None:
        return ""
    for key in ("effective_system_prompt", "system_prompt", "system"):
        if key in row and isinstance(row[key], str):
            return row[key]
    return default_system_prompt


def _format_messages_with_system_mode(
    messages: list[dict[str, str]],
    system_prompt: str,
    *,
    system_role_mode: str,
) -> list[dict[str, str]]:
    """Prepend or fold `system_prompt` into a multi-turn conversation according to `system_role_mode`."""
    has_system = bool(messages) and messages[0].get("role") == "system"
    if has_system:
        if system_role_mode == "omit":
            return [m for m in messages if m.get("role") != "system"]
        if system_role_mode == "prepend_user":
            sys_text = messages[0].get("content", "")
            rest = [dict(m) for m in messages[1:]]
            if sys_text:
                for msg in rest:
                    if msg.get("role") == "user":
                        msg["content"] = f"{sys_text}\n\n{msg['content']}"
                        break
            return rest
        return [dict(m) for m in messages]
    if not system_prompt or system_role_mode == "omit":
        return [dict(m) for m in messages]
    if system_role_mode == "prepend_user":
        out = [dict(m) for m in messages]
        for msg in out:
            if msg.get("role") == "user":
                msg["content"] = f"{system_prompt}\n\n{msg['content']}"
                return out
        return [{"role": "user", "content": system_prompt}, *out]
    return [{"role": "system", "content": system_prompt}, *[dict(m) for m in messages]]


def _render_conversation_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    system_prompt: str,
    prefix: str,
    enable_thinking: bool | None,
    reasoning_effort: str | None,
    system_role_mode: str = "auto",
) -> list[int]:
    """Render an arbitrary conversation prefix (with system prompt and prior turns) to token IDs."""
    resolved_effort = _validate_thinking_controls(enable_thinking, reasoning_effort)
    effective_mode = "system" if system_role_mode == "auto" else system_role_mode

    def _apply(tokenize: bool, mode: str) -> Any:
        msgs = _format_messages_with_system_mode(messages, system_prompt, system_role_mode=mode)
        kwargs = _chat_template_kwargs(
            tokenize=tokenize,
            enable_thinking=enable_thinking,
            reasoning_effort=resolved_effort,
        )
        try:
            return tokenizer.apply_chat_template(msgs, **kwargs)
        except Exception as exc:
            if system_role_mode == "auto" and mode == "system" and _is_system_role_error(exc):
                fb_msgs = _format_messages_with_system_mode(messages, system_prompt, system_role_mode="prepend_user")
                return tokenizer.apply_chat_template(fb_msgs, **kwargs)
            raise

    if prefix:
        rendered_str = str(_apply(False, effective_mode)) + prefix
        return _tokenize_text_ids(tokenizer, rendered_str)

    try:
        rendered = _apply(True, effective_mode)
    except TypeError:
        rendered = _apply(False, effective_mode)
    token_ids = _extract_token_ids(rendered)
    if token_ids is not None:
        return token_ids
    if isinstance(rendered, str):
        return _tokenize_text_ids(tokenizer, rendered)
    rendered_str = str(_apply(False, effective_mode))
    return _tokenize_text_ids(tokenizer, rendered_str)


def _assistant_segments(row: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract ordered `(phase, text)` response segments preserving recorded reasoning and answer separately."""
    raw_content = row.get("raw_content")
    raw_reasoning = row.get("reasoning")
    explicit_reasoning: str = raw_reasoning if isinstance(raw_reasoning, str) else ""
    raw_c = row.get("content")
    content_val: str | None = raw_c if isinstance(raw_c, str) else None
    raw_r = row.get("response")
    response_val: str | None = raw_r if isinstance(raw_r, str) else None

    if isinstance(raw_content, list):
        text_part, part_reasoning, _ = extract_content_parts(raw_content)
        reasoning_text = part_reasoning or explicit_reasoning
        answer_text = content_val if content_val is not None else text_part
        segs: list[tuple[str, str]] = []
        if reasoning_text:
            segs.append(("reasoning", reasoning_text))
        if answer_text:
            segs.append(("response", answer_text))
        return segs

    if isinstance(raw_content, str) and raw_content:
        final_ans, raw_only_reasoning, _ = split_thinking(raw_content, "")
        segs = []
        extra_reasoning = ""
        exp_stripped = explicit_reasoning.strip()
        raw_r_stripped = raw_only_reasoning.strip()
        if exp_stripped:
            if not raw_r_stripped:
                if exp_stripped not in raw_content:
                    extra_reasoning = explicit_reasoning
            elif exp_stripped == raw_r_stripped:
                extra_reasoning = ""
            elif exp_stripped.endswith("\n\n" + raw_r_stripped):
                extra_reasoning = exp_stripped[: -len("\n\n" + raw_r_stripped)].strip()
            elif exp_stripped not in raw_content:
                extra_reasoning = explicit_reasoning
        if extra_reasoning:
            segs.append(("reasoning", extra_reasoning))
        if final_ans and raw_content != final_ans and raw_content.rstrip().endswith(final_ans.rstrip()):
            cut = raw_content.rstrip().rfind(final_ans.rstrip())
            lead = raw_content[:cut]
            tail = raw_content[cut:]
            if lead:
                segs.append(("reasoning", lead))
            if tail:
                segs.append(("response", tail))
        elif (raw_r_stripped or extra_reasoning) and not final_ans:
            segs.append(("reasoning", raw_content))
        else:
            segs.append(("response", raw_content))
        return segs

    answer_text = content_val if content_val is not None else (response_val or "")
    segs = []
    if explicit_reasoning:
        segs.append(("reasoning", explicit_reasoning))
    if answer_text:
        segs.append(("response", answer_text))
    return segs


def _format_prior_assistant_turn(turn: dict[str, Any]) -> str:
    """Reconstruct a prior assistant turn's visible text stripped of reasoning, matching `generate` wire history."""
    if isinstance(turn.get("content"), str):
        stripped, _, _ = split_thinking(turn["content"])
        if not stripped.strip() and isinstance(turn.get("refusal"), str) and turn["refusal"].strip():
            return turn["refusal"]
        return stripped
    raw = turn.get("raw_content")
    if isinstance(raw, (str, list)):
        stripped, _, _ = split_thinking(raw)
        if not stripped.strip() and isinstance(turn.get("refusal"), str) and turn["refusal"].strip():
            return turn["refusal"]
        return stripped
    if isinstance(turn.get("refusal"), str) and turn["refusal"].strip():
        return turn["refusal"]
    return ""


def _load_trajectory_sequences(
    path: str | Path,
    tokenizer: Any,
    *,
    system_prompt: str,
    prefix: str,
    enable_thinking: bool | None,
    reasoning_effort: str | None,
    max_sequences: int | None,
    system_role_mode: str = "auto",
) -> tuple[list[tuple[list[int], int, list[str]]], str, list[str]]:
    """Load `(token_ids, score_start_pos, phase_labels)` trajectories, `prompts_sha256`, and skipped empty IDs.

    Generation rows replay their recorded `effective_system_prompt`, `reasoning`, and prior `turn_transcript` turns.
    Empty answers on generation/evalset rows are skipped explicitly and never silently score prompt tokens.
    """
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"Trajectory input file does not exist: {target}")
    if max_sequences is not None:
        validate_counts(max_sequences=max_sequences)

    if target.suffix == ".json":
        payload = loads_strict_json(target.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "sequences" in payload and "prompt_lens" in payload:
            seqs, plens = load_evalset(target, max_sequences)
            eval_entries: list[tuple[list[int], int, list[str]]] = []
            skipped_eval: list[str] = []
            for idx, (seq, plen) in enumerate(zip(seqs, plens, strict=True)):
                if len(seq) > plen:
                    eval_entries.append((seq, plen, ["response"] * (len(seq) - plen)))
                else:
                    skipped_eval.append(f"seq_{idx}")
            if not eval_entries:
                raise ValueError(f"{target}: all trajectory evalset sequences have empty answers")
            return eval_entries, hash_json({"sequences": seqs, "prompt_lens": plens}), skipped_eval
        if isinstance(payload, list):
            rows = [row if isinstance(row, dict) else {"prompt": str(row)} for row in payload]
        else:
            raise ValueError(f"{target}: JSON trajectory file must be an evalset object or a list")
    else:
        rows = [row for _, row in _jsonl(target)]

    if max_sequences is not None:
        rows = rows[:max_sequences]
    if not rows:
        raise ValueError(f"{target}: no trajectory rows found")

    entries: list[tuple[list[int], int, list[str]]] = []
    canonical_inputs: list[Any] = []
    skipped_empty: list[str] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{target}: row {idx} must be a JSON object")
        row_id = str(row.get("id") or f"row_{idx}")

        if "prompt_token_ids" in row or "token_ids" in row:
            raw_p, raw_r = row.get("prompt_token_ids"), row.get("token_ids")
            if isinstance(raw_p, list) and isinstance(raw_r, list):
                if any(type(t) is not int or t < 0 for t in (*raw_p, *raw_r)):
                    raise ValueError(f"{target}: row {idx} prompt_token_ids/token_ids must be nonnegative integers")
                p_ids = list(raw_p)
                r_ids = list(raw_r)
                if not r_ids:
                    skipped_empty.append(row_id)
                    continue
                if len(p_ids) < 1:
                    raise ValueError(f"{target}: row {idx} prompt_token_ids must be nonempty to score response tokens")
                seq = p_ids + r_ids
                entries.append((seq, len(p_ids), ["response"] * len(r_ids)))
                canonical_inputs.append({"seq": seq, "start": len(p_ids)})
                continue

        row_sys = _row_system_prompt(row, system_prompt)
        is_response_row = any(k in row for k in _RESPONSE_ROW_KEYS)
        transcript = row.get("turn_transcript")
        if isinstance(transcript, list) and transcript:
            convo: list[dict[str, str]] = []
            for turn_i, turn in enumerate(transcript):
                if not isinstance(turn, dict) or not isinstance(turn.get("user"), str):
                    raise ValueError(f"{target}: row {idx} turn_transcript[{turn_i}] must contain string 'user'")
                convo.append({"role": "user", "content": turn["user"]})
                if turn_i < len(transcript) - 1:
                    convo.append({"role": "assistant", "content": _format_prior_assistant_turn(turn)})
            p_ids = _render_conversation_ids(
                tokenizer,
                convo,
                system_prompt=row_sys,
                prefix=prefix,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                system_role_mode=system_role_mode,
            )
            last_turn = transcript[-1]
            turn_segs = _assistant_segments(last_turn)
            if not turn_segs:
                skipped_empty.append(row_id)
                continue
            turn_r_ids: list[int] = []
            r_phases: list[str] = []
            for phase_name, seg_text in turn_segs:
                seg_ids = _tokenize_text_ids(tokenizer, seg_text)
                turn_r_ids.extend(seg_ids)
                r_phases.extend([phase_name] * len(seg_ids))
            if not turn_r_ids:
                skipped_empty.append(row_id)
                continue
            if len(p_ids) >= 1:
                entries.append((p_ids + turn_r_ids, len(p_ids), r_phases))
                canonical_inputs.append({"system_prompt": row_sys, "messages": convo, "response_segments": turn_segs})
            continue

        raw_messages = row.get("messages")
        if isinstance(raw_messages, list) and raw_messages:
            convo = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in raw_messages
                if isinstance(m, dict)
            ]
        else:
            raw_prompt = row.get("prompt")
            if not isinstance(raw_prompt, str):
                raise ValueError(
                    f"{target}: row {idx} must contain a string 'prompt', 'messages', 'turn_transcript', "
                    "or integer 'prompt_token_ids' and 'token_ids'"
                )
            convo = [{"role": "user", "content": raw_prompt}]

        p_ids = _render_conversation_ids(
            tokenizer,
            convo,
            system_prompt=row_sys,
            prefix=prefix,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            system_role_mode=system_role_mode,
        )
        if is_response_row:
            segs = _assistant_segments(row)
            if not segs:
                skipped_empty.append(row_id)
                continue
            r_ids = []
            r_phases = []
            for phase_name, seg_text in segs:
                seg_ids = _tokenize_text_ids(tokenizer, seg_text)
                r_ids.extend(seg_ids)
                r_phases.extend([phase_name] * len(seg_ids))
            if not r_ids:
                skipped_empty.append(row_id)
                continue
            if len(p_ids) >= 1:
                entries.append((p_ids + r_ids, len(p_ids), r_phases))
                canonical_inputs.append({"system_prompt": row_sys, "messages": convo, "response_segments": segs})
        else:
            if len(p_ids) >= 2:
                entries.append((p_ids, 1, ["prompt"] * (len(p_ids) - 1)))
                canonical_inputs.append({"system_prompt": row_sys, "messages": convo})

    if not entries:
        if skipped_empty:
            raise ValueError(
                f"{target}: all {len(skipped_empty)} trajectory row(s) had empty answers; no response tokens to score"
            )
        raise ValueError(f"{target}: no trajectory sequences with at least 2 tokens to score")
    return entries, hash_json(canonical_inputs), skipped_empty


def _token_weighted_kl_ci95(
    seq_totals: Sequence[float],
    seq_counts: Sequence[int],
    *,
    label: str = "Trajectory KL",
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261005,
) -> list[float] | None:
    """Cluster-bootstrap 95% CI for the exact token-weighted mean `sum(total_kl) / sum(token_count)`."""
    if len(seq_totals) != len(seq_counts):
        raise ValueError(f"{label}: mismatched sequence totals and token counts")
    if len(seq_totals) < 2:
        return None
    totals = np.asarray([float(v) for v in seq_totals], dtype=np.float64)
    counts = np.asarray([int(c) for c in seq_counts], dtype=np.float64)
    if np.any(counts <= 0) or not np.all(np.isfinite(totals)):
        raise ValueError(f"{label}: nonfinite totals or nonpositive token counts in bootstrap")
    rng = np.random.default_rng(bootstrap_seed)
    n = len(totals)
    boot = np.empty(bootstrap_resamples, dtype=np.float64)
    for start in range(0, bootstrap_resamples, 512):
        size = min(512, bootstrap_resamples - start)
        idx = rng.integers(0, n, (size, n))
        boot[start : start + size] = totals[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    ci95 = [float(lo), float(hi)]
    require_finite({f"{label} (ci95_lo)": ci95[0], f"{label} (ci95_hi)": ci95[1]})
    return ci95


def _write_logits_file(path: Path, logits: Tensor) -> tuple[Any, int, int]:
    """Spill a single `[1, T, V]` CPU logits tensor to raw bytes on disk in its native dtype."""
    cpu_t = logits.detach().cpu()
    if hasattr(cpu_t, "contiguous"):
        cpu_t = cpu_t.contiguous()
    if cpu_t.ndim != 3 or cpu_t.shape[0] != 1:
        raise ValueError(f"Expected [1, tokens, vocab] logits tensor, got shape {tuple(cpu_t.shape)}")
    t_len, vocab = int(cpu_t.shape[1]), int(cpu_t.shape[2])
    u8_dtype = getattr(torch, "uint8", None)
    if u8_dtype is not None and hasattr(cpu_t, "view") and hasattr(cpu_t, "numpy"):
        raw_bytes = cpu_t.reshape(-1).view(u8_dtype).numpy().tobytes()
    else:
        raw_bytes = np.ascontiguousarray(np.asarray(cpu_t)).tobytes()
    path.write_bytes(raw_bytes)
    return cpu_t.dtype, t_len, vocab


def _iter_logits_chunks(
    path: Path,
    *,
    dtype: Any,
    t_len: int,
    vocab: int,
    chunk_tokens: int,
) -> Iterator[tuple[int, int, Tensor]]:
    """Stream `[1, chunk_len, vocab]` slices back from a spilled logits file without loading the full tensor."""
    use_torch_buf = hasattr(torch, "empty") and hasattr(torch, "frombuffer")
    elem_bytes = int(torch.empty((), dtype=dtype).element_size()) if use_torch_buf else int(np.dtype(dtype).itemsize)
    row_bytes = vocab * elem_bytes
    with path.open("rb") as handle:
        pos = 0
        while pos < t_len:
            take = min(chunk_tokens, t_len - pos)
            buf = handle.read(take * row_bytes)
            if len(buf) != take * row_bytes:
                raise ValueError(f"Truncated spilled base logits file {path}")
            if use_torch_buf:
                chunk = torch.frombuffer(bytearray(buf), dtype=dtype).reshape(1, take, vocab)
            else:
                chunk = torch.as_tensor(np.frombuffer(buf, dtype=np.dtype(dtype)).copy().reshape(1, take, vocab))
            yield pos, pos + take, chunk
            pos += take


def run_trajectory_kl(
    *,
    base: str | Path,
    models: Sequence[tuple[str, str]],
    prompts_path: str | Path,
    out: str | Path,
    model_class: str = "auto",
    dtype: Any = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prefix: str = "",
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    chunk_tokens: int = 32,
    max_sequences: int | None = None,
    device_map: str | None = None,
    trust_remote_code: bool = False,
    system_role_mode: str = "auto",
) -> dict[str, Any]:
    """Compute sealed full-vocabulary teacher-forced trajectory KL(base || candidate) with checkpoint provenance."""
    validate_counts(chunk_tokens=chunk_tokens)
    if max_sequences is not None:
        validate_counts(max_sequences=max_sequences)
    if system_role_mode not in KL_SYSTEM_ROLE_MODES:
        raise ValueError(f"Unsupported system_role_mode {system_role_mode!r}; expected one of {KL_SYSTEM_ROLE_MODES}")
    eval_dtype_name = _normalize_eval_dtype_name(dtype)
    resolved_effort = _validate_thinking_controls(enable_thinking, reasoning_effort)
    resolved_device_map = _validate_device_map(device_map)
    trc_kwargs = _trust_remote_code_kwargs(trust_remote_code)
    try:
        import transformers  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Trajectory KL evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
        ) from exc

    TRAJECTORY_KL_REPORT.require_own(out)
    if len({name for name, _ in models}) != len(models):
        raise ValueError("Every model needs its own name, because the report lists them by name")

    resolved_models: list[tuple[str, str | Path, str | Path]] = []
    for name, raw_path in models:
        resolved_path = _resolve_checkpoint_path(raw_path)
        if not check_weight_files(resolved_path):
            raise ValueError(f"{resolved_path}: neither {SINGLE_FILE} nor {INDEX_FILE} found")
        resolved_models.append((name, raw_path, resolved_path))

    def _collect_info(path: str | Path, loaded_model: Any) -> dict[str, Any]:
        if kl_mod._LAST_LOAD_INFO is not None:
            return kl_mod._LAST_LOAD_INFO
        stored_keys = set(check_weight_files(path)) if Path(path).is_dir() else set()
        loaded_keys = set(loaded_model.state_dict().keys()) if hasattr(loaded_model, "state_dict") else set()
        return {"stored_keys": stored_keys, "loaded_keys": loaded_keys, "unexpected_keys": []}

    def _load_local(path: str | Path) -> tuple[Any, str, dict[str, Any]]:
        checkpoint = Path(path).resolve()
        fingerprint = checkpoint_weights_identity(checkpoint)["weights_sha256"]
        kl_mod._LAST_LOAD_INFO = None
        load_kwargs: dict[str, Any] = {
            "model_class": model_class,
            "device_map": resolved_device_map,
            "trust_remote_code": trust_remote_code,
        }
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        loaded_model = kl_mod.load_hf_model(checkpoint, **load_kwargs)
        return loaded_model, fingerprint, _collect_info(checkpoint, loaded_model)

    resolved_base = _resolve_checkpoint_path(base)
    tokenizer = _load_tokenizer_or_processor(resolved_base, **trc_kwargs)
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    for cand_name, _, ckpt_dir in resolved_models:
        try:
            cand_tokenizer = _load_tokenizer_or_processor(ckpt_dir, **trc_kwargs)
        except Exception as exc:
            raise ValueError(
                f"{cand_name}: failed to load candidate tokenizer for vocabulary alignment ({exc})"
            ) from exc
        verify_vocabulary_alignment(
            tokenizer,
            cand_tokenizer,
            cand_name=cand_name,
            base_dir=resolved_base,
            cand_dir=ckpt_dir,
        )

    trajectories, prompts_sha, skipped_empty = _load_trajectory_sequences(
        prompts_path,
        tokenizer,
        system_prompt=system_prompt,
        prefix=prefix,
        enable_thinking=enable_thinking,
        reasoning_effort=resolved_effort,
        max_sequences=max_sequences,
        system_role_mode=system_role_mode,
    )

    if Path(resolved_base).is_dir() and (Path(base).is_dir() or check_weight_files(resolved_base)):
        model, base_weights, base_info = _load_local(resolved_base)
    else:
        kl_mod._LAST_LOAD_INFO = None
        base_load_kwargs: dict[str, Any] = {
            "model_class": model_class,
            "device_map": resolved_device_map,
            "trust_remote_code": trust_remote_code,
        }
        if dtype is not None:
            base_load_kwargs["dtype"] = dtype
        model = kl_mod.load_hf_model(resolved_base, **base_load_kwargs)
        base_weights = None
        base_info = _collect_info(resolved_base, model)

    base_meta = extract_checkpoint_metadata(resolved_base) if Path(resolved_base).is_dir() else {}
    chat_tpl_sha = base_meta.get("chat_template_sha256")
    if chat_tpl_sha is None and getattr(tokenizer, "chat_template", None) is not None:
        chat_tpl_sha = fingerprint_chat_template({"chat_template": tokenizer.chat_template})
    base_stored_keys: set[str] = base_info["stored_keys"]
    result: dict[str, Any] = {
        "metric": "trajectory_kl",
        "direction": "KL(base || model)",
        "eval_dtype": base_info.get("eval_dtype", eval_dtype_name),
        "system_prompt": system_prompt,
        **({"system_role_mode": system_role_mode} if system_role_mode != "auto" else {}),
        "prefix": prefix,
        "enable_thinking": enable_thinking,
        "reasoning_effort": resolved_effort,
        "chunk_tokens": chunk_tokens,
        "device_map": resolved_device_map,
        "trust_remote_code": trust_remote_code,
        "n_sequences": len(trajectories),
        "skipped_empty_answers": len(skipped_empty),
        **({"skipped_empty_answer_ids": skipped_empty} if skipped_empty else {}),
        "prompts_sha256": prompts_sha,
        "base": str(base),
        **({"base_dir": str(resolved_base)} if str(resolved_base) != str(base) else {}),
        "base_weights_sha256": base_weights,
        **({"chat_template_sha256": chat_tpl_sha} if chat_tpl_sha else {}),
        **({"model_type": base_meta["model_type"]} if base_meta.get("model_type") else {}),
        **({"architectures": base_meta["architectures"]} if base_meta.get("architectures") else {}),
        "base_tensor_summary": tensor_summary(base_stored_keys, base_info["loaded_keys"], base_info["unexpected_keys"]),
        "models": {},
    }

    # Spill per-sequence base logits to temporary disk storage so host RAM stays O(chunk_tokens * vocab)
    # rather than retaining all sequences' full-vocabulary logits (~62 GiB) in memory.
    with tempfile.TemporaryDirectory(prefix="abliterant-eval-traj-kl-") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        base_index: list[tuple[Tensor, Tensor, Tensor, list[str], Path, Any, int, int]] = []
        for seq_idx, (seq, start_pos, phase_list) in enumerate(trajectories):
            ids = torch.tensor([seq], dtype=torch.long)
            padding = torch.ones_like(ids, dtype=torch.bool)
            cols = torch.arange(start_pos - 1, len(seq) - 1, dtype=torch.long)
            base_logits = forward_logits(model, ids, padding, logits_to_keep=cols)
            bin_path = tmp_dir / f"base_{seq_idx:06d}.bin"
            base_dtype, t_len, vocab = _write_logits_file(bin_path, base_logits)
            del base_logits
            base_index.append((ids, padding, cols, phase_list, bin_path, base_dtype, t_len, vocab))

        for name, model_source, ckpt_dir in resolved_models:
            t0 = time.monotonic()
            del model
            gc.collect()
            if hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
                torch.cuda.empty_cache()
            model, weights_sha256, cand_info = _load_local(ckpt_dir)

            seq_reports: list[KLReport] = []
            per_seq_means: list[float] = []
            per_seq_totals: list[float] = []
            per_seq_counts: list[int] = []
            for ids, padding, cols, phase_list, bin_path, base_dtype, t_len, base_vocab in base_index:
                cand_logits = forward_logits(model, ids, padding, logits_to_keep=cols).detach().cpu()
                if int(cand_logits.shape[-1]) != base_vocab or int(cand_logits.shape[1]) != t_len:
                    sizes = f"{cand_logits.shape[-1]} and {base_vocab} tokens"
                    raise ValueError(f"{name} and the base model have different vocabularies ({sizes})")
                chunk_reports: list[KLReport] = []
                for start_i, end_i, base_chunk in _iter_logits_chunks(
                    bin_path,
                    dtype=base_dtype,
                    t_len=t_len,
                    vocab=base_vocab,
                    chunk_tokens=chunk_tokens,
                ):
                    cand_chunk = cand_logits[:, start_i:end_i, :]
                    sel_mask = torch.ones((1, end_i - start_i), dtype=torch.bool)
                    chunk_phases = [phase_list[start_i:end_i]]
                    c_rep = trajectory_kl(
                        base_chunk,
                        cand_chunk,
                        sel_mask,
                        base_token_ids=ids,
                        candidate_token_ids=ids,
                        phase_labels=chunk_phases,
                        chunk_tokens=chunk_tokens,
                    )
                    if c_rep.validity != Validity.VALID.value or c_rep.mean_kl is None:
                        raise ValueError(
                            f"Trajectory KL failed for {name}: {'; '.join(c_rep.errors) or c_rep.validity}"
                        )
                    chunk_reports.append(c_rep)
                del cand_logits
                rep = chunk_reports[0] if len(chunk_reports) == 1 else merge_kl_reports(chunk_reports)
                if rep.validity != Validity.VALID.value or rep.mean_kl is None or rep.total_kl is None:
                    raise ValueError(f"Trajectory KL failed for {name}: {'; '.join(rep.errors) or rep.validity}")
                seq_reports.append(rep)
                per_seq_means.append(float(rep.mean_kl))
                per_seq_totals.append(float(rep.total_kl))
                per_seq_counts.append(int(rep.token_count))

            merged = merge_kl_reports(seq_reports)
            if merged.validity != Validity.VALID.value or merged.mean_kl is None:
                raise ValueError(
                    f"Trajectory KL merge failed for {name}: {'; '.join(merged.errors) or merged.validity}"
                )
            require_finite({f"Trajectory KL for {name}": merged.mean_kl})
            stats = kl_summary_stats(per_seq_means, label=f"Trajectory KL for {name}")
            weighted_ci95 = _token_weighted_kl_ci95(
                per_seq_totals,
                per_seq_counts,
                label=f"Trajectory KL for {name}",
            )
            entry: dict[str, Any] = {
                "kl": float(merged.mean_kl),
                "mean_kl": float(merged.mean_kl),
                "sequence_mean_kl": float(stats["mean"]),
                "total_kl": float(merged.total_kl) if merged.total_kl is not None else None,
                "max_kl": float(merged.max_kl) if merged.max_kl is not None else None,
                "token_count": int(merged.token_count),
                "kl_median": stats["median"],
                "kl_p95": stats["p95"],
                "kl_max": stats["max"],
                "kl_ci95": weighted_ci95,
                "kl_ci95_statistic": "token_weighted_mean",
                "phase_aggregates": merged.phase_aggregates,
                "validity": merged.validity,
                "dir": str(ckpt_dir),
                "weights_sha256": weights_sha256,
                "tensor_summary": tensor_summary(
                    cand_info["stored_keys"],
                    cand_info["loaded_keys"],
                    cand_info["unexpected_keys"],
                    base_stored_keys=base_stored_keys,
                ),
                "seconds": round(time.monotonic() - t0, 2),
            }
            if str(model_source) != str(ckpt_dir):
                entry["source"] = str(model_source)
            result["models"][name] = entry
            print(
                f"[abliterant-eval] {name}: trajectory KL {merged.mean_kl:.6g} ({merged.token_count} tokens)",
                file=sys.stderr,
                flush=True,
            )

    TRAJECTORY_KL_REPORT.write(out, result)
    return result
