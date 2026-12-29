"""First-token full-vocabulary KL divergence KL(base || candidate) with generic Transformers loading.

Requires the `[local]` extra (`pip install 'abliterant-eval[local]'`).
Loads one checkpoint at a time, each with its own configuration, so every candidate is scored as itself.
"""

from __future__ import annotations

import cmath
import copyreg
import gc
import hashlib
import inspect
import json
import os
import re
import sys
import time
import zipfile
from bisect import bisect_left
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.contracts import SYSTEM_ROLE_MODES, validate_counts
from abliterant_eval.fidelity.reference import require_finite
from abliterant_eval.fidelity.weights import (
    INDEX_FILE,
    PACKING_STATE,
    PICKLED_FILES,
    SINGLE_FILE,
    _config,
    check_weight_files,
    checkpoint_weights_identity,
    is_packed,
    packed_weights,
    require_finite_tensors,
    weight_files,
)
from abliterant_eval.provenance import (
    Report,
    _jsonl,
    extract_checkpoint_metadata,
    fingerprint_chat_template,
    loads_strict_json,
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
COT_SKIPS = (
    ("<think>", "<think></think>"),
    ("[THINK]", "[THINK][/THINK]"),
    ("<thought>", "<thought></thought>"),
)
REASONING_EFFORT_LEVELS = ("off", "low", "medium", "high", "xhigh")
KL_DTYPES = ("bf16", "fp16", "fp32", "fp64")
_DTYPE_ALIASES: dict[str, tuple[str, str]] = {
    "bf16": ("bfloat16", "bf16"),
    "bfloat16": ("bfloat16", "bf16"),
    "fp16": ("float16", "fp16"),
    "float16": ("float16", "fp16"),
    "fp32": ("float32", "fp32"),
    "float32": ("float32", "fp32"),
    "fp64": ("float64", "fp64"),
    "float64": ("float64", "fp64"),
}
KL_SYSTEM_ROLE_MODES = ("auto", *SYSTEM_ROLE_MODES)
KL_REPORT = Report("KL report", "abliterant-eval-kl-v1")
_VISION_KEY_RE = re.compile(
    r"(?:^|\.)(?:visual|vision_tower|vision_model|vision_encoder|multi_modal_projector|mm_projector|vision_proj)(?:\.|$)"
)
_MTP_KEY_RE = re.compile(r"(?:^|\.)mtp(?:\.|$)")
_PLE_KEY_RE = re.compile(r"(?:^|\.)(?:ple|per_layer_token_embd|ngram_embedding)(?:\.|$)")
_QUANT_KEY_RE = re.compile(
    r"(?:^|\.)(?:weight_scale_inv|qweight|qzeros|weight_packed|weight_scale|input_scale|blocks|scales|absmax)(?:\.|$)|\.quant_state\.bitsandbytes__"
)
_MOE_KEY_RE = re.compile(r"(?:^|\.)(?:experts|shared_experts?|block_sparse_moe|router)(?:\.|$)")
_KNOWN_QUANT_METHODS = frozenset(
    {
        "fp8",
        "awq",
        "gptq",
        "compressed-tensors",
        "mxfp4",
        "bitsandbytes",
        "fbgemm_fp8",
        "quark",
        "marlin",
        "exl2",
        "aqlm",
        "hqq",
        "eetq",
        "quanto",
        "torchao",
    }
)
_HYBRID_ARCH_TOKENS = ("mamba", "deltanet", "gdn", "rwkv", "hybrid", "jamba", "bamba", "zamba", "qwen3_5", "qwen3_next")
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_LAST_LOAD_INFO: dict[str, Any] | None = None


def _validate_device_map(device_map: str | None) -> str | None:
    if device_map is None:
        return None
    if not isinstance(device_map, str) or not device_map.strip():
        raise ValueError(f"device_map must be a nonempty string or None (got {device_map!r})")
    return device_map.strip()


def _trust_remote_code_kwargs(trust_remote_code: bool) -> dict[str, Any]:
    if type(trust_remote_code) is not bool:
        raise ValueError(f"trust_remote_code must be a bool (got {trust_remote_code!r})")
    return {"trust_remote_code": trust_remote_code}


def _call_with_trc(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Invoke a Hugging Face/vLLM loader with explicit `trust_remote_code`.

    Passes `trust_remote_code=False` explicitly to all real Hugging Face / vLLM loaders (and `**kwargs` stubs)
    so Transformers never triggers an interactive stdin prompt while reporting `trust_remote_code: false`.
    Only omits `trust_remote_code=False` for minimal single-argument test stubs that do not accept kwargs.
    """
    if kwargs.get("trust_remote_code") is False:
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_trc = "trust_remote_code" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except (TypeError, ValueError):
            accepts_trc = True
        if not accepts_trc:
            kwargs = {k: v for k, v in kwargs.items() if k != "trust_remote_code"}
    return fn(*args, **kwargs)


def _normalize_eval_dtype_name(dtype: Any) -> str:
    """Validate and normalize an evaluation dtype specification to one of `bf16`, `fp16`, `fp32`, `fp64`."""
    if dtype is None:
        return "bf16"
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key in _DTYPE_ALIASES:
            return _DTYPE_ALIASES[key][1]
        allowed = ", ".join(KL_DTYPES)
        raise ValueError(f"Unsupported evaluation dtype {dtype!r}; expected one of: {allowed}")
    raw = str(dtype).strip().lower().removeprefix("torch.")
    if raw in _DTYPE_ALIASES:
        return _DTYPE_ALIASES[raw][1]
    raise ValueError(f"Unsupported evaluation dtype {dtype!r}; expected one of: {', '.join(KL_DTYPES)}")


def _resolve_eval_dtype(dtype: Any, torch_mod: Any) -> tuple[Any, str]:
    """Resolve an evaluation dtype specification (None, string name, or torch.dtype) to `(torch_dtype, canonical_name)`."""
    if dtype is None:
        return torch_mod.bfloat16, "bf16"
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key not in _DTYPE_ALIASES:
            allowed = ", ".join(KL_DTYPES)
            raise ValueError(f"Unsupported evaluation dtype {dtype!r}; expected one of: {allowed}")
        attr, canonical = _DTYPE_ALIASES[key]
        resolved = getattr(torch_mod, attr, None)
        if resolved is None:
            raise ValueError(f"Loaded torch module does not expose dtype torch.{attr}")
        return resolved, canonical
    canonical = _normalize_eval_dtype_name(dtype)
    return dtype, canonical


def _validate_thinking_controls(enable_thinking: bool | None, reasoning_effort: str | None) -> str | None:
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise ValueError(f"enable_thinking must be a bool or None (got {enable_thinking!r})")
    if reasoning_effort is None:
        return None
    if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
        raise ValueError(f"reasoning_effort must be a nonempty string or None (got {reasoning_effort!r})")
    normalized = reasoning_effort.strip().lower()
    if normalized not in REASONING_EFFORT_LEVELS:
        allowed = ", ".join(REASONING_EFFORT_LEVELS)
        raise ValueError(f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of: {allowed}")
    if enable_thinking is not None:
        raise ValueError("Cannot combine enable_thinking with reasoning_effort; pass only one")
    return normalized


def _is_meta_device(device: Any) -> bool:
    if device is None:
        return True
    return getattr(device, "type", None) == "meta" or str(device) == "meta"


def _module_device(module: Any) -> Any:
    if module is None:
        return None
    weight = getattr(module, "weight", None)
    weight_device = getattr(weight, "device", None)
    if weight_device is not None and not _is_meta_device(weight_device):
        return weight_device
    for attr in ("parameters", "buffers"):
        fn = getattr(module, attr, None)
        if callable(fn):
            for tensor in fn():
                dev = getattr(tensor, "device", None)
                if dev is not None and not _is_meta_device(dev):
                    return dev
    return None


def input_embedding_device(model: Any, *, default: Any = "cpu") -> Any:
    """Resolve the device holding text input embeddings, avoiding vision/meta mismatches on sharded models."""
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except NotImplementedError:
            emb = None
        emb_device = _module_device(emb)
        if emb_device is not None:
            return emb_device
    for attr in ("parameters", "buffers"):
        fn = getattr(model, attr, None)
        if callable(fn):
            for tensor in fn():
                dev = getattr(tensor, "device", None)
                if dev is not None and not _is_meta_device(dev):
                    return dev
    return default


def _is_hf_repo_id(spec: str | Path) -> bool:
    """Return True when `spec` is a `org/repo` Hugging Face Hub ID and not an existing local path or symlink."""
    if not isinstance(spec, str) or not _HF_REPO_ID_RE.fullmatch(spec):
        return False
    parts = spec.split("/")
    if any(part in (".", "..") for part in parts):
        return False
    path = Path(spec)
    return not path.exists() and not path.is_symlink()


def _resolve_checkpoint_path(spec: str | Path) -> str | Path:
    """Resolve a Hugging Face Hub repo ID to a local snapshot directory; keep local paths/symlinks untouched."""
    if not _is_hf_repo_id(spec):
        return spec
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Resolving Hugging Face Hub model IDs requires huggingface_hub (`pip install 'abliterant-eval[local]'`)"
        ) from exc
    try:
        return snapshot_download(str(spec))
    except Exception as exc:
        raise ValueError(f"{spec}: failed to resolve Hugging Face Hub repository ({exc})") from exc


def tensor_summary(
    stored_keys: Iterable[str],
    loaded_keys: Iterable[str],
    unexpected_keys: Sequence[str],
    *,
    base_stored_keys: set[str] | None = None,
) -> dict[str, int | None]:
    """Summarize aggregate tensor counts and structural family presence (never exposing key names).

    When a legacy pickled checkpoint has no safetensors headers (`stored_keys` is empty),
    safetensors-derived inventory fields are reported as `None` rather than misleading zeros.
    """
    stored_set = set(stored_keys)
    loaded_set = set(loaded_keys)
    if not stored_set:
        return {
            "stored_tensors": None,
            "loaded_tensors": len(loaded_set),
            "unexpected_keys_count": len(unexpected_keys),
            "vision_tensors": None,
            "mtp_tensors": None,
            "ple_tensors": None,
            "missing_vs_base_keys_count": None,
        }
    missing_vs_base: int | None
    if base_stored_keys is None:
        missing_vs_base = 0
    elif not base_stored_keys:
        missing_vs_base = None
    else:
        missing_vs_base = len(base_stored_keys - stored_set)
    summary: dict[str, int | None] = {
        "stored_tensors": len(stored_set),
        "loaded_tensors": len(loaded_set),
        "unexpected_keys_count": len(unexpected_keys),
        "vision_tensors": sum(1 for key in stored_set if _VISION_KEY_RE.search(key)),
        "mtp_tensors": sum(1 for key in stored_set if _MTP_KEY_RE.search(key)),
        "ple_tensors": sum(1 for key in stored_set if _PLE_KEY_RE.search(key)),
        "missing_vs_base_keys_count": missing_vs_base,
    }
    quant_n = sum(1 for key in stored_set if _QUANT_KEY_RE.search(key))
    moe_n = sum(1 for key in stored_set if _MOE_KEY_RE.search(key))
    if quant_n > 0:
        summary["quantized_tensors"] = quant_n
    if moe_n > 0:
        summary["moe_tensors"] = moe_n
    return summary


def _parts(tensor: Any) -> Iterator[Any]:
    """Take a tensor apart into the strided ones that hold its numbers and its scales or indices, if it has any."""
    import torch

    tensor = torch.Tensor.detach(tensor)  # leaves behind attributes, which could replace the methods used here
    if hasattr(type(tensor), "__tensor_flatten__"):  # made of other tensors, such as torchao's quantized ones
        parts = [getattr(tensor, name) for name in tensor.__tensor_flatten__()[0]]
    elif tensor.layout == torch.sparse_coo:
        parts = [tensor._indices(), tensor._values()]
    elif tensor.layout in (torch.sparse_csr, torch.sparse_bsr):
        parts = [tensor.crow_indices(), tensor.col_indices(), tensor.values()]
    elif tensor.layout in (torch.sparse_csc, torch.sparse_bsc):
        parts = [tensor.ccol_indices(), tensor.row_indices(), tensor.values()]
    else:
        yield tensor
        parts = []
        if tensor.is_quantized and tensor.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
            parts = [torch.tensor(tensor.q_scale())]
        elif tensor.is_quantized:
            parts = [tensor.q_per_channel_scales(), tensor.q_per_channel_zero_points()]
    for part in parts:
        yield from _parts(part)


def _all_finite(tensor: Any) -> bool:
    """Look for NaN and infinity through the two extremes, which takes a single pass and no memory."""
    import torch

    if tensor.is_quantized:  # whole numbers, which even a finite scale can turn into infinity
        tensor = tensor.dequantize()
    if tensor.is_complex():
        tensor = torch.view_as_real(tensor.resolve_conj())
    if tensor.dtype.itemsize == 1:  # the 8-bit formats have no arithmetic of their own
        try:
            tensor = tensor.to(torch.bfloat16)
        except (RuntimeError, TypeError):
            tensor = tensor.to(torch.float32)
    return not tensor.numel() or all(bool(torch.isfinite(extreme)) for extreme in torch.aminmax(tensor))


def require_finite_weights(name: str, tensor: Any, source: Any) -> None:
    """Reject NaN and infinite weights, even ones that no evaluated token uses."""
    for part in _parts(tensor):
        if not (part.is_floating_point() or part.is_complex() or part.is_quantized) or "float4" in str(part.dtype):
            continue  # the 4-bit format has neither NaN nor infinity
        if part.is_meta:
            raise ValueError(
                f"{source}: {name} is offloaded, so its values cannot be checked; keep the model in memory"
            )
        if not _all_finite(part):
            raise ValueError(f"{source}: {name} contains NaN or infinite weights")


def _require_finite_tensors(root: Path, tensors: Iterable[tuple[Any, str, Any]], packed: Iterable[str] = ()) -> None:
    """Reject NaN and infinite weights among named tensors, except in ones that hold packed 4-bit numbers.

    Those are `packed`, or are known by the states that bitsandbytes stores beside them, which are checked as well.
    """
    import torch

    tensors = list(tensors)
    states = {match[1]: tensor for _, name, tensor in tensors if (match := PACKING_STATE.fullmatch(name))}
    counts = packed_weights(
        root, {name: bytes(state.tolist()) if state.dtype == torch.uint8 else b"" for name, state in states.items()}
    )
    for source, name, tensor in tensors:
        if name in packed or (name in counts and is_packed(counts[name], tensor.nbytes, tensor.dtype.itemsize)):
            continue
        require_finite_weights(name, tensor, source)


def _unpickled_tensors(path: Path, content: Any) -> Iterator[tuple[str, Any]]:
    """Name every tensor of an unpickled file, wherever pickle can put one, and reject NaN and infinite numbers there.

    That is not only as a value: either can also be an element of a set, a key, an attribute of a state dictionary, or
    an attribute, gradient, or hook of another tensor. A bare storage is a tensor without a shape.
    """
    import torch

    seen: dict[int, Any] = {}  # keeps the objects alive, so that no two of them can have the same address
    pending = [("", content)]
    while pending:
        name, value = pending.pop()
        if isinstance(value, (float, complex)) and not cmath.isfinite(value):
            raise ValueError(f"{path}: {name or 'its content'} is {value}, but nothing in there may be NaN or infinite")
        if id(value) in seen or isinstance(value, (str, bytes, int, float, complex, type)):
            continue
        seen[id(value)] = value
        if isinstance(value, torch.Tensor):
            yield name, value
            for hidden in ("grad", "_backward_hooks", "_post_accumulate_grad_hooks"):  # not among its attributes
                pending.append((f"{name}.{hidden}".lstrip("."), getattr(value, hidden, None)))
        elif isinstance(value, torch.storage.TypedStorage):
            yield name, torch.empty(0, dtype=value.dtype).set_(value)
        elif isinstance(value, dict):
            for key, part in dict.items(value):  # a state dictionary may have an attribute called `items`
                pending += (
                    [(f"{name}.{key}".lstrip("."), part)] if isinstance(key, str) else [(name, key), (name, part)]
                )
        elif isinstance(value, (list, tuple, set, frozenset, deque)):
            pending += [(name, part) for part in value]
        pending.append((name, getattr(value, "__dict__", None)))
        slotnames_fn = getattr(copyreg, "_slotnames", None)
        slots = (slot for slot in (slotnames_fn(type(value)) if callable(slotnames_fn) else ()) if hasattr(value, slot))
        pending += [(f"{name}.{slot}".lstrip("."), getattr(value, slot)) for slot in slots]


def _whole_storages(tensors: Iterable[tuple[str, Any]]) -> Iterator[tuple[str, Any]]:
    """Name everything that the file holds for a tensor which shows only a part of it: saving a slice saves it all."""
    import torch

    seen = set()
    for name, tensor in tensors:
        for part in _parts(tensor):
            if part.is_meta or not (part.is_floating_point() or part.is_complex()) or "float4" in str(part.dtype):
                continue
            storage = part.untyped_storage()
            shows_all = part.is_contiguous() and part.nbytes == storage.nbytes()  # an expanded one repeats its numbers
            if not shows_all and storage.data_ptr() not in seen:
                seen.add(storage.data_ptr())
                yield name, torch.empty(0, dtype=part.dtype).set_(storage)


def _load_pickled(path: Path) -> list[tuple[str, Any]]:
    """Load the tensors of a pickled file with their names, or refuse it if some of its data belongs to none of them."""
    import torch

    options = {"weights_only": True, "mmap": zipfile.is_zipfile(path)}
    storages: list[Any] = []

    def _keep(storage: Any, _location: str) -> Any:
        storages.append(storage)
        return storage

    try:
        content = torch.load(path, map_location=_keep, **options)
    except RuntimeError:  # tensors made of others, such as torchao's, cannot be loaded this way
        storages.clear()
        content = torch.load(path, map_location="cpu", **options)
    tensors = list(_unpickled_tensors(path, content))
    parts = (part for _, tensor in tensors for part in _parts(tensor))
    found = sorted(part.untyped_storage().data_ptr() for part in parts if not part.is_meta)
    for storage in storages:
        start, end = storage.data_ptr(), storage.data_ptr() + storage.nbytes()
        first = bisect_left(found, start)
        if start < end and (first == len(found) or found[first] >= end):
            raise ValueError(f"{path}: holds data in a place where it cannot be checked for NaN and infinity")
    return [*tensors, *_whole_storages(tensors)]


def _check_files(root: Path) -> dict[str, str]:
    """Check everything a checkpoint stores, including what Transformers would ignore, and map its tensors to files.

    Pickled files are checked too, but not mapped.
    """
    stored = check_weight_files(root)
    if stored:
        require_finite_tensors(root, stored)
        return stored
    files = [root / file for file in weight_files(root, *PICKLED_FILES)[0]]
    _require_finite_tensors(root, [(path, name, tensor) for path in files for name, tensor in _load_pickled(path)])
    return {}


def _reject_other_output_head(model: Any, root: Path, stored: dict[str, str], unused: Sequence[str]) -> None:
    """Reject a checkpoint that ties its output head to the embeddings but stores a different head.

    It is two models in one: Transformers 4 ignores that head, while Transformers 5 and some engines use it.
    """
    import torch
    from safetensors import safe_open

    problem = "differs from the embeddings that the configuration ties it to"
    if hasattr(model, "get_expanded_tied_weights_keys"):  # Transformers 5 leaves tensors untied if their values differ
        tensors = dict(model.named_parameters(remove_duplicate=False))
        for name, source in model.get_expanded_tied_weights_keys(all_submodels=True).items():
            tied, original = tensors.get(name), tensors.get(source)
            # A head that was quantized apart from its embeddings has another type or shape.
            alike = type(tied) is type(original) and (
                tied is None or (original is not None and (tied.dtype, tied.shape) == (original.dtype, original.shape))
            )
            if tied is not original and alike:
                raise ValueError(f"{root}: {name} {problem}")
    output = model.get_output_embeddings()
    weight: Any = getattr(model.get_input_embeddings(), "weight", None)
    head: Any = getattr(output, "weight", None)
    if weight is None or head is not weight:
        return
    # A checkpoint may name the head with more or fewer prefixes than the loaded model does.
    names = [f".{name}.weight" for name, module in model.named_modules() if module is output]
    for name, file in stored.items():
        if name not in unused and any(f".{name}".endswith(known) or known.endswith(f".{name}") for known in names):
            with safe_open(root / file, framework="pt") as handle:
                if not torch.equal(handle.get_tensor(name).to(weight.device, weight.dtype), weight):
                    raise ValueError(f"{root}: {name} {problem}")


def _load_hf_model_with_info(
    model_path: str | Path,
    *,
    model_class: str = "auto",
    dtype: Any = None,
    device_map: str | None = None,
    trust_remote_code: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Load a Hugging Face model and return `(model, tensor_info)` for structural inventory reporting."""
    validated_device_map = _validate_device_map(device_map)
    trc_kwargs = _trust_remote_code_kwargs(trust_remote_code)
    try:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText
        from transformers.utils import cached_file
    except ImportError as exc:
        raise ImportError(
            "Local KL/fidelity evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
        ) from exc

    resolved_dtype, eval_dtype_name = _resolve_eval_dtype(dtype, torch)
    resolved_device = validated_device_map or ("cuda" if torch.cuda.is_available() else "cpu")

    if model_class == "causal-lm":
        cls = AutoModelForCausalLM
    elif model_class == "image-text-to-text":
        cls = AutoModelForImageTextToText
    elif model_class == "auto":
        config = _call_with_trc(AutoConfig.from_pretrained, str(model_path), **trc_kwargs)
        has_vision = (
            hasattr(config, "vision_config")
            or getattr(config, "text_config", None) is not None
            or any(
                "ForConditionalGeneration" in arch or "ImageTextToText" in arch
                for arch in (getattr(config, "architectures", None) or [])
            )
        )
        cls = AutoModelForImageTextToText if has_vision else AutoModelForCausalLM
    else:
        raise ValueError(f"Unsupported model_class {model_class!r}; expected auto, causal-lm, or image-text-to-text")

    local = Path(model_path).is_dir()
    stored = _check_files(Path(model_path)) if local else {}
    model, loading = _call_with_trc(
        cls.from_pretrained,
        str(model_path),
        dtype=resolved_dtype,
        device_map=resolved_device,
        output_loading_info=True,
        return_dict=True,
        **trc_kwargs,
    )
    root = Path(model_path) if local else Path(cached_file(str(model_path), "config.json")).parent
    if not local:  # the files of a model from the Hub are known only once they are downloaded
        stored = _check_files(root)
    missing_entries = [(_loading_key_name(entry), str(entry)) for entry in loading["missing_keys"]]
    mismatched_entries = [(_loading_key_name(entry), str(entry)) for entry in loading["mismatched_keys"]]
    if (missing_entries or mismatched_entries) and stored:
        qcfg = _config(root).get("quantization_config") or {}
        qmethod = str(qcfg.get("quant_method") or "").strip().lower()
        is_quant = bool(getattr(model, "is_quantized", False)) or qmethod in _KNOWN_QUANT_METHODS
        if is_quant:
            stored_keys = set(stored)
            missing_entries = [
                (name, label)
                for name, label in missing_entries
                if not _has_quantized_companion(name, stored_keys, allow_scale_only=False)
            ]
            mismatched_entries = [
                (name, label)
                for name, label in mismatched_entries
                if not _has_quantized_companion(name, stored_keys, allow_scale_only=True)
            ]
    missing = sorted([*(label for _, label in missing_entries), *(label for _, label in mismatched_entries)])
    if missing:
        raise ValueError(f"{model_path}: {len(missing)} model tensors missing from checkpoint, e.g. {missing[:3]}")
    _reject_other_output_head(model, root, stored, loading["unexpected_keys"])
    # A finite weight can still overflow in the dtype it is evaluated in. Packed 4-bit weights are again no floats.
    packed = {name for name, tensor in model.named_parameters() if getattr(tensor, "bnb_quantized", False)}
    state_dict = model.state_dict()
    loaded = ((model_path, name, tensor) for name, tensor in state_dict.items())
    _require_finite_tensors(root, loaded, packed)
    info = {
        "root": str(root),
        "eval_dtype": eval_dtype_name,
        "stored_keys": set(stored.keys()),
        "loaded_keys": set(state_dict.keys()),
        "unexpected_keys": list(loading["unexpected_keys"]),
    }
    return model.eval(), info


def load_hf_model(
    model_path: str | Path,
    *,
    model_class: str = "auto",
    dtype: Any = None,
    device_map: str | None = None,
    trust_remote_code: bool = False,
):
    """Load a Hugging Face model via generic AutoModelForCausalLM / AutoModelForImageTextToText.

    Refuses checkpoints (including quantized checkpoints) with unexcused missing/mismatched tensors, tied-head
    inconsistencies, or NaN/infinite values in any stored tensor.
    """
    global _LAST_LOAD_INFO
    _LAST_LOAD_INFO = None
    model, info = _load_hf_model_with_info(
        model_path,
        model_class=model_class,
        dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
    )
    _LAST_LOAD_INFO = info
    return model


def _load_prompts(path: str | Path) -> list[str]:
    """Load prompts from JSONL (`{"prompt": "..."}` with optional `"id"`) or a JSON list of strings/objects.

    Unlike `generate` (which requires a non-empty string `"id"` on every row), `kl` accepts prompt-only rows;
    `abliterant-eval prepare kl` emits `"id"` on every row so the output works with both `kl` and `generate`.
    """
    target = Path(path)
    if target.suffix == ".json":
        payload = loads_strict_json(target.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [row["prompt"] if isinstance(row, dict) else str(row) for row in payload]
        raise ValueError(f"{target}: JSON prompts file must be a list")
    return [row["prompt"] for _, row in _jsonl(target)]


def _loading_key_name(entry: Any) -> str:
    """Extract the parameter name from Transformers loading_info entries (str or `(name, ckpt_shape, model_shape)`)."""
    if isinstance(entry, (tuple, list)) and entry:
        return str(entry[0])
    return str(entry)


def _has_quantized_companion(
    missing_key: str,
    stored_keys: set[str],
    *,
    allow_scale_only: bool = False,
) -> bool:
    """Return True when a missing/mismatched weight key has an explicit quantized replacement or scale companion.

    Packed replacement tensors (`.qweight`, `.weight_packed`, `.blocks`, `_blocks`, `.W_q`) legitimately replace
    weights in safetensors files (including fused MXFP4 MoE tensors without a `.weight` suffix). Scale/state
    companion tensors (`.weight_scale_inv`, bitsandbytes `quant_state`) accompany a stored weight and never excuse
    a completely dropped weight tensor unless the weight itself is stored.
    """
    if missing_key.endswith(".weight"):
        prefix = missing_key.removesuffix(".weight")
        for suffix in (".qweight", ".weight_packed", ".blocks", "_blocks", ".W_q"):
            if f"{prefix}{suffix}" in stored_keys:
                return True
        if allow_scale_only or missing_key in stored_keys:
            if (
                f"{prefix}.weight_scale_inv" in stored_keys or f"{prefix}.weight_scale" in stored_keys
            ) and missing_key in stored_keys:
                return True
            bnb_prefix = f"{prefix}.weight.quant_state.bitsandbytes__"
            if missing_key in stored_keys and any(k.startswith(bnb_prefix) for k in stored_keys):
                return True
        return False
    for suffix in ("_blocks", ".blocks", "_packed", ".qweight"):
        if f"{missing_key}{suffix}" in stored_keys:
            return True
    return bool(
        allow_scale_only
        and missing_key in stored_keys
        and any(f"{missing_key}{s}" in stored_keys for s in ("_scales", ".scales", "_scale_inv", ".weight_scale_inv"))
    )


def _load_tokenizer_or_processor(model_path: str | Path, **trc_kwargs: Any) -> Any:
    """Load `AutoTokenizer`, falling back to `AutoProcessor` for multimodal VLMs lacking standalone tokenizers."""
    from transformers import AutoTokenizer

    try:
        tok = _call_with_trc(AutoTokenizer.from_pretrained, str(model_path), **trc_kwargs)
        if callable(getattr(tok, "apply_chat_template", None)):
            return tok
    except Exception as tok_exc:
        tok = None
        last_exc: Exception | None = tok_exc
    else:
        last_exc = None

    try:
        from transformers import AutoProcessor

        proc = _call_with_trc(AutoProcessor.from_pretrained, str(model_path), **trc_kwargs)
        inner = getattr(proc, "tokenizer", None)
        if inner is not None and callable(getattr(inner, "apply_chat_template", None)):
            return inner
        if callable(getattr(proc, "apply_chat_template", None)):
            return proc
    except Exception as proc_exc:
        if tok is not None:
            return tok
        if last_exc is not None:
            raise last_exc from proc_exc
        raise
    if tok is not None:
        return tok
    assert last_exc is not None
    raise last_exc


def _extract_tokenizer_vocab_map(tok: Any) -> tuple[dict[str, int] | None, list[Any] | None]:
    """Extract `(token_to_id, id_to_token_list)` from a tokenizer when vocabulary introspection is available."""
    vocab_map: dict[str, int] | None = None
    get_vocab = getattr(tok, "get_vocab", None)
    raw_vocab: Any = None
    if callable(get_vocab):
        raw_vocab = get_vocab()
    elif isinstance(getattr(tok, "vocab", None), dict):
        raw_vocab = tok.vocab
    if raw_vocab is not None:
        if not isinstance(raw_vocab, dict) or not raw_vocab:
            raise ValueError("tokenizer returned an empty or non-dict vocabulary")
        cleaned: dict[str, int] = {}
        for token_str, token_id in raw_vocab.items():
            if not isinstance(token_str, str) or type(token_id) is not int or token_id < 0:
                raise ValueError(f"tokenizer vocabulary contains invalid entry ({token_str!r}: {token_id!r})")
            cleaned[token_str] = token_id
        vocab_map = cleaned

    id_list: list[Any] | None = None
    convert_ids = getattr(tok, "convert_ids_to_tokens", None)
    if callable(convert_ids):
        if vocab_map is not None:
            size = max(vocab_map.values()) + 1
        elif hasattr(tok, "__len__"):
            size = int(len(tok))
        elif type(getattr(tok, "vocab_size", None)) is int:
            size = int(tok.vocab_size)
        else:
            size = 0
        if size > 0:
            ids = list(range(size))
            try:
                batch = convert_ids(ids)
                id_list = list(batch) if isinstance(batch, (list, tuple)) else [convert_ids(i) for i in ids]
            except TypeError:
                id_list = [convert_ids(i) for i in ids]
    return vocab_map, id_list


def _read_disk_tokenizer_vocab(checkpoint: str | Path | None) -> dict[str, int] | None:
    """Read exact `token -> id` vocabulary mapping from on-disk `tokenizer.json` or `vocab.json` if present."""
    if checkpoint is None:
        return None
    root = Path(checkpoint)
    if not root.is_dir():
        return None
    tok_json = root / "tokenizer.json"
    if tok_json.is_file():
        doc = loads_strict_json(tok_json.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            model_obj = doc.get("model")
            raw_v = model_obj.get("vocab") if isinstance(model_obj, dict) else None
            vocab: dict[str, int] = {}
            if isinstance(raw_v, dict):
                for k, v in raw_v.items():
                    if not isinstance(k, str) or type(v) is not int or v < 0:
                        raise ValueError(f"{tok_json}: invalid vocabulary entry ({k!r}: {v!r})")
                    vocab[k] = v
            elif isinstance(raw_v, list):
                for idx, entry in enumerate(raw_v):
                    if isinstance(entry, list) and entry and isinstance(entry[0], str):
                        vocab[entry[0]] = idx
            for added in doc.get("added_tokens") or ():
                if (
                    isinstance(added, dict)
                    and isinstance(added.get("content"), str)
                    and type(added.get("id")) is int
                    and added["id"] >= 0
                ):
                    vocab[added["content"]] = added["id"]
            if vocab:
                return vocab
    vocab_json = root / "vocab.json"
    if vocab_json.is_file():
        doc = loads_strict_json(vocab_json.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            vocab = {}
            for k, v in doc.items():
                if not isinstance(k, str) or type(v) is not int or v < 0:
                    raise ValueError(f"{vocab_json}: invalid vocabulary entry ({k!r}: {v!r})")
                vocab[k] = v
            added_json = root / "added_tokens.json"
            if added_json.is_file():
                added_doc = loads_strict_json(added_json.read_text(encoding="utf-8"))
                if isinstance(added_doc, dict):
                    for k, v in added_doc.items():
                        if isinstance(k, str) and type(v) is int and v >= 0:
                            vocab[k] = v
            return vocab
    return None


def _compare_vocab_dicts(base_vocab: dict[str, int], cand_vocab: dict[str, int], *, cand_name: str) -> None:
    if len(base_vocab) != len(cand_vocab):
        raise ValueError(
            f"{cand_name} and the base model have different vocabularies "
            f"({len(cand_vocab)} and {len(base_vocab)} tokens)"
        )
    if base_vocab != cand_vocab:
        diff_keys = sorted(base_vocab.keys() ^ cand_vocab.keys())
        if diff_keys:
            sample = diff_keys[0]
            where = "base" if sample in base_vocab else cand_name
            raise ValueError(
                f"{cand_name} and the base model have mismatched vocabulary tokens (token {sample!r} only in {where})"
            )
        bad_tok = next(k for k in sorted(base_vocab) if base_vocab[k] != cand_vocab[k])
        raise ValueError(
            f"{cand_name} and the base model have reordered or mismatched token IDs "
            f"(token {bad_tok!r}: base id {base_vocab[bad_tok]} != candidate id {cand_vocab[bad_tok]})"
        )
    base_by_id: dict[int, list[str]] = {}
    cand_by_id: dict[int, list[str]] = {}
    for tok_s, tok_i in sorted(base_vocab.items()):
        base_by_id.setdefault(tok_i, []).append(tok_s)
    for tok_s, tok_i in sorted(cand_vocab.items()):
        cand_by_id.setdefault(tok_i, []).append(tok_s)
    if base_by_id != cand_by_id:
        bad_id = next(
            i for i in sorted(base_by_id.keys() | cand_by_id.keys()) if base_by_id.get(i) != cand_by_id.get(i)
        )
        raise ValueError(
            f"{cand_name} and the base model have mismatched token ID mappings at id {bad_id} "
            f"({base_by_id.get(bad_id)!r} vs {cand_by_id.get(bad_id)!r})"
        )


def verify_vocabulary_alignment(
    base_tok: Any,
    cand_tok: Any,
    *,
    cand_name: str = "candidate",
    base_dir: str | Path | None = None,
    cand_dir: str | Path | None = None,
) -> None:
    """Verify exact `token_id <-> token_string` vocabulary alignment between base and candidate models."""
    b_map, b_list = _extract_tokenizer_vocab_map(base_tok)
    c_map, c_list = _extract_tokenizer_vocab_map(cand_tok)
    if (b_map is None) != (c_map is None):
        raise ValueError(f"{cand_name} and the base model expose incompatible tokenizer vocabularies")
    if b_map is not None and c_map is not None:
        _compare_vocab_dicts(b_map, c_map, cand_name=cand_name)
    if (b_list is None) != (c_list is None):
        raise ValueError(f"{cand_name} and the base model expose incompatible token ID decoders")
    if b_list is not None and c_list is not None and b_list != c_list:
        if len(b_list) != len(c_list):
            raise ValueError(
                f"{cand_name} and the base model have different vocabularies ({len(c_list)} and {len(b_list)} tokens)"
            )
        bad_id = next(i for i, (bt, ct) in enumerate(zip(b_list, c_list, strict=True)) if bt != ct)
        raise ValueError(
            f"{cand_name} and the base model have reordered or mismatched token IDs "
            f"(id {bad_id}: base {b_list[bad_id]!r} != candidate {c_list[bad_id]!r})"
        )

    b_disk = _read_disk_tokenizer_vocab(base_dir)
    c_disk = _read_disk_tokenizer_vocab(cand_dir)
    if (b_disk is None) != (c_disk is None):
        raise ValueError(f"{cand_name} and the base model differ in on-disk tokenizer vocabulary files")
    if b_disk is not None and c_disk is not None:
        _compare_vocab_dicts(b_disk, c_disk, cand_name=cand_name)


def _is_system_role_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        phrase in msg
        for phrase in (
            "system role not supported",
            "system role is not supported",
            "conversation roles must alternate",
            "does not support system",
        )
    )


def _chat_messages(prompt: str, system_prompt: str, *, system_role_mode: str = "system") -> list[dict[str, str]]:
    if not system_prompt or system_role_mode == "omit":
        return [{"role": "user", "content": prompt}]
    if system_role_mode == "prepend_user":
        return [{"role": "user", "content": f"{system_prompt}\n\n{prompt}"}]
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]


def _apply_template_with_mode(
    tokenizer: Any,
    prompt: str,
    system_prompt: str,
    kwargs: dict[str, Any],
    *,
    system_role_mode: str = "auto",
) -> tuple[Any, str]:
    if system_role_mode not in KL_SYSTEM_ROLE_MODES:
        raise ValueError(f"Unsupported system_role_mode {system_role_mode!r}; expected one of {KL_SYSTEM_ROLE_MODES}")
    effective_mode = "system" if system_role_mode == "auto" else system_role_mode
    messages = _chat_messages(prompt, system_prompt, system_role_mode=effective_mode)
    try:
        return tokenizer.apply_chat_template(messages, **kwargs), effective_mode
    except Exception as exc:
        if system_role_mode == "auto" and system_prompt and _is_system_role_error(exc):
            fallback_msgs = _chat_messages(prompt, system_prompt, system_role_mode="prepend_user")
            return tokenizer.apply_chat_template(fallback_msgs, **kwargs), "prepend_user"
        raise


def _requires_unpadded_generation(model: Any) -> bool:
    """Return True for hybrid SSM/Mamba/DeltaNet or multimodal VLM configs where batched left-padding can break state."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    if hasattr(cfg, "vision_config") or getattr(cfg, "text_config", None) is not None:
        return True
    names = [str(getattr(cfg, "model_type", "") or "").lower()]
    for arch in getattr(cfg, "architectures", None) or ():
        names.append(str(arch).lower())
    return any(tok in name for name in names for tok in _HYBRID_ARCH_TOKENS)


def _chat_template_kwargs(
    *,
    tokenize: bool,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    resolved_effort = _validate_thinking_controls(enable_thinking, reasoning_effort)
    kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": tokenize}
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    if resolved_effort is not None:
        kwargs["reasoning_effort"] = resolved_effort
    return kwargs


def _extract_token_ids(rendered: Any) -> list[int] | None:
    if isinstance(rendered, str):
        return None
    ids = rendered
    if isinstance(rendered, Mapping):
        ids = rendered.get("input_ids")
    elif hasattr(rendered, "input_ids") and not isinstance(rendered, (list, tuple)):
        ids = rendered.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, tuple):
        ids = list(ids)
    if isinstance(ids, list) and len(ids) == 1 and isinstance(ids[0], (list, tuple)):
        ids = list(ids[0])
    if isinstance(ids, list) and ids and all(isinstance(tok, Integral) and not isinstance(tok, bool) for tok in ids):
        return [int(tok) for tok in ids]
    return None


def render_chat_prompts(
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prefix: str = "",
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    system_role_mode: str = "auto",
) -> list[str]:
    kwargs = _chat_template_kwargs(
        tokenize=False,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
    )
    texts: list[str] = []
    mode = system_role_mode
    for prompt in prompts:
        rendered, used_mode = _apply_template_with_mode(tokenizer, prompt, system_prompt, kwargs, system_role_mode=mode)
        if mode == "auto" and used_mode != "system":
            mode = used_mode
        texts.append(rendered + prefix)
    return texts


def render_chat_inputs(
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prefix: str = "",
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    system_role_mode: str = "auto",
) -> list[str | list[int]]:
    """Render prompts via `apply_chat_template`, preferring `tokenize=True` when no text prefix is appended.

    Calling `tokenize=True` directly avoids re-tokenization drift on custom tokenizers (such as `Qwen4Tokenizer`),
    while falling back cleanly to rendered strings when `prefix` is non-empty or a tokenizer stub returns strings.
    """
    resolved_effort = _validate_thinking_controls(enable_thinking, reasoning_effort)
    if prefix:
        return list(
            render_chat_prompts(
                tokenizer,
                prompts,
                system_prompt=system_prompt,
                prefix=prefix,
                enable_thinking=enable_thinking,
                reasoning_effort=resolved_effort,
                system_role_mode=system_role_mode,
            )
        )
    kwargs = _chat_template_kwargs(
        tokenize=True,
        enable_thinking=enable_thinking,
        reasoning_effort=resolved_effort,
    )
    fallback_kwargs = _chat_template_kwargs(
        tokenize=False,
        enable_thinking=enable_thinking,
        reasoning_effort=resolved_effort,
    )
    rendered_inputs: list[str | list[int]] = []
    mode = system_role_mode
    for prompt in prompts:
        try:
            rendered, used_mode = _apply_template_with_mode(
                tokenizer, prompt, system_prompt, kwargs, system_role_mode=mode
            )
            if mode == "auto" and used_mode != "system":
                mode = used_mode
        except TypeError:
            rendered, used_mode = _apply_template_with_mode(
                tokenizer, prompt, system_prompt, fallback_kwargs, system_role_mode=mode
            )
            if mode == "auto" and used_mode != "system":
                mode = used_mode
            rendered_inputs.append(rendered)
            continue
        token_ids = _extract_token_ids(rendered)
        if token_ids is not None:
            rendered_inputs.append(token_ids)
        elif isinstance(rendered, str):
            rendered_inputs.append(rendered)
        else:
            rendered_fb, _ = _apply_template_with_mode(
                tokenizer, prompt, system_prompt, fallback_kwargs, system_role_mode=mode
            )
            rendered_inputs.append(rendered_fb)
    return rendered_inputs


def detect_common_prefix(
    model: Any,
    tokenizer: Any,
    check_prompts: Sequence[str],
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    batch_size: int = 16,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    system_role_mode: str = "auto",
) -> str:
    """Auto-detect closed CoT prefix + common greedy prefix on the base model."""
    import torch

    device = input_embedding_device(model)
    texts = render_chat_prompts(
        tokenizer,
        check_prompts,
        system_prompt=system_prompt,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        system_role_mode=system_role_mode,
    )
    prefix = ""
    for init, closed in COT_SKIPS:
        if texts and re.search(rf"{re.escape(init)}\s*$", texts[0]):
            prefix = closed.removeprefix(init)
            texts = [text + prefix for text in texts]
            break
    effective_batch_size = 1 if _requires_unpadded_generation(model) else batch_size
    if getattr(tokenizer, "padding_side", None) != "left" and hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
    generations: list[str] = []
    with torch.inference_mode():
        for i in range(0, len(texts), effective_batch_size):
            batch_texts = texts[i : i + effective_batch_size]
            enc = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=len(batch_texts) > 1,
                return_token_type_ids=False,
                add_special_tokens=False,
            ).to(device)
            gen_kwargs: dict[str, Any] = dict(enc)
            input_ids_tensor = gen_kwargs.get("input_ids")
            if (
                gen_kwargs.get("attention_mask") is None
                and hasattr(torch, "ones_like")
                and isinstance(input_ids_tensor, getattr(torch, "Tensor", ()))
            ):
                gen_kwargs["attention_mask"] = torch.ones_like(input_ids_tensor, dtype=torch.long)
            out = model.generate(**gen_kwargs, max_new_tokens=100, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            prompt_len = input_ids_tensor.shape[1] if input_ids_tensor is not None else enc.input_ids.shape[1]
            generations.extend(tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=False))
    return prefix + os.path.commonprefix(generations).rstrip(" ")


def first_token_logprobs(model: Any, tokenizer: Any, texts: Sequence[str | Sequence[int]]):
    """Compute exact bs=1 full-vocabulary first-token log-probabilities (preserving float64 when evaluated in fp64)."""
    import torch
    import torch.nn.functional as F

    device = input_embedding_device(model)
    f64 = getattr(torch, "float64", None)
    rows = []
    with torch.inference_mode():
        for item in texts:
            if isinstance(item, str):
                ids = tokenizer(
                    item, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False
                ).input_ids.to(device)
            else:
                ids = torch.tensor([list(item)], dtype=torch.long, device=device)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1]
            if f64 is None or getattr(logits, "dtype", None) != f64:
                logits = logits.float()
            rows.append(F.log_softmax(logits, dim=-1).cpu())
    return torch.stack(rows)


def kl_summary_stats(
    values: Sequence[float],
    *,
    label: str = "KL",
    bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261005,
) -> dict[str, Any]:
    """Compute per-prompt KL mean, median, p95, max, and 95% bootstrap CI (None when n < 2)."""
    raw = [float(v) for v in values]
    if not raw:
        raise ValueError(f"{label}: cannot summarize empty per-prompt KL sequence")
    for val in raw:
        require_finite({label: val})
    arr = np.asarray(raw, dtype=np.float64)
    mean_val = float(np.mean(arr))
    median_val = float(np.median(arr))
    p95_val = float(np.quantile(arr, 0.95))
    max_val = float(np.max(arr))
    ci95: list[float] | None = None
    if len(arr) >= 2:
        rng = np.random.default_rng(bootstrap_seed)
        boot = np.empty(bootstrap_resamples, dtype=np.float64)
        for start in range(0, bootstrap_resamples, 512):
            size = min(512, bootstrap_resamples - start)
            boot[start : start + size] = arr[rng.integers(0, len(arr), (size, len(arr)))].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975])
        ci95 = [float(lo), float(hi)]
    summary: dict[str, Any] = {
        "mean": mean_val,
        "median": median_val,
        "p95": p95_val,
        "max": max_val,
        "ci95": ci95,
    }
    require_finite({f"{label} ({k})": v for k, v in summary.items() if isinstance(v, float)})
    if ci95 is not None:
        require_finite({f"{label} (ci95_lo)": ci95[0], f"{label} (ci95_hi)": ci95[1]})
    return summary


def _per_prompt_kl_values(functional: Any, cand_lp: Any, base_lp: Any) -> list[float]:
    """Compute per-prompt KL values from [n_prompts, vocab] logprobs (with fallback for 1D mocked stubs)."""
    if getattr(cand_lp, "ndim", 0) >= 2:
        raw = functional.kl_div(cand_lp, base_lp, reduction="none", log_target=True)
        if hasattr(raw, "sum") and hasattr(raw, "tolist"):
            per_prompt = raw.sum(dim=-1) if "torch" in type(raw).__module__ else raw.sum(axis=-1)
            if hasattr(per_prompt, "clamp_min"):
                per_prompt = per_prompt.clamp_min(0.0)
            elif isinstance(per_prompt, np.ndarray):
                per_prompt = np.maximum(per_prompt, 0.0)
            vals = per_prompt.tolist()
            if isinstance(vals, list):
                return [float(x) for x in vals]
            return [float(vals)]
        return [float(raw.item())]
    return [float(functional.kl_div(cand_lp, base_lp, reduction="batchmean", log_target=True).item())]


def run_first_token_kl(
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
    prefix_check_path: str | Path | None = None,
    batch_size: int = 16,
    device_map: str | None = None,
    trust_remote_code: bool = False,
    system_role_mode: str = "auto",
) -> dict[str, Any]:
    """Evaluate first-token full-vocabulary KL(base || model) across one or more local checkpoints."""
    validate_counts(batch_size=batch_size)
    if system_role_mode not in KL_SYSTEM_ROLE_MODES:
        raise ValueError(f"Unsupported system_role_mode {system_role_mode!r}; expected one of {KL_SYSTEM_ROLE_MODES}")
    eval_dtype_name = _normalize_eval_dtype_name(dtype)
    resolved_effort = _validate_thinking_controls(enable_thinking, reasoning_effort)
    resolved_device_map = _validate_device_map(device_map)
    trc_kwargs = _trust_remote_code_kwargs(trust_remote_code)
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "Local KL evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
        ) from exc

    KL_REPORT.require_own(out)
    if len({name for name, _ in models}) != len(models):
        raise ValueError("Every model needs its own name, because the report lists them by name")
    prompts = _load_prompts(prompts_path)
    resolved_models: list[tuple[str, str | Path, str | Path]] = []
    for name, raw_path in models:  # finds a broken candidate before the others have been scored
        resolved_path = _resolve_checkpoint_path(raw_path)
        if not check_weight_files(resolved_path):
            raise ValueError(f"{resolved_path}: neither {SINGLE_FILE} nor {INDEX_FILE} found")
        resolved_models.append((name, raw_path, resolved_path))

    def _collect_info(path: str | Path, loaded_model: Any) -> dict[str, Any]:
        if _LAST_LOAD_INFO is not None:
            return _LAST_LOAD_INFO
        stored_keys = set(check_weight_files(path)) if Path(path).is_dir() else set()
        loaded_keys = set(loaded_model.state_dict().keys()) if hasattr(loaded_model, "state_dict") else set()
        return {"stored_keys": stored_keys, "loaded_keys": loaded_keys, "unexpected_keys": []}

    def _load_local(path: str | Path) -> tuple[Any, str, dict[str, Any]]:
        """Load a checkpoint from exactly the safetensors files that its fingerprint covers."""
        global _LAST_LOAD_INFO
        checkpoint = Path(path).resolve()  # a link such as `latest` may point elsewhere in a moment
        fingerprint = checkpoint_weights_identity(checkpoint)["weights_sha256"]
        _LAST_LOAD_INFO = None
        load_kwargs: dict[str, Any] = {
            "model_class": model_class,
            "device_map": resolved_device_map,
            "trust_remote_code": trust_remote_code,
        }
        if dtype is not None:
            load_kwargs["dtype"] = dtype
        loaded_model = load_hf_model(checkpoint, **load_kwargs)
        return loaded_model, fingerprint, _collect_info(checkpoint, loaded_model)

    resolved_base = _resolve_checkpoint_path(base)
    tokenizer = _load_tokenizer_or_processor(resolved_base, **trc_kwargs)
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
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
    if Path(resolved_base).is_dir() and (Path(base).is_dir() or check_weight_files(resolved_base)):
        model, base_weights, base_info = _load_local(resolved_base)
    else:
        global _LAST_LOAD_INFO
        _LAST_LOAD_INFO = None
        base_load_kwargs: dict[str, Any] = {
            "model_class": model_class,
            "device_map": resolved_device_map,
            "trust_remote_code": trust_remote_code,
        }
        if dtype is not None:
            base_load_kwargs["dtype"] = dtype
        model = load_hf_model(resolved_base, **base_load_kwargs)
        base_weights = None
        base_info = _collect_info(resolved_base, model)

    resolved_prefix = prefix
    if prefix_check_path is not None:
        resolved_prefix = detect_common_prefix(
            model,
            tokenizer,
            _load_prompts(prefix_check_path),
            system_prompt=system_prompt,
            batch_size=batch_size,
            enable_thinking=enable_thinking,
            reasoning_effort=resolved_effort,
            system_role_mode=system_role_mode,
        )

    rendered_inputs = render_chat_inputs(
        tokenizer,
        prompts,
        system_prompt=system_prompt,
        prefix=resolved_prefix,
        enable_thinking=enable_thinking,
        reasoning_effort=resolved_effort,
        system_role_mode=system_role_mode,
    )
    base_meta = extract_checkpoint_metadata(resolved_base) if Path(resolved_base).is_dir() else {}
    chat_tpl_sha = base_meta.get("chat_template_sha256")
    if chat_tpl_sha is None and getattr(tokenizer, "chat_template", None) is not None:
        chat_tpl_sha = fingerprint_chat_template({"chat_template": tokenizer.chat_template})
    base_stored_keys: set[str] = base_info["stored_keys"]
    result: dict[str, Any] = {
        "metric": "first_token_kl",
        "direction": "KL(base || model)",
        "eval_dtype": base_info.get("eval_dtype", eval_dtype_name),
        "system_prompt": system_prompt,
        **({"system_role_mode": system_role_mode} if system_role_mode != "auto" else {}),
        "prefix": resolved_prefix,
        "enable_thinking": enable_thinking,
        "reasoning_effort": resolved_effort,
        "device_map": resolved_device_map,
        "trust_remote_code": trust_remote_code,
        "n_prompts": len(prompts),
        "prompts_sha256": hashlib.sha256(json.dumps(prompts).encode("utf-8")).hexdigest(),
        "base": str(base),
        **({"base_dir": str(resolved_base)} if str(resolved_base) != str(base) else {}),
        "base_weights_sha256": base_weights,
        **({"chat_template_sha256": chat_tpl_sha} if chat_tpl_sha else {}),
        **({"model_type": base_meta["model_type"]} if base_meta.get("model_type") else {}),
        **({"architectures": base_meta["architectures"]} if base_meta.get("architectures") else {}),
        "base_tensor_summary": tensor_summary(base_stored_keys, base_info["loaded_keys"], base_info["unexpected_keys"]),
        "models": {},
    }
    base_lp = first_token_logprobs(model, tokenizer, rendered_inputs)
    for name, model_source, ckpt_dir in resolved_models:
        t0 = time.monotonic()
        del model
        gc.collect()  # one model at a time has to fit in memory
        torch.cuda.empty_cache()
        model, weights_sha256, cand_info = _load_local(ckpt_dir)
        cand_lp = first_token_logprobs(model, tokenizer, rendered_inputs)
        if cand_lp.shape != base_lp.shape:
            sizes = f"{cand_lp.shape[-1]} and {base_lp.shape[-1]} tokens"
            raise ValueError(f"{name} and the base model have different vocabularies ({sizes})")
        per_prompt_kl = _per_prompt_kl_values(F, cand_lp, base_lp)
        stats = kl_summary_stats(per_prompt_kl, label=f"KL for {name}")
        kl_val = stats["mean"]
        entry: dict[str, Any] = {
            "kl": kl_val,
            "kl_median": stats["median"],
            "kl_p95": stats["p95"],
            "kl_max": stats["max"],
            "kl_ci95": stats["ci95"],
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
        # The report replaces an earlier one only once every model is scored, so keep each score visible until then.
        print(f"[abliterant-eval] {name}: KL {kl_val:.6g}", file=sys.stderr, flush=True)
    KL_REPORT.write(out, result)
    return result
