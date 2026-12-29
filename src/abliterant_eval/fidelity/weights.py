"""What a checkpoint directory's weight files contain, and their combined SHA-256 (without PyTorch)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from abliterant_eval.contracts import hash_file, hash_json
from abliterant_eval.provenance import loads_strict_json

SINGLE_FILE = "model.safetensors"
INDEX_FILE = "model.safetensors.index.json"
# Older checkpoints hold pickled files, which Transformers loads only if there are no safetensors ones.
PICKLED_FILES = ("pytorch_model.bin", "pytorch_model.bin.index.json")

# How each float format of safetensors spells NaN and infinity: as a word whose bits under a mask have this value.
# The formats missing here, which are smaller than a byte, have neither.
NONFINITE_WORDS = {
    "F64": ("<u8", 0x7FF0000000000000, 0x7FF0000000000000),
    "F32": ("<u4", 0x7F800000, 0x7F800000),
    "C64": ("<u4", 0x7F800000, 0x7F800000),
    "F16": ("<u2", 0x7C00, 0x7C00),
    "BF16": ("<u2", 0x7F80, 0x7F80),
    "F8_E5M2": ("u1", 0x7C, 0x7C),
    "F8_E4M3": ("u1", 0x7F, 0x7F),
    "F8_E8M0": ("u1", 0xFF, 0xFF),
    "F8_E5M2FNUZ": ("u1", 0xFF, 0x80),
    "F8_E4M3FNUZ": ("u1", 0xFF, 0x80),
}
WORDS_AT_A_TIME = 1 << 19  # few enough to stay in the processor's cache

# The name of a tensor that says how bitsandbytes packed the weight named in the group.
PACKING_STATE = re.compile(r"(.+)\.quant_state\.bitsandbytes__(?:nf4|fp4)")


def _read_config(path: Path) -> Any:
    try:
        return loads_strict_json(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path}: not a strict JSON configuration ({exc})") from exc


def _config(root: Path) -> dict[str, Any]:
    """Read `config.json`, which has to be all there is to configure the model with."""
    path = root / "config.json"
    config = _read_config(path) if path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError(f"{path}: not a strict JSON configuration (expected an object)")
    named = config.get("configuration_files") or []
    if others := [name for name in (named if isinstance(named, list) else [named]) if name != path.name]:
        raise ValueError(
            f"{path}: configuration_files redirects to one of {others}, depending on the version of Transformers; keep "
            "the one that counts as config.json"
        )
    return config


def check_config_files(checkpoint_dir: str | Path) -> None:
    """Reject a configuration that is not strict JSON, although Transformers and other engines read it without a word.

    NaN and infinity are no numbers to configure a model with, and which of two values under one key counts depends on
    the reader. This covers `config.json` and the files named after it, such as `tokenizer_config.json`, but not what
    nothing loads: training logs, and hidden files such as macOS leaves on other file systems. Whatever is no local
    directory has none.
    """
    root = Path(checkpoint_dir)
    for path in sorted(root.glob("*config.json")):
        if path.is_file() and not path.name.startswith("."):
            _read_config(path)
    _config(root)


def weight_files(
    checkpoint_dir: str | Path, single: str = SINGLE_FILE, index: str = INDEX_FILE
) -> tuple[list[str], dict[str, str] | None]:
    """Name the files that Transformers loads a directory's weights from, and the index that lists their tensors.

    Like Transformers, this prefers a single file to an index left beside it.
    """
    root = Path(checkpoint_dir)
    entry = next((name for name in (single, index) if (root / name).is_file()), None)
    chosen = _config(root).get("transformers_weights")
    if chosen and chosen != entry:
        raise ValueError(f"{root}: transformers_weights in config.json redirects to {chosen}, which is not supported")
    if (root / "adapter_config.json").is_file():
        raise ValueError(
            f"{root}: whether the adapter of its adapter_config.json is applied to the weights depends on `peft` being "
            "installed; merge the adapter into the weights or remove it"
        )
    if entry is None:
        return [], None
    if entry == single:
        return [single], None
    try:
        weight_map = loads_strict_json((root / index).read_text(encoding="utf-8"))["weight_map"]
        if not weight_map or not all(isinstance(file, str) for file in weight_map.values()):
            raise ValueError("invalid weight_map")
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"{root / index}: not a readable index ({exc})") from exc
    return sorted(set(weight_map.values())), weight_map


def _header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    """Read a safetensors header: eight bytes with its length, then that much JSON. The tensors start behind it."""
    if not path.is_file():
        raise ValueError(f"{path}: weight file is missing")
    with path.open("rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        try:
            header = loads_strict_json(handle.read(length))
        except (OverflowError, MemoryError, ValueError) as exc:
            raise ValueError(f"{path}: not a readable safetensors file ({exc})") from exc
    if not isinstance(header, dict):
        raise ValueError(f"{path}: not a readable safetensors file")
    return 8 + length, {name: entry for name, entry in header.items() if name != "__metadata__"}


def check_weight_files(checkpoint_dir: str | Path) -> dict[str, str]:
    """Map every stored tensor to its file, rejecting damage that Transformers may load without a word.

    Depending on its version, that is a tensor stored twice, an index that lists other tensors than its shards hold,
    or a mixture-of-experts tensor whose numbering skips an expert. Broken configuration files are refused as well.
    """
    root = Path(checkpoint_dir)
    check_config_files(root)
    files, weight_map = weight_files(root)
    stored: dict[str, str] = {}
    for file in files:
        for name in _header(root / file)[1]:
            if name in stored:
                raise ValueError(f"{root}: duplicate tensor {name} in {stored[name]} and {file}")
            stored[name] = file
    if weight_map is not None and weight_map != stored:
        wrong = sorted(name for name in stored.keys() | weight_map if stored.get(name) != weight_map.get(name))
        raise ValueError(f"{root / INDEX_FILE}: {len(wrong)} tensors are not where it says, e.g. {wrong[:3]}")
    experts: dict[str, set[int]] = defaultdict(set)
    for name in stored:
        if match := re.fullmatch(r"(.+\.experts\.)(\d+)(\..+)", name):
            experts[f"{match[1]}*{match[3]}"].add(int(match[2]))
    for pattern, numbers in experts.items():
        if numbers != set(range(len(numbers))):
            raise ValueError(f"{root}: tensors missing from checkpoint, {pattern} skips an expert")
    return stored


def _packing_states(path: Path) -> Iterator[tuple[str, bytes]]:
    """Read what a safetensors file says about the weights that bitsandbytes packed."""
    start, header = _header(path)
    with path.open("rb") as handle:
        for name, entry in header.items():
            if match := PACKING_STATE.fullmatch(name):
                begin, end = entry["data_offsets"]
                handle.seek(start + begin)
                yield match[1], handle.read(end - begin)


def packed_weights(root: Path, states: Mapping[str, bytes]) -> dict[str, int]:
    """Count the numbers in each weight that bitsandbytes packed, four bits each, from the states stored beside them.

    Both the configuration and such a state say that a weight is packed. A state is JSON, where double quantization
    also keeps an offset, which a single broken number in the weight turns into NaN.
    """
    counts = {}
    for name, state in states.items():
        try:
            counts[name] = math.prod(loads_strict_json(state)["shape"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"{root}: the quantization state of {name} is broken ({exc})") from exc
    quantization = _config(root).get("quantization_config") or {}
    return counts if quantization.get("quant_method") == "bitsandbytes" else {}


def is_packed(count: int, size: int, word: int) -> bool:
    """Whether so many packed numbers take this many bytes, stored in whole words of a format that may be a float."""
    return abs(size - (count + 1) // 2) < word


def _nonfinite_tensors(path: Path, packed: Mapping[str, int]) -> Iterator[str]:
    """Name the tensors of a safetensors file that hold NaN or infinity, reading each of them once, piece by piece."""
    start, header = _header(path)
    for name, entry in header.items():
        begin, end = entry["data_offsets"]
        if entry["dtype"] not in NONFINITE_WORDS or begin == end:
            continue
        word, mask, nonfinite = NONFINITE_WORDS[entry["dtype"]]
        if name in packed and is_packed(packed[name], end - begin, np.dtype(word).itemsize):
            continue
        try:
            words = np.memmap(path, word, "r", start + begin, (end - begin) // np.dtype(word).itemsize)
        except ValueError as exc:
            raise ValueError(f"{path}: ends before {name} does") from exc
        pieces = (words[at : at + WORDS_AT_A_TIME] for at in range(0, len(words), WORDS_AT_A_TIME))
        if any(((piece & piece.dtype.type(mask)) == nonfinite).any() for piece in pieces):
            yield name


def require_finite_tensors(checkpoint_dir: str | Path, stored: dict[str, str]) -> None:
    """Reject NaN and infinity in any stored tensor, even one that the model has no place for."""
    root, files = Path(checkpoint_dir), dict.fromkeys(stored.values())
    packed = packed_weights(root, dict(state for file in files for state in _packing_states(root / file)))
    for file in files:
        for name in _nonfinite_tensors(root / file, packed):
            raise ValueError(f"{root / file}: {name} contains NaN or infinite weights")


def checkpoint_weights_identity(checkpoint_dir: str | Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 fingerprint over the weight files a checkpoint is loaded from.

    Returns the digest of each file and a combined `weights_sha256`.
    """
    root = Path(checkpoint_dir)
    if not root.is_dir():
        raise ValueError(f"Checkpoint directory does not exist: {root}")
    names, _ = weight_files(root)
    if not names:
        raise ValueError(f"{root}: neither {SINGLE_FILE} nor {INDEX_FILE} found")
    shards = {}
    for name in names:
        if not (root / name).is_file():
            raise ValueError(f"{root}: indexed weight shard missing: {name}")
        shards[name] = hash_file(root / name)
    combined = hashlib.sha256(json.dumps(shards, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {"checkpoint": str(root), "shards": shards, "weights_sha256": combined}


def onnx_weights_sha256(checkpoint_dir: str | Path) -> str | None:
    """Compute a deterministic combined SHA-256 over local ONNX Runtime GenAI weight files, or None if none exist."""
    root = Path(checkpoint_dir)
    if not root.is_dir():
        return None
    weight_paths = sorted(
        path
        for path in root.iterdir()
        if path.is_file()
        and (
            path.name.endswith(".onnx")
            or path.name.endswith(".onnx.data")
            or path.name.endswith(".onnx_data")
            or ".onnx.data" in path.name
        )
    )
    if not weight_paths:
        return None
    shards = {path.name: hash_file(path) for path in weight_paths}
    return hashlib.sha256(json.dumps(shards, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def optional_weights_sha256(checkpoint: str | Path) -> str | None:
    """Return `weights_sha256` when `checkpoint` is a local safetensors/ONNX dir or GGUF file, else None."""
    target = Path(checkpoint)
    if target.is_dir():
        try:
            return checkpoint_weights_identity(target)["weights_sha256"]
        except ValueError:
            return onnx_weights_sha256(target)
    if target.is_file() and target.suffix.lower() == ".gguf":
        try:
            return gguf_weights_identity(target)["weights_sha256"]
        except ValueError:
            return None
    return None


# --------------------------------------------------------------------------- GGUF & Ollama provenance

_GGUF_MAGIC = b"GGUF"
_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),  # UINT8
    1: ("<b", 1),  # INT8
    2: ("<H", 2),  # UINT16
    3: ("<h", 2),  # INT16
    4: ("<I", 4),  # UINT32
    5: ("<i", 4),  # INT32
    6: ("<f", 4),  # FLOAT32
    7: ("<?", 1),  # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGUF_STRING_TYPE = 8
_GGUF_ARRAY_TYPE = 9
_GGUF_MAX_KV_COUNT = 1_000_000
_GGUF_MAX_STRING_BYTES = 16 * 1024 * 1024  # 16 MiB safety cap for single metadata string
_GGUF_WANTED_KEYS = frozenset(
    {
        "general.architecture",
        "general.file_type",
        "general.quantization_version",
        "general.name",
        "general.basename",
        "general.size_label",
        "tokenizer.chat_template",
    }
)
# Standard llama.cpp llama_ftype enum values recorded under `general.file_type`.
GGUF_FILE_TYPES: dict[int, str] = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
}
_GGUF_SHARD_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})(\.gguf)$", re.IGNORECASE)


def _read_exact(handle: BinaryIO, nbytes: int, path: Path) -> bytes:
    data = handle.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{path}: truncated GGUF header")
    return data


def _read_gguf_string(handle: BinaryIO, path: Path, *, max_bytes: int = _GGUF_MAX_STRING_BYTES) -> str:
    (length,) = struct.unpack("<Q", _read_exact(handle, 8, path))
    if length > max_bytes:
        raise ValueError(f"{path}: GGUF metadata string length {length} exceeds safety cap")
    raw = _read_exact(handle, length, path)
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_value(handle: BinaryIO, value_type: int, path: Path, file_size: int, depth: int = 0) -> None:
    if depth > 8:
        raise ValueError(f"{path}: GGUF metadata nesting too deep")
    if value_type in _GGUF_SCALAR_FORMATS:
        _, size = _GGUF_SCALAR_FORMATS[value_type]
        _read_exact(handle, size, path)
        return
    if value_type == _GGUF_STRING_TYPE:
        (length,) = struct.unpack("<Q", _read_exact(handle, 8, path))
        target = handle.tell() + length
        if target > file_size:
            raise ValueError(f"{path}: truncated GGUF string value")
        handle.seek(target)
        return
    if value_type == _GGUF_ARRAY_TYPE:
        elem_type, count = struct.unpack("<IQ", _read_exact(handle, 12, path))
        if elem_type in _GGUF_SCALAR_FORMATS:
            _, size = _GGUF_SCALAR_FORMATS[elem_type]
            target = handle.tell() + count * size
            if target > file_size:
                raise ValueError(f"{path}: truncated GGUF array value")
            handle.seek(target)
            return
        if elem_type not in (_GGUF_STRING_TYPE, _GGUF_ARRAY_TYPE):
            raise ValueError(f"{path}: unsupported GGUF metadata value type {elem_type}")
        if elem_type == _GGUF_ARRAY_TYPE and depth >= 8:
            raise ValueError(f"{path}: GGUF metadata nesting too deep")
        if count > _GGUF_MAX_KV_COUNT:
            raise ValueError(f"{path}: GGUF array count {count} exceeds safety cap")
        for _ in range(count):
            _skip_gguf_value(handle, elem_type, path, file_size, depth + 1)
        return
    raise ValueError(f"{path}: unsupported GGUF metadata value type {value_type}")


def _read_gguf_value(handle: BinaryIO, value_type: int, path: Path, file_size: int) -> Any:
    if value_type in _GGUF_SCALAR_FORMATS:
        fmt, size = _GGUF_SCALAR_FORMATS[value_type]
        return struct.unpack(fmt, _read_exact(handle, size, path))[0]
    if value_type == _GGUF_STRING_TYPE:
        return _read_gguf_string(handle, path)
    _skip_gguf_value(handle, value_type, path, file_size)
    return None


def parse_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Parse GGUF v2/v3 binary header KV metadata (architecture, quant type, chat template digest)."""
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"GGUF file does not exist: {target}")
    file_size = target.stat().st_size
    with target.open("rb") as handle:
        magic = _read_exact(handle, 4, target)
        if magic != _GGUF_MAGIC:
            raise ValueError(f"{target}: not a GGUF file (bad magic {magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(handle, 20, target))
        if version not in (2, 3):
            raise ValueError(f"{target}: unsupported GGUF version {version} (expected 2 or 3)")
        if kv_count > _GGUF_MAX_KV_COUNT:
            raise ValueError(f"{target}: GGUF metadata kv_count {kv_count} exceeds safety cap")
        extracted: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(handle, target, max_bytes=4096)
            (value_type,) = struct.unpack("<I", _read_exact(handle, 4, target))
            if key in _GGUF_WANTED_KEYS:
                extracted[key] = _read_gguf_value(handle, value_type, target, file_size)
            else:
                _skip_gguf_value(handle, value_type, target, file_size)

    raw_ft = extracted.get("general.file_type")
    file_type = int(raw_ft) if isinstance(raw_ft, int) and not isinstance(raw_ft, bool) else None
    chat_tpl = extracted.get("tokenizer.chat_template")
    chat_template_sha256 = (
        hashlib.sha256(chat_tpl.encode("utf-8")).hexdigest() if isinstance(chat_tpl, str) and chat_tpl else None
    )
    return {
        "gguf_version": int(version),
        "tensor_count": int(tensor_count),
        "kv_count": int(kv_count),
        "architecture": extracted.get("general.architecture")
        if isinstance(extracted.get("general.architecture"), str)
        else None,
        "file_type": file_type,
        "quant_type": GGUF_FILE_TYPES.get(file_type) if file_type is not None else None,
        "quantization_version": int(extracted["general.quantization_version"])
        if isinstance(extracted.get("general.quantization_version"), int)
        and not isinstance(extracted.get("general.quantization_version"), bool)
        else None,
        "name": extracted.get("general.name") if isinstance(extracted.get("general.name"), str) else None,
        "chat_template_sha256": chat_template_sha256,
    }


def gguf_weights_identity(path: str | Path) -> dict[str, Any]:
    """Fingerprint one GGUF file (or complete multi-part GGUF shard set) with SHA-256 and header KV metadata."""
    target = Path(path)
    if not target.is_file():
        raise ValueError(f"GGUF file does not exist: {target}")
    match = _GGUF_SHARD_RE.fullmatch(target.name)
    if match is not None:
        prefix, idx_str, total_str, ext = match.groups()
        shard_idx = int(idx_str)
        total = int(total_str)
        if total < 1:
            raise ValueError(f"{target}: invalid GGUF shard total {total_str}")
        if not (1 <= shard_idx <= total):
            raise ValueError(f"{target}: invalid GGUF shard index {idx_str} of {total_str}")
        shard_paths: list[Path] = []
        for idx in range(1, total + 1):
            shard = target.with_name(f"{prefix}-{idx:05d}-of-{total:05d}{ext}")
            if not shard.is_file():
                raise ValueError(f"{target}: missing GGUF shard {shard.name}")
            shard_paths.append(shard)
        # Validate every shard's GGUF binary header fail-closed; in llama.cpp splits, shard 00001 holds architecture/template KV metadata
        # while llama-perplexity reports the total tensor count across all shards.
        meta = parse_gguf_metadata(shard_paths[0])
        total_tensors = int(meta.get("tensor_count") or 0)
        for shard in shard_paths[1:]:
            shard_meta = parse_gguf_metadata(shard)
            total_tensors += int(shard_meta.get("tensor_count") or 0)
        meta["tensor_count"] = total_tensors
        shards = {shard.name: hash_file(shard) for shard in shard_paths}
        combined = hashlib.sha256(json.dumps(shards, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        total_bytes = sum(shard.stat().st_size for shard in shard_paths)
        return {
            "format": "gguf",
            "path": str(target),
            "bytes": total_bytes,
            "shards": shards,
            "weights_sha256": combined,
            "gguf_metadata": meta,
        }
    meta = parse_gguf_metadata(target)
    digest_hex = hash_file(target)
    return {
        "format": "gguf",
        "path": str(target),
        "bytes": target.stat().st_size,
        "shards": {target.name: digest_hex},
        "weights_sha256": digest_hex,
        "gguf_metadata": meta,
    }


def ollama_manifest_identity(manifest_path: str | Path) -> dict[str, Any]:
    """Parse an OCI/Ollama model manifest JSON strictly and extract pinned layer and manifest digests."""
    target = Path(manifest_path)
    if not target.is_file():
        raise ValueError(f"Ollama manifest file does not exist: {target}")
    try:
        doc = loads_strict_json(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{target}: malformed Ollama manifest JSON ({exc})") from exc
    if not isinstance(doc, dict):
        raise ValueError(f"{target}: Ollama manifest must be a JSON object")
    layers = doc.get("layers")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{target}: Ollama manifest must contain a nonempty 'layers' list")

    def _normalize_digest(raw: Any, label: str) -> str:
        if not isinstance(raw, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", raw.strip()):
            raise ValueError(f"{target}: invalid {label} digest {raw!r} (expected 'sha256:<64-hex>')")
        return raw.strip()

    config = doc.get("config")
    if config is not None and not isinstance(config, dict):
        raise ValueError(f"{target}: Ollama manifest 'config' must be a JSON object")
    config_digest = (
        _normalize_digest(config.get("digest"), "config")
        if isinstance(config, dict) and config.get("digest") is not None
        else None
    )
    model_digests: list[str] = []
    projector_digests: list[str] = []
    adapter_digests: list[str] = []
    template_digest: str | None = None
    params_digest: str | None = None
    layer_digests: list[dict[str, Any]] = []
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ValueError(f"{target}: layers[{idx}] must be an object")
        raw_media = layer.get("mediaType")
        if not isinstance(raw_media, str) or not raw_media.strip():
            raise ValueError(f"{target}: layers[{idx}] missing nonempty string 'mediaType'")
        media = raw_media.strip()
        ldig = _normalize_digest(layer.get("digest"), f"layers[{idx}]")
        entry: dict[str, Any] = {"mediaType": media, "digest": ldig}
        if isinstance(layer.get("size"), int) and not isinstance(layer.get("size"), bool):
            entry["size"] = layer["size"]
        layer_digests.append(entry)
        if media == "application/vnd.ollama.image.model":
            model_digests.append(ldig)
        elif media == "application/vnd.ollama.image.projector":
            projector_digests.append(ldig)
        elif media == "application/vnd.ollama.image.adapter":
            adapter_digests.append(ldig)
        elif media == "application/vnd.ollama.image.template":
            if template_digest is not None and template_digest != ldig:
                raise ValueError(f"{target}: Ollama manifest contains conflicting template layers")
            template_digest = ldig
        elif media == "application/vnd.ollama.image.params":
            if params_digest is not None and params_digest != ldig:
                raise ValueError(f"{target}: Ollama manifest contains conflicting params layers")
            params_digest = ldig
    if not model_digests:
        raise ValueError(f"{target}: Ollama manifest missing 'application/vnd.ollama.image.model' layer")
    if len(model_digests) > 1:
        raise ValueError(
            f"{target}: Ollama manifest contains multiple 'application/vnd.ollama.image.model' layers "
            f"({len(model_digests)}); cannot unambiguously bind model weights"
        )
    model_digest = model_digests[0]
    if projector_digests or adapter_digests:
        weight_binding: dict[str, Any] = {"model": model_digest}
        if projector_digests:
            weight_binding["projector"] = sorted(projector_digests)
        if adapter_digests:
            weight_binding["adapter"] = sorted(adapter_digests)
        weights_sha256 = hash_json(weight_binding)
    else:
        weights_sha256 = model_digest.removeprefix("sha256:")
    result: dict[str, Any] = {
        "format": "ollama",
        "manifest_sha256": hash_json(doc),
        "config_digest": config_digest,
        "model_digest": model_digest,
        "weights_sha256": weights_sha256,
        "template_digest": template_digest,
        "params_digest": params_digest,
        "layers": layer_digests,
    }
    if projector_digests:
        result["projector_digests"] = sorted(projector_digests)
    if adapter_digests:
        result["adapter_digests"] = sorted(adapter_digests)
    return result
