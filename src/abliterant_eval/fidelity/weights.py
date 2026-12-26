"""What a checkpoint directory's weight files contain, and their combined SHA-256 (without PyTorch)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.contracts import hash_file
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
