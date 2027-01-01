"""Parse llama-perplexity `--kl-divergence` logs into structured JSON."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from abliterant_eval.fidelity.weights import _GGUF_SHARD_RE, gguf_weights_identity, ollama_manifest_identity
from abliterant_eval.provenance import Report

FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
PROTOCOL = "llama-perplexity --kl-divergence vs BF16 GGUF"
KLD_SUMMARY = Report("KLD summary", "abliterant-eval-parse-kld-v1")


def _number(field: str) -> float | None:
    """Accept only complete finite numeric fields, including signed exponents."""
    text = field.strip().removesuffix("%").rstrip()
    if not re.fullmatch(FLOAT_RE, text):
        return None
    value = float(text)
    return value if math.isfinite(value) else None


def _grab(text: str, label: str) -> tuple[float | None, float | None]:
    match = re.search(rf"^[ \t]*{label}[ \t]*:(.*)$", text, re.M)
    if not match:
        return None, None
    value, _, error = match.group(1).partition("±")
    return _number(value), _number(error)


def _validate_path_token(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or ".." in value
        or not re.fullmatch(r"[A-Za-z0-9._+-]+", value)
    ):
        raise ValueError(f"Invalid {label} (only [A-Za-z0-9._+-] without '..' are allowed): {value!r}")
    return value


def _find_gguf_for_quant(root: Path, model_name: str, qtype: str) -> Path | None:
    """Locate single-file or split-shard GGUF for `<model_name>-<qtype>` under `out/GGUF/` or `root`."""
    stem = f"{model_name}-{qtype}"
    for directory in (root / "out" / "GGUF", root):
        single = directory / f"{stem}.gguf"
        if single.is_file():
            return single
        if not directory.is_dir():
            continue
        shards: list[tuple[int, int, Path]] = []
        for candidate in sorted(directory.iterdir()):
            if not candidate.is_file():
                continue
            match = _GGUF_SHARD_RE.fullmatch(candidate.name)
            if match is not None and match.group(1) == stem:
                shards.append((int(match.group(2)), int(match.group(3)), candidate))
        if shards:
            for shard_idx, total, shard_path in shards:
                if total < 1 or not (1 <= shard_idx <= total):
                    raise ValueError(f"{shard_path}: invalid GGUF shard index {shard_idx:05d} of {total:05d}")
            totals = {total for _, total, _ in shards}
            if len(totals) > 1:
                raise ValueError(
                    f"{directory}: ambiguous split GGUF shard sets for {stem!r} (found shard totals {sorted(totals)})"
                )
            return shards[0][2]
    return None


_GGUF_LOADER_RE = re.compile(
    r"loaded\s+meta\s+data\s+with\s+\d+\s+key-value\s+pairs\s+and\s+(\d+)\s+tensors\s+from\s+([^\s()]+?\.gguf)\b",
    re.I,
)
_GGUF_MODEL_LINE_RE = re.compile(
    r"(?:^[ \t]*(?:main:[ \t]*)?(?:model|model_path)[ \t]*=[ \t]*|(?:^|[ \t])(?:-m|--model)[ \t]+)([^\s\"']+?\.gguf)\b",
    re.I | re.M,
)
_LOG_ARCH_RE = re.compile(
    r"^[ \t]*(?:general\.architecture[ \t]+str|print_info:[ \t]*arch|llm_load_print_meta:[ \t]*arch)[ \t]*=[ \t]*([^\r\n]+)$",
    re.I | re.M,
)
_LOG_NAME_RE = re.compile(
    r"^[ \t]*(?:general\.name[ \t]+str|print_info:[ \t]*name|llm_load_print_meta:[ \t]*name)[ \t]*=[ \t]*([^\r\n]+)$",
    re.I | re.M,
)
_LOG_FTYPE_RE = re.compile(
    r"^[ \t]*(?:general\.file_type[ \t]+u32[ \t]*=[ \t]*\d+[ \t]*\(([^)\r\n]+)\)|(?:print_info|llm_load_print_meta):[ \t]*file[ \t]+type[ \t]*=[ \t]*([^\r\n]+))$",
    re.I | re.M,
)


def _normalize_gguf_qtype(raw: str) -> str | None:
    """Normalize llama.cpp file type descriptions (e.g. 'mostly Q4_K - Medium', 'MOSTLY_Q8_0') to canonical quant tokens."""
    text = raw.strip().lower()
    text = re.sub(r"^(?:mostly|all)[_\s]+", "", text)
    text = re.sub(r"^fp(16|32)\b", r"f\1", text)
    if re.match(r"^mxfp4[_\s]+moe\b", text):
        return "mxfp4_moe"
    # In llama.cpp, LLAMA_FTYPE_MOSTLY_Q2_K prints "Q2_K - Medium" (there is no Q2_K_M; Q2_K_S prints "Q2_K - Small").
    if re.match(r"^q2_k\s*-\s*medium\b", text):
        return "q2_k"
    # LLAMA_FTYPE_MOSTLY_IQ3_M prints "IQ3_S mix - 3.66 bpw"; LLAMA_FTYPE_MOSTLY_IQ2_M prints "IQ2_S - 2.7 bpw" / "IQ2_S mix".
    if re.match(r"^iq3_s\s+mix\b", text):
        return "iq3_m"
    if re.match(r"^(?:iq2_xxs/iq2_xs/)?iq2_s\s+mix\b|^iq2_s\s*-\s*2\.7\d*\s*bpw\b", text):
        return "iq2_m"
    size_map = {"small": "s", "medium": "m", "large": "l"}
    m = re.match(r"^((?:i?q|tq)\d+_[a-z0-9]+)\s*-\s*(small|medium|large)\b", text)
    if m:
        return f"{m.group(1)}_{size_map[m.group(2)]}"
    m2 = re.match(r"^((?:i?q|tq)\d+(?:_[a-z0-9]+)*|bf16|f16|f32|mxfp4(?:_moe)?)\b", text)
    if m2:
        return m2.group(1)
    return None


def _extract_kld_log_model_info(text: str) -> dict[str, Any]:
    """Extract loaded GGUF filename(s), tensor count, architecture, name, and file type from a llama-perplexity log."""
    gguf_refs: list[str] = []
    tensor_count: int | None = None
    for match in _GGUF_LOADER_RE.finditer(text):
        if tensor_count is None:
            tensor_count = int(match.group(1))
        gguf_refs.append(match.group(2).strip().strip("\"'"))
    for match in _GGUF_MODEL_LINE_RE.finditer(text):
        ref = match.group(1).strip().strip("\"'")
        if ref not in gguf_refs:
            gguf_refs.append(ref)
    arch_m = _LOG_ARCH_RE.search(text)
    name_m = _LOG_NAME_RE.search(text)
    ftype_m = _LOG_FTYPE_RE.search(text)
    ftype_raw = (ftype_m.group(1) or ftype_m.group(2)).strip() if ftype_m else None
    return {
        "gguf_refs": gguf_refs,
        "tensor_count": tensor_count,
        "architecture": arch_m.group(1).strip() if arch_m else None,
        "name": name_m.group(1).strip() if name_m else None,
        "file_type_raw": ftype_raw,
        "file_type_norm": _normalize_gguf_qtype(ftype_raw) if ftype_raw else None,
    }


def _gguf_basename_matches(ref: str, *, model_name: str, qtype: str, allowed_names: set[str]) -> bool:
    """Return True when a logged GGUF path refers to `<model_name>-<qtype>` or one of `allowed_names`."""
    base = ref.replace("\\", "/").rsplit("/", 1)[-1]
    base_lower = base.lower()
    if base_lower in {name.lower() for name in allowed_names}:
        return True
    stem = f"{model_name}-{qtype}".lower()
    if base_lower == f"{stem}.gguf":
        return True
    shard_match = _GGUF_SHARD_RE.fullmatch(base)
    return shard_match is not None and shard_match.group(1).lower() == stem


def _verify_kld_log_correspondence(
    log_path: Path,
    log_info: dict[str, Any],
    *,
    model_name: str,
    qtype: str,
    gguf: Path | None,
    ginfo: dict[str, Any] | None,
    require_log_model_match: bool,
) -> bool:
    """Verify KLD log model identity against expected `<model_name>-<qtype>` and discovered GGUF metadata."""
    allowed_names: set[str] = set()
    if gguf is not None:
        allowed_names.add(gguf.name)
    if ginfo is not None:
        for shard in ginfo.get("shards") or ():
            if isinstance(shard, dict) and isinstance(shard.get("name"), str):
                allowed_names.add(shard["name"])
            elif isinstance(shard, str):
                allowed_names.add(Path(shard).name)

    gguf_refs: list[str] = log_info["gguf_refs"]
    if gguf_refs:
        for ref in gguf_refs:
            if not _gguf_basename_matches(ref, model_name=model_name, qtype=qtype, allowed_names=allowed_names):
                raise ValueError(
                    f"{log_path}: KLD log references GGUF {ref!r}, which does not match expected model "
                    f"{model_name}-{qtype}.gguf"
                )

    logged_ftype = log_info["file_type_norm"]
    req_ftype = _normalize_gguf_qtype(qtype)
    if logged_ftype and req_ftype and logged_ftype != req_ftype:
        raise ValueError(
            f"{log_path}: KLD log file type {log_info['file_type_raw']!r} ({logged_ftype}) "
            f"does not match requested quant type {qtype!r} ({req_ftype})"
        )

    if ginfo is not None:
        meta = ginfo.get("gguf_metadata") or {}
        meta_qtype_raw = meta.get("quant_type")
        meta_qtype = (
            _normalize_gguf_qtype(str(meta_qtype_raw))
            if isinstance(meta_qtype_raw, str) and meta_qtype_raw.strip()
            else None
        )
        if meta_qtype and req_ftype and meta_qtype != req_ftype:
            raise ValueError(
                f"{gguf or log_path}: GGUF header quant_type {meta_qtype_raw!r} ({meta_qtype}) "
                f"does not match requested quant type {qtype!r} ({req_ftype})"
            )
        if meta_qtype and logged_ftype and meta_qtype != logged_ftype:
            raise ValueError(
                f"{log_path}: KLD log file type {log_info['file_type_raw']!r} ({logged_ftype}) "
                f"disagrees with GGUF header quant_type {meta_qtype_raw!r} ({meta_qtype})"
            )
        if (
            log_info["architecture"]
            and meta.get("architecture")
            and log_info["architecture"].lower() != str(meta["architecture"]).lower()
        ):
            raise ValueError(
                f"{log_path}: KLD log architecture {log_info['architecture']!r} disagrees with "
                f"GGUF metadata architecture {meta['architecture']!r}"
            )
        if log_info["name"] and meta.get("name") and log_info["name"].lower() != str(meta["name"]).lower():
            raise ValueError(
                f"{log_path}: KLD log model name {log_info['name']!r} disagrees with "
                f"GGUF metadata name {meta['name']!r}"
            )
        log_tensors = log_info["tensor_count"]
        meta_tensors = meta.get("tensor_count")
        if (
            isinstance(log_tensors, int)
            and log_tensors > 0
            and isinstance(meta_tensors, int)
            and meta_tensors > 0
            and log_tensors != meta_tensors
        ):
            raise ValueError(
                f"{log_path}: KLD log tensor count ({log_tensors}) disagrees with "
                f"GGUF header tensor count ({meta_tensors})"
            )

    verified = bool(gguf_refs)
    if require_log_model_match and not verified:
        raise ValueError(
            f"{log_path}: KLD log does not identify the loaded GGUF model file "
            "(require_log_model_match=True refuses unattributed KLD logs)"
        )
    return verified


def parse_llama_perplexity_kld(
    log_dir: str | Path,
    model_name: str,
    quant_types: Sequence[str],
    out: str | Path | None = None,
    *,
    ollama_manifest: str | Path | None = None,
    require_log_model_match: bool = False,
) -> dict[str, Any]:
    """Parse `kld_<TYPE>.log` outputs from `llama-perplexity --kl-divergence` with GGUF/Ollama provenance."""
    _validate_path_token(model_name, "model_name")
    validated_types = [_validate_path_token(qtype, "quant_type") for qtype in quant_types]
    if type(require_log_model_match) is not bool:
        raise ValueError(f"require_log_model_match must be a bool (got {require_log_model_match!r})")
    KLD_SUMMARY.require_own(out)
    ollama_info = ollama_manifest_identity(ollama_manifest) if ollama_manifest is not None else None
    root = Path(log_dir)
    rows: dict[str, Any] = {}
    for qtype in validated_types:
        path = root / f"kld_{qtype}.log"
        if not path.is_file():
            rows[qtype] = {"error": "missing log"}
            continue
        text = path.read_text(encoding="utf-8")
        log_info = _extract_kld_log_model_info(text)

        mean_kld, kld_err = _grab(text, r"Mean\s+KLD")
        p99, p99_err = _grab(text, r"99\.0%\s+KLD")
        same_top, same_top_err = _grab(text, r"Same top p")
        ppl, ppl_err = _grab(text, r"Mean PPL\(Q\)")
        if mean_kld is not None and mean_kld < 0.0:
            raise ValueError(f"{path}: invalid negative Mean KLD ({mean_kld}); KL divergence must be >= 0")
        if p99 is not None and p99 < 0.0:
            raise ValueError(f"{path}: invalid negative 99.0% KLD ({p99}); KL divergence must be >= 0")
        if kld_err is not None and kld_err < 0.0:
            raise ValueError(f"{path}: invalid negative Mean KLD error ({kld_err})")
        if p99_err is not None and p99_err < 0.0:
            raise ValueError(f"{path}: invalid negative 99.0% KLD error ({p99_err})")
        if same_top is not None and not (0.0 <= same_top <= 100.0):
            raise ValueError(f"{path}: Same top p agreement {same_top}% is outside [0, 100%]")
        if same_top_err is not None and same_top_err < 0.0:
            raise ValueError(f"{path}: invalid negative Same top p error ({same_top_err})")
        if ppl is not None and ppl <= 0.0:
            raise ValueError(f"{path}: invalid non-positive Mean PPL(Q) ({ppl})")
        if ppl_err is not None and ppl_err < 0.0:
            raise ValueError(f"{path}: invalid negative Mean PPL(Q) error ({ppl_err})")
        gguf = _find_gguf_for_quant(root, model_name, qtype)
        ginfo = gguf_weights_identity(gguf) if gguf is not None else None
        log_verified = _verify_kld_log_correspondence(
            path,
            log_info,
            model_name=model_name,
            qtype=qtype,
            gguf=gguf,
            ginfo=ginfo,
            require_log_model_match=require_log_model_match,
        )
        entry: dict[str, Any] = {
            "bytes": None,
            "mean_kld": mean_kld,
            "mean_kld_err": kld_err,
            "kld_p99": p99,
            "same_top_token_pct": same_top,
            "same_top_token_err": same_top_err,
            "ppl": ppl,
            "ppl_err": ppl_err,
            "log_model_verified": log_verified,
        }
        if mean_kld is None:
            entry["incomplete"] = True
            entry["error"] = "incomplete log: missing Mean KLD"
        if ginfo is not None:
            entry["weights_sha256"] = ginfo["weights_sha256"]
            entry["bytes"] = ginfo["bytes"]
            entry["gguf_metadata"] = ginfo["gguf_metadata"]
            if ginfo["gguf_metadata"].get("chat_template_sha256"):
                entry["chat_template_sha256"] = ginfo["gguf_metadata"]["chat_template_sha256"]
        rows[qtype] = entry
    result: dict[str, Any] = {"protocol": PROTOCOL, "model": model_name, "quants": rows}
    if ollama_info is not None:
        result["ollama"] = ollama_info
    if out:
        KLD_SUMMARY.write(out, result)
    return result


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--types", nargs="+", required=True)
    ap.add_argument("--ollama-manifest", default=None)
    ap.add_argument(
        "--require-log-model-match",
        action="store_true",
        help="Fail closed if a KLD log lacks explicit loaded GGUF model headers",
    )
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    result = parse_llama_perplexity_kld(
        args.log_dir,
        args.model_name,
        args.types,
        args.out,
        ollama_manifest=args.ollama_manifest,
        require_log_model_match=args.require_log_model_match,
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
