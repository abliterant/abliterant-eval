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


def parse_llama_perplexity_kld(
    log_dir: str | Path,
    model_name: str,
    quant_types: Sequence[str],
    out: str | Path | None = None,
    *,
    ollama_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Parse `kld_<TYPE>.log` outputs from `llama-perplexity --kl-divergence` with GGUF/Ollama provenance."""
    _validate_path_token(model_name, "model_name")
    validated_types = [_validate_path_token(qtype, "quant_type") for qtype in quant_types]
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

        mean_kld, kld_err = _grab(text, r"Mean\s+KLD")
        p99, _ = _grab(text, r"99\.0%\s+KLD")
        same_top, same_top_err = _grab(text, r"Same top p")
        ppl, ppl_err = _grab(text, r"Mean PPL\(Q\)")
        gguf = _find_gguf_for_quant(root, model_name, qtype)
        entry: dict[str, Any] = {
            "bytes": None,
            "mean_kld": mean_kld,
            "mean_kld_err": kld_err,
            "kld_p99": p99,
            "same_top_token_pct": same_top,
            "same_top_token_err": same_top_err,
            "ppl": ppl,
            "ppl_err": ppl_err,
        }
        if gguf is not None:
            ginfo = gguf_weights_identity(gguf)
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
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    result = parse_llama_perplexity_kld(
        args.log_dir, args.model_name, args.types, args.out, ollama_manifest=args.ollama_manifest
    )
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
