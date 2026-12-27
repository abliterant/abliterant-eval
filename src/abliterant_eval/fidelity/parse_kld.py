"""Parse llama-perplexity `--kl-divergence` logs into structured JSON."""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from abliterant_eval.contracts import hash_file
from abliterant_eval.fidelity.weights import gguf_weights_identity, ollama_manifest_identity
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
        gguf = root / "out" / "GGUF" / f"{model_name}-{qtype}.gguf"
        if not gguf.is_file():
            alt_gguf = root / f"{model_name}-{qtype}.gguf"
            if alt_gguf.is_file():
                gguf = alt_gguf
        size = os.path.getsize(gguf) if gguf.is_file() else None
        entry: dict[str, Any] = {
            "bytes": size,
            "mean_kld": mean_kld,
            "mean_kld_err": kld_err,
            "kld_p99": p99,
            "same_top_token_pct": same_top,
            "same_top_token_err": same_top_err,
            "ppl": ppl,
            "ppl_err": ppl_err,
        }
        if gguf.is_file():
            try:
                ginfo = gguf_weights_identity(gguf)
                entry["weights_sha256"] = ginfo["weights_sha256"]
                entry["bytes"] = ginfo["bytes"]
                entry["gguf_metadata"] = ginfo["gguf_metadata"]
                if ginfo["gguf_metadata"].get("chat_template_sha256"):
                    entry["chat_template_sha256"] = ginfo["gguf_metadata"]["chat_template_sha256"]
            except ValueError:
                entry["weights_sha256"] = hash_file(gguf)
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
