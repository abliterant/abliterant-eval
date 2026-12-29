"""Sequence-bound top-k references shared by the teacher-forced evaluators."""

from __future__ import annotations

import hashlib
import math
import os
import re
import zipfile
import zlib
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from abliterant_eval.contracts import hash_json, validate_counts
from abliterant_eval.provenance import (
    Report,
    atomic_replace_all,
    fill,
    kept_until_saved,
    loads_strict_json,
    printed_unless_saved,
    require_own_output,
)

FIDELITY_REPORT = Report("fidelity report", "abliterant-eval-fidelity-v1")
MAX_LOGPROB = 700.0  # no log-probability comes near this, and beyond it `exp` leaves the range of float64
_HF_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _looks_like_hub_repo_id(raw: str) -> bool:
    if not _HF_REPO_ID_RE.fullmatch(raw) or _WIN_DRIVE_RE.match(raw):
        return False
    return all(part not in (".", "..") for part in raw.split("/"))


def require_model_path(model: str | Path, *, allow_hub_repo_id: bool = True) -> str:
    """Verify a local model path exists, or allow a Hugging Face Hub `org/repo` ID when permitted."""
    raw = os.fspath(model)
    if not raw or not raw.strip():
        raise FileNotFoundError(f"Local model directory not found: {raw!r}")
    candidate = Path(raw).expanduser() if raw.startswith("~") else Path(raw)
    if candidate.exists():
        return str(candidate)
    if allow_hub_repo_id and not raw.startswith(("/", "./", "../", "~", "\\")) and _looks_like_hub_repo_id(raw):
        return raw
    raise FileNotFoundError(f"Local model directory not found: {raw}")


def default_model_name(model: str | Path) -> str:
    """Derive a readable report model name, avoiding raw HF cache snapshot SHAs when possible."""
    raw = str(model).rstrip("/\\")
    parts = [p for p in re.split(r"[/\\]+", raw) if p]
    if len(parts) >= 3 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].removeprefix("models--").replace("--", "/", 1)
    return parts[-1] if parts else raw


def resolve_model_name(model: str | Path, name: str | None = None) -> str:
    """Validate an optional report model name override or fall back to `default_model_name`."""
    if name is not None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"name must be a nonempty string (got {name!r})")
        return name.strip()
    return default_model_name(model)


def require_finite(metrics: Mapping[str, Any]) -> None:
    """Reject the scores of a broken model, which JSON could not store and a bound would read as perfect."""
    bad = [name for name, value in metrics.items() if isinstance(value, float) and not math.isfinite(value)]
    if bad:
        raise ValueError(
            f"Non-finite {', '.join(bad)}: a model produced NaN logits or gave a scored token zero probability"
        )


def require_logprobs(name: str, values: np.ndarray) -> None:
    """Allow -inf, a legitimate zero probability, but not NaN or +inf."""
    if (np.isnan(values) | np.isposinf(values)).any():
        raise ValueError(f"Invalid {name} log-probability (NaN or +inf): the model's logits are not finite")
    if (values > MAX_LOGPROB).any():
        raise ValueError(f"Invalid {name} log-probability ({values.max()}): it is far above zero")


def validate_topk(ids: np.ndarray, lps: np.ndarray, actual: np.ndarray) -> None:
    """Each scored position has one actual-token logprob and one nonempty, optionally padded top-k row."""
    if ids.ndim != 2 or not ids.size or ids.shape != lps.shape or actual.shape != (len(ids),):
        raise ValueError("Expected matching [positions, k] ids/lps and [positions] actual arrays")
    if not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("Top-k token IDs must be integers")
    require_logprobs("top-k", lps)
    require_logprobs("actual-token", actual)
    padding = ids < 0
    if padding.any() and (
        padding[:, 0].any()
        or (padding[:, :-1] & ~padding[:, 1:]).any()
        or (ids[padding] != -1).any()
        or (lps[padding] != -np.inf).any()
    ):
        raise ValueError("Top-k padding must consist of trailing (-1, -inf) pairs")
    if ids.shape[1] > 1:
        ordered = np.sort(ids, axis=1)
        if ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any():
            raise ValueError("Duplicate top-k token ID")


def _arrays_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    seal = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        seal.update(f"{name} {array.dtype.str} {array.shape}\n".encode())
        seal.update(array.tobytes())
    return seal.hexdigest()


def _read_reference(path: str | Path) -> dict[str, np.ndarray]:
    """Return the arrays of a saved reference, which has to be as it was saved."""
    with np.load(path) as archive:
        arrays = {name: archive[name] for name in archive.files}
    seal = arrays.pop("reference_sha256", None)
    if seal is None:
        raise ValueError(
            f"{path}: has no reference_sha256, so nothing shows whether it was changed; save a new one with "
            "--save-ref, under another name"
        )
    if seal.tolist() != _arrays_sha256(arrays):
        raise ValueError(f"{path}: was changed after it was saved (its reference_sha256 does not match)")
    return arrays


def _is_reference(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:  # as is a checkpoint of many gigabytes, so look at the names first
            if "reference_sha256.npy" not in archive.namelist():
                return False
        _read_reference(path)
        return True
    except (ValueError, OSError, RuntimeError, EOFError, zlib.error, zipfile.BadZipFile):  # damaged, or encrypted since
        return False


def require_own_results(*, ref: str | Path, save_ref: bool, out: str | Path | None) -> None:
    """Refuse a report, or a reference to be saved, that would replace anything but an earlier one."""
    FIDELITY_REPORT.require_own(out)
    if save_ref:
        require_own_output(ref, "fidelity reference", _is_reference)
        if out and os.path.realpath(out) == os.path.realpath(ref):
            raise ValueError(f"{out}: a reference and its report need two different files")


def load_evalset(path: str | Path, n_seq: int | None = None) -> tuple[list[list[int]], list[int]]:
    """Return the first `n_seq` token sequences of an evaluation set and the lengths of their prompts.

    What an evaluation scores are the probabilities of the tokens behind the prompts. A sequence may have none, as early
    builds of `fidelity calib` saved empty answers, but not all of them.
    """
    if n_seq is not None:
        validate_counts(n_seq=n_seq)
    evalset = loads_strict_json(Path(path).read_text(encoding="utf-8"))
    try:
        seqs, plens = evalset["sequences"], evalset["prompt_lens"]
        good = len(seqs) == len(plens) and all(
            all(type(token) is int and token >= 0 for token in seq) and type(plen) is int and 0 < plen <= len(seq)
            for seq, plen in zip(seqs, plens, strict=True)
        )
        chosen = seqs[:n_seq], plens[:n_seq]
        scored = good and sum(map(len, chosen[0])) - sum(chosen[1])
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: not an evaluation set of token `sequences` and their `prompt_lens`") from exc
    if not good:
        raise ValueError(f"{path}: every sequence needs a prompt, no longer than itself, and token IDs")
    if not scored:
        raise ValueError(f"{path}: no sequence has a token behind its prompt, so there is nothing to score")
    return chosen


def read_disk_tokenizer_vocab(checkpoint: str | Path | None) -> dict[str, int] | None:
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


def vocab_map_sha256(vocab: Mapping[str, int]) -> str:
    """Compute canonical SHA-256 over a `token_string -> token_id` vocabulary mapping."""
    return hash_json(dict(vocab))


def checkpoint_vocab_sha256(checkpoint: str | Path | None) -> str | None:
    """Return canonical vocabulary SHA-256 when `checkpoint` has on-disk `tokenizer.json` or `vocab.json`."""
    vocab = read_disk_tokenizer_vocab(checkpoint)
    return vocab_map_sha256(vocab) if vocab is not None else None


def _binding(seqs: list[list[int]], plens: list[int]) -> tuple[list[str], list[int]]:
    hashes, counts = [], []
    for seq, plen in zip(seqs, plens, strict=True):
        hashes.append(hash_json([seq, plen]))
        counts.append(len(seq) - plen)
    return hashes, counts


def save_reference(
    path: str | Path,
    seqs: list[list[int]],
    plens: list[int],
    ids: np.ndarray,
    lps: np.ndarray,
    actual: np.ndarray,
    log_residual: np.ndarray | None = None,
    *,
    report: dict[str, Any] | None = None,
    out: str | Path | None = None,
    vocab_sha256: str | None = None,
) -> None:
    """Bind rows to whole sequences, including targets and prompt boundaries, and publish them all at once.

    The `report` on them, if it is to be written to `out`, is published together with them. If either cannot take its
    place, neither does. The reference is then kept beside it, and the report is printed.
    """
    hashes, counts = _binding(seqs, plens)
    validate_topk(ids, lps, actual)
    nll_metrics(actual)  # raises, so that a reference nothing can be compared with never replaces a good one
    if len(actual) != sum(counts) or (log_residual is not None and log_residual.shape != actual.shape):
        raise ValueError("Reference arrays must cover exactly the scored positions")
    arrays = {"ids": ids, "lps": lps, "actual": actual}
    arrays |= {"sequence_sha256": np.array(hashes), "position_counts": np.array(counts)}
    if log_residual is not None:
        require_logprobs("residual", log_residual)
        arrays["log_residual"] = log_residual
    if vocab_sha256 is not None:
        arrays["vocab_sha256"] = np.array(vocab_sha256)
    text = "" if report is None else FIDELITY_REPORT.text(report)

    def _require_own() -> None:
        require_own_results(ref=path, save_ref=True, out=out)

    def _write(handle: BinaryIO) -> None:
        all_arrays: dict[str, Any] = {**arrays, "reference_sha256": np.array(_arrays_sha256(arrays))}
        np.savez(handle, **all_arrays)

    with (
        printed_unless_saved(FIDELITY_REPORT.kind, text) if report is not None else nullcontext(),
        kept_until_saved(path, _write) as kept,
        atomic_replace_all(path, *([out] if out else []), check=_require_own) as temporaries,
    ):
        fill(temporaries[0], kept)
        if out:
            temporaries[1].write_text(text, encoding="utf-8")


def load_reference(
    path: str | Path,
    seqs: list[list[int]],
    plens: list[int],
    *,
    k: int | None = None,
    vocab_sha256: str | None = None,
) -> dict[str, np.ndarray]:
    """Validate the entire archive before selecting a prefix of sequences and, optionally, tokens."""
    hashes, counts = _binding(seqs, plens)
    arrays = _read_reference(path)
    if "vocab_sha256" in arrays and vocab_sha256 is not None:
        stored_vocab_sha = str(arrays["vocab_sha256"].tolist())
        if stored_vocab_sha != vocab_sha256:
            raise ValueError(
                f"{path}: candidate and reference models have reordered or mismatched tokenizer vocabularies "
                f"(reference vocab_sha256={stored_vocab_sha[:12]} != candidate vocab_sha256={vocab_sha256[:12]})"
            )
    stored_hashes, stored_counts = arrays["sequence_sha256"], arrays["position_counts"]
    if (
        stored_hashes.ndim != 1
        or stored_hashes.shape != stored_counts.shape
        or stored_hashes[: len(hashes)].tolist() != hashes
        or stored_counts[: len(counts)].tolist() != counts
    ):
        raise ValueError("Evaluation sequences or prompt lengths do not match the reference prefix")
    ids, lps, actual, residual = arrays["ids"], arrays["lps"], arrays["actual"], arrays.get("log_residual")
    validate_topk(ids, lps, actual)
    if len(actual) != sum(stored_counts.tolist()) or (residual is not None and residual.shape != actual.shape):
        raise ValueError("Reference arrays do not match the stored position counts")
    n = sum(counts)
    if k is not None and not 1 <= k <= ids.shape[1]:
        raise ValueError(f"Requested k={k} must be between 1 and the reference width {ids.shape[1]}")
    ref = {"ids": ids[:n, :k], "lps": lps[:n, :k], "actual": actual[:n]}
    if residual is None and k is not None and k < ids.shape[1]:
        # Only the full row shows how much mass lies outside it; after truncation that is no longer recoverable.
        with np.errstate(divide="ignore"):
            row_lse = np.asarray(
                np.logaddexp.reduce(lps, axis=1, dtype=np.float64, keepdims=True),
                dtype=np.float64,
            )[:, 0]
            residual = np.log(np.maximum(0.0, -np.expm1(row_lse)))
    if residual is not None:
        require_logprobs("residual", residual)
        tail = residual[:n].astype(np.float64, copy=False)
        if k is not None and k < ids.shape[1]:
            dropped = np.asarray(
                np.logaddexp.reduce(lps[:n, k:], axis=1, dtype=np.float64, keepdims=True),
                dtype=np.float64,
            )[:, 0]
            tail = np.logaddexp(tail, dropped)
        ref["log_residual"] = tail
    return ref


def gather_ids(ids: np.ndarray) -> np.ndarray:
    """Mask a padded slot by excluding the first token again, never a vocabulary token at index -1."""
    if (ids < 0).any():
        return np.where(ids < 0, ids[:, :1], ids)
    return ids


def nll_metrics(actual: np.ndarray, ref_actual: np.ndarray | None = None) -> dict[str, float | int | None]:
    """Accumulate NLLs in binary64 and keep overflowing perplexity ratios out of JSON."""
    nll = float(-actual.mean(dtype=np.float64))
    result: dict[str, float | int | None] = {"positions": len(actual), "nll": nll}
    if ref_actual is not None:
        baseline = float(-ref_actual.mean(dtype=np.float64))
        delta = nll - baseline
        try:
            ratio = math.exp(delta) if math.isfinite(delta) else None
        except OverflowError:
            ratio = None
        result.update(nll_bf16=baseline, delta_nll=delta, ppl_ratio=ratio or None)
    require_finite(result)
    return result


def full_logit_metrics(
    actual: np.ndarray, ref_actual: np.ndarray, agreement: np.ndarray, kl: np.ndarray
) -> dict[str, float | int | None]:
    """Summarize common-support KL and NLL over the same positions."""
    result = {
        **nll_metrics(actual, ref_actual),
        "top1_agreement": float(agreement.mean()),
        "kl_topk_mean": float(kl.mean()),
        "kl_topk_p99": float(np.quantile(kl, 0.99)),
        "kl_topk_max": float(kl.max()),
    }
    require_finite(result)
    return result
