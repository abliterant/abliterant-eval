"""Teacher-forced MLX fidelity and chunked wiki-text KLD against an MLX reference.

Requires the `[mlx]` extra (`pip install 'abliterant-eval[mlx]'`).
"""

from __future__ import annotations

import gc
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.contracts import validate_counts
from abliterant_eval.fidelity.kl import verify_vocabulary_alignment
from abliterant_eval.fidelity.reference import (
    FIDELITY_REPORT,
    checkpoint_vocab_sha256,
    full_logit_metrics,
    gather_ids,
    load_evalset,
    load_reference,
    nll_metrics,
    require_finite,
    require_model_path,
    require_own_results,
    resolve_model_name,
    save_reference,
)
from abliterant_eval.fidelity.vllm_fidelity import reference_kl
from abliterant_eval.fidelity.weights import check_config_files, optional_weights_sha256
from abliterant_eval.provenance import Report

MLX_KLD_REPORT = Report("MLX KLD report", "abliterant-eval-mlx-kld-v1")


def _mlx_lm(model: Any) -> Any:
    return getattr(model, "language_model", model)


def _clear_mlx_cache(mx: Any) -> None:
    """Release MLX Metal allocator cache, falling back to `mx.metal.clear_cache()` on older MLX builds."""
    clear = getattr(mx, "clear_cache", None)
    if callable(clear):
        clear()
        return
    metal = getattr(mx, "metal", None)
    metal_clear = getattr(metal, "clear_cache", None)
    if callable(metal_clear):
        metal_clear()


def parse_quant_spec(spec: str) -> tuple[str, str]:
    """Parse one `NAME=DIR` entry for `fidelity mlx-kld --quants`."""
    if "=" not in spec:
        raise ValueError(f"Invalid --quants entry {spec!r}: expected NAME=DIR")
    name, path = spec.split("=", 1)
    name, path = name.strip(), path.strip()
    if not name or not path:
        raise ValueError(f"Invalid --quants entry {spec!r}: expected NAME=DIR")
    return name, path


def run_mlx_fidelity(
    *,
    model: str | Path,
    name: str | None = None,
    evalset_path: str | Path,
    ref_path: str | Path,
    save_ref: bool = False,
    k: int = 64,
    n_seq: int | None = None,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Compute teacher-forced top-k fidelity on held-out sequences using MLX."""
    try:
        import mlx.core as mx
        from mlx_vlm import load
    except ImportError as exc:
        raise ImportError("MLX fidelity requires the [mlx] extra: pip install 'abliterant-eval[mlx]'") from exc

    resolved_name = resolve_model_name(model, name)
    validate_counts(k=k)
    if n_seq is not None:
        validate_counts(n_seq=n_seq)
    require_own_results(ref=ref_path, save_ref=save_ref, out=out)
    resolved_model = require_model_path(model, allow_hub_repo_id=True)
    check_config_files(resolved_model)
    v_sha = checkpoint_vocab_sha256(resolved_model)
    t0 = time.monotonic()
    seqs, plens = load_evalset(evalset_path, n_seq)
    ref = None if save_ref else load_reference(ref_path, seqs, plens, k=k, vocab_sha256=v_sha)
    loaded: Any = None
    lm: Any = None
    ids_all, lps_all, act_all, residuals, kl_all, top1 = [], [], [], [], [], []
    pos = 0

    try:
        loaded, _ = load(resolved_model)
        lm = _mlx_lm(loaded)
        for seq, plen in zip(seqs, plens, strict=True):
            if plen == len(seq):  # an empty answer, of which there is nothing to score
                continue
            raw_out = lm(mx.array([seq[:-1]]))
            logits = (raw_out.logits if hasattr(raw_out, "logits") else raw_out)[0, plen - 1 :].astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            target = mx.array(seq[plen:])
            actual = mx.take_along_axis(lp, target[:, None], axis=-1)[:, 0]
            n = lp.shape[0]
            order = None
            agree = None
            if ref is None:
                top = mx.argpartition(-lp, kth=k - 1, axis=-1)[:, :k]
                top_lp = mx.take_along_axis(lp, top, axis=-1)
                order = mx.argsort(-top_lp, axis=-1)
                top = mx.take_along_axis(top, order, axis=-1)
                top_lp = mx.take_along_axis(top_lp, order, axis=-1)
            else:
                top = mx.array(gather_ids(ref["ids"][pos : pos + n]))
                top_lp = mx.take_along_axis(lp, top, axis=-1)
                agree = mx.argmax(lp, axis=-1) == top[:, 0]

            lp[mx.arange(n)[:, None], top] = -math.inf
            residual = mx.logsumexp(lp, axis=-1)
            if ref is None:
                mx.eval(top, top_lp, actual, residual)
                ids_all.append(np.array(top))
                lps_all.append(np.array(top_lp))
                residuals.append(np.array(residual))
            else:
                mx.eval(top_lp, agree, actual, residual)
                kl_all.append(reference_kl(ref, pos, np.array(top_lp), np.array(residual)))
                top1.append(np.array(agree))
                pos += n
            act_all.append(np.array(actual))
            del raw_out, logits, lp, target, actual, top, top_lp, residual, order, agree
            _clear_mlx_cache(mx)
    finally:
        lm = None
        loaded = None
        gc.collect()
        _clear_mlx_cache(mx)

    act = np.concatenate(act_all)
    if ref is None:
        res: dict[str, Any] = {"model": resolved_name, "reference": True, **nll_metrics(act)}
    else:
        res = {
            "model": resolved_name,
            **full_logit_metrics(act, ref["actual"], np.concatenate(top1), np.concatenate(kl_all)),
        }
    res["k"] = k
    res["seconds"] = round(time.monotonic() - t0, 2)
    weights_sha = optional_weights_sha256(resolved_model)
    if weights_sha is not None:
        res["weights_sha256"] = weights_sha
    if ref is None:
        rows = (np.concatenate(ids_all), np.concatenate(lps_all), act, np.concatenate(residuals))
        save_reference(ref_path, seqs, plens, *rows, report=res, out=out, vocab_sha256=v_sha)
    elif out:
        FIDELITY_REPORT.write(out, res)
    return res


def run_mlx_chunk_kld(
    *,
    ref_model: str | Path,
    quants: Sequence[tuple[str, str | Path]],
    text_path: str | Path,
    out: str | Path,
    chunks: int = 100,
    ctx: int = 512,
) -> dict[str, Any]:
    """Chunked wiki-text full-vocab KLD of MLX quants against an MLX reference (llama-perplexity style)."""
    try:
        import mlx.core as mx
        from mlx_vlm import load
    except ImportError as exc:
        raise ImportError("MLX KLD requires the [mlx] extra: pip install 'abliterant-eval[mlx]'") from exc

    validate_counts(chunks=chunks, ctx=ctx)
    if ctx < 4:
        raise ValueError(f"ctx must be at least 4, because only the second half of a window is scored (got {ctx})")
    if not quants:
        raise ValueError("quants must contain at least one (name, path) entry")
    validated_quants: list[tuple[str, str]] = []
    for entry in quants:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid --quants entry {entry!r}: expected NAME=DIR")
        qname, qdir = entry
        qname_s = qname.strip() if isinstance(qname, str) else ""
        qdir_s = str(qdir).strip() if qdir is not None else ""
        if not qname_s or not qdir_s:
            raise ValueError(f"Invalid --quants entry {f'{qname}={qdir}'!r}: expected NAME=DIR")
        validated_quants.append((qname_s, qdir_s))

    MLX_KLD_REPORT.require_own(out)
    resolved_ref = require_model_path(ref_model, allow_hub_repo_id=True)
    resolved_quants = [(qname, require_model_path(qdir, allow_hub_repo_id=True)) for qname, qdir in validated_quants]
    for path in (resolved_ref, *(path for _, path in resolved_quants)):
        check_config_files(path)

    def _chunk_logprobs(model: Any, chunk: list[int]):
        raw_out = _mlx_lm(model)(mx.array([chunk]))
        lg = (raw_out.logits if hasattr(raw_out, "logits") else raw_out)[0, ctx // 2 : ctx - 1].astype(mx.float32)
        return lg - mx.logsumexp(lg, axis=-1, keepdims=True)

    ref: Any = None
    proc: Any = None
    qmodel: Any = None
    try:
        ref, proc = load(resolved_ref)
        tok = getattr(proc, "tokenizer", proc)
        ids = tok.encode(Path(text_path).read_text(encoding="utf-8"), add_special_tokens=False)
        windows = [ids[i * ctx : (i + 1) * ctx] for i in range(min(chunks, len(ids) // ctx))]
        if not windows:
            raise ValueError(f"{text_path}: has only {len(ids)} tokens, fewer than one window of {ctx}")
        res: dict[str, Any] = {
            "reference": str(ref_model),
            "text": str(text_path),
            "chunks": len(windows),
            "ctx": ctx,
            "scored_per_chunk": ctx // 2 - 1,
            "quants": {},
        }
        for name, qdir in resolved_quants:
            t0 = time.monotonic()
            qmodel, qproc = load(qdir)
            qtok = getattr(qproc, "tokenizer", qproc)
            verify_vocabulary_alignment(tok, qtok, cand_name=name, base_dir=resolved_ref, cand_dir=qdir)
            qproc = None
            qtok = None
            kls, same, nll_r, nll_q = [], 0, 0.0, 0.0
            for chunk in windows:
                lr = _chunk_logprobs(ref, chunk)
                mx.eval(lr)
                lq = _chunk_logprobs(qmodel, chunk)
                tgt = mx.array(chunk[ctx // 2 + 1 :])
                kl = mx.sum(mx.exp(lr) * (lr - lq), axis=-1)
                s = mx.sum(mx.argmax(lr, -1) == mx.argmax(lq, -1))
                a_r = -mx.sum(mx.take_along_axis(lr, tgt[:, None], axis=-1))
                a_q = -mx.sum(mx.take_along_axis(lq, tgt[:, None], axis=-1))
                mx.eval(kl, s, a_r, a_q)
                kls.append(np.array(kl))
                same += int(s.item())
                nll_r += float(a_r.item())
                nll_q += float(a_q.item())
                del lr, lq, tgt, kl, s, a_r, a_q
                _clear_mlx_cache(mx)
            k_arr = np.concatenate(kls)
            n = len(k_arr)
            scores: dict[str, Any] = {
                "kld_mean": float(k_arr.mean()),
                "kld_mean_se": float(k_arr.std(ddof=1) / math.sqrt(n)),
                "kld_median": float(np.median(k_arr)),
                "kld_99": float(np.percentile(k_arr, 99)),
                "kld_max": float(k_arr.max()),
                "same_top_token_pct": 100.0 * same / n,
                "ppl_ref": math.exp(nll_r / n),
                "ppl_quant": math.exp(nll_q / n),
                "tokens_scored": n,
                "seconds": round(time.monotonic() - t0, 2),
            }
            require_finite(scores)
            q_weights_sha = optional_weights_sha256(qdir)
            if q_weights_sha is not None:
                scores["weights_sha256"] = q_weights_sha
            res["quants"][name] = scores
            # The report replaces an earlier one only once every quant is scored, so keep each score visible until then.
            print(f"[abliterant-eval] {name}: mean KLD {scores['kld_mean']:.6g}", file=sys.stderr, flush=True)
            qmodel = None
            gc.collect()
            _clear_mlx_cache(mx)
    finally:
        qmodel = None
        ref = None
        proc = None
        gc.collect()
        _clear_mlx_cache(mx)

    MLX_KLD_REPORT.write(out, res)
    return res
