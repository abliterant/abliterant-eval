"""Teacher-forced fidelity in Transformers using generic AutoModelForCausalLM / AutoModelForImageTextToText."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.contracts import validate_counts
from abliterant_eval.fidelity import kl as kl_mod
from abliterant_eval.fidelity.kl import (
    _normalize_eval_dtype_name,
    _trust_remote_code_kwargs,
    _validate_device_map,
    input_embedding_device,
    load_hf_model,
)
from abliterant_eval.fidelity.reference import (
    FIDELITY_REPORT,
    default_model_name,
    full_logit_metrics,
    gather_ids,
    load_evalset,
    load_reference,
    nll_metrics,
    require_model_path,
    require_own_results,
    resolve_model_name,
    save_reference,
)
from abliterant_eval.fidelity.vllm_fidelity import reference_kl
from abliterant_eval.fidelity.weights import optional_weights_sha256

_default_model_name = default_model_name


def _deterministic_top1(lp: Any, torch_mod: Any) -> Any:
    """Return the lowest token index attaining the maximum log-probability per row (deterministic across ties)."""
    if hasattr(lp, "amax") and hasattr(torch_mod, "where") and hasattr(torch_mod, "arange"):
        vocab = int(lp.shape[-1])
        max_lp = lp.amax(dim=-1, keepdim=True)
        arange = torch_mod.arange(vocab, device=getattr(lp, "device", None), dtype=torch_mod.long)
        return torch_mod.where(lp == max_lp, arange, vocab).amin(dim=-1)
    return lp.argmax(-1)


def _canonicalize_topk_top1(lp: Any, top_lp: Any, top: Any, torch_mod: Any) -> tuple[Any, Any]:
    """Ensure column 0 of `top` always holds the canonical lowest-index maximizer without duplicating any top-k ID."""
    det_top1 = _deterministic_top1(lp, torch_mod)
    mismatch = top[:, 0] != det_top1
    if not bool(mismatch.any()):
        return top_lp, top
    top = top.clone() if hasattr(top, "clone") else top.copy()
    top_lp = top_lp.clone() if hasattr(top_lp, "clone") else top_lp.copy()
    mismatch_rows = np.flatnonzero(mismatch.cpu().numpy())
    for row_idx in mismatch_rows.tolist():
        det_val = det_top1[row_idx]
        want = int(det_val.item()) if hasattr(det_val, "item") else int(det_val)
        row_ids = top[row_idx].cpu().numpy().tolist()
        if want in row_ids:
            j = row_ids.index(want)
            old_id = top[row_idx, 0].clone() if hasattr(top[row_idx, 0], "clone") else top[row_idx, 0]
            old_val = top_lp[row_idx, 0].clone() if hasattr(top_lp[row_idx, 0], "clone") else top_lp[row_idx, 0]
            top[row_idx, 0] = top[row_idx, j]
            top_lp[row_idx, 0] = top_lp[row_idx, j]
            top[row_idx, j] = old_id
            top_lp[row_idx, j] = old_val
        else:
            top[row_idx, 0] = want
    return top_lp, top


def run_hf_fidelity(
    *,
    model: str | Path,
    name: str | None = None,
    evalset_path: str | Path,
    ref_path: str | Path,
    save_ref: bool = False,
    k: int = 64,
    n_seq: int = 64,
    model_class: str = "auto",
    dtype: Any = None,
    device_map: str | None = None,
    trust_remote_code: bool = False,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Compute teacher-forced NLL, top-1 agreement, and top-k KL(BF16 || model) in PyTorch/Transformers."""
    resolved_device_map = _validate_device_map(device_map)
    eval_dtype_name = _normalize_eval_dtype_name(dtype)
    _trust_remote_code_kwargs(trust_remote_code)
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "HF fidelity evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"
        ) from exc

    resolved_name = resolve_model_name(model, name)
    validate_counts(k=k)
    require_own_results(ref=ref_path, save_ref=save_ref, out=out)
    resolved_model = require_model_path(model, allow_hub_repo_id=True)
    v_sha = kl_mod.resolve_vocab_sha256(resolved_model, trust_remote_code=trust_remote_code)
    t0 = time.monotonic()
    seqs, plens = load_evalset(evalset_path, n_seq)
    ref = None if save_ref else load_reference(ref_path, seqs, plens, k=k, vocab_sha256=v_sha)
    load_kwargs: dict[str, Any] = {
        "model_class": model_class,
        "device_map": resolved_device_map,
        "trust_remote_code": trust_remote_code,
    }
    if dtype is not None:
        load_kwargs["dtype"] = dtype
    loaded = load_hf_model(resolved_model, **load_kwargs)
    device = input_embedding_device(loaded)
    ids_all, lps_all, act_all, residuals, kl_all, top1 = [], [], [], [], [], []
    pos = 0

    with torch.inference_mode():
        for seq, plen in zip(seqs, plens, strict=True):
            if plen == len(seq):  # an empty answer, of which there is nothing to score
                continue
            x = torch.tensor([seq[:-1]], device=device)
            logits = loaded(input_ids=x, use_cache=False).logits[0, plen - 1 :]
            logits_device = getattr(logits, "device", None)
            lp_device = logits_device if logits_device is not None else device
            lp = torch.log_softmax(logits.float() if str(lp_device).startswith("mps") else logits.double(), dim=-1)
            del logits
            target = torch.tensor(seq[plen:], device=lp_device)
            act_all.append(lp.gather(1, target[:, None])[:, 0].cpu().numpy())
            if ref is None:
                top_lp, top = lp.topk(k, dim=-1)
                top_lp, top = _canonicalize_topk_top1(lp, top_lp, top, torch)
                ids_all.append(top.cpu().numpy())
                lps_all.append(top_lp.cpu().numpy())
            else:
                top = torch.tensor(gather_ids(ref["ids"][pos : pos + len(lp)]), device=lp_device, dtype=torch.long)
                q = lp.gather(1, top).cpu().numpy()
                top1.append((_deterministic_top1(lp, torch) == top[:, 0]).cpu().numpy())

            lp.scatter_(1, top, -np.inf)
            residual = torch.logsumexp(lp, dim=-1).cpu().numpy()
            if ref is None:
                residuals.append(residual)
            else:
                kl_all.append(reference_kl(ref, pos, q, residual))
                pos += len(lp)

    act = np.concatenate(act_all)
    if ref is None:
        res: dict[str, Any] = {"model": resolved_name, "reference": True, **nll_metrics(act)}
    else:
        res = {
            "model": resolved_name,
            **full_logit_metrics(act, ref["actual"], np.concatenate(top1), np.concatenate(kl_all)),
        }
    res["k"] = k
    res["eval_dtype"] = (
        kl_mod._LAST_LOAD_INFO.get("eval_dtype", eval_dtype_name)
        if isinstance(kl_mod._LAST_LOAD_INFO, dict)
        else eval_dtype_name
    )
    res["seconds"] = round(time.monotonic() - t0, 2)
    weights_sha = optional_weights_sha256(resolved_model)
    if weights_sha is None and isinstance(kl_mod._LAST_LOAD_INFO, dict) and kl_mod._LAST_LOAD_INFO.get("root"):
        weights_sha = optional_weights_sha256(kl_mod._LAST_LOAD_INFO["root"])
    if weights_sha is not None:
        res["weights_sha256"] = weights_sha
    if resolved_device_map is not None:
        res["device_map"] = resolved_device_map
    res["trust_remote_code"] = trust_remote_code
    if ref is None:
        rows = (np.concatenate(ids_all), np.concatenate(lps_all), act, np.concatenate(residuals))
        save_reference(ref_path, seqs, plens, *rows, report=res, out=out, vocab_sha256=v_sha)
    elif out:
        FIDELITY_REPORT.write(out, res)
    return res
