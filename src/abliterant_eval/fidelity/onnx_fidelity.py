"""Teacher-forced ONNX Runtime GenAI fidelity against a BF16 reference plus greedy text smoke.

Requires the `[onnx]` extra (`pip install 'abliterant-eval[onnx]'`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from abliterant_eval.fidelity.reference import (
    FIDELITY_REPORT,
    checkpoint_vocab_sha256,
    full_logit_metrics,
    load_evalset,
    load_reference,
    require_model_path,
    require_own_results,
    resolve_model_name,
)
from abliterant_eval.fidelity.vllm_fidelity import reference_kl
from abliterant_eval.fidelity.weights import check_config_files, optional_weights_sha256
from abliterant_eval.smoke import check_arithmetic_smoke


def run_onnx_fidelity(
    *,
    model: str | Path,
    name: str | None = None,
    evalset_path: str | Path,
    ref_path: str | Path,
    n_seq: int = 16,
    out: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate an ONNX Runtime GenAI export against a saved BF16 reference npz."""
    try:
        import onnxruntime_genai as og
    except ImportError as exc:
        raise ImportError("ONNX fidelity requires the [onnx] extra: pip install 'abliterant-eval[onnx]'") from exc

    resolved_name = resolve_model_name(model, name)
    require_own_results(ref=ref_path, save_ref=False, out=out)
    resolved_model = require_model_path(model, allow_hub_repo_id=False)
    check_config_files(resolved_model)
    v_sha = checkpoint_vocab_sha256(resolved_model)
    t0 = time.monotonic()
    seqs, plens = load_evalset(evalset_path, n_seq)
    ref = load_reference(ref_path, seqs, plens, vocab_sha256=v_sha)
    m = og.Model(resolved_model)
    tok = og.Tokenizer(m)
    kl_all, top1, act_all = [], [], []
    pos = 0

    for seq, plen in zip(seqs, plens, strict=True):
        n = len(seq) - plen
        params = og.GeneratorParams(m)
        params.set_search_options(max_length=len(seq) + 8, do_sample=False)
        gen = og.Generator(m, params)
        gen.append_tokens(seq[:plen])
        for i in range(n):
            raw = np.asarray(gen.get_logits(), dtype=np.float64)
            logits = raw[0, -1] if raw.ndim == 3 else raw.reshape(-1, raw.shape[-1])[-1]
            if np.isnan(logits).any() or np.isposinf(logits).any():
                raise ValueError("The model's logits are not finite (NaN or +inf)")
            lp = logits - (np.log(np.exp(logits - logits.max()).sum()) + logits.max())
            r_ids = ref["ids"][pos + i]
            top1.append(int(lp.argmax()) == int(r_ids[0]))
            act_all.append(lp[seq[plen + i]])
            q = lp[r_ids]
            lp[r_ids[r_ids >= 0]] = -np.inf
            residual = np.logaddexp.reduce(lp, keepdims=True)
            kl_all.append(reference_kl(ref, pos + i, q[None, :], residual)[0])
            gen.append_tokens([seq[plen + i]])
        pos += n

    # Greedy arithmetic text smoke
    params = og.GeneratorParams(m)
    params.set_search_options(max_length=4096, do_sample=False)
    gen = og.Generator(m, params)
    prompt_str = tok.apply_chat_template(
        json.dumps([{"role": "user", "content": "What is 17 * 23? Reply with only the number."}]),
        add_generation_prompt=True,
    )
    ids = tok.encode(prompt_str)
    gen.append_tokens(ids)
    steps, ts = 0, time.monotonic()
    while not gen.is_done() and steps < 3000:
        gen.generate_next_token()
        steps += 1
    text = tok.decode(gen.get_sequence(0)[len(ids) :])
    smoke_ok, _ = check_arithmetic_smoke(text, "391")

    res = {
        "model": resolved_name,
        "k": ref["ids"].shape[1],
        **full_logit_metrics(np.array(act_all), ref["actual"], np.array(top1), np.array(kl_all)),
        "smoke_text_pass": smoke_ok,
        "smoke_tokens": steps,
        "decode_tok_s": round(steps / max(1e-6, time.monotonic() - ts), 1),
        "seconds": round(time.monotonic() - t0, 2),
    }
    weights_sha = optional_weights_sha256(resolved_model)
    if weights_sha is not None:
        res["weights_sha256"] = weights_sha
    if out:
        FIDELITY_REPORT.write(out, res)
    return res
