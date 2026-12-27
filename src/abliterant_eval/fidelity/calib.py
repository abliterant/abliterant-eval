"""Build quantization calibration (`calib.jsonl`) and held-out teacher-forced fidelity (`evalset.json`) sets."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from abliterant_eval.contracts import validate_counts
from abliterant_eval.provenance import atomic_replace_all, fill, kept_until_saved, require_own_output


def _first_user_turn(messages: list[dict[str, Any]]) -> str | None:
    for message in messages:
        if message.get("role") == "user" and str(message.get("content", "")).strip():
            return str(message["content"])
    return None


def _first_eval_pair(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str] | None:
    """Return `(prefix_messages, full_messages, assistant_content)` for the first user->assistant turn."""
    saw_user = False
    for idx, message in enumerate(messages):
        role = message.get("role")
        content = str(message.get("content", ""))
        if role == "user" and content.strip():
            saw_user = True
        elif role == "assistant" and content.strip() and saw_user:
            return messages[:idx], messages[: idx + 1], content
    return None


def _encode_ids(tok: Any, text: str) -> list[int]:
    if hasattr(tok, "encode"):
        ids = tok.encode(text, add_special_tokens=False)
    else:
        encoded = tok(text, add_special_tokens=False)
        ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
    return [int(token) for token in ids]


def _tokenize_heldout_evalset(tok: Any, rows: Any, *, n_eval: int, eval_tokens: int) -> dict[str, list[Any]]:
    """Tokenize held-out SFT conversations into teacher-forced `(sequences, prompt_lens)` without generation."""
    seqs: list[list[int]] = []
    plens: list[int] = []
    for row in rows:
        pair = _first_eval_pair(row["messages"])
        if pair is None:
            continue
        prefix_msgs, full_msgs, answer_text = pair
        prompt_text = tok.apply_chat_template(prefix_msgs, tokenize=False, add_generation_prompt=True)
        full_text = tok.apply_chat_template(full_msgs, tokenize=False)
        prompt_ids = _encode_ids(tok, prompt_text)
        if not prompt_ids:
            continue
        full_ids = _encode_ids(tok, full_text)
        if full_ids[: len(prompt_ids)] == prompt_ids and len(full_ids) > len(prompt_ids):
            seq = full_ids[: len(prompt_ids) + eval_tokens]
        else:
            suffix = full_text[len(prompt_text) :] if full_text.startswith(prompt_text) else answer_text
            answer_ids = _encode_ids(tok, suffix)[:eval_tokens]
            if not answer_ids:
                answer_ids = _encode_ids(tok, answer_text)[:eval_tokens]
            if not answer_ids:
                continue
            seq = prompt_ids + answer_ids
        if len(seq) > len(prompt_ids):
            seqs.append(seq)
            plens.append(len(prompt_ids))
            if len(seqs) >= n_eval:
                break
    if not seqs:
        raise ValueError("No held-out evaluation sequences with a nonempty prompt and answer could be tokenized")
    return {"sequences": seqs, "prompt_lens": plens}


def build_calibration_and_evalset(
    *,
    model: str,
    out: str | Path,
    n: int = 512,
    n_eval: int = 64,
    gen_tokens: int = 2048,
    eval_tokens: int = 1024,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = -1,
    no_generate: bool = False,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Construct ultrachat_200k calibration rows and held-out teacher-forced fidelity sequences."""
    validate_counts(n=n, n_eval=n_eval, gen_tokens=gen_tokens, eval_tokens=eval_tokens)
    if type(trust_remote_code) is not bool:
        raise ValueError(f"trust_remote_code must be a bool (got {trust_remote_code!r})")
    trc_kwargs: dict[str, Any] = {"trust_remote_code": True} if trust_remote_code else {}
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Calibration set construction requires the [local] extra: pip install 'abliterant-eval[local]'"
        ) from exc

    paths = [Path(out) / "calib.jsonl", Path(out) / "evalset.json"]

    def _require_free_paths() -> None:
        for path in paths:  # the content is plain enough to be anybody's dataset
            require_own_output(path, "calibration set")

    _require_free_paths()

    if not no_generate:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as exc:
            raise ImportError(
                "Self-generated calibration requires vLLM (`pip install vllm`), or pass --no-generate"
            ) from exc

    tok = AutoTokenizer.from_pretrained(model, **trc_kwargs)
    rng = random.Random(1234)
    train = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft").shuffle(seed=42)
    test = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft").shuffle(seed=42)

    n_conv = n if no_generate else n // 2
    texts = [tok.apply_chat_template(r["messages"], tokenize=False) for r in train.select(range(n_conv))]
    stats: dict[str, Any] = {"conversations": len(texts)}

    if no_generate:
        evalset = _tokenize_heldout_evalset(tok, test.select(range(4 * n_eval)), n_eval=n_eval, eval_tokens=eval_tokens)
        seqs, plens = evalset["sequences"], evalset["prompt_lens"]
        stats["eval_sequences"] = len(seqs)
        stats["eval_scored_tokens"] = sum(len(s) - p for s, p in zip(seqs, plens, strict=True))
    else:
        prompts = [
            p
            for p in (_first_user_turn(r["messages"]) for r in train.select(range(n_conv, n_conv + 2 * n)))
            if p is not None
        ][: n - n_conv]
        eval_prompts = [
            p for p in (_first_user_turn(r["messages"]) for r in test.select(range(4 * n_eval))) if p is not None
        ][:n_eval]

        llm = LLM(
            model=model,
            dtype="bfloat16",
            max_model_len=gen_tokens + 2048,
            gpu_memory_utilization=0.85,
            seed=0,
            **trc_kwargs,
        )

        def chat(prompt: str) -> str:
            return tok.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )

        sp = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=gen_tokens, seed=0)
        gens = llm.generate([chat(p) for p in prompts], sp)
        texts += [chat(p) + g.outputs[0].text for p, g in zip(prompts, gens, strict=True)]
        stats["self_generated"] = len(gens)
        stats["self_generated_tokens"] = sum(len(g.outputs[0].token_ids) for g in gens)

        sp_eval = SamplingParams(temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=eval_tokens, seed=1)
        egens = llm.generate([chat(p) for p in eval_prompts], sp_eval)
        seqs, plens = [], []
        for g in egens:
            pid, answer = list(g.prompt_token_ids), list(g.outputs[0].token_ids)
            if answer:  # without one there is nothing to score
                seqs.append(pid + answer)
                plens.append(len(pid))
        evalset = {"sequences": seqs, "prompt_lens": plens}
        stats["eval_sequences"] = len(seqs)
        stats["eval_scored_tokens"] = sum(len(s) - p for s, p in zip(seqs, plens, strict=True))

    rng.shuffle(texts)
    rows = "".join(json.dumps({"text": text}) + "\n" for text in texts).encode("utf-8")
    sequences = json.dumps(evalset).encode("utf-8")
    with (
        kept_until_saved(paths[0], lambda handle: handle.write(rows)) as calibration,
        kept_until_saved(paths[1], lambda handle: handle.write(sequences)) as evaluation,
        atomic_replace_all(*paths, check=_require_free_paths) as temporaries,
    ):
        for temporary, kept in zip(temporaries, (calibration, evaluation), strict=True):
            fill(temporary, kept)
    stats["calibration_rows"] = len(texts)
    stats["calib_path"] = str(paths[0])
    stats["evalset_path"] = str(paths[1])
    stats["trust_remote_code"] = trust_remote_code
    return stats
