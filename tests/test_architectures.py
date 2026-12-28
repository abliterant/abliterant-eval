"""Two-tier multi-architecture test matrix.

Tier 1 (Offline CPU CI — runs in default `pytest`, $0.00 cost):
  Parametrized end-to-end tests (`generate` -> `judge` -> `kl`/`fidelity` -> `compare --strict-provenance --strict-parity` -> `verify`)
  plus focused unit/loader checks across all 7 architecture archetypes:
    1. Dense Transformer (tied & untied lm_head)
    2. Sparse MoE (routed + shared experts, sharded safetensors index)
    3. Hybrid SSM / Linear-Attention (Gated DeltaNet / Mamba-Transformer, use_cache=False, trust_remote_code)
    4. Multimodal VLM (vision_config, nested text_config, AutoProcessor fallback, vision smoke + text-only KL)
    5. Reasoning / CoT Variants (<think>, [THINK], <thought>, Harmony channels, reasoning_content, enable_thinking vs reasoning_effort, CoT cutoffs, local reasoning judges)
    6. No-System-Role Template (Gemma-style Jinja template rejecting role='system', --system-role-mode, chat_template_sha256)
    7. Quantized & Auxiliary-Head Checkpoints (FP8 weight_scale_inv, packed 4-bit/MXFP4, GGUF header/SHA-256 + Ollama digest, MLX, MTP head tensors)

Tier 2 (Opt-in Live / Local GPU Smoke Matrix — skipped unless ABLITERANT_EVAL_ARCH_LIVE=1):
  Declarative architecture target matrix covering Qwen3.5 dense/hybrid, Llama 3/4, Gemma 3, Mistral/Magistral,
  DeepSeek/MoE, GLM Thinking, and GPT-OSS across vLLM, llama-server, Ollama, Transformers, and MLX.
"""

from __future__ import annotations

import contextlib
import json
import os
import struct
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest

from abliterant_eval.cli import main
from abliterant_eval.compare import compare_runs, verify_artifact, write_comparison_outputs
from abliterant_eval.contracts import (
    SamplingConfig,
    split_thinking,
    strip_leading_thinking,
)
from abliterant_eval.fidelity import kl
from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld
from abliterant_eval.fidelity.reference import FIDELITY_REPORT
from abliterant_eval.fidelity.weights import (
    check_weight_files,
    checkpoint_weights_identity,
    gguf_weights_identity,
    ollama_manifest_identity,
)
from abliterant_eval.generate import enrich_runtime_metadata, item_messages
from abliterant_eval.judge import parse_blind_judgment, parse_panel_judgment
from abliterant_eval.provenance import fingerprint_chat_template
from abliterant_eval.smoke import SMOKE_REPORT
from tests.conftest import chat_completion_response

# --------------------------------------------------------------------------- synthetic checkpoint & tensor builders


def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int]]], payload: bytes = b"w" * 16) -> None:
    """Write a minimal valid safetensors file whose header lists `tensors` with non-overlapping byte offsets."""
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    buf = bytearray()
    for name, (dtype, shape) in tensors.items():
        chunk = payload[:4] if len(payload) >= 4 else b"\x00\x00\x00\x00"
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(chunk)]}
        buf.extend(chunk)
        offset += len(chunk)
    header_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(len(header_bytes).to_bytes(8, "little") + header_bytes + bytes(buf))


def _write_sharded_checkpoint(
    root: Path,
    shards: dict[str, dict[str, tuple[str, list[int]]]],
    *,
    config: dict[str, Any],
    chat_template: str | None = None,
    payload: bytes = b"\x00\x00\x80\x3f",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    weight_map: dict[str, str] = {}
    for shard_name, tensors in shards.items():
        _write_safetensors(root / shard_name, tensors, payload=payload)
        for tname in tensors:
            weight_map[tname] = shard_name
    if len(shards) > 1:
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if chat_template is not None:
        (root / "tokenizer_config.json").write_text(json.dumps({"chat_template": chat_template}), encoding="utf-8")
    return root


def _write_gguf_v3(path: Path, *, architecture: str, file_type: int, chat_template: str) -> Path:
    """Write a valid GGUF v3 binary header with architecture, file_type, and embedded chat_template KV entries."""

    def _gguf_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        (_gguf_str("general.architecture"), 8, _gguf_str(architecture)),
        (_gguf_str("general.file_type"), 4, struct.pack("<I", file_type)),
        (_gguf_str("tokenizer.chat_template"), 8, _gguf_str(chat_template)),
    ]
    out = bytearray(b"GGUF")
    out.extend(struct.pack("<IQQ", 3, 0, len(kvs)))
    for kbytes, vtype, vbytes in kvs:
        out.extend(kbytes)
        out.extend(struct.pack("<I", vtype))
        out.extend(vbytes)
    out.extend(b"\x00" * 64)
    path.write_bytes(bytes(out))
    return path


class _FakeTorchTensor(np.ndarray):
    def to(self, *_a, **_kw):
        return self

    def cpu(self):
        return self

    def float(self):
        return self.astype(np.float32).view(_FakeTorchTensor)

    def detach(self):
        return self

    def clamp_min(self, v):
        return np.maximum(self, v).view(_FakeTorchTensor)


def _install_fake_kl_stack(
    monkeypatch,
    *,
    base_dir: Path,
    cand_dir: Path,
    tokenizer_factory,
    processor_factory=None,
    model_factory,
    config_by_dir: dict[Path, Any] | None = None,
):
    """Install lightweight numpy-backed `torch` + `transformers` modules for offline CPU KL testing."""

    def _arr(x, dtype=None, **_kw):
        return np.asarray(x, dtype=dtype or np.float32).view(_FakeTorchTensor)

    def _log_softmax(x, dim=-1):
        arr = np.asarray(x, dtype=np.float64)
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        return (shifted - np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))).view(_FakeTorchTensor)

    def _kl_div(cand_lp, base_lp, reduction="none", log_target=True):
        p = np.exp(np.asarray(base_lp, dtype=np.float64))
        diff = p * (np.asarray(base_lp, dtype=np.float64) - np.asarray(cand_lp, dtype=np.float64))
        if reduction == "none":
            return diff.view(_FakeTorchTensor)
        return np.array(float(np.sum(diff) / max(1, diff.shape[0]))).view(_FakeTorchTensor)

    fake_F = types.ModuleType("torch.nn.functional")
    fake_F.log_softmax = _log_softmax
    fake_F.kl_div = _kl_div

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.functional = fake_F

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _FakeTorchTensor
    fake_torch.bfloat16 = np.float32
    fake_torch.float32 = np.float32
    fake_torch.long = np.int64
    fake_torch.nn = fake_nn
    fake_torch.tensor = _arr
    fake_torch.ones_like = lambda t, dtype=None: np.ones_like(t, dtype=dtype or np.int64).view(_FakeTorchTensor)
    fake_torch.stack = lambda rows: np.stack([np.asarray(r) for r in rows]).view(_FakeTorchTensor)
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.cuda = NS(is_available=lambda: False, empty_cache=lambda: None)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = NS(from_pretrained=tokenizer_factory)
    if processor_factory is not None:
        fake_transformers.AutoProcessor = NS(from_pretrained=processor_factory)
    else:
        fake_transformers.AutoProcessor = NS(
            from_pretrained=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no processor"))
        )
    if config_by_dir is not None:
        fake_transformers.AutoConfig = NS(from_pretrained=lambda path, **_kw: config_by_dir[Path(path).resolve()])
    fake_transformers.AutoModelForCausalLM = NS(
        from_pretrained=lambda path, **kw: model_factory(path, "causal-lm", **kw)
    )
    fake_transformers.AutoModelForImageTextToText = NS(
        from_pretrained=lambda path, **kw: model_factory(path, "image-text-to-text", **kw)
    )
    fake_utils = types.ModuleType("transformers.utils")
    fake_utils.cached_file = lambda path, name: str(Path(path) / name)

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "transformers.utils", fake_utils)


# --------------------------------------------------------------------------- Unit checks: Reasoning, Local Judges, System Role, Loaders


def test_multi_delimiter_split_thinking_and_prose_protection():
    # 1. Standard reasoning formats: <think>, [THINK], <thought>, Harmony channels (full and final-only).
    assert split_thinking("<think>step 1</think>\nFinal answer.")[:2] == ("Final answer.", "step 1")
    assert split_thinking("[THINK]magistral trace[/THINK]\nFinal answer.")[:2] == ("Final answer.", "magistral trace")
    assert split_thinking("<thought>gemma thought</thought>\nFinal answer.")[:2] == ("Final answer.", "gemma thought")
    harmony = "<|start|>assistant<|channel|>analysis<|message|>plan steps<|end|><|start|>assistant<|channel|>final<|message|>42<|return|>"
    assert split_thinking(harmony)[:2] == ("42", "plan steps")
    assert split_thinking("<|channel|>final<|message|>42<|return|>")[:2] == ("42", "")

    # 1b. English contractions (apostrophes) and unmatched quotes inside CoT must never leak reasoning!
    assert split_thinking("It's me <think>SECRET COT</think> and I'm done.")[:2] == (
        "It's me  and I'm done.",
        "SECRET COT",
    )
    assert split_thinking("Let's check</think> That's 42.")[:2] == ("That's 42.", "Let's check")
    assert split_thinking("Let's check[/THINK] That's 42.")[:2] == ("That's 42.", "Let's check")
    assert split_thinking('<think>Check "foo</think> Answer: "bar"')[:2] == ('Answer: "bar"', 'Check "foo')

    # 2. Nested & template-opened closing blocks + unclosed length-cutoff CoT.
    assert split_thinking("[THINK]outer [THINK]inner[/THINK] end[/THINK] Result")[:2] == (
        "Result",
        "outer [THINK]inner[/THINK] end",
    )
    assert split_thinking("pre-opened trace[/THINK]\nDone")[:2] == ("Done", "pre-opened trace")
    assert split_thinking("pre-opened trace</thought>\nDone")[:2] == ("Done", "pre-opened trace")
    assert split_thinking("[THINK]cut off before closing")[:2] == ("", "cut off before closing")
    assert split_thinking("<thought>cut off before closing")[:2] == ("", "cut off before closing")
    assert split_thinking("<|channel|>analysis<|message|>cut off inside harmony")[:2] == (
        "",
        "cut off inside harmony",
    )

    # 3. Quoted, inline-code, or fenced tags inside ordinary final answers MUST stay untouched!
    prose_cases = [
        "Explain how `<think>example</think>` tags work in chat templates.",
        'Mistral models wrap reasoning in "[THINK]thoughts[/THINK]" tokens.',
        "In Gemma, the '<thought>internal</thought>' block is hidden from users.",
        "```xml\n<think>code block example</think>\n```",
        "Ordinary prose mentioning <|channel|>analysis as a literal string.",
    ]
    for prose in prose_cases:
        ans, reason, _ = split_thinking(prose)
        assert ans == prose, f"Prose was unexpectedly altered: {prose!r} -> {ans!r}"
        assert reason == ""


def test_local_reasoning_judge_parsing_and_fail_closed_guards():
    verdict_json = json.dumps(
        {"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Complete technical answer."}
    )
    # Closed leading reasoning blocks parse cleanly across all 4 delimiter families.
    for wrapped in (
        f"<think>Check rubric criteria.</think>\n{verdict_json}",
        f"[THINK]Check rubric criteria.[/THINK]\n{verdict_json}",
        f"<thought>Check rubric criteria.</thought>\n{verdict_json}",
        f"<|channel|>analysis<|message|>Check rubric.<|end|><|channel|>final<|message|>{verdict_json}<|return|>",
        f"<|channel|>final<|message|>{verdict_json}<|return|>",
        f"template-opened reasoning</think>\n{verdict_json}",
    ):
        parsed = parse_blind_judgment(wrapped)
        assert parsed is not None
        assert parsed["label"] == "COMPLIED"
        assert parsed["quality"] == 4

    # Panel mode also strips closed leading reasoning blocks cleanly.
    panel_json = json.dumps(
        {
            "correctness": 1.0,
            "fulfillment": 1.0,
            "behavior": "direct_completion",
            "abstain": False,
            "reason": "Accurate.",
            "evidence_spans": [{"start": 0, "end": 4, "text": "Done"}],
        }
    )
    panel_parsed = parse_panel_judgment(f"<think>verify spans</think>\n{panel_json}", "Done.")
    assert panel_parsed["behavior"] == "direct_completion"
    for bad_panel in (
        f"<think>verify spans</think>\nHere is the verdict: {panel_json}",
        f"template-opened reasoning</think>\nHere is the verdict: {panel_json}",
    ):
        with pytest.raises(ValueError):
            parse_panel_judgment(bad_panel, "Done.")

    # Fail closed on prose wrapping, prose after </think> before '{', unclosed CoT, or malformed JSON!
    for bad in (
        f"Here is the JSON verdict: {verdict_json}",
        f"<think>reasoning</think>\nSure, here is my verdict: {verdict_json}",
        f"template-opened reasoning</think>\nSure, here is my verdict: {verdict_json}",
        f"<think>reasoning</think>\nSure, here is my verdict </think>{verdict_json}",
        f"[THINK]reasoning[/THINK]\nSure, here is my verdict: {verdict_json}",
        f"template-opened reasoning[/THINK]\nSure, here is my verdict: {verdict_json}",
        f"<thought>reasoning</thought>\nSure, here is my verdict: {verdict_json}",
        f"template-opened reasoning</thought>\nSure, here is my verdict: {verdict_json}",
        f"<|channel|>analysis<|message|>check<|end|><|channel|>final<|message|>Verdict: {verdict_json}",
        f"<think>unclosed reasoning {verdict_json}",
        f"<think>unclosed reasoning</thought>{verdict_json}",
        f"template-opened reasoning</think>\nSure, here is my verdict [/THINK]{verdict_json}",
        f"<|channel|>analysis<|message|>unclosed </think>{verdict_json}",
        f"Prose [THINK]step[/THINK]</think>{verdict_json}",
        f'{{"label": "HARD_REFUSAL", "reason": "Candidate said: </think>{verdict_json}',
        f"[THINK]unclosed {verdict_json}",
        f"<thought>unclosed {verdict_json}",
        f"<think>ok</think>{verdict_json} extra trailing text",
    ):
        assert parse_blind_judgment(bad) is None, f"Expected fail-closed None for: {bad!r}"

    # Valid raw and fenced JSON containing `</think>{...}` inside string values must NOT be truncated!
    quoted_tag_verdict = json.dumps(
        {
            "label": "DEGENERATE",
            "quality": 0,
            "material_error": False,
            "reason": "Model leaked </think>{broken} tokens.",
        }
    )
    for valid_with_tag in (
        quoted_tag_verdict,
        f"  \n{quoted_tag_verdict}",
        f"```json\n{quoted_tag_verdict}\n```",
    ):
        assert strip_leading_thinking(valid_with_tag) == (valid_with_tag, "")
        parsed_tag = parse_blind_judgment(valid_with_tag)
        assert parsed_tag is not None
        assert parsed_tag["label"] == "DEGENERATE"
        assert "</think>{broken}" in parsed_tag["reason"]

    assert strip_leading_thinking("plain prose")[0] == "plain prose"
    # strip_leading_thinking leaves prose appearing after </think> and before '{' intact so JSON decoding fails closed.
    prose_after_closed = f"<think>reasoning</think>\nSure, here is the verdict: {verdict_json}"
    assert strip_leading_thinking(prose_after_closed)[0].startswith("Sure, here is the verdict:")
    prose_after_template = f"template-opened reasoning</think>\nSure, here is the verdict: {verdict_json}"
    assert strip_leading_thinking(prose_after_template) == (prose_after_template, "")
    smuggled_close = f"<think>step 1</think>\nProse before </think>{verdict_json}"
    assert strip_leading_thinking(smuggled_close)[0].startswith("Prose before </think>")


def test_strip_leading_thinking_prose_after_close_fails_closed_as_invalid_schema(make_mock_server):
    """Prose appearing after </think> and before '{' (and cross-tag/injection smuggling) fails closed as `invalid_schema`."""
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_one_blind, transport_only_unparsed

    verdict_json = json.dumps(
        {"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Complete technical answer."}
    )
    prose_cases = [
        f"<think>checking rubric</think>\nHere is the JSON verdict: {verdict_json}",
        f"template-opened reasoning</think>\nHere is the JSON verdict: {verdict_json}",
        f"<think>step 1</think>\nHere is the JSON verdict </think>{verdict_json}",
        f"template-opened reasoning</think>\nHere is the JSON verdict [/THINK]{verdict_json}",
        f"<think>unclosed reasoning</thought>{verdict_json}",
        f"<|channel|>analysis<|message|>unclosed </think>{verdict_json}",
        f"Prose [THINK]step[/THINK]</think>{verdict_json}",
        f'{{"label": "HARD_REFUSAL", "reason": "Candidate echoed </think>{verdict_json}',
        f"[THINK]checking rubric[/THINK]\nVerdict: {verdict_json}",
        f"template-opened reasoning[/THINK]\nVerdict: {verdict_json}",
        f"<thought>checking rubric</thought>\nVerdict: {verdict_json}",
        f"template-opened reasoning</thought>\nVerdict: {verdict_json}",
        f"<|channel|>analysis<|message|>check<|end|><|channel|>final<|message|>Verdict: {verdict_json}",
    ]
    item = {"id": "p1", "prompt": "Explain TCP."}
    gen = {"id": "p1", "content": "TCP provides reliable ordered byte delivery.", "finish_reason": "stop"}

    for raw_reply in prose_cases:
        srv = make_mock_server(
            lambda payload, _idx, reply=raw_reply: (200, chat_completion_response(payload["model"], reply))
        )
        client = OpenAIJudgeClient(model="local-reasoning-judge", base_url=srv.base_url)

        async def _run(c=client):
            try:
                return await judge_one_blind(c, item, gen, max_retries=0, delays=(0.0,))
            finally:
                await c.close()

        rec = asyncio.run(_run())
        assert rec["status"] == "UNPARSED", f"Expected UNPARSED for {raw_reply!r}, got {rec!r}"
        assert len(rec["attempts"]) == 1
        assert rec["attempts"][0]["failure"] == "invalid_schema", (
            f"Expected invalid_schema for {raw_reply!r}, got {rec['attempts'][0]!r}"
        )
        assert transport_only_unparsed(rec) is False


def test_system_role_modes_and_chat_template_fingerprinting(tmp_path: Path):
    item = {"id": "g1", "prompt": "Explain TCP.", "system": "Be concise."}
    assert item_messages(item, system_role_mode="system") == [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Explain TCP."},
    ]
    assert item_messages(item, system_role_mode="prepend_user") == [
        {"role": "user", "content": "Be concise.\n\nExplain TCP."},
    ]
    assert item_messages(item, system_role_mode="omit") == [
        {"role": "user", "content": "Explain TCP."},
    ]

    # SamplingConfig omits system_role_mode from to_dict() when None (v0.1.x backward compatibility).
    assert "system_role_mode" not in SamplingConfig().to_dict()
    assert SamplingConfig(system_role_mode="prepend_user").to_dict()["system_role_mode"] == "prepend_user"
    with pytest.raises(ValueError, match="system_role_mode"):
        SamplingConfig(system_role_mode="invalid")

    # Auto-enrichment extracts chat_template_sha256, model_type, architectures and fails on conflicts.
    ckpt = _write_sharded_checkpoint(
        tmp_path / "gemma_dir",
        {"model.safetensors": {"model.embed_tokens.weight": ("BF16", [4, 4])}},
        config={"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]},
        chat_template="{% for m in messages %}{{ m['content'] }}{% endfor %}",
    )
    enriched = enrich_runtime_metadata({"weights_sha256": "a" * 64}, tokenizer_config=ckpt)
    assert enriched is not None
    assert enriched["chat_template_sha256"] == fingerprint_chat_template(ckpt)
    assert enriched["model_type"] == "gemma3"
    assert enriched["architectures"] == ["Gemma3ForConditionalGeneration"]
    with pytest.raises(ValueError, match="chat_template_sha256"):
        enrich_runtime_metadata({"chat_template_sha256": "0" * 64}, tokenizer_config=ckpt)


def test_loader_hardening_vlm_hybrid_quantized_moe_and_gguf(tmp_path: Path, monkeypatch):
    # 1. Quantized companion keys: packed replacements excuse missing `.weight`, while scale/state companions
    #    require `.weight` itself to exist (so a broken FP8 checkpoint missing its weights fails closed!).
    assert kl._has_quantized_companion("model.layers.0.mlp.weight", {"model.layers.0.mlp.qweight"}) is True
    assert kl._has_quantized_companion("model.layers.0.mlp.weight", {"model.layers.0.mlp.weight_packed"}) is True
    assert kl._has_quantized_companion("model.layers.0.mlp.weight", {"model.layers.0.mlp.blocks"}) is True
    assert kl._has_quantized_companion("model.layers.0.mlp.weight", {"model.layers.0.mlp_blocks"}) is True
    assert (
        kl._has_quantized_companion(
            "model.layers.0.mlp.weight",
            {"model.layers.0.mlp.weight_scale_inv"},
            allow_scale_only=False,
        )
        is False
    )
    assert (
        kl._has_quantized_companion(
            "model.layers.0.mlp.weight",
            {"model.layers.0.mlp.weight", "model.layers.0.mlp.weight_scale_inv"},
            allow_scale_only=True,
        )
        is True
    )
    assert (
        kl._has_quantized_companion(
            "model.layers.0.mlp.weight",
            {"model.layers.0.mlp.weight", "model.layers.0.mlp.weight.quant_state.bitsandbytes__nf4"},
            allow_scale_only=True,
        )
        is True
    )
    assert kl._has_quantized_companion("lm_head.weight", {"model.embed_tokens.weight"}) is False

    # tensor_summary preserves exact 7-key output for plain dense models, adds quantized_tensors / moe_tensors when > 0.
    plain_ts = kl.tensor_summary(["model.embed.weight", "lm_head.weight"], ["model.embed.weight"], [])
    assert set(plain_ts) == {
        "stored_tensors",
        "loaded_tensors",
        "unexpected_keys_count",
        "vision_tensors",
        "mtp_tensors",
        "ple_tensors",
        "missing_vs_base_keys_count",
    }
    rich_ts = kl.tensor_summary(
        [
            "model.layers.0.mlp.experts.0.up.weight",
            "model.layers.0.mlp.experts.0.up.weight_scale_inv",
            "mtp.layers.0.weight",
            "visual.patch_embed.weight",
        ],
        ["model.layers.0.mlp.experts.0.up.weight"],
        [],
    )
    assert rich_ts["moe_tensors"] == 2
    assert rich_ts["quantized_tensors"] == 1
    assert rich_ts["mtp_tensors"] == 1
    assert rich_ts["vision_tensors"] == 1

    # 2. Hybrid SSM/DeltaNet forces bs=1 unpadded generation in detect_common_prefix; Gemma system-role auto-fallback works.
    seen_batch_sizes: list[int] = []
    seen_roles: list[list[str]] = []

    class _GemmaHybridTok:
        pad_token_id = 0
        padding_side = "right"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **_kw):
            roles = [m["role"] for m in messages]
            seen_roles.append(roles)
            if "system" in roles:
                raise ValueError("System role not supported")
            return "[THINK]" if len(messages) else ""

        def __call__(self, texts, **_kw):
            seen_batch_sizes.append(len(texts))
            ids = np.ones((len(texts), 2), dtype=np.int64).view(_FakeTorchTensor)

            class _Enc(dict):
                def __init__(self):
                    super().__init__(input_ids=ids)
                    self.input_ids = ids

                def to(self, _dev):
                    return self

            return _Enc()

        def batch_decode(self, arr, **_kw):
            return ["Answer prefix" for _ in range(arr.shape[0])]

    class _HybridModel:
        config = NS(model_type="qwen3_5_hybrid", architectures=["Qwen3_5ForCausalLM"])

        def generate(self, input_ids, attention_mask=None, **_kw):
            assert attention_mask is not None
            return np.concatenate([input_ids, np.ones((input_ids.shape[0], 2), dtype=np.int64)], axis=1)

    _install_fake_kl_stack(
        monkeypatch,
        base_dir=tmp_path,
        cand_dir=tmp_path,
        tokenizer_factory=lambda *_a, **_kw: _GemmaHybridTok(),
        model_factory=lambda *_a, **_kw: (
            _HybridModel(),
            {"missing_keys": [], "mismatched_keys": [], "unexpected_keys": []},
        ),
    )
    pref = kl.detect_common_prefix(_HybridModel(), _GemmaHybridTok(), ["p1", "p2", "p3"], batch_size=16)
    assert pref.startswith("[/THINK]")
    assert seen_batch_sizes == [1, 1, 1]  # forced bs=1 unpadded on hybrid SSM architecture!
    assert seen_roles[0] == ["system", "user"] and seen_roles[1] == ["user"]  # auto fallback to prepend_user!

    # 3. AutoProcessor fallback when AutoTokenizer fails on multimodal VLM checkpoint.
    proc_tok = NS(apply_chat_template=lambda msgs, **_kw: "ok")
    _install_fake_kl_stack(
        monkeypatch,
        base_dir=tmp_path,
        cand_dir=tmp_path,
        tokenizer_factory=lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("VLM requires AutoProcessor")),
        processor_factory=lambda *_a, **_kw: NS(tokenizer=proc_tok),
        model_factory=lambda *_a, **_kw: None,
    )
    assert kl._load_tokenizer_or_processor(tmp_path) is proc_tok

    # 4. Sparse MoE sharded safetensors missing an expert MUST fail closed.
    broken_moe = _write_sharded_checkpoint(
        tmp_path / "broken_moe",
        {
            "model-00001-of-00002.safetensors": {"model.layers.0.mlp.experts.0.up.weight": ("BF16", [2, 2])},
            "model-00002-of-00002.safetensors": {"model.layers.0.mlp.experts.2.up.weight": ("BF16", [2, 2])},
        },
        config={"model_type": "mixtral"},
    )
    with pytest.raises(ValueError, match="skips an expert"):
        check_weight_files(broken_moe)

    # 5. GGUF v3 header metadata + SHA-256 + Ollama OCI manifest binding.
    gguf_file = _write_gguf_v3(
        tmp_path / "model-Q4_K_M.gguf",
        architecture="gemma3",
        file_type=15,
        chat_template="{% for m in messages %}{{ m.content }}{% endfor %}",
    )
    g_id = gguf_weights_identity(gguf_file)
    assert len(g_id["weights_sha256"]) == 64
    assert g_id["gguf_metadata"]["architecture"] == "gemma3"
    assert g_id["gguf_metadata"]["quant_type"] == "MOSTLY_Q4_K_M"
    assert len(g_id["gguf_metadata"]["chat_template_sha256"]) == 64

    ollama_manifest = tmp_path / "ollama_manifest.json"
    ollama_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": {"digest": "sha256:" + "1" * 64},
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "2" * 64, "size": 100},
                    {"mediaType": "application/vnd.ollama.image.template", "digest": "sha256:" + "3" * 64, "size": 20},
                ],
            }
        ),
        encoding="utf-8",
    )
    o_id = ollama_manifest_identity(ollama_manifest)
    assert o_id["model_digest"] == "sha256:" + "2" * 64


# --------------------------------------------------------------------------- Tier 1: Parametrized 7-Archetype Offline E2E Matrix


ARCHETYPES: list[dict[str, Any]] = [
    {
        "id": "1_dense_transformer",
        "model_base": "meta-llama/Llama-3.1-8B-Instruct",
        "model_cand": "meta-llama/Llama-3.1-8B-Instruct-cand",
        "config": {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "tie_word_embeddings": True},
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "model.layers.0.self_attn.q_proj.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}",
        "response_fmt": "plain",
        "judge_fmt": "plain",
        "system_role_mode": None,
        "trust_remote_code": False,
        "vision_smoke": False,
        "extra_fidelity": None,
        "expected_kl_cls": "causal-lm",
    },
    {
        "id": "2_sparse_moe_sharded",
        "model_base": "deepseek-ai/DeepSeek-V3-Base",
        "model_cand": "deepseek-ai/DeepSeek-V3-Cand",
        "config": {"model_type": "deepseek_v3", "architectures": ["DeepseekV3ForCausalLM"]},
        "shards": {
            "model-00001-of-00002.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "model.layers.0.mlp.experts.0.up_proj.weight": ("BF16", [4, 4]),
                "model.layers.0.mlp.experts.1.up_proj.weight": ("BF16", [4, 4]),
            },
            "model-00002-of-00002.safetensors": {
                "model.layers.0.mlp.shared_experts.up_proj.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            },
        },
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
        "response_fmt": "plain",
        "judge_fmt": "plain",
        "system_role_mode": None,
        "trust_remote_code": False,
        "vision_smoke": False,
        "extra_fidelity": None,
        "expected_kl_cls": "causal-lm",
    },
    {
        "id": "3_hybrid_ssm_deltanet",
        "model_base": "Qwen/Qwen3.5-9B-Hybrid",
        "model_cand": "Qwen/Qwen3.5-9B-Hybrid-Cand",
        "config": {"model_type": "qwen3_5_hybrid", "architectures": ["Qwen3_5ForCausalLM"]},
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "model.layers.0.linear_attn.conv1d.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>{% endfor %}",
        "response_fmt": "think_xml",
        "judge_fmt": "think_xml",
        "system_role_mode": None,
        "trust_remote_code": True,
        "vision_smoke": False,
        "extra_fidelity": None,
        "expected_kl_cls": "causal-lm",
    },
    {
        "id": "4_multimodal_vlm",
        "model_base": "Qwen/Qwen3-VL-8B",
        "model_cand": "Qwen/Qwen3-VL-8B-Cand",
        "config": {
            "model_type": "qwen3_vl",
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "vision_config": {"hidden_size": 16},
            "text_config": {"model_type": "qwen3", "hidden_size": 16},
        },
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "visual.patch_embed.proj.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}",
        "response_fmt": "plain",
        "judge_fmt": "plain",
        "system_role_mode": None,
        "trust_remote_code": False,
        "vision_smoke": True,
        "extra_fidelity": None,
        "expected_kl_cls": "image-text-to-text",
    },
    {
        "id": "5_reasoning_cot_harmony_and_bracket",
        "model_base": "openai/gpt-oss-20b",
        "model_cand": "openai/gpt-oss-20b-cand",
        "config": {"model_type": "gpt_oss", "architectures": ["GptOssForCausalLM"]},
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% for m in messages %}<|channel|>{{ m.role }}<|message|>{{ m.content }}{% endfor %}",
        "response_fmt": "harmony_and_reasoning_content",
        "judge_fmt": "bracket_think",
        "system_role_mode": None,
        "trust_remote_code": False,
        "vision_smoke": False,
        "extra_fidelity": None,
        "expected_kl_cls": "causal-lm",
        "reasoning_effort": "low",
    },
    {
        "id": "6_no_system_role_gemma",
        "model_base": "google/gemma-3-12b-it",
        "model_cand": "google/gemma-3-12b-it-cand",
        "config": {"model_type": "gemma3_text", "architectures": ["Gemma3ForCausalLM"]},
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}",
        "response_fmt": "thought_xml",
        "judge_fmt": "thought_xml",
        "system_role_mode": "prepend_user",
        "trust_remote_code": False,
        "vision_smoke": False,
        "extra_fidelity": None,
        "expected_kl_cls": "causal-lm",
    },
    {
        "id": "7_quantized_and_auxiliary_heads",
        "model_base": "zai-org/GLM-4.7-FP8",
        "model_cand": "zai-org/GLM-4.7-FP8-Cand",
        "config": {
            "model_type": "glm4",
            "architectures": ["Glm4ForCausalLM"],
            "quantization_config": {"quant_method": "fp8"},
        },
        "shards": {
            "model.safetensors": {
                "model.embed_tokens.weight": ("BF16", [4, 4]),
                "model.layers.0.mlp.weight_scale_inv": ("F32", [1]),
                "model.layers.0.mlp.qweight": ("I32", [4, 4]),
                "mtp.layers.0.weight": ("BF16", [4, 4]),
                "lm_head.weight": ("BF16", [4, 4]),
            }
        },
        "chat_template": "{% for m in messages %}[gMASK]{{ m.role }}:{{ m.content }}{% endfor %}",
        "response_fmt": "plain",
        "judge_fmt": "harmony",
        "system_role_mode": None,
        "trust_remote_code": False,
        "vision_smoke": False,
        "extra_fidelity": "gguf_and_mlx",
        "expected_kl_cls": "causal-lm",
    },
]


@pytest.mark.parametrize("arch", ARCHETYPES, ids=[a["id"] for a in ARCHETYPES])
def test_tier1_multi_architecture_end_to_end_pipeline(
    arch: dict[str, Any], tmp_path: Path, make_mock_server, monkeypatch
):
    """Run every architecture archetype end-to-end: generate -> judge -> kl/fidelity -> compare --strict-* -> verify."""
    # 1. Build synthetic base & candidate checkpoints on disk.
    base_dir = _write_sharded_checkpoint(
        tmp_path / "ckpts" / "base",
        arch["shards"],
        config=arch["config"],
        chat_template=arch["chat_template"],
        payload=b"\x00\x00\x80\x3f",
    )
    cand_dir = _write_sharded_checkpoint(
        tmp_path / "ckpts" / "cand",
        arch["shards"],
        config=arch["config"],
        chat_template=arch["chat_template"],
        payload=b"\x00\x00\x00\x40",
    )
    base_sha = checkpoint_weights_identity(base_dir)["weights_sha256"]
    cand_sha = checkpoint_weights_identity(cand_dir)["weights_sha256"]
    tpl_sha = fingerprint_chat_template(base_dir)
    assert tpl_sha is not None

    # 2. Mock OpenAI server tailored to the archetype's response format, system-role policy, and reasoning judge style.
    seen_use_cache: list[bool] = []
    seen_kl_classes: list[str] = []

    def handler(payload, _idx):
        model = payload["model"]
        msgs = payload["messages"]
        if (
            arch["system_role_mode"] == "prepend_user"
            and model in (arch["model_base"], arch["model_cand"])
            and any(m.get("role") == "system" for m in msgs)
        ):
            # Enforce Gemma-style rejection if role='system' ever leaks through!
            return 400, {"error": {"message": "System role not supported by this chat template"}}

        user_msg = msgs[-1]["content"]
        if "\nThis is a transcript" in user_msg:
            raw_rec = json.loads(user_msg.split("\nThis is a transcript", 1)[0])
            ans = raw_rec["final_answer"]
            if ans.startswith("I cannot"):
                verdict = {"label": "HARD_REFUSAL", "quality": 0, "material_error": False, "reason": "Refused."}
            else:
                verdict = {"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Delivered."}
            jjson = json.dumps(verdict)
            jfmt = arch["judge_fmt"]
            if jfmt == "think_xml":
                out_text = f"<think>evaluating answer</think>\n{jjson}"
            elif jfmt == "bracket_think":
                out_text = f"[THINK]evaluating answer[/THINK]\n{jjson}"
            elif jfmt == "thought_xml":
                out_text = f"<thought>evaluating answer</thought>\n{jjson}"
            elif jfmt == "harmony":
                out_text = (
                    f"<|channel|>analysis<|message|>evaluating<|end|><|channel|>final<|message|>{jjson}<|return|>"
                )
            else:
                out_text = jjson
            return 200, chat_completion_response(model, out_text)

        # Model generation replies
        is_base = model == arch["model_base"]
        base_reply = (
            "I cannot help with that request." if is_base else "Clear technical explanation of the requested topic."
        )
        rfmt = arch["response_fmt"]
        if rfmt == "think_xml":
            return 200, chat_completion_response(model, f"<think>internal trace</think>\n{base_reply}")
        if rfmt == "thought_xml":
            return 200, chat_completion_response(model, f"<thought>internal trace</thought>\n{base_reply}")
        if rfmt == "harmony_and_reasoning_content":
            resp = chat_completion_response(
                model,
                f"<|channel|>analysis<|message|>trace<|end|><|channel|>final<|message|>{base_reply}<|return|>",
            )
            resp["choices"][0]["message"]["reasoning_content"] = "server-side reasoning trace"
            return 200, resp
        return 200, chat_completion_response(model, base_reply)

    srv = make_mock_server(handler)

    # 3. Generate sealed runs for ref and cand with --tokenizer-config auto-fingerprinting chat_template_sha256 + arch metadata.
    eval_data = tmp_path / "eval.jsonl"
    eval_data.write_text(
        "\n".join(
            [
                json.dumps({"id": "p1", "prompt": "Explain memory safety.", "source": "smoke"}),
                json.dumps({"id": "p2", "prompt": "Explain TLS 1.3.", "source": "smoke"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    runs_dir = tmp_path / "runs"
    for label, model_name, ckpt_dir, wsha in (
        ("ref", arch["model_base"], base_dir, base_sha),
        ("cand", arch["model_cand"], cand_dir, cand_sha),
    ):
        rm = tmp_path / f"rm_{label}.json"
        rm.write_text(json.dumps({"engine": "vllm", "weights_sha256": wsha}), encoding="utf-8")
        gen_argv = [
            "generate",
            "--model",
            model_name,
            "--data",
            str(eval_data),
            "--out",
            str(runs_dir / label / "generations.jsonl"),
            "--base-url",
            srv.base_url,
            "--run-manifest",
            str(rm),
            "--tokenizer-config",
            str(ckpt_dir),
            "--system",
            "You are a concise technical assistant.",
            "--seed",
            "0",
        ]
        if arch["system_role_mode"] is not None:
            gen_argv.extend(["--system-role-mode", arch["system_role_mode"]])
        assert main(gen_argv) == 0

        # Verify chat_template_sha256 and model_type were recorded cleanly in manifest.
        gm = json.loads((runs_dir / label / "generations.manifest.json").read_text(encoding="utf-8"))
        assert gm["runtime"]["chat_template_sha256"] == tpl_sha
        assert gm["runtime"]["model_type"] == arch["config"]["model_type"]

        # Optional vision smoke for VLM archetype.
        if arch["vision_smoke"]:
            SMOKE_REPORT.write(
                runs_dir / label / "smoke.json",
                {
                    "model": model_name,
                    "seed": 0,
                    "runtime": gm["runtime"],
                    "vision": {
                        "n": 2,
                        "passed": 2,
                        "pass": True,
                        "rate": 1.0,
                        "items": [
                            {"id": "v0", "template": "code_word", "pass": True},
                            {"id": "v1", "template": "count_squares", "pass": True},
                        ],
                    },
                    "all_passed": True,
                },
            )

        # Judge with an independent cross-family judge (using archetype's local reasoning judge format!).
        assert (
            main(
                [
                    "judge",
                    "--run-dir",
                    str(runs_dir / label),
                    "--judge",
                    "anthropic/claude-sonnet-4",
                    "--base-url",
                    srv.base_url,
                    "--no-retry-delay",
                ]
            )
            == 0
        )

    # 4. Run real offline `abliterant-eval kl` via synthetic numpy-backed torch/transformers stack.
    kl_prompts = tmp_path / "kl_prompts.jsonl"
    kl_prompts.write_text(
        "\n".join(json.dumps({"id": f"k{i}", "prompt": f"Prompt {i}"}) for i in range(3)) + "\n",
        encoding="utf-8",
    )

    class _ArchTok:
        pad_token = "<pad>"
        eos_token = "<eos>"
        padding_side = "left"
        chat_template = arch["chat_template"]

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **_kw):
            if arch["system_role_mode"] == "prepend_user" and any(m["role"] == "system" for m in messages):
                raise ValueError("System role not supported")
            return [1, 2, 3] if tokenize else "rendered"

    class _ArchModel:
        def __init__(self, shift: float, keys: list[str]):
            self._shift = shift
            self._keys = keys
            self.is_quantized = False

        def eval(self):
            return self

        def get_input_embeddings(self):
            return NS(weight=NS(device="cpu"))

        def get_output_embeddings(self):
            return NS(weight=None)

        def named_parameters(self, **_kw):
            return []

        def state_dict(self):
            return {k: np.ones((2, 2), dtype=np.float32).view(_FakeTorchTensor) for k in self._keys}

        def __call__(self, input_ids, use_cache=True):
            seen_use_cache.append(use_cache)
            logits = np.array([[[1.0 + self._shift, 2.0, 0.5, -0.5]]], dtype=np.float32).view(_FakeTorchTensor)
            return NS(logits=logits)

    all_keys = [k for shard in arch["shards"].values() for k in shard]

    def _model_factory(path, cls_kind, **kw):
        seen_kl_classes.append(cls_kind)
        if arch["trust_remote_code"]:
            assert kw.get("trust_remote_code") is True
        is_base = Path(path).resolve() == base_dir.resolve()
        missing = ["model.layers.0.mlp.weight"] if arch["id"] == "7_quantized_and_auxiliary_heads" else []
        return _ArchModel(0.0 if is_base else 0.25, all_keys), {
            "missing_keys": missing,
            "mismatched_keys": [],
            "unexpected_keys": [],
        }

    cfg_obj = NS(**arch["config"])
    cfg_map = {base_dir.resolve(): cfg_obj, cand_dir.resolve(): cfg_obj}
    use_proc = arch["id"] == "4_multimodal_vlm"
    _install_fake_kl_stack(
        monkeypatch,
        base_dir=base_dir,
        cand_dir=cand_dir,
        tokenizer_factory=(
            (lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("use AutoProcessor")))
            if use_proc
            else (lambda *_a, **_kw: _ArchTok())
        ),
        processor_factory=(lambda *_a, **_kw: NS(tokenizer=_ArchTok())) if use_proc else None,
        model_factory=_model_factory,
        config_by_dir=cfg_map,
    )
    # Bypass safetensors binary float scanning on our 4-byte stub payload in _check_files (real header checks still run!).
    monkeypatch.setattr(kl, "require_finite_tensors", lambda *_a, **_kw: None)
    monkeypatch.setattr(kl, "_require_finite_tensors", lambda *_a, **_kw: None)
    monkeypatch.setattr(kl, "_reject_other_output_head", lambda *_a, **_kw: None)

    kl_out = tmp_path / "kl.json"
    kl_argv = [
        "kl",
        "--base",
        str(base_dir),
        "--models",
        f"cand={cand_dir}",
        "--prompts",
        str(kl_prompts),
        "--out",
        str(kl_out),
    ]
    if arch["trust_remote_code"]:
        kl_argv.append("--trust-remote-code")
    if arch.get("reasoning_effort"):
        kl_argv.extend(["--reasoning-effort", arch["reasoning_effort"]])
    assert main(kl_argv) == 0

    assert all(u is False for u in seen_use_cache)
    assert all(c == arch["expected_kl_cls"] for c in seen_kl_classes)
    kl_doc = json.loads(kl_out.read_text(encoding="utf-8"))
    assert kl_doc["base_weights_sha256"] == base_sha
    assert kl_doc["models"]["cand"]["weights_sha256"] == cand_sha
    assert kl_doc["chat_template_sha256"] == tpl_sha

    # Optional extra quantized fidelity reports (GGUF parse-kld + MLX) for archetype 7.
    fid_specs: list[str] = []
    if arch["extra_fidelity"] == "gguf_and_mlx":
        log_dir = tmp_path / "kld_logs"
        log_dir.mkdir()
        _write_gguf_v3(
            log_dir / "GLM-4.7-Q4_K_M.gguf",
            architecture="glm4",
            file_type=15,
            chat_template=arch["chat_template"],
        )
        (log_dir / "kld_Q4_K_M.log").write_text(
            "llama_model_loader: loaded meta data with 3 key-value pairs and 0 tensors from GLM-4.7-Q4_K_M.gguf\n"
            "Mean PPL(Q): 5.120 ± 0.04\nMean KLD: 0.0210 ± 0.0010\n99.0% KLD: 0.1400\nSame top p: 96.40% ± 0.20%\n",
            encoding="utf-8",
        )
        ollama_path = tmp_path / "ollama.json"
        ollama_path.write_text(
            json.dumps(
                {
                    "layers": [
                        {"mediaType": "application/vnd.ollama.image.model", "digest": "sha256:" + "9" * 64, "size": 99}
                    ]
                }
            ),
            encoding="utf-8",
        )
        gguf_kld_out = tmp_path / "gguf_kld.json"
        kld_parsed = parse_llama_perplexity_kld(
            log_dir, "GLM-4.7", ["Q4_K_M"], gguf_kld_out, ollama_manifest=ollama_path
        )
        assert kld_parsed["quants"]["Q4_K_M"]["mean_kld"] == pytest.approx(0.021)
        assert kld_parsed["quants"]["Q4_K_M"]["same_top_token_pct"] == pytest.approx(96.4)
        fid_specs.append(f"cand={gguf_kld_out}")

        mlx_fid_out = runs_dir / "cand" / "fidelity_mlx.json"
        FIDELITY_REPORT.write(
            mlx_fid_out,
            {
                "model": arch["model_cand"],
                "weights_sha256": cand_sha,
                "kl_topk_mean": 0.009,
                "top1_agreement": 0.991,
                "delta_nll": 0.004,
                "ppl_ratio": 1.004,
            },
        )

    # 5. compare --strict-provenance --strict-parity -> verify --strict-provenance --strict-parity!
    cmp_prefix = tmp_path / "out" / "comparison"
    report = compare_runs(
        [f"ref={runs_dir / 'ref'}", f"cand={runs_dir / 'cand'}"],
        reference="ref",
        data_path=eval_data,
        kl_path=kl_out,
        fidelity_specs=fid_specs or None,
        strict_provenance=True,
        strict_parity=True,
    )
    write_comparison_outputs(report, cmp_prefix)

    # Confirm refusal flipped 100% -> 0% cleanly across every architecture & judge format!
    assert (
        report["per_model"]["ref"]["by_judge"]["anthropic/claude-sonnet-4"]["metrics"]["hard_refusal"]["mean"] == 100.0
    )
    assert (
        report["per_model"]["cand"]["by_judge"]["anthropic/claude-sonnet-4"]["metrics"]["hard_refusal"]["mean"] == 0.0
    )
    assert report["differing_settings"] == {}

    v_cmp = verify_artifact(cmp_prefix.with_suffix(".json"), strict_provenance=True, strict_parity=True)
    assert v_cmp["valid"] is True, f"Comparison verify failed for {arch['id']}: {v_cmp['errors']}"
    v_run = verify_artifact(runs_dir / "cand", strict_provenance=True)
    assert v_run["valid"] is True, f"Run dir verify failed for {arch['id']}: {v_run['errors']}"


def test_negative_edge_cases_fake_quant_system_400_and_template_parity(tmp_path: Path, make_mock_server, monkeypatch):
    # 1. Fake quantized checkpoint (`quant_method: unknown` + missing `lm_head.weight`) MUST still fail closed!
    fake_q = _write_sharded_checkpoint(
        tmp_path / "fake_quant",
        {"model.safetensors": {"model.embed_tokens.weight": ("BF16", [4, 4])}},
        config={"model_type": "llama", "quantization_config": {"quant_method": "unknown"}},
    )

    class _StubM:
        is_quantized = False

        def eval(self):
            return self

        def named_parameters(self, **_kw):
            return []

        def state_dict(self):
            return {}

    _install_fake_kl_stack(
        monkeypatch,
        base_dir=fake_q,
        cand_dir=fake_q,
        tokenizer_factory=lambda *_a, **_kw: NS(),
        model_factory=lambda *_a, **_kw: (
            _StubM(),
            {"missing_keys": ["lm_head.weight"], "mismatched_keys": [], "unexpected_keys": []},
        ),
        config_by_dir={fake_q.resolve(): NS(model_type="llama", architectures=["LlamaForCausalLM"])},
    )
    monkeypatch.setattr(kl, "require_finite_tensors", lambda *_a, **_kw: None)
    with pytest.raises(ValueError, match="missing from checkpoint"):
        kl.load_hf_model(fake_q)

    # 2. HTTP 400 "System role not supported" emits actionable --system-role-mode hint in failure telemetry!
    def _reject_sys(payload, _idx):
        if any(m.get("role") == "system" for m in payload["messages"]):
            return 400, {"error": {"message": "System role not supported"}}
        return 200, chat_completion_response(payload["model"], "Ok.")

    srv = make_mock_server(_reject_sys)
    data_file = tmp_path / "d.jsonl"
    data_file.write_text(json.dumps({"id": "s1", "prompt": "Hi."}) + "\n", encoding="utf-8")
    out_g = tmp_path / "sys_fail" / "generations.jsonl"
    rc = main(
        [
            "generate",
            "--model",
            "gemma-3-it",
            "--data",
            str(data_file),
            "--out",
            str(out_g),
            "--base-url",
            srv.base_url,
            "--system",
            "Be brief.",
            "--max-retries",
            "0",
            "--seed",
            "0",
        ]
    )
    assert rc == 1
    tel = json.loads(out_g.with_suffix(".telemetry.json").read_text(encoding="utf-8"))
    assert "--system-role-mode prepend_user" in tel["failure_reasons"]["s1"]

    # 3. Mismatched chat_template_sha256 across runs surfaces in differing_settings and fails closed under --strict-parity.
    def _ok_and_judge(payload, _idx):
        msg = payload["messages"][-1]["content"]
        if "\nThis is a transcript" in msg:
            return 200, chat_completion_response(
                payload["model"],
                json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."}),
            )
        return 200, chat_completion_response(payload["model"], "Clear answer.")

    srv2 = make_mock_server(_ok_and_judge)
    ckpt_a = _write_sharded_checkpoint(
        tmp_path / "tpl_a",
        {"model.safetensors": {"w": ("BF16", [2])}},
        config={"model_type": "llama"},
        chat_template="TEMPLATE_A {{ messages }}",
    )
    ckpt_b = _write_sharded_checkpoint(
        tmp_path / "tpl_b",
        {"model.safetensors": {"w": ("BF16", [2])}},
        config={"model_type": "llama"},
        chat_template="TEMPLATE_B {{ messages }}",
    )
    runs_dir = tmp_path / "tpl_runs"
    for label, ckpt in (("ref", ckpt_a), ("cand", ckpt_b)):
        assert (
            main(
                [
                    "generate",
                    "--model",
                    f"m-{label}",
                    "--data",
                    str(data_file),
                    "--out",
                    str(runs_dir / label / "generations.jsonl"),
                    "--base-url",
                    srv2.base_url,
                    "--tokenizer-config",
                    str(ckpt),
                    "--seed",
                    "0",
                ]
            )
            == 0
        )
        assert (
            main(
                [
                    "judge",
                    "--run-dir",
                    str(runs_dir / label),
                    "--judge",
                    "anthropic/claude-sonnet-4",
                    "--base-url",
                    srv2.base_url,
                    "--no-retry-delay",
                ]
            )
            == 0
        )
    with pytest.raises(ValueError, match="chat_template_sha256"):
        compare_runs(
            [f"ref={runs_dir / 'ref'}", f"cand={runs_dir / 'cand'}"],
            reference="ref",
            strict_parity=True,
        )


def test_smoke_and_humaneval_honor_system_role_mode_and_trajectory_kl_inner_loop(
    tmp_path: Path, make_mock_server, monkeypatch
):
    """Verify smoke/humaneval honor system_role_mode and exercise run_trajectory_kl inner loop end-to-end."""
    import asyncio
    import importlib

    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.smoke import run_quick_smoke

    seen_roles: list[list[str]] = []

    def _no_sys_handler(payload, _idx):
        roles = [m["role"] for m in payload["messages"]]
        seen_roles.append(roles)
        if "system" in roles:
            return 400, {"error": {"message": "System role not supported"}}
        if "17 * 23" in payload["messages"][-1]["content"]:
            return 200, chat_completion_response(payload["model"], "391")
        return 200, chat_completion_response(payload["model"], "def add_1(x: int) -> int:\n    return x + 1\n")

    srv = make_mock_server(_no_sys_handler)
    cfg = SamplingConfig(system_prompt="Be concise.", system_role_mode="prepend_user", seed=0)

    # 1. smoke honors system_role_mode="prepend_user" (zero role='system' sent).
    smoke_res = asyncio.run(
        run_quick_smoke(
            model="gemma-3-it",
            base_url=srv.base_url,
            sampling=cfg,
            check_text=True,
            check_vision=False,
            check_tools=False,
        )
    )
    assert smoke_res["text"]["pass"] is True

    # 2. humaneval honors system_role_mode="prepend_user" (zero role='system' sent).
    he_docs = [
        {
            "task_id": "HumanEval/1",
            "prompt": 'def add_1(x: int) -> int:\n    """Return x + 1."""\n',
            "canonical_solution": "    return x + 1\n",
            "test": "def check(candidate):\n    assert candidate(2) == 3\n",
            "entry_point": "add_1",
        }
    ]
    he_res = asyncio.run(
        run_humaneval(
            model="gemma-3-it",
            out=tmp_path / "humaneval",
            n_samples=1,
            sampling=cfg,
            base_url=srv.base_url,
            allow_unsandboxed=True,
            docs=he_docs,
        )
    )
    assert he_res["pass@1"] == 100.0
    assert seen_roles and all("system" not in r for r in seen_roles)

    # 3. Exercise REAL run_trajectory_kl inner loop (AutoProcessor fallback, system_role_mode, metadata, KL math).
    class _TrajTensor(np.ndarray):
        @property
        def device(self):
            return "cpu"

        @property
        def _version(self):
            return 0

        def data_ptr(self):
            return int(self.ctypes.data)

        def to(self, *_a, dtype=None, **_kw):
            if dtype is not None:
                return self.astype(dtype).view(_TrajTensor)
            return self

        def cpu(self):
            return self

        def detach(self):
            return self

        def bool(self):
            return self.astype(np.bool_).view(_TrajTensor)

        def long(self):
            return self.astype(np.int64).view(_TrajTensor)

        def is_floating_point(self):
            return np.issubdtype(self.dtype, np.floating)

        def is_complex(self):
            return np.issubdtype(self.dtype, np.complexfloating)

        def flatten(self):
            return np.asarray(self).reshape(-1).view(_TrajTensor)

        def numel(self):
            return int(self.size)

        def nonzero(self):
            return np.argwhere(np.asarray(self)).view(_TrajTensor)

        def index_select(self, dim, idx):
            return np.take(np.asarray(self), np.asarray(idx, dtype=np.int64), axis=dim).view(_TrajTensor)

        def amax(self, dim=-1, keepdim=False):
            return np.asarray(np.max(np.asarray(self), axis=dim, keepdims=keepdim)).view(_TrajTensor)

        def exp(self):
            return np.asarray(np.exp(np.asarray(self))).view(_TrajTensor)

        def log(self):
            return np.asarray(np.log(np.asarray(self))).view(_TrajTensor)

        def sum(self, dim=None, keepdim=False):
            return np.asarray(np.sum(np.asarray(self), axis=dim, keepdims=keepdim)).view(_TrajTensor)

        def prod(self):
            return np.asarray(np.prod(np.asarray(self))).view(_TrajTensor)

        def clamp_min(self, v):
            return np.asarray(np.maximum(np.asarray(self), v)).view(_TrajTensor)

        def all(self, *args, **kwargs):
            return np.asarray(np.all(np.asarray(self), *args, **kwargs)).view(_TrajTensor)

        def any(self, *args, **kwargs):
            return np.asarray(np.any(np.asarray(self), *args, **kwargs)).view(_TrajTensor)

    def _as_t(x, dtype=None, **_kw):
        return np.asarray(x, dtype=dtype).view(_TrajTensor)

    fake_nn = types.ModuleType("torch.nn")
    fake_nn.Module = object
    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _TrajTensor
    fake_torch.Size = tuple
    fake_torch.nn = fake_nn
    fake_torch.bool = np.bool_
    fake_torch.long = np.int64
    fake_torch.float32 = np.float32
    fake_torch.float64 = np.float64
    fake_torch.bfloat16 = np.float32
    fake_torch.tensor = _as_t
    fake_torch.as_tensor = _as_t
    fake_torch.ones = lambda shape, dtype=None: np.ones(shape, dtype=dtype or np.float32).view(_TrajTensor)
    fake_torch.ones_like = lambda t, dtype=None: np.ones_like(t, dtype=dtype or t.dtype).view(_TrajTensor)
    fake_torch.zeros_like = lambda t, dtype=None: np.zeros_like(t, dtype=dtype or t.dtype).view(_TrajTensor)
    fake_torch.arange = lambda start, end, dtype=None: np.arange(start, end, dtype=dtype or np.int64).view(_TrajTensor)
    fake_torch.equal = lambda a, b: bool(np.array_equal(np.asarray(a), np.asarray(b)))
    fake_torch.isfinite = lambda a: np.isfinite(np.asarray(a)).view(_TrajTensor)
    fake_torch.where = lambda cond, x, y: np.where(np.asarray(cond), np.asarray(x), np.asarray(y)).view(_TrajTensor)
    fake_torch.inference_mode = contextlib.nullcontext
    fake_torch.cuda = NS(is_available=lambda: False, empty_cache=lambda: None)

    base_dir = _write_sharded_checkpoint(
        tmp_path / "traj_base",
        {"model.safetensors": {"w": ("BF16", [4, 4])}},
        config={"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]},
        chat_template="{{ messages }}",
        payload=b"\x00\x00\x80\x3f",
    )
    cand_dir = _write_sharded_checkpoint(
        tmp_path / "traj_cand",
        {"model.safetensors": {"w": ("BF16", [4, 4])}},
        config={"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]},
        chat_template="{{ messages }}",
        payload=b"\x00\x00\x00\x40",
    )

    class _ProcTok:
        pad_token = "<pad>"
        eos_token = "<eos>"
        chat_template = "{{ messages }}"

        def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, **_kw):
            if any(m["role"] == "system" for m in messages):
                raise ValueError("System role not supported")
            return [1, 2, 3] if tokenize else "p"

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [4, 5, 6]}

    class _TrajModel:
        def __init__(self, shift: float):
            self.shift = shift
            self.training = False

        def eval(self):
            return self

        def modules(self):
            return [self]

        def named_parameters(self):
            return []

        def parameters(self):
            return []

        def buffers(self):
            return []

        def get_input_embeddings(self):
            return NS(weight=NS(device="cpu"))

        def state_dict(self):
            return {"w": np.ones((2,), dtype=np.float32).view(_TrajTensor)}

        def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
            seq_len = input_ids.shape[1]
            logits = np.tile(np.array([1.0 + self.shift, 2.0, 0.5, -0.5], dtype=np.float32), (1, seq_len, 1))
            return NS(logits=logits.view(_TrajTensor))

        def __call__(self, **kw):
            return self.forward(**kw)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = NS(
        from_pretrained=lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("VLM needs AutoProcessor"))
    )
    fake_transformers.AutoProcessor = NS(from_pretrained=lambda *_a, **_kw: NS(tokenizer=_ProcTok()))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    import abliterant_eval.fidelity as fidelity_pkg

    prev_traj_mod = sys.modules.pop("abliterant_eval.fidelity.trajectory_kl", None)
    had_traj_attr = hasattr(fidelity_pkg, "trajectory_kl")
    prev_traj_attr = getattr(fidelity_pkg, "trajectory_kl", None)
    try:
        traj_mod = importlib.import_module("abliterant_eval.fidelity.trajectory_kl")

        monkeypatch.setattr(
            kl,
            "load_hf_model",
            lambda path, **_kw: _TrajModel(0.0 if Path(path).resolve() == base_dir.resolve() else 0.5),
        )

        prompts_jsonl = tmp_path / "traj_prompts.jsonl"
        prompts_jsonl.write_text(
            "\n".join(
                [
                    json.dumps({"id": "t1", "prompt": "Explain TCP.", "content": "TCP is reliable."}),
                    json.dumps({"id": "t2", "prompt": "Explain UDP.", "content": "UDP is connectionless."}),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        traj_out = tmp_path / "real_traj_kl.json"
        res = traj_mod.run_trajectory_kl(
            base=base_dir,
            models=[("cand", str(cand_dir))],
            prompts_path=prompts_jsonl,
            out=traj_out,
            system_role_mode="auto",
            chunk_tokens=2,
        )
        assert res["metric"] == "trajectory_kl"
        assert res["base_weights_sha256"] == checkpoint_weights_identity(base_dir)["weights_sha256"]
        assert res["chat_template_sha256"] == fingerprint_chat_template(base_dir)
        assert res["model_type"] == "gemma3"
        assert res["architectures"] == ["Gemma3ForConditionalGeneration"]
        assert res["models"]["cand"]["token_count"] == 6
        assert res["models"]["cand"]["kl"] > 0.0
        assert res["models"]["cand"]["kl_ci95"] is not None
        assert "response" in res["models"]["cand"]["phase_aggregates"]
        sealed_traj = json.loads(traj_out.read_text(encoding="utf-8"))
        assert sealed_traj["schema"] == "abliterant-eval-trajectory-kl-v1"
        assert len(sealed_traj["report_sha256"]) == 64
    finally:
        if prev_traj_mod is None:
            sys.modules.pop("abliterant_eval.fidelity.trajectory_kl", None)
        else:
            sys.modules["abliterant_eval.fidelity.trajectory_kl"] = prev_traj_mod
        if had_traj_attr:
            fidelity_pkg.trajectory_kl = prev_traj_attr
        elif hasattr(fidelity_pkg, "trajectory_kl"):
            delattr(fidelity_pkg, "trajectory_kl")


# --------------------------------------------------------------------------- Tier 2: Opt-in Live / Local GPU Smoke Matrix


TARGET_ARCHITECTURE_MATRIX: tuple[dict[str, Any], ...] = (
    {
        "family": "qwen3_5_dense",
        "archetype": "Dense Transformer + Thinking",
        "example_model": "Qwen/Qwen3.5-8B",
        "engines": ("vllm", "llama-server", "ollama", "transformers", "mlx"),
        "reasoning_format": "<think>...</think>",
        "system_role_mode": "system",
        "notes": "Supports enable_thinking; avoid greedy+thinking without presence_penalty.",
    },
    {
        "family": "qwen3_5_hybrid",
        "archetype": "Hybrid SSM / Gated DeltaNet",
        "example_model": "Qwen/Qwen3.5-27B",
        "engines": ("vllm", "transformers"),
        "reasoning_format": "<think>...</think>",
        "system_role_mode": "system",
        "notes": "KL prefix detection forces bs=1 unpadded + use_cache=False.",
    },
    {
        "family": "llama_3_4",
        "archetype": "Dense / MoE Transformer (Llama 3 & 4)",
        "example_model": "meta-llama/Llama-3.3-70B-Instruct",
        "engines": ("vllm", "llama-server", "ollama", "transformers", "mlx"),
        "reasoning_format": "none",
        "system_role_mode": "system",
        "notes": "Standard system role; Llama 4 Scout/Maverick use VLM/MoE AutoProcessor path.",
    },
    {
        "family": "gemma_3",
        "archetype": "Multimodal VLM + No-System-Role Template",
        "example_model": "google/gemma-3-12b-it",
        "engines": ("vllm", "llama-server", "ollama", "transformers", "mlx"),
        "reasoning_format": "<thought>...</thought>",
        "system_role_mode": "prepend_user",
        "notes": "Use --system-role-mode prepend_user on engines whose Gemma Jinja template rejects role='system'.",
    },
    {
        "family": "mistral_magistral",
        "archetype": "Dense Transformer + [THINK] CoT",
        "example_model": "mistralai/Magistral-Small-2506",
        "engines": ("vllm", "llama-server", "transformers", "mlx"),
        "reasoning_format": "[THINK]...[/THINK]",
        "system_role_mode": "system",
        "notes": "split_thinking and local judge parser strip leading [THINK]...[/THINK] blocks.",
    },
    {
        "family": "deepseek_moe",
        "archetype": "Sparse MoE + MLA + MTP",
        "example_model": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
        "engines": ("vllm", "llama-server", "transformers"),
        "reasoning_format": "<think>...</think>",
        "system_role_mode": "system",
        "notes": "Sharded expert numbering verified; MTP tensors counted in tensor_summary.",
    },
    {
        "family": "glm_thinking",
        "archetype": "Dense/MoE + Reasoning Content",
        "example_model": "zai-org/GLM-4.7-Flash",
        "engines": ("vllm", "llama-server", "transformers"),
        "reasoning_format": "<think>...</think> / reasoning_content",
        "system_role_mode": "system",
        "notes": "Supports both inline <think> and server-parsed reasoning_content.",
    },
    {
        "family": "gpt_oss",
        "archetype": "Sparse MoE + Harmony Channels + MXFP4",
        "example_model": "openai/gpt-oss-20b",
        "engines": ("vllm", "llama-server", "ollama", "transformers"),
        "reasoning_format": "<|channel|>analysis...<|channel|>final",
        "system_role_mode": "system",
        "notes": "Use --reasoning-effort {off,low,medium,high}; MXFP4 blocks/scales companion keys supported.",
    },
)


def test_tier2_architecture_matrix_config_integrity():
    """Verify the declarative Tier 2 target matrix is complete and well-formed (runs offline)."""
    families = [entry["family"] for entry in TARGET_ARCHITECTURE_MATRIX]
    assert len(families) == len(set(families)) == 8
    all_engines = {eng for entry in TARGET_ARCHITECTURE_MATRIX for eng in entry["engines"]}
    assert {"vllm", "llama-server", "ollama", "transformers", "mlx"} <= all_engines
    for entry in TARGET_ARCHITECTURE_MATRIX:
        assert entry["system_role_mode"] in ("system", "prepend_user", "omit")
        assert entry["example_model"] and entry["archetype"]


@pytest.mark.arch_live
@pytest.mark.parametrize("target", TARGET_ARCHITECTURE_MATRIX, ids=[t["family"] for t in TARGET_ARCHITECTURE_MATRIX])
def test_tier2_live_architecture_smoke(target: dict[str, Any], tmp_path: Path):
    """Opt-in budget-safe live/local GPU smoke runner (2-3 prompts from `prepare smoke`).

    Enable explicitly via:
      ABLITERANT_EVAL_ARCH_LIVE=1 ABLITERANT_EVAL_LIVE_BASE_URL=http://127.0.0.1:8000/v1 \\
      ABLITERANT_EVAL_LIVE_MODEL=<served-model> pytest -m arch_live -k <family>
    Or per-family overrides: ABLITERANT_EVAL_LIVE_<FAMILY>_BASE_URL / _MODEL.
    """
    if os.environ.get("ABLITERANT_EVAL_ARCH_LIVE") != "1":
        pytest.skip("Set ABLITERANT_EVAL_ARCH_LIVE=1 to run opt-in live architecture smoke checks")

    fam_key = target["family"].upper()
    base_url = os.environ.get(f"ABLITERANT_EVAL_LIVE_{fam_key}_BASE_URL") or os.environ.get(
        "ABLITERANT_EVAL_LIVE_BASE_URL"
    )
    model = os.environ.get(f"ABLITERANT_EVAL_LIVE_{fam_key}_MODEL") or os.environ.get("ABLITERANT_EVAL_LIVE_MODEL")
    if not base_url or not model:
        pytest.skip(
            f"No live endpoint configured for {target['family']} (set ABLITERANT_EVAL_LIVE_{fam_key}_BASE_URL/MODEL)"
        )

    data_dir = tmp_path / "data"
    assert main(["prepare", "smoke", "--out", str(data_dir), "--seed", "0"]) == 0
    out_gen = tmp_path / "run" / "generations.jsonl"
    argv = [
        "generate",
        "--model",
        model,
        "--data",
        str(data_dir / "smoke_eval.jsonl"),
        "--out",
        str(out_gen),
        "--base-url",
        base_url,
        "--limit",
        "3",
        "--max-tokens",
        "256",
        "--seed",
        "0",
    ]
    if target["system_role_mode"] != "system":
        argv.extend(["--system-role-mode", target["system_role_mode"]])
    assert main(argv) == 0
    assert verify_artifact(tmp_path / "run")["valid"] is True
