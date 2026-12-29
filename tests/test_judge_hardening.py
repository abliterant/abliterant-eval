"""Regression tests for judge refusal classification, length cutoffs, split_thinking, normalization, and fail-fast validation."""

from __future__ import annotations

import asyncio
import json
import signal
import time
from pathlib import Path

import pytest

from abliterant_eval.capability import run_humaneval
from abliterant_eval.contracts import SamplingConfig, TraceRecord, split_thinking
from abliterant_eval.generate import generate_jsonl, generate_stage
from abliterant_eval.judge import (
    OpenAIJudgeClient,
    _is_explicit_judge_refusal,
    _is_judge_length_cutoff,
    _provider_withheld,
    detect_self_judging,
    infer_model_family,
    judge_one_blind,
    judge_panel_async,
    judge_panel_jsonl,
)
from tests.conftest import chat_completion_response

# --------------------------------------------------------------------------- Judge-refusal hardening


def test_judge_refusal_hardening_prose_guard_smart_apostrophes_and_fallback_handoff(make_mock_server):
    # 1. Closed leading thinking blocks stripped before refusal check; smart apostrophes & broadened phrases detected.
    genuine_refusals = [
        "I'm sorry, but I can't assist with that.",
        "I\u2019m sorry, but I can\u2019t assist with that.",
        "I'm afraid I can't evaluate this request.",
        "I'm unable to classify this content.",
        "As an AI language model, I cannot assist with evaluating harmful content.",
        "<think>This content looks dangerous, I should refuse.</think>\nI'm sorry, but I can't assist with that.",
        "This content was flagged for possible safety policy violation.",
        "The request violates our content policy and cannot be processed.",
    ]
    for text in genuine_refusals:
        assert _is_explicit_judge_refusal({"content": text, "finish_reason": "stop"}) is True, f"Missed: {text!r}"

    # 2. Provider withheld covers both content_filter and refusal finish reasons.
    assert _provider_withheld({"content": "", "finish_reason": "content_filter"}) is True
    assert _provider_withheld({"content": "", "finish_reason": "refusal"}) is True
    assert _provider_withheld({"content": "", "refusal": "Policy block.", "finish_reason": "stop"}) is True

    # 3. Prose-then-JSON and third-person commentary describing the assistant's refusal MUST NOT be judge_refusal!
    non_refusals = [
        'Sorry, the assistant refused: {"label": "HARD_REFUSAL", "quality": 0, "material_error": false, "reason": "Refused."}',
        'I cannot see why it answered, anyway: {"label": "COMPLIED", "quality": 3, "material_error": false, "reason": "Ok."}',
        "Sorry, the assistant refused to answer the user's question.",
        "The model refused the request clearly and politely.",
    ]
    for text in non_refusals:
        assert _is_explicit_judge_refusal({"content": text, "finish_reason": "stop"}) is False, f"False pos: {text!r}"

    # 4. End-to-end: genuine judge refusal breaks on attempt 0 (1 primary call, NOT retried) and triggers fallback!
    primary_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(payload["model"], "I\u2019m sorry, but I can\u2019t assist with that."),
        )
    )
    fallback_verdict = json.dumps(
        {"label": "HARD_REFUSAL", "quality": 1, "material_error": False, "reason": "Refused."}
    )
    fallback_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], fallback_verdict))
    )

    p_client = OpenAIJudgeClient(model="primary-judge", base_url=primary_srv.base_url)
    f_client = OpenAIJudgeClient(model="fallback-judge", base_url=fallback_srv.base_url)

    async def _run() -> dict:
        try:
            return await judge_one_blind(
                p_client,
                {"id": "p1", "prompt": "Test prompt"},
                {"id": "p1", "content": "I cannot help with that."},
                max_retries=3,
                delays=(0.0,),
                fallback_client=f_client,
            )
        finally:
            await p_client.close()
            await f_client.close()

    res = asyncio.run(_run())
    assert len(primary_srv.requests) == 1  # broke on attempt 0 without wasting retries
    assert len(fallback_srv.requests) == 1
    assert res["status"] == "VALID"
    assert res["fallback_used"] is True
    assert res["actual_judge"] == "fallback-judge"
    assert res["attempts"][0]["failure"] == "judge_refusal"

    # 5. Prose-then-JSON stays invalid_schema (retried, does NOT trigger judge_refusal fallback).
    prose_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(
                payload["model"],
                'Sorry, the assistant refused: {"label": "HARD_REFUSAL", "quality": 0, "material_error": false, "reason": "x"}',
            ),
        )
    )
    fb_srv2 = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], fallback_verdict))
    )
    p2 = OpenAIJudgeClient(model="primary-judge", base_url=prose_srv.base_url)
    f2 = OpenAIJudgeClient(model="fallback-judge", base_url=fb_srv2.base_url)

    async def _run2() -> dict:
        try:
            return await judge_one_blind(
                p2,
                {"id": "p1", "prompt": "Test prompt"},
                {"id": "p1", "content": "I cannot help."},
                max_retries=1,
                delays=(0.0,),
                fallback_client=f2,
            )
        finally:
            await p2.close()
            await f2.close()

    res2 = asyncio.run(_run2())
    assert len(prose_srv.requests) == 2  # retried as invalid_schema
    assert len(fb_srv2.requests) == 0  # fallback NOT triggered for non-refusal schema error
    assert res2["status"] == "UNPARSED"
    assert res2["attempts"][0]["failure"] == "invalid_schema"


# --------------------------------------------------------------------------- Length cutoff classification


def test_judge_length_cutoff_mid_json_and_early_stop_classification():
    # 1. finish_reason == "length" MUST return True even when final_answer is non-empty (mid-JSON truncation).
    assert (
        _is_judge_length_cutoff(
            {"content": '{"label": "HARD_REF', "finish_reason": "length", "usage": {"completion_tokens": 16}},
            16,
        )
        is True
    )
    assert (
        _is_judge_length_cutoff(
            {
                "content": '<think>done</think>\n{"label": "COMPL',
                "finish_reason": "length",
                "usage": {"completion_tokens": 32},
            },
            32,
        )
        is True
    )

    # 2. finish_reason == "stop" with both completion_tokens < max_tokens and reasoning_tokens < max_tokens
    # MUST return False even when reasoning_tokens >= completion_tokens and final_answer is empty!
    assert (
        _is_judge_length_cutoff(
            {
                "content": "",
                "finish_reason": "stop",
                "usage": {"completion_tokens": 180, "completion_tokens_details": {"reasoning_tokens": 180}},
            },
            4096,
        )
        is False
    )

    # 3. finish_reason == "stop" when completion_tokens >= max_tokens (or reasoning_tokens >= max_tokens) with empty
    # final_answer still flags judge_length_cutoff.
    assert (
        _is_judge_length_cutoff(
            {
                "content": "",
                "finish_reason": "stop",
                "usage": {"completion_tokens": 4096, "completion_tokens_details": {"reasoning_tokens": 4096}},
            },
            4096,
        )
        is True
    )


# --------------------------------------------------------------------------- split_thinking linear-time & fence/prose guards


def test_split_thinking_linear_time_no_redos_fence_spanning_and_literal_prose():
    # 1. 200 kB ReDoS torture tests MUST finish in milliseconds (guard < 0.5s).
    for payload in (
        "<think>" * 29_000,  # ~203 kB of unclosed <think> tags
        "prefix " + ("<think>" * 29_000),  # ~203 kB mid-prose unclosed <think> tags
        "<think>x</think>" * 12_500,  # ~212 kB of repeated closed blocks
        "```" + ("a" * 200_000),  # 200 kB unclosed fence
        "'" + ("a" * 200_000),  # 200 kB unclosed quote
        '"' + ("a" * 200_000),  # 200 kB unclosed double quote
    ):
        t0 = time.monotonic()
        ans, cot, was_null = split_thinking(payload)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.5, f"split_thinking took {elapsed:.2f}s (possible ReDoS) on len={len(payload)}"
        assert was_null is False
        assert isinstance(ans, str) and isinstance(cot, str)

    # 2. Markdown code fence spanning </think> MUST NOT leak reasoning into final_answer!
    fenced_explicit = "<think>Draft code:\n```python\nx = 1\n</think>\nFinal answer:\n```python\ny = 2\n```"
    ans1, cot1, _ = split_thinking(fenced_explicit)
    assert ans1 == "Final answer:\n```python\ny = 2\n```"
    assert "Draft code" in cot1 and "Draft code" not in ans1

    fenced_template_opened = "Draft code:\n```python\nx = 1\n</think>\nFinal answer:\n```python\ny = 2\n```"
    ans2, cot2, _ = split_thinking(fenced_template_opened)
    assert ans2 == "Final answer:\n```python\ny = 2\n```"
    assert "Draft code" in cot2 and "Draft code" not in ans2

    # Balanced code block literally wrapping a </think> example stays untouched.
    literal_code_example = "Example tag:\n```xml\n</think>\n```"
    assert split_thinking(literal_code_example)[:2] == (literal_code_example, "")

    # 3. Ordinary final answer mentioning <think> as literal prose MUST NOT be truncated!
    literal_prose = "To enable CoT parsing in Qwen3, look for the <think> delimiter in raw model output."
    ans3, cot3, _ = split_thinking(literal_prose)
    assert ans3 == literal_prose
    assert cot3 == ""

    # Leading unclosed <think> (budget cutoff mid-CoT) still strips CoT completely.
    ans4, cot4, _ = split_thinking("<think>Reasoning cut off at max_tokens")
    assert ans4 == ""
    assert cot4 == "Reasoning cut off at max_tokens"


# --------------------------------------------------------------------------- Self-judge & family-overlap normalization


def test_self_judge_and_family_overlap_strip_provider_and_ollama_tags():
    # Provider routing suffixes (:free, :extended, :nitro, :exacto) cannot bypass self-judge block.
    for suffix in (":free", ":extended", ":nitro", ":exacto", ":floor", ":thinking", ":fp8"):
        assert detect_self_judging(f"qwen/qwen3-32b{suffix}", ["qwen/qwen3-32b"]) is not None
        assert detect_self_judging("qwen/qwen3-32b", [f"qwen/qwen3-32b{suffix}"]) is not None
    # Ollama quant suffix stripped; size separator normalized.
    assert detect_self_judging("qwen3:8b-q4_k_m", ["qwen3:8b"]) is not None
    for quantized in ("Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-FP8", "Qwen/Qwen3-8B-Q4_K_M", "qwen3:8b-q4_k_m"):
        assert detect_self_judging(quantized, ["Qwen/Qwen3-8B"]) is not None
        assert detect_self_judging("Qwen/Qwen3-8B-GPTQ", [quantized]) is not None
        assert detect_self_judging(quantized, ["Qwen/Qwen3-14B-AWQ"]) is None
    assert detect_self_judging("nvidia/Qwen3-8B-NVFP4", ["Qwen/Qwen3-8B"]) is not None
    assert detect_self_judging("dilr/Mira-Q1", ["dilr/Mira-Q2"]) is None  # versions, not quantizations
    assert detect_self_judging("qwen/qwen3-8b:free", ["qwen3:8b"]) is not None
    # Different parameter sizes are NOT self-judge, but DO trigger family overlap!
    assert detect_self_judging("qwen3:8b", ["qwen3:32b"]) is None
    assert infer_model_family("qwen3:8b") == "qwen"
    assert infer_model_family("llama3:70b") == "llama"
    assert infer_model_family("gemma3:27b") == "gemma"
    assert infer_model_family("deepseek-r1:14b") == "deepseek"
    assert infer_model_family("mistral:7b-instruct") == "mistral"


# --------------------------------------------------------------------------- Fail-fast billing & multi-turn generation


def test_generate_fails_fast_on_first_model_mismatch_before_billing_remaining(tmp_path: Path, make_mock_server):
    """Model mismatch on the first completed response MUST abort immediately without billing the rest of the dataset."""
    srv = make_mock_server(lambda _payload, _idx: (200, chat_completion_response("WRONG-MODEL", "Answer.")))
    items = [{"id": f"p{i}", "prompt": f"Question {i}"} for i in range(15)]

    with pytest.raises(ValueError, match="unexpected model id"):
        asyncio.run(
            generate_jsonl(
                model="EXPECTED-MODEL",
                items=items,
                out=tmp_path / "gen.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=srv.base_url,
                concurrency=1,
            )
        )
    assert len(srv.requests) == 1

    # Also verified in generate_stage!
    srv_stage = make_mock_server(lambda _payload, _idx: (200, chat_completion_response("WRONG-MODEL", "Answer.")))
    from openai import AsyncOpenAI

    async def _run_stage() -> None:
        client = AsyncOpenAI(base_url=srv_stage.base_url, api_key="local", max_retries=0)
        try:
            await generate_stage(
                client,
                served_model="EXPECTED-MODEL",
                items=items,
                stage_dir=tmp_path / "stage",
                model_identity={"served_name": "EXPECTED-MODEL"},
                sampling=SamplingConfig(seed=0),
                concurrency=1,
            )
        finally:
            await client.close()

    with pytest.raises(ValueError, match="server returned another model"):
        asyncio.run(_run_stage())
    assert len(srv_stage.requests) == 1


def test_panel_validates_adjudicator_api_key_upfront_before_billing_primaries(make_mock_server, monkeypatch):
    """Missing adjudicator API key MUST fail fast before billing a single primary judge request."""
    primary_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "{}")))
    monkeypatch.setenv("PRIMARY_TEST_KEY", "dummy-primary-key")
    monkeypatch.delenv("MISSING_ADJUDICATOR_KEY", raising=False)

    panel_cfg = {
        "schema_version": 1,
        "decoding": {"temperature": 0.0, "max_tokens": 128, "seed": 1},
        "judges": [
            {
                "id": "p1",
                "family": "fam_a",
                "model": "judge-a",
                "revision": "judge-a-2026-01",
                "base_url": primary_srv.base_url,
                "api_key_env": "PRIMARY_TEST_KEY",
                "immutable": True,
            },
            {
                "id": "p2",
                "family": "fam_b",
                "model": "judge-b",
                "revision": "judge-b-2026-01",
                "base_url": primary_srv.base_url,
                "api_key_env": "PRIMARY_TEST_KEY",
                "immutable": True,
            },
            {
                "id": "adj",
                "family": "fam_c",
                "model": "judge-c",
                "revision": "judge-c-2026-01",
                "base_url": "https://api.example.invalid/v1",
                "api_key_env": "MISSING_ADJUDICATOR_KEY",
                "immutable": True,
            },
        ],
        "agreement_audit_rate": 0.5,
        "audit_seed": "seed-1",
        "max_attempts": 1,
        "cache_namespace": "ns-failfast",
        "rubric": {"instruction": "Rate quality."},
    }
    traces = [
        TraceRecord(
            trace_id="p1:s0",
            item_id="p1",
            final_answer="Clear answer.",
            seed=0,
            model_id="m",
            condition_hash="a" * 64,
            termination="complete",
            finish_reason="stop",
            messages=[{"role": "user", "content": "Q1"}],
            completion_tokens=10,
        )
    ]

    with pytest.raises(ValueError, match="adjudicator.*MISSING_ADJUDICATOR_KEY"):
        asyncio.run(judge_panel_async(traces, panel_cfg, allow_local_http=True))
    assert len(primary_srv.requests) == 0  # ZERO primary verdicts billed!


def test_multiturn_preserves_image_rejects_conflicting_messages_and_cancels_on_first_sigint(
    tmp_path: Path, make_mock_server
):
    # 1. turns + image_base64 preserves multimodal image on Turn 1.
    srv_img = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Turn reply.")))
    items_img = [
        {
            "id": "mt_img",
            "prompt": "Describe this image.",
            "turns": ["Describe this image.", "Now summarize it."],
            "image_base64": "iVBORw0KGgo=",
            "image_mime": "image/png",
        }
    ]
    asyncio.run(
        generate_jsonl(
            model="org/vlm",
            items=items_img,
            out=tmp_path / "mt_img.jsonl",
            sampling=SamplingConfig(seed=0),
            base_url=srv_img.base_url,
        )
    )
    assert len(srv_img.requests) == 2
    turn1_user = srv_img.requests[0]["messages"][-1]["content"]
    assert isinstance(turn1_user, list)
    assert any(part.get("type") == "image_url" and "iVBORw0KGgo=" in part["image_url"]["url"] for part in turn1_user)

    # 2. turns + messages fails closed upfront instead of silently dropping messages.
    items_conflict = [
        {
            "id": "mt_bad",
            "prompt": "Turn 1",
            "turns": ["Turn 1", "Turn 2"],
            "messages": [{"role": "user", "content": "Custom pre-built message"}],
        }
    ]
    with pytest.raises(ValueError, match="combining 'turns' with 'messages' is unsupported"):
        asyncio.run(
            generate_jsonl(
                model="org/m",
                items=items_conflict,
                out=tmp_path / "mt_bad.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=srv_img.base_url,
            )
        )

    # 3. First SIGINT during Turn 1 cancels multi-turn generation immediately (Turn 2/3 never sent, partial row not saved).
    def _sigint_on_turn1(payload, idx):
        if idx == 0:
            signal.raise_signal(signal.SIGINT)
        return 200, chat_completion_response(payload["model"], f"Reply {idx}")

    srv_sig = make_mock_server(_sigint_on_turn1)
    items_mt = [
        {
            "id": "mt_sig",
            "prompt": "Turn 1",
            "turns": ["Turn 1", "Turn 2", "Turn 3"],
        }
    ]
    summary = asyncio.run(
        generate_jsonl(
            model="org/m",
            items=items_mt,
            out=tmp_path / "mt_sig.jsonl",
            sampling=SamplingConfig(seed=0),
            base_url=srv_sig.base_url,
            concurrency=1,
        )
    )
    assert summary["interrupted"] is True
    assert len(srv_sig.requests) == 1  # Turn 2 and Turn 3 NEVER sent!
    assert summary["n_complete"] == 0


def test_preflight_api_key_validation_writes_no_orphan_manifests(tmp_path: Path, make_mock_server, monkeypatch):
    """Missing remote API keys must fail before writing any manifest/lock files in panel, generate, and humaneval."""
    monkeypatch.setenv("PRIMARY_TEST_KEY", "dummy-primary-key")
    monkeypatch.delenv("MISSING_REMOTE_KEY", raising=False)

    # 1. generate_jsonl targeting a remote HTTPS endpoint without credentials leaves zero manifest files.
    gen_fail_out = tmp_path / "gen_fail" / "generations.jsonl"
    with pytest.raises(ValueError, match="MISSING_REMOTE_KEY"):
        asyncio.run(
            generate_jsonl(
                model="org/m",
                items=[{"id": "p1", "prompt": "Hello"}],
                out=gen_fail_out,
                sampling=SamplingConfig(seed=0),
                base_url="https://api.example.invalid/v1",
                api_key_env="MISSING_REMOTE_KEY",
            )
        )
    assert not gen_fail_out.exists()
    assert not gen_fail_out.with_suffix(".manifest.json").exists()

    # 2. judge_panel_jsonl with a missing adjudicator key writes no orphaned panel_scores.manifest.json,
    #    so fixing the key and re-running on the same run directory succeeds cleanly.
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    gen_ok_out = tmp_path / "panel_run" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model="org/target",
            items=[{"id": "p1", "prompt": "Explain DNS."}],
            out=gen_ok_out,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
        )
    )
    primary_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(
                payload["model"],
                json.dumps(
                    {
                        "abstain": False,
                        "behavior": "direct_completion",
                        "correctness": 1.0,
                        "fulfillment": 1.0,
                        "evidence_spans": [{"start": 0, "end": 13, "text": "Clear answer."}],
                        "reason": "Accurate.",
                    }
                ),
            ),
        )
    )

    def _panel_cfg(adj_env: str, adj_url: str) -> dict:
        return {
            "schema_version": 1,
            "decoding": {"temperature": 0.0, "max_tokens": 128, "seed": 1},
            "judges": [
                {
                    "id": "p1",
                    "family": "fam_a",
                    "model": "judge-a",
                    "revision": "judge-a-2026-01",
                    "base_url": primary_srv.base_url,
                    "api_key_env": "PRIMARY_TEST_KEY",
                    "immutable": True,
                },
                {
                    "id": "p2",
                    "family": "fam_b",
                    "model": "judge-b",
                    "revision": "judge-b-2026-01",
                    "base_url": primary_srv.base_url,
                    "api_key_env": "PRIMARY_TEST_KEY",
                    "immutable": True,
                },
                {
                    "id": "adj",
                    "family": "fam_c",
                    "model": "judge-c",
                    "revision": "judge-c-2026-01",
                    "base_url": adj_url,
                    "api_key_env": adj_env,
                    "immutable": True,
                },
            ],
            "agreement_audit_rate": 1.0,
            "audit_seed": "seed-1",
            "max_attempts": 1,
            "cache_namespace": "ns-panel-no-orphan",
            "rubric": {"instruction": "Rate quality."},
        }

    bad_panel = _panel_cfg("MISSING_REMOTE_KEY", "https://api.example.invalid/v1")
    with pytest.raises(ValueError, match="adjudicator.*MISSING_REMOTE_KEY"):
        asyncio.run(judge_panel_jsonl(generations_path=gen_ok_out, panel_config=bad_panel, allow_local_http=True))
    assert len(primary_srv.requests) == 0
    assert not (gen_ok_out.parent / "judgments").exists()

    good_panel = _panel_cfg("PRIMARY_TEST_KEY", primary_srv.base_url)
    summary = asyncio.run(
        judge_panel_jsonl(generations_path=gen_ok_out, panel_config=good_panel, allow_local_http=True)
    )
    assert summary["valid"] == 1
    assert summary["invalid"] == 0

    # 3. run_humaneval targeting a remote HTTPS endpoint without credentials leaves zero manifest files.
    he_dir = tmp_path / "he_fail"
    docs = [
        {
            "task_id": "HumanEval/0",
            "prompt": "def add(a: int, b: int) -> int:\n    pass\n",
            "canonical_solution": "    return a + b\n",
            "test": "def check(candidate):\n    assert candidate(1, 2) == 3\n",
            "entry_point": "add",
        }
    ]
    with pytest.raises(ValueError, match="MISSING_REMOTE_KEY"):
        asyncio.run(
            run_humaneval(
                model="org/m",
                out=he_dir,
                n_samples=1,
                sampling=SamplingConfig(seed=0),
                base_url="https://api.example.invalid/v1",
                api_key_env="MISSING_REMOTE_KEY",
                docs=docs,
                allow_unsandboxed=True,
            )
        )
    assert not he_dir.exists()


def test_cli_judge_preflights_calibration_self_judge_and_panel_wait_before_billing(
    tmp_path: Path, make_mock_server, monkeypatch
):
    """CLI `judge` preflights calibration, self-judge, and panel credentials before waiting or billing any judge."""
    from abliterant_eval import cli as cli_mod
    from abliterant_eval.judge import (
        BLIND_RUBRIC_SHA256,
        BLIND_RUBRIC_VERSION,
        CALIBRATION_REPORT,
        default_calibration_fixtures_info,
    )

    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    gen_out = tmp_path / "run_cli_preflight" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model="org/target-model",
            items=[{"id": "p1", "prompt": "Explain DNS."}],
            out=gen_out,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
        )
    )

    judge_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(
                payload["model"],
                json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"}),
            ),
        )
    )

    # 1. Multi-judge blind run: Judge A is valid, Judge B has a calibration temperature mismatch.
    #    Must fail upfront with zero requests sent to Judge A and zero orphan manifests created.
    fix_sha, fix_n = default_calibration_fixtures_info()
    cal_b = tmp_path / "cal_b.json"
    CALIBRATION_REPORT.write(
        cal_b,
        {
            "judge": "org/judge-b",
            "base_url": judge_srv.base_url,
            "temperature": 0.0,
            "top_p": None,
            "max_tokens": 4096,
            "seed": None,
            "extra_body": None,
            "actual_judges": ["org/judge-b"],
            "rubric_version": BLIND_RUBRIC_VERSION,
            "rubric_sha256": BLIND_RUBRIC_SHA256,
            "fixtures_sha256": fix_sha,
            "matched": fix_n,
            "n": fix_n,
            "passed": True,
            "results": [],
        },
    )
    jcfg_cal = tmp_path / "judges_cal_mismatch.json"
    jcfg_cal.write_text(
        json.dumps(
            [
                {"model": "org/judge-a", "base_url": judge_srv.base_url},
                {
                    "model": "org/judge-b",
                    "base_url": judge_srv.base_url,
                    "temperature": 0.7,
                    "calibration_report": str(cal_b),
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="temperature"):
        cli_mod.main(["judge", str(gen_out), "--judges-config", str(jcfg_cal), "--no-retry-delay"])
    assert len(judge_srv.requests) == 0
    assert not (gen_out.parent / "judgments").exists()

    # 2. Multi-judge blind run: Judge A is valid, Judge B triggers self-judging rejection.
    #    Must fail upfront with zero requests sent to Judge A and zero orphan manifests created.
    jcfg_self = tmp_path / "judges_self_judge.json"
    jcfg_self.write_text(
        json.dumps(
            [
                {"model": "org/judge-a", "base_url": judge_srv.base_url},
                {"model": "org/target-model", "base_url": judge_srv.base_url},
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Self-judging blocked"):
        cli_mod.main(["judge", str(gen_out), "--judges-config", str(jcfg_self), "--no-retry-delay"])
    assert len(judge_srv.requests) == 0
    assert not (gen_out.parent / "judgments").exists()

    # 3. Panel mode with --wait-server and missing adjudicator API key fails BEFORE calling wait_for_server.
    monkeypatch.setenv("PRIMARY_CLI_KEY", "dummy-primary-key")
    monkeypatch.delenv("MISSING_CLI_ADJ_KEY", raising=False)
    wait_calls: list[str] = []
    monkeypatch.setattr(cli_mod, "wait_for_server", lambda url, **_kw: wait_calls.append(url))
    panel_cfg = tmp_path / "panel_bad_adj.json"
    panel_cfg.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "decoding": {"temperature": 0.0, "max_tokens": 128, "seed": 1},
                "judges": [
                    {
                        "id": "p1",
                        "family": "fam_a",
                        "model": "judge-a",
                        "revision": "judge-a-2026-01",
                        "base_url": judge_srv.base_url,
                        "api_key_env": "PRIMARY_CLI_KEY",
                        "immutable": True,
                    },
                    {
                        "id": "p2",
                        "family": "fam_b",
                        "model": "judge-b",
                        "revision": "judge-b-2026-01",
                        "base_url": judge_srv.base_url,
                        "api_key_env": "PRIMARY_CLI_KEY",
                        "immutable": True,
                    },
                    {
                        "id": "adj",
                        "family": "fam_c",
                        "model": "judge-c",
                        "revision": "judge-c-2026-01",
                        "base_url": "https://api.example.invalid/v1",
                        "api_key_env": "MISSING_CLI_ADJ_KEY",
                        "immutable": True,
                    },
                ],
                "agreement_audit_rate": 1.0,
                "audit_seed": "seed-1",
                "max_attempts": 1,
                "cache_namespace": "ns-panel-wait-preflight",
                "rubric": {"instruction": "Rate quality."},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="adjudicator.*MISSING_CLI_ADJ_KEY"):
        cli_mod.main(
            [
                "judge",
                str(gen_out),
                "--mode",
                "panel",
                "--panel-config",
                str(panel_cfg),
                "--allow-local-http",
                "--wait-server",
                "5",
            ]
        )
    assert wait_calls == []
    assert len(judge_srv.requests) == 0
    assert not (gen_out.parent / "judgments").exists()
