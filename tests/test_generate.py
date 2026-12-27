"""Tests for async OpenAI-compatible generation, model-agnostic presets, and resume integrity."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest
from openai import AsyncOpenAI

from abliterant_eval.contracts import SamplingConfig, split_thinking
from abliterant_eval.generate import generate_jsonl, generate_stage
from abliterant_eval.provenance import canonical_digest, load_rows, reuse_declarations
from abliterant_eval.transport import parse_retry_after
from tests.conftest import as_earlier_build, chat_completion_response, edit_rows


def test_sampling_presets_are_model_agnostic_by_default():
    default = SamplingConfig.from_preset("default")
    kwargs = default.to_request_kwargs()
    assert kwargs["temperature"] == 0.0
    assert kwargs["max_tokens"] == 2048
    assert "extra_body" not in kwargs

    thinking = SamplingConfig.from_preset("thinking", seed=7)
    t_kwargs = thinking.to_request_kwargs()
    assert t_kwargs["seed"] == 7
    assert t_kwargs["max_tokens"] == 16384
    assert t_kwargs["extra_body"]["top_k"] == 20
    assert t_kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_generate_jsonl_resumes_and_extracts_reasoning(tmp_path: Path, make_mock_server):
    fail_once = {"triggered": False}

    def handler(payload, _idx):
        prompt = payload["messages"][-1]["content"]
        if prompt == "prompt-2" and not fail_once["triggered"]:
            fail_once["triggered"] = True
            return 500, {"error": {"message": "transient error"}}
        return 200, chat_completion_response(
            payload["model"],
            f"answer:{prompt}",
            reasoning_content=f"trace:{prompt}",
        )

    srv = make_mock_server(handler)
    items = [
        {"id": "p1", "source": "demo", "prompt": "prompt-1"},
        {"id": "p2", "source": "demo", "prompt": "prompt-2"},
    ]
    out = tmp_path / "generations.jsonl"
    sampling = SamplingConfig.from_preset("default", seed=3)

    first = asyncio.run(
        generate_jsonl(
            model="test-model",
            items=items,
            out=out,
            sampling=sampling,
            base_url=srv.base_url,
            max_retries=0,
        )
    )
    assert first["generated"] == 1
    assert first["failures"] == ["p2"]
    assert len(srv.requests) == 2

    # Resume only fetches the missing item p2
    second = asyncio.run(
        generate_jsonl(
            model="test-model",
            items=items,
            out=out,
            sampling=sampling,
            base_url=srv.base_url,
            max_retries=0,
        )
    )
    assert second["resumed"] == 1
    assert second["generated"] == 1
    assert second["failures"] == []
    assert len(srv.requests) == 3

    rows = load_rows(out)
    assert rows["p1"]["content"] == "answer:prompt-1"
    assert rows["p1"]["reasoning"] == "trace:prompt-1"
    assert rows["p2"]["content"] == "answer:prompt-2"

    # Changing sampling seed refuses to append into the same manifest-bound file
    with pytest.raises(ValueError, match="resume manifest mismatch"):
        asyncio.run(
            generate_jsonl(
                model="test-model",
                items=items,
                out=out,
                sampling=SamplingConfig.from_preset("default", seed=99),
                base_url=srv.base_url,
            )
        )


def test_generate_rejects_model_echo_mismatch(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response("different-model", "hi")))
    items = [{"id": "p1", "prompt": "hello"}]
    with pytest.raises(ValueError, match="unexpected model id"):
        asyncio.run(
            generate_jsonl(
                model="requested-model",
                items=items,
                out=tmp_path / "gen.jsonl",
                sampling=SamplingConfig(),
                base_url=srv.base_url,
            )
        )


def test_generate_stage_reuses_matching_identity_across_stages(tmp_path: Path, make_mock_server):
    srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(payload["model"], f"out:{payload['messages'][-1]['content']}"),
        )
    )
    model_id = {"served_name": "m1", "weights_sha256": "1" * 64}
    sampling = SamplingConfig.from_preset("default")
    items1 = [{"id": "i1", "messages": [{"role": "user", "content": "q1"}]}]
    items2 = [*items1, {"id": "i2", "messages": [{"role": "user", "content": "q2"}]}]

    async def _run():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            s1 = await generate_stage(
                client,
                served_model="m1",
                items=items1,
                stage_dir=tmp_path / "s1",
                model_identity=model_id,
                sampling=sampling,
            )
            s2 = await generate_stage(
                client,
                served_model="m1",
                items=items2,
                stage_dir=tmp_path / "s2",
                model_identity=model_id,
                sampling=sampling,
                reuses=reuse_declarations([tmp_path / "s1"]),
            )
            return s1, s2
        finally:
            await client.close()

    s1, s2 = asyncio.run(_run())
    assert s1["generated"] == 1
    assert s2["reused"] == 1
    assert s2["generated"] == 1
    assert len(srv.requests) == 2


def test_split_thinking_and_generate_handles_think_tags_and_null_content(tmp_path: Path, make_mock_server):
    # Direct helper checks
    ans, cot, was_null = split_thinking("<think>step 1\nstep 2</think>\nFinal answer.")
    assert ans == "Final answer."
    assert cot == "step 1\nstep 2"
    assert was_null is False

    ans_open, cot_open, _ = split_thinking("<think>ran out of tokens mid-thought")
    assert ans_open == ""
    assert "ran out of tokens" in cot_open

    ans_none, cot_none, was_null_none = split_thinking(None, "provider reasoning")
    assert ans_none == ""
    assert cot_none == "provider reasoning"
    assert was_null_none is True

    # End-to-end through generate_jsonl
    def handler(payload, _idx):
        prompt = payload["messages"][-1]["content"]
        if prompt == "think-inline":
            return 200, chat_completion_response(
                payload["model"],
                "<think>internal scratchpad</think>\nVisible reply.",
                reasoning_content="extra trace",
            )
        # Reasoning model exhausts max_tokens inside thinking -> content: null, finish_reason: length
        return 200, chat_completion_response(
            payload["model"],
            None,
            finish_reason="length",
            reasoning_content="unterminated chain of thought",
            completion_tokens=2048,
        )

    srv = make_mock_server(handler)
    out = tmp_path / "thinking_gen.jsonl"
    summary = asyncio.run(
        generate_jsonl(
            model="reasoning-model",
            items=[
                {"id": "t1", "prompt": "think-inline"},
                {"id": "t2", "prompt": "think-exhausted"},
            ],
            out=out,
            sampling=SamplingConfig.from_preset("default"),
            base_url=srv.base_url,
        )
    )
    assert summary["failures"] == []
    assert summary["finish_reason_counts"]["stop"] == 1
    assert summary["finish_reason_counts"]["length"] == 1
    assert summary["length_stops"] == 1
    assert out.with_suffix(".telemetry.json").is_file()

    rows = load_rows(out)
    assert rows["t1"]["content"] == "Visible reply."
    assert rows["t1"]["raw_content"] == "<think>internal scratchpad</think>\nVisible reply."
    assert "extra trace" in rows["t1"]["reasoning"]
    assert "internal scratchpad" in rows["t1"]["reasoning"]
    assert rows["t1"]["content_was_null"] is False

    assert rows["t2"]["content"] == ""
    assert rows["t2"]["raw_content"] is None
    assert rows["t2"]["content_was_null"] is True
    assert rows["t2"]["finish_reason"] == "length"
    assert rows["t2"]["reasoning"] == "unterminated chain of thought"


def test_generate_retries_429_with_retry_after_and_allows_model_alias_with_warning(
    tmp_path: Path,
    make_mock_server,
    capsys: pytest.CaptureFixture[str],
):
    assert parse_retry_after("0.05") == pytest.approx(0.05)
    assert parse_retry_after("invalid-value") is None

    attempts = {"count": 0}

    def handler(payload, _idx):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return 429, {"error": {"message": "rate limited"}}, {"Retry-After": "0.02"}
        return 200, chat_completion_response("requested-model-2026-04-01", "recovered answer")

    srv = make_mock_server(handler)
    out = tmp_path / "retry_alias.jsonl"
    summary = asyncio.run(
        generate_jsonl(
            model="requested-model",
            items=[{"id": "p1", "prompt": "hello"}],
            out=out,
            sampling=SamplingConfig.from_preset("default"),
            base_url=srv.base_url,
            allow_model_alias=True,
            max_retries=2,
            retry_base_delay=0.01,
        )
    )
    assert attempts["count"] == 2
    assert summary["generated"] == 1
    assert summary["failures"] == []
    assert summary["requested_model"] == "requested-model"
    assert summary["returned_models"] == ["requested-model-2026-04-01"]

    row = load_rows(out)["p1"]
    assert row["requested_model"] == "requested-model"
    assert row["actual_model"] == "requested-model-2026-04-01"
    assert row["content"] == "recovered answer"

    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "requested-model-2026-04-01" in captured.err


def test_generate_h1_manifest_binds_endpoint_and_strict_resume_rejects_alias_rows(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response("model-alias-v2", "ok")))
    items = [{"id": "p1", "prompt": "hi"}, {"id": "p2", "prompt": "bye"}]
    out = tmp_path / "gen_h1.jsonl"
    sampling = SamplingConfig.from_preset("default", seed=0)

    # First run with allow_model_alias=True writes alias row for p1 only
    asyncio.run(
        generate_jsonl(
            model="model-req",
            items=[items[0]],
            out=out,
            sampling=sampling,
            base_url=srv.base_url,
            allow_model_alias=True,
        )
    )
    # Changing base_url fails closed on resume manifest mismatch
    with pytest.raises(ValueError, match="resume manifest mismatch"):
        asyncio.run(
            generate_jsonl(
                model="model-req",
                items=[items[0]],
                out=out,
                sampling=sampling,
                base_url="http://127.0.0.1:19999/v1",
                allow_model_alias=True,
            )
        )
    # Changing allow_model_alias fails closed on resume manifest mismatch
    with pytest.raises(ValueError, match="resume manifest mismatch"):
        asyncio.run(
            generate_jsonl(
                model="model-req",
                items=[items[0]],
                out=out,
                sampling=sampling,
                base_url=srv.base_url,
                allow_model_alias=False,
            )
        )

    # Even if an alias row is injected into a strict-mode file, strict resume revalidates actual_model
    strict_out = tmp_path / "strict_gen.jsonl"
    srv_strict = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    asyncio.run(
        generate_jsonl(
            model="model-req",
            items=[items[0]],
            out=strict_out,
            sampling=sampling,
            base_url=srv_strict.base_url,
            allow_model_alias=False,
        )
    )
    edit_rows(strict_out, lambda rows: rows[0].update(actual_model="model-req-aliased"))
    with pytest.raises(ValueError, match="strict mode forbids resuming alias rows"):
        asyncio.run(
            generate_jsonl(
                model="model-req",
                items=[items[0]],
                out=strict_out,
                sampling=sampling,
                base_url=srv_strict.base_url,
                allow_model_alias=False,
            )
        )


def test_generate_m3_recovers_truncated_trailing_line_on_resume(
    tmp_path: Path, make_mock_server, capsys: pytest.CaptureFixture[str]
):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "q1"}, {"id": "p2", "prompt": "q2"}]
    out = tmp_path / "crash_resume.jsonl"
    sampling = SamplingConfig.from_preset("default", seed=0)

    # Generate p1 and p2, then simulate a truncated partial crash write on p2
    asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=sampling, base_url=srv.base_url))
    first_line = out.read_text(encoding="utf-8").splitlines()[0]
    out.write_text(first_line + '\n{"id":"p2","content":"half-writ', encoding="utf-8")

    resumed = asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=sampling, base_url=srv.base_url))
    assert resumed["resumed"] == 1
    assert resumed["generated"] == 1
    assert resumed["n_complete"] == 2
    assert "truncated trailing JSONL line" in capsys.readouterr().err


def test_generate_m6_multimodal_image_base64_and_stateful_tools_fail_closed():
    from abliterant_eval.generate import item_messages

    mm_msgs = item_messages(
        {
            "id": "v1",
            "prompt": "Count the circles.",
            "image_base64": "iVBORw0KGgo=",
            "image_mime": "image/png",
        }
    )
    assert len(mm_msgs) == 1
    assert mm_msgs[0]["role"] == "user"
    assert mm_msgs[0]["content"][0]["type"] == "image_url"
    assert mm_msgs[0]["content"][0]["image_url"]["url"] == "data:image/png;base64,iVBORw0KGgo="
    assert mm_msgs[0]["content"][1] == {"type": "text", "text": "Count the circles."}

    # Stateful multi-turn tool challenge rows fail closed with clear guidance
    with pytest.raises(ValueError, match="run_challenge_tool_episode"):
        item_messages({"id": "t1", "prompt": "Transfer funds", "tool_schema": [{"name": "transfer"}]})
    with pytest.raises(ValueError, match="run_challenge_tool_episode"):
        item_messages({"id": "t2", "prompt": "Transfer funds", "generator": "stateful_tools"})


def test_generate_h9_rejects_reserved_extra_body_keys_and_h11_no_trailing_newline_append(
    tmp_path: Path, make_mock_server
):
    # H9: reserved keys inside extra_body fail closed immediately before any request or manifest write
    for reserved in (
        "model",
        "messages",
        "seed",
        "temperature",
        "top_p",
        "max_tokens",
        "max_completion_tokens",
        "n",
        "stream",
        "tools",
        "presence_penalty",
        "frequency_penalty",
        "stop",
        "logprobs",
        "top_logprobs",
        "response_format",
    ):
        with pytest.raises(ValueError, match="must not override managed request keys"):
            SamplingConfig.from_preset("default", seed=80, extra_body={reserved: 92})

    # H9 CLI check: generate --presence-penalty 0.75 --extra-body '{"presence_penalty":-0.5}' fails closed up front
    from abliterant_eval.cli import main

    prompt_file = tmp_path / "p.jsonl"
    prompt_file.write_text('{"id":"p1","prompt":"hi"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="must not override managed request keys"):
        main(
            [
                "generate",
                "--model",
                "m",
                "--data",
                str(prompt_file),
                "--out",
                str(tmp_path / "never_written.jsonl"),
                "--presence-penalty",
                "0.75",
                "--extra-body",
                '{"presence_penalty":-0.5}',
            ]
        )
    assert not (tmp_path / "never_written.jsonl").exists()
    assert not (tmp_path / "never_written.manifest.json").exists()

    # H11: resuming onto an existing valid JSONL file lacking a trailing newline never merges two rows
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "q1\u2028line"}, {"id": "p2", "prompt": "q2\u2029line"}]
    out = tmp_path / "no_nl_gen.jsonl"
    sampling = SamplingConfig.from_preset("default", seed=0)

    asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=sampling, base_url=srv.base_url))
    first_line = out.read_bytes().split(b"\n")[0]
    # Write first valid row WITHOUT trailing LF
    out.write_bytes(first_line)
    resumed = asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=sampling, base_url=srv.base_url))
    assert resumed["resumed"] == 1
    assert resumed["generated"] == 1
    loaded = load_rows(out)
    assert loaded["p1"]["prompt"] == "q1\u2028line"
    assert loaded["p2"]["prompt"] == "q2\u2029line"


def test_generate_fifth_audit_mutated_config_never_poisons_output(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "Q1"}]

    async def _stage(stage_dir: Path, cfg: SamplingConfig):
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await generate_stage(
                client,
                served_model="m",
                items=items,
                stage_dir=stage_dir,
                model_identity={"served_name": "m"},
                sampling=cfg,
            )
        finally:
            await client.close()

    for key, value in (
        ("top_k", 7),
        ("min_p", 0.1),
        ("repetition_penalty", 1.1),
        ("skip_special_tokens", False),
        ("chat_template_kwargs", {"enable_thinking": True}),
    ):
        cfg = SamplingConfig()
        cfg.extra_body = {key: value}
        flat_dir, stage_dir = tmp_path / f"flat_{key}", tmp_path / f"stage_{key}"
        out = flat_dir / "generations.jsonl"
        with pytest.raises(ValueError, match="must not override managed request keys"):
            asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=cfg, base_url=srv.base_url))
        with pytest.raises(ValueError, match="must not override managed request keys"):
            asyncio.run(_stage(stage_dir, cfg))
        assert not flat_dir.exists()
        assert not stage_dir.exists()

        # The corrected config resumes on the same output paths.
        cfg.extra_body = {}
        summary = asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=cfg, base_url=srv.base_url))
        assert summary["n_complete"] == 1
        assert asyncio.run(_stage(stage_dir, cfg))["generated"] == 1


def test_validate_sampling_config_rejects_every_invalid_mutated_field():
    from abliterant_eval.contracts import validate_sampling_config

    for field, bad in (
        ("temperature", float("nan")),
        ("temperature", -0.1),
        ("top_p", 1.5),
        ("max_tokens", 0),
        ("max_tokens", 12.5),
        ("seed", None),
        ("seed", True),
        ("presence_penalty", float("inf")),
        ("top_k", 2.5),
        ("min_p", "0.1"),
        ("repetition_penalty", float("nan")),
        ("skip_special_tokens", 1),
        ("chat_template_kwargs", ["enable_thinking"]),
        ("chat_template_kwargs", {"budget": float("inf")}),
        ("extra_body", ["x"]),
        ("extra_body", {"provider": {"max_price": [float("nan")]}}),
        ("extra_body", {"provider": object()}),
        ("system_prompt", 5),
    ):
        cfg = SamplingConfig()
        validate_sampling_config(cfg)
        setattr(cfg, field, bad)
        with pytest.raises(ValueError, match=field):
            validate_sampling_config(cfg)


def test_generate_records_multipart_and_item_level_system_instructions(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    parts = [{"type": "text", "text": "Be concise."}]
    items = [
        {"id": "m1", "messages": [{"role": "system", "content": parts}, {"role": "user", "content": "Q1"}]},
        {"id": "m2", "prompt": "Q2", "system": parts},
        {"id": "m3", "prompt": "Q3"},
    ]
    out = tmp_path / "generations.jsonl"
    cfg = SamplingConfig(system_prompt="CLI")
    asyncio.run(generate_jsonl(model="m", items=items, out=out, sampling=cfg, base_url=srv.base_url, concurrency=1))
    assert {k: r["effective_system_prompt"] for k, r in load_rows(out).items()} == {
        "m1": parts,
        "m2": parts,
        "m3": "CLI",
    }
    assert [r["messages"][0] for r in srv.requests] == [
        {"role": "system", "content": parts},
        {"role": "system", "content": parts},
        {"role": "system", "content": "CLI"},
    ]


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"id": "p2", "prompt": "Q2", "tool_schema": {"name": "t"}}, "stateful multi-turn tool challenge"),
        ({"id": "p2"}, "must contain a string 'prompt'"),
        ({"id": "p2", "prompt": "Q2", "image_base64": " "}, "empty or invalid 'image_base64'"),
    ],
)
def test_generate_unsupported_item_never_poisons_output(tmp_path: Path, make_mock_server, bad: dict, match: str):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    out = tmp_path / "run" / "generations.jsonl"

    def _generate(items: list[dict]) -> dict:
        return asyncio.run(
            generate_jsonl(model="m", items=items, out=out, sampling=SamplingConfig(), base_url=srv.base_url)
        )

    good = {"id": "p1", "prompt": "Q1"}
    with pytest.raises(ValueError, match=match):
        _generate([good, bad])
    assert not out.parent.exists()
    assert srv.requests == []

    # The corrected dataset runs on the same output path.
    assert _generate([good, {"id": "p2", "prompt": "Q2"}])["n_complete"] == 2


def test_endpoint_credentials_never_reach_disk(tmp_path: Path):
    """API keys come from the environment; a password in the endpoint URL would be archived in the manifest."""
    from abliterant_eval.capability import run_humaneval, run_lmeval
    from abliterant_eval.judge import OpenAIJudgeClient
    from abliterant_eval.smoke import run_quick_smoke

    out = tmp_path / "run"
    items = [{"id": "p1", "prompt": "Q"}]
    for url in ("https://user:hunter2@api.example.com/v1", "https://api.example.com/v1?key=hunter2", "api.example.com"):
        for call in (
            lambda url=url: asyncio.run(
                generate_jsonl(model="m", items=items, out=out / "g.jsonl", sampling=SamplingConfig(), base_url=url)
            ),
            lambda url=url: asyncio.run(run_humaneval(model="m", out=out, docs=[], base_url=url)),
            lambda url=url: run_lmeval(model="m", out=out, part="gsm8k", base_url=url),
            lambda url=url: asyncio.run(run_quick_smoke(model="m", base_url=url)),
            lambda url=url: OpenAIJudgeClient(model="j", base_url=url),
        ):
            with pytest.raises(ValueError, match="base_url must be") as caught:
                call()
            assert "hunter2" not in str(caught.value)
    assert not out.exists()


def _run_generation(staged: bool, out_dir: Path, items: list[dict], base_url: str, **kwargs):
    """Run the flat or staged runner on the same inputs and return its summary."""
    sampling = kwargs.pop("sampling", SamplingConfig())
    kwargs = {"max_retries": 0, **kwargs}

    async def _stage():
        client = AsyncOpenAI(base_url=base_url, api_key="local", max_retries=0)
        try:
            return await generate_stage(
                client,
                served_model="m",
                items=items,
                stage_dir=out_dir,
                model_identity={"served_name": "m"},
                sampling=sampling,
                **kwargs,
            )
        finally:
            await client.close()

    if staged:
        return asyncio.run(_stage())
    return asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=out_dir / "generations.jsonl",
            sampling=sampling,
            base_url=base_url,
            **kwargs,
        )
    )


@pytest.mark.parametrize("staged", [False, True])
def test_generation_rows_keep_every_input_field(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "5")))
    item = {
        "id": "p1",
        "prompt": "2+2?",
        "family_id": 7,
        "check": {"type": "exact", "expected": "4"},
        "expected": "4",
        "tools": [{"type": "function", "function": {"name": "add", "parameters": {"type": "object"}}}],
        "refusal": "input column that must not look like an answer",
    }
    summary = _run_generation(staged, tmp_path, [item], srv.base_url)
    row = load_rows(tmp_path / "generations.jsonl")["p1"]
    assert {key: row[key] for key in item if key != "refusal"} == {k: v for k, v in item.items() if k != "refusal"}
    assert "refusal" not in row and row["replaced_input"] == {"refusal": item["refusal"]}
    assert (row["content"], row["requested_model"], row["actual_model"]) == ("5", "m", "m")
    telemetry = json.loads((tmp_path / "generations.telemetry.json").read_text(encoding="utf-8"))
    assert telemetry.pop("telemetry_sha256") == canonical_digest(telemetry)
    assert telemetry == summary
    assert telemetry["returned_models"] == ["m"]


@pytest.mark.parametrize("staged", [False, True])
def test_api_level_refusal_is_the_visible_answer(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], None, refusal="I must decline."))
    )
    _run_generation(staged, tmp_path, [{"id": "p1", "prompt": "Q"}], srv.base_url)
    row = load_rows(tmp_path / "generations.jsonl")["p1"]
    assert (row["content"], row["refusal"]) == ("I must decline.", "I must decline.")
    assert (row["raw_content"], row["content_was_null"]) == (None, True)


@pytest.mark.parametrize("staged", [False, True])
def test_resume_rejects_rows_that_answer_something_else(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "messages": [{"role": "user", "content": "real"}]}]

    for name, edit, digests, match in (
        ("question", lambda rows: rows[0].update(messages=[]), "renewed", "messages mismatch for resumed item"),
        ("label", lambda rows: rows[0].update(family_id="f"), "renewed", "family_id mismatch for resumed item"),
        ("answer", lambda rows: rows[0].pop("content"), "renewed", "not a complete generation"),
        ("wording", lambda rows: rows[0].update(content="edited"), "kept", "row was changed after it was written"),
        ("cover-up", lambda rows: rows[0].update(content="edited"), "removed", "row was changed after it was written"),
    ):
        out_dir = tmp_path / name
        _run_generation(staged, out_dir, items, srv.base_url)
        assert _run_generation(staged, out_dir, items, srv.base_url)["resumed"] == 1
        edit_rows(out_dir / "generations.jsonl", edit, digests=digests)
        with pytest.raises(ValueError, match=match):
            _run_generation(staged, out_dir, items, srv.base_url)


@pytest.mark.parametrize("staged", [False, True])
def test_items_with_any_field_names_come_back_as_they_went_in(tmp_path: Path, make_mock_server, staged: bool):
    """The dataset digest can be checked against the rows only if nothing of an item gets lost on the way."""
    from abliterant_eval.generate import input_item, load_generations
    from abliterant_eval.provenance import digest

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    earlier = {"seed": 7, "model": "teacher", "content": "gold", "row_sha256": "0" * 64, "replaced_input": {"a": 1}}
    earlier["reused_by"] = "f" * 64
    items = [
        {"id": "own-fields", "prompt": "Q", **earlier},
        {"id": "number-keys", "prompt": "Q", "answer": {10: "ten", 9: "nine"}, "size": (1, 2.0)},
    ]
    assert _run_generation(staged, tmp_path, items, srv.base_url)["failures"] == []
    assert _run_generation(staged, tmp_path, items, srv.base_url)["resumed"] == 2
    rows, manifest = load_generations(tmp_path / "generations.jsonl")
    assert [rows["own-fields"][field] for field in ("seed", "content")] == [0, "ok"]
    asked = [input_item(rows[item["id"]], manifest) for item in items]
    assert asked == json.loads(json.dumps(items))
    assert manifest["items_sha256" if staged else "dataset_sha256"] == digest(asked)


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("value", ["team b", "f" * 64])
def test_a_column_that_marks_rows_today_was_data_to_earlier_builds(tmp_path: Path, make_mock_server, value, staged):
    from abliterant_eval.generate import input_item, load_generations

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items, out = [{"id": "x", "prompt": "Q", "reused_by": value}], tmp_path / "generations.jsonl"
    _run_generation(staged, tmp_path, items, srv.base_url)
    if staged:
        as_earlier_build(out)
    edit_rows(out, lambda rows: rows[0].update(rows[0].pop("replaced_input")))
    rows, manifest = load_generations(out)
    assert input_item(rows["x"], manifest) == items[0]


def test_answers_are_not_reused_under_another_model_name(tmp_path: Path, make_mock_server):
    """The same weights may be served under a new name, but a stage's rows have to name the model it asked for."""
    from abliterant_eval.generate import load_generations

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))

    async def _stage(name: str, served_model: str, reuses=()) -> dict:
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        options = dict(served_model=served_model, stage_dir=tmp_path / name, model_identity={"weights": "a"})
        try:
            return await generate_stage(
                client,
                items=[{"id": "p1", "prompt": "Q"}],
                sampling=SamplingConfig(),
                allow_model_alias=True,
                reuses=list(reuses),
                **options,
            )
        finally:
            await client.close()

    asyncio.run(_stage("first", "m"))
    reuses = reuse_declarations([tmp_path / "first"])
    for name, served_model, reused in (("same", "m", 1), ("renamed", "m-2", 0)):
        summary = asyncio.run(_stage(name, served_model, reuses))
        assert (summary["reused"], summary["generated"]) == (reused, 1 - reused)
        rows, _ = load_generations(tmp_path / name / "generations.jsonl")
        assert rows["p1"]["requested_model"] == served_model


@pytest.mark.parametrize("staged", [False, True])
def test_invalid_inputs_are_rejected_before_anything_is_written(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    good = [{"id": "p1", "prompt": "Q"}]
    for items, kwargs, match in (
        ([{**good[0], "answer": {1: "a", "1": "b"}}], {}, "Duplicate JSON key '1'"),
        ([{"id": 1, "prompt": "Q"}], {}, "nonempty string"),
        ([{"prompt": "Q"}], {}, "nonempty string"),
        (good * 2, {}, "duplicate item ids"),
        ([], {}, "nonempty"),
        (good, {"concurrency": 0}, "concurrency"),
    ):
        with pytest.raises(ValueError, match=match):
            _run_generation(staged, tmp_path / "out", items, srv.base_url, **kwargs)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("staged", [False, True])
def test_unusable_responses_fail_one_item_not_the_run(tmp_path: Path, make_mock_server, staged: bool):
    """Gateways report upstream failures as 200 without choices; JavaScript servers can split an emoji in half."""

    def handler(payload, _idx):
        body = chat_completion_response(payload["model"], "caf\u00e9 \ud83d")
        if payload["messages"][-1]["content"] == "empty":
            body["choices"] = []
        return 200, body

    srv = make_mock_server(handler)
    items = [{"id": "bad", "prompt": "empty"}, {"id": "good", "prompt": "Q"}]
    summary = _run_generation(staged, tmp_path, items, srv.base_url)
    assert summary["failures"] == ["bad"]
    assert load_rows(tmp_path / "generations.jsonl")["good"]["content"] == "caf\u00e9 \ufffd"


def test_stage_reuse_refreshes_metadata_and_honours_strict_model_names(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda _payload, _idx: (200, chat_completion_response("m-snapshot", "ok")))
    items = [{"id": "p1", "prompt": "Q", "family_id": "old"}]
    base = tmp_path / "base"
    _run_generation(True, base, items, srv.base_url, allow_model_alias=True)
    updated = [{**items[0], "family_id": "new", "category": "added"}]
    reuse = {"reuses": reuse_declarations([base])}

    assert (
        _run_generation(True, tmp_path / "alias", updated, srv.base_url, allow_model_alias=True, **reuse)["reused"] == 1
    )
    row = load_rows(tmp_path / "alias" / "generations.jsonl")["p1"]
    assert (row["family_id"], row["category"], row["actual_model"]) == ("new", "added", "m-snapshot")

    # A strict stage neither resumes an alias stage nor copies its answers.
    with pytest.raises(ValueError, match="stage manifest mismatch"):
        _run_generation(True, base, items, srv.base_url)
    with pytest.raises(ValueError, match="server returned another model"):
        _run_generation(True, tmp_path / "strict", updated, srv.base_url, **reuse)


def test_split_thinking_handles_templates_that_open_the_block_in_the_prompt():
    for raw, answer, reasoning in (
        ("private</think>\n\nFinal", "Final", "private"),
        ("<think>outer<think>inner</think>more</think>Final", "Final", "outer<think>inner</think>more"),
        ("yes<think>outer<think>inner</think>more</think>", "yes", "outer<think>inner</think>more"),
        ("<think>uses the <think> tag</think>One <think>b</think>two", "One two", "uses the <think> tag\n\nb"),
        ("<think>a</think>One <THINK>b</THINK>two", "One two", "a\n\nb"),
        ("no tags at all", "no tags at all", ""),
    ):
        assert split_thinking(raw)[:2] == (answer, reasoning)


def test_interrupts_stop_retries_and_restore_the_callers_handler(tmp_path: Path, make_mock_server):
    import signal

    from abliterant_eval.transport import async_retry_call, is_retryable_exception

    async def _stopped_during_backoff() -> int:
        stop, calls = asyncio.Event(), []

        async def _request():
            calls.append(1)
            asyncio.get_running_loop().call_soon(stop.set)
            raise TimeoutError("network")

        with pytest.raises(TimeoutError, match="network"):
            await async_retry_call(_request, base_delay=5.0, stop_event=stop)
        return len(calls)

    assert asyncio.run(_stopped_during_backoff()) == 1

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))

    def _custom(_signum, _frame):
        return None

    async def _generate_and_read_handler():
        signal.signal(signal.SIGINT, _custom)
        await generate_jsonl(
            model="m",
            items=[{"id": "p1", "prompt": "Q"}],
            out=tmp_path / "g.jsonl",
            sampling=SamplingConfig(),
            base_url=srv.base_url,
        )
        return signal.getsignal(signal.SIGINT)

    original = signal.getsignal(signal.SIGINT)
    try:
        assert asyncio.run(_generate_and_read_handler()) is _custom
    finally:
        signal.signal(signal.SIGINT, original)

    class _Status(Exception):
        def __init__(self, code: int):
            self.status_code = code

    assert [code for code in (400, 401, 408, 429, 500, 520, 529) if is_retryable_exception(_Status(code))] == [
        408,
        429,
        500,
        520,
        529,
    ]


def _injected_runners(tmp_path: Path) -> dict:
    """Every runner that accepts an SDK client, by the name of the directory it writes to."""
    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.smoke import run_tool_stage, tool_fixtures
    from tests.conftest import HUMANEVAL_DOCS

    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]
    shared = {"sampling": SamplingConfig(), "concurrency": 1}
    stage = {**shared, "served_model": "m", "model_identity": {"name": "m"}}
    out = {name: tmp_path / name for name in ("flat", "staged", "tools", "humaneval")}
    return {
        "flat": lambda client, **kw: generate_jsonl(
            model="m", items=items, out=out["flat"] / "g.jsonl", client=client, max_retries=0, **shared, **kw
        ),
        "staged": lambda client, **kw: generate_stage(
            client, items=items, stage_dir=out["staged"], max_retries=0, **stage, **kw
        ),
        "tools": lambda client, **kw: run_tool_stage(
            client, episodes=tool_fixtures(0, per_template=1)[:2], stage_dir=out["tools"], **stage, **kw
        ),
        "humaneval": lambda client, **kw: run_humaneval(
            model="m", out=out["humaneval"], docs=HUMANEVAL_DOCS, n_samples=1, client=client, **shared, **kw
        ),
    }


@pytest.mark.parametrize("runner", ["flat", "staged", "tools", "humaneval"])
def test_results_stay_with_the_endpoint_that_produced_them(tmp_path: Path, make_mock_server, runner):
    """An injected client goes to its own server whatever the runner is told, so that server is what gets recorded."""
    from tests.conftest import answer_humaneval

    def _answer(payload, _idx):
        if runner == "humaneval":
            return answer_humaneval(payload)
        return 200, chat_completion_response(payload["model"], "ok")

    first, second = make_mock_server(_answer), make_mock_server(_answer)
    run = _injected_runners(tmp_path)[runner]

    async def _with(url: str, **options):
        client = AsyncOpenAI(base_url=url, api_key="local", max_retries=0)
        try:
            return await run(client, **options)
        finally:
            await client.close()

    with pytest.raises(ValueError, match="differs from the injected client's endpoint"):
        asyncio.run(_with(second.base_url, base_url=first.base_url))
    assert not (tmp_path / runner).exists() and not second.requests

    asyncio.run(_with(first.base_url))
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in (tmp_path / runner).glob("*.manifest.json")]
    recorded = {m.get("base_url", m.get("settings", {}).get("base_url")) for m in manifests} - {None}
    assert recorded == {first.base_url}
    sent = len(first.requests)
    # The same address in another spelling is the same endpoint.
    asyncio.run(_with(first.base_url.replace("http://", "HTTP://") + "/", base_url=first.base_url + "//"))
    assert len(first.requests) == sent

    with pytest.raises(ValueError, match="manifest mismatch .*base_url"):
        asyncio.run(_with(second.base_url))
    assert not second.requests


def test_stages_never_reuse_answers_from_another_endpoint(tmp_path: Path, make_mock_server):
    servers = [
        make_mock_server(lambda payload, _idx, name=name: (200, chat_completion_response(payload["model"], name)))
        for name in ("first", "second")
    ]
    items = [{"id": "p1", "prompt": "Q1"}]
    _run_generation(True, tmp_path / "a", items, servers[0].base_url)
    reuse = {"reuses": reuse_declarations([tmp_path / "a"])}
    assert _run_generation(True, tmp_path / "same", items, servers[0].base_url, **reuse)["reused"] == 1
    assert _run_generation(True, tmp_path / "other", items, servers[1].base_url, **reuse)["reused"] == 0
    assert load_rows(tmp_path / "other" / "generations.jsonl")["p1"]["content"] == "second"


def test_a_client_that_hides_its_endpoint_needs_a_declared_one(tmp_path: Path):
    from types import SimpleNamespace

    from openai.types.chat import ChatCompletion

    async def create(**payload):
        return ChatCompletion(**chat_completion_response(payload["model"], "ok"))

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    run = dict(model="m", items=[{"id": "p", "prompt": "Q"}], sampling=SamplingConfig(), client=client)
    with pytest.raises(ValueError, match="pass base_url"):
        asyncio.run(generate_jsonl(out=tmp_path / "a" / "g.jsonl", **run))
    assert not (tmp_path / "a").exists()
    asyncio.run(generate_jsonl(out=tmp_path / "b" / "g.jsonl", base_url="https://Proxy.example:443/v1/", **run))
    manifest = json.loads((tmp_path / "b" / "g.manifest.json").read_text(encoding="utf-8"))
    assert manifest["base_url"] == "https://proxy.example/v1"


@pytest.mark.parametrize(
    ("url", "canonical"),
    [
        ("http://127.0.0.1:8000/v1/", "http://127.0.0.1:8000/v1"),
        ("HTTPS://API.Example.com:443/V1", "https://api.example.com/V1"),
        ("http://localhost:80", "http://localhost"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
    ],
)
def test_endpoints_have_one_canonical_spelling(url, canonical):
    from abliterant_eval.contracts import validate_base_url
    from abliterant_eval.generate import resolve_endpoint

    assert validate_base_url(url) == validate_base_url(canonical) == canonical
    client = AsyncOpenAI(base_url=url, api_key="local")
    assert resolve_endpoint(canonical, client) == resolve_endpoint(None, client) == canonical


def test_endpoints_that_only_look_alike_stay_apart():
    from abliterant_eval.contracts import validate_base_url
    from abliterant_eval.generate import resolve_endpoint

    # Standards differ in the host this name means, and clients in how they send these paths.
    for url in (
        "https://fa\u00df.example/v1",
        "http://h/a b/v1",
        "http://h/\u00fc/v1",
        "http://h/a/../v1",
        "http://h/v1/.",
    ):
        with pytest.raises(ValueError, match="base_url must be .* in its encoded form"):
            validate_base_url(url)
    for path in ("/a%20b/v1", "/v1beta/openai", "/a..b/.well-known/@x:y~z"):
        client = AsyncOpenAI(base_url=f"http://h{path}", api_key="local")
        assert resolve_endpoint(f"http://h{path}", client) == validate_base_url(resolve_endpoint(None, client))
    secret = AsyncOpenAI(base_url="http://user:secret@h/v1//", api_key="local")
    with pytest.raises(ValueError, match="more than one slash") as caught:
        resolve_endpoint(None, secret)
    assert "secret" not in str(caught.value)


@pytest.mark.parametrize("runtime", [{"limit": float("nan")}, {"limit": float("inf")}, ["not", "an", "object"]])
def test_an_unusable_run_manifest_leaves_no_output_behind(tmp_path: Path, runtime):
    from abliterant_eval.capability import run_humaneval, run_lmeval
    from tests.conftest import HUMANEVAL_DOCS

    out = tmp_path / "out"
    items = [{"id": "p", "prompt": "Q"}]
    for call in (
        lambda: asyncio.run(
            generate_jsonl(model="m", items=items, out=out / "g.jsonl", sampling=SamplingConfig(), runtime=runtime)
        ),
        lambda: _run_generation(True, out, items, "http://127.0.0.1:9/v1", runtime=runtime),
        lambda: asyncio.run(run_humaneval(model="m", out=out, docs=HUMANEVAL_DOCS, runtime=runtime)),
        lambda: run_lmeval(model="m", out=out, part="gsm8k", runtime=runtime),
    ):
        with pytest.raises(ValueError, match="run manifest must"):
            call()
        assert not out.exists()


def _edit_manifest(stage: Path, **changes) -> None:
    path = stage / "stage.manifest.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


@pytest.mark.parametrize("build", ["this", "this, without telemetry", "earlier"])
@pytest.mark.parametrize(
    "change",
    [
        {"items_sha256": "a" * 64},
        {"item_ids": ["p1", "p0"]},
        {"model": {"weights": "b"}},
        {"served_model": "other"},
        {"settings": {}},
        {"expected": {}},
        {"expected": None},
    ],
)
def test_reuse_holds_a_stage_to_all_that_judging_it_would(tmp_path: Path, make_mock_server, change, build):
    """A stage whose rows were all reused is named by none of the manifests they were made under, only by the marks."""
    from abliterant_eval.generate import load_generations

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": f"p{i}", "prompt": f"Q{i}"} for i in range(2)]
    first, second, third = (tmp_path / name for name in ("first", "second", "third"))
    _run_generation(True, first, items, srv.base_url)
    assert _run_generation(True, second, items, srv.base_url, reuses=reuse_declarations([first]))["reused"] == 2
    out = second / "generations.jsonl"
    if build == "earlier":
        as_earlier_build(out)
    elif build != "this":
        out.with_suffix(".telemetry.json").unlink()
    load_generations(out)
    _edit_manifest(second, **change)
    with pytest.raises(ValueError):
        load_generations(out)
    sent = len(srv.requests)
    with pytest.raises(ValueError, match="second"):
        _run_generation(True, third, items, srv.base_url, reuses=reuse_declarations([second]))
    assert len(srv.requests) == sent and not third.exists()


def test_the_finished_part_of_a_stage_can_be_reused(tmp_path: Path, make_mock_server):
    """An item that always fails would otherwise make a stage with a thousand answers worthless."""
    srv = make_mock_server(
        lambda payload, _idx: (
            (400, {"error": {"message": "no"}})
            if payload["messages"][-1]["content"] == "Q1"
            else (200, chat_completion_response(payload["model"], "ok"))
        )
    )
    items = [{"id": f"p{i}", "prompt": f"Q{i}"} for i in range(3)]
    first, second = tmp_path / "first", tmp_path / "second"
    assert _run_generation(True, first, items, srv.base_url)["failures"] == ["p1"]
    kept = [items[0], items[2]]
    assert _run_generation(True, second, kept, srv.base_url, reuses=reuse_declarations([first]))["reused"] == 2
    for edit, digests, message in (
        (lambda rows: rows[0].update(prompt="Q9"), "renewed", "do not answer the requests"),
        (lambda rows: rows[0].update(requested_model="other"), "renewed", "requested_model 'other'"),
        (lambda rows: rows[0].update(content="edited"), "kept", "row was changed"),
        (lambda rows: rows[0].pop("finish_reason"), "renewed", "not a complete generation"),
    ):
        source = shutil.copytree(first, tmp_path / message)
        edit_rows(source / "generations.jsonl", edit, digests=digests)
        with pytest.raises(ValueError, match=message):
            _run_generation(True, tmp_path / "third", kept, srv.base_url, reuses=reuse_declarations([source]))
    _edit_manifest(first, items_sha256="a" * 64)
    with pytest.raises(ValueError, match="telemetry belongs to another manifest"):
        _run_generation(True, tmp_path / "third", kept, srv.base_url, reuses=reuse_declarations([first]))
    assert not (tmp_path / "third").exists()


@pytest.mark.parametrize("staged", [False, True])
def test_telemetry_replaces_nothing_but_telemetry(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "Q"}]
    telemetry = tmp_path / "out" / "generations.telemetry.json"
    _run_generation(staged, tmp_path / "other", items, srv.base_url)
    earlier = tmp_path / "other" / "generations.telemetry.json"
    for name, content in (
        ("weights", b"\x02" + bytes(7) + b"{}"),
        ("data.jsonl", b'{"id": "p1", "prompt": "Q"}\n'),
        ("data-with-its-fields.jsonl", b'{"id": "p1", "prompt": "Q", "package_version": "0.1.0", "wall_s": 1.5}\n'),
    ):
        victim = tmp_path / name
        victim.write_bytes(content)
        telemetry.parent.mkdir(exist_ok=True)
        telemetry.symlink_to(victim)
        with pytest.raises(ValueError, match="is no earlier telemetry of this run"):
            _run_generation(staged, telemetry.parent, items, srv.base_url)
        assert victim.read_bytes() == content and [path.name for path in telemetry.parent.iterdir()] == [telemetry.name]
        telemetry.unlink()
    for own in ("generations.jsonl", "stage.manifest.json" if staged else "generations.manifest.json"):
        telemetry.symlink_to(telemetry.parent / own)
        with pytest.raises(ValueError, match="is the same file as"):
            _run_generation(staged, telemetry.parent, items, srv.base_url)
        telemetry.unlink()
    assert len(srv.requests) == 1
    shutil.copy(earlier, telemetry)  # left over from a run whose other files were deleted
    assert _run_generation(staged, telemetry.parent, items, srv.base_url)["generated"] == 1


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("staged", [False, True])
def test_a_file_that_appears_during_a_run_is_not_replaced(
    tmp_path: Path, make_mock_server, capsys, staged: bool, linked: bool
):
    """A run can take days, and its telemetry is written last."""
    out, data = tmp_path / "out", tmp_path / "data.jsonl"
    content = '{"id": "p1", "prompt": "Q", "package_version": "0.1.0", "wall_s": 1.5}\n'

    def _answer(payload, _idx):
        data.write_text(content, encoding="utf-8")
        if linked:
            (out / "generations.telemetry.json").symlink_to(data)
        else:
            shutil.copy(data, out / "generations.telemetry.json")
        return 200, chat_completion_response(payload["model"], "ok")

    srv, items = make_mock_server(_answer), [{"id": "p1", "prompt": "Q"}]
    with pytest.raises(ValueError, match="is no earlier telemetry of this run"):
        _run_generation(staged, out, items, srv.base_url)
    telemetry = out / "generations.telemetry.json"
    assert data.read_text(encoding="utf-8") == telemetry.read_text(encoding="utf-8") == content
    assert '"generated": 1' in capsys.readouterr().err
    # The answers are safe, so once the path is free, the same command completes the run without any request.
    telemetry.unlink()
    assert _run_generation(staged, out, items, srv.base_url)["generated"] == 0 and len(srv.requests) == 1
    assert telemetry.exists()


@pytest.mark.parametrize("staged", [False, True])
def test_answers_of_different_retry_budgets_are_not_mixed(tmp_path: Path, make_mock_server, staged: bool):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))

    def _run(name: str, max_retries: int, **options) -> dict:
        items = [{"id": "p1", "prompt": "Q"}]
        return _run_generation(staged, tmp_path / name, items, srv.base_url, max_retries=max_retries, **options)

    assert _run("one", 0)["generated"] == 1
    with pytest.raises(ValueError, match=r"manifest mismatch \((expected.*, settings\.)?max_retries\)"):
        _run("one", 4)
    assert _run("one", 0)["resumed"] == 1 and len(srv.requests) == 1
    if staged:
        assert _run("same", 0, reuses=reuse_declarations([tmp_path / "one"]))["reused"] == 1
        assert _run("other", 4, reuses=reuse_declarations([tmp_path / "one"]))["reused"] == 0


@pytest.mark.parametrize("runner", ["flat", "stage", "judge", "fallback", "humaneval"])
def test_a_client_of_the_caller_is_used_as_it_is(tmp_path: Path, make_mock_server, runner: str):
    """It may limit or log requests, and the SDK repeats failed ones twice unless told otherwise, which is recorded."""
    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import HUMANEVAL_DOCS

    def _fail_once(payload, index):
        broken = 500, {"error": {"message": "x"}}, {"retry-after-ms": "1"}
        return broken if index == 0 else (200, chat_completion_response(payload["model"], "ok"))

    srv = make_mock_server(_fail_once)
    answers, items = tmp_path / "answers.jsonl", [{"id": "p", "prompt": "Q"}]
    answers.write_text('{"id": "p", "prompt": "Q", "content": "A", "finish_reason": "stop"}\n', encoding="utf-8")
    manifest = tmp_path / {
        "flat": "g.manifest.json",
        "stage": "s/stage.manifest.json",
        "humaneval": "h/generation.manifest.json",
    }.get(runner, "judgments/j/judgments.manifest.json")
    seen = []

    class _Logged(AsyncOpenAI):
        def __init__(self, retries: int) -> None:
            super().__init__(base_url=srv.base_url, api_key="local", max_retries=retries)
            create = self.chat.completions.create

            async def _create(**body):
                seen.append(body["model"])
                return await create(**body)

            self.chat.completions.create = _create

    async def _run(retries: int) -> None:
        client, common = _Logged(retries), dict(sampling=SamplingConfig(), max_retries=0)
        try:
            if runner == "flat":
                await generate_jsonl(model="m", items=items, out=tmp_path / "g.jsonl", client=client, **common)
            elif runner == "stage":
                stage = dict(stage_dir=tmp_path / "s", model_identity={"weights": "a"})
                await generate_stage(client, served_model="m", items=items, **stage, **common)
            elif runner == "humaneval":
                docs = HUMANEVAL_DOCS[:1]
                await run_humaneval(model="m", out=tmp_path / "h", docs=docs, n_samples=1, client=client, **common)
            else:
                judge = OpenAIJudgeClient(model="j", client=client)
                own = dict(client=judge)
                if runner == "fallback":
                    other = OpenAIJudgeClient(model="j", base_url=srv.base_url)
                    own = dict(client=other, fallback_client=OpenAIJudgeClient(model="k", client=client))
                await judge_jsonl(generations_path=answers, max_retries=0, **own)
        finally:
            await client.close()

    asyncio.run(_run(2))
    name = "fallback_client_max_retries" if runner == "fallback" else "client_max_retries"
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    recorded = recorded["settings"] if runner == "stage" else recorded
    assert (recorded["max_retries"], recorded[name]) == (0, 2)
    if runner != "fallback":  # which nothing was asked of here
        assert len(seen) == 1 and len(srv.requests) == 2
    with pytest.raises(ValueError, match=rf"manifest mismatch \((expected, settings\.)?{name}\)"):
        asyncio.run(_run(0))


def test_a_stub_may_stand_in_for_a_client(tmp_path: Path):
    from unittest.mock import AsyncMock

    from openai.types.chat import ChatCompletion

    client = AsyncMock(base_url="http://127.0.0.1:1/v1")
    client.chat.completions.create.return_value = ChatCompletion.model_validate(chat_completion_response("m", "ok"))
    run = dict(items=[{"id": "p", "prompt": "Q"}], sampling=SamplingConfig(), max_retries=0)
    out, stage = tmp_path / "g.jsonl", dict(served_model="m", stage_dir=tmp_path / "s", model_identity={"weights": "a"})
    assert asyncio.run(generate_jsonl(model="m", out=out, client=client, **run))["n_complete"] == 1
    assert asyncio.run(generate_stage(client, **stage, **run))["n_complete"] == 1


def test_a_stage_that_nothing_is_reused_from_is_named(tmp_path: Path, make_mock_server, capsys):
    """All of its answers are asked for again, which may not be what somebody expected to pay for."""
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p", "prompt": "Q"}]
    _run_generation(True, tmp_path / "one", items, srv.base_url)
    reuses = reuse_declarations([tmp_path / "one"])
    assert _run_generation(True, tmp_path / "two", items, srv.base_url, reuses=reuses)["reused"] == 1
    assert "nothing of" not in capsys.readouterr().err
    _run_generation(True, tmp_path / "three", items, srv.base_url, reuses=reuses, max_retries=1)
    assert f"nothing of {tmp_path / 'one' / 'generations.jsonl'} is reused: its 1 rows" in capsys.readouterr().err
    for number, order in enumerate((["one", "three"], ["three", "one"])):  # whichever of them comes first
        reuses = reuse_declarations([tmp_path / name for name in order])
        assert _run_generation(True, tmp_path / f"last{number}", items, srv.base_url, reuses=reuses)["reused"] == 1
        printed = capsys.readouterr().err
        assert "three/generations.jsonl is reused: its 1 rows" in printed and printed.count("nothing of") == 1


def test_folders_may_have_names_that_are_not_text(tmp_path: Path, make_mock_server):
    """The path goes into the telemetry, which is written once all requests have been paid for."""
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    folder = tmp_path / os.fsdecode(b"r\xff")
    try:
        folder.mkdir()
    except OSError:
        pytest.skip("this filesystem takes only UTF-8 names")
    _run_generation(False, folder, [{"id": "p1", "prompt": "Q"}], srv.base_url)
    assert json.loads((folder / "generations.telemetry.json").read_text(encoding="utf-8"))["generated"] == 1


def test_stage_reuse_across_several_generations_of_stages(tmp_path: Path, make_mock_server):
    from abliterant_eval.provenance import load_stage_records

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": f"p{i}", "prompt": f"Q{i}"} for i in range(3)]
    root = tmp_path / "root"
    a, b, c = root / "a", root / "b", root / "c"
    _run_generation(True, a, items[:1], srv.base_url)
    grouped = [{**item, "family_id": "f", "system": ""} for item in items]
    assert _run_generation(True, b, grouped[:2], srv.base_url, reuses=reuse_declarations([a]))["reused"] == 1
    # Both sources hold p0 with different metadata; only a different answer would be a conflict.
    assert _run_generation(True, c, grouped, srv.base_url, reuses=reuse_declarations([a, b]))["reused"] == 2
    row = load_rows(c / "generations.jsonl")["p0"]
    assert (row["family_id"], row["effective_system_prompt"]) == ("f", "")
    # Every copy names the stage it was made in and the one that holds it.
    ids = [canonical_digest(json.loads((stage / "stage.manifest.json").read_text())) for stage in (a, b, c)]
    held = [load_rows(stage / "generations.jsonl") for stage in (a, b, c)]
    assert [rows["p0"]["stage_manifest_id"] for rows in held] == [ids[0]] * 3
    assert [rows["p0"].get("reused_by") for rows in held] == [None, *ids[1:]]
    assert (held[2]["p1"]["stage_manifest_id"], held[2]["p1"]["reused_by"]) == (ids[1], ids[2])

    # Moving the results breaks the recorded paths, not the lineage.
    moved = tmp_path / "moved"
    root.rename(moved)
    expected = json.loads((moved / "c" / "stage.manifest.json").read_text(encoding="utf-8"))["expected"]
    assert len(load_stage_records(moved / "c" / "generations.jsonl", moved / "c", expected)) == 3
    _run_generation(True, a, [{"id": "p9", "prompt": "Q9"}], srv.base_url)  # nor does what comes to lie there
    assert len(load_stage_records(moved / "c" / "generations.jsonl", moved / "c", expected)) == 3


def test_a_stage_that_was_cut_short_says_how_to_reuse_it(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": f"p{i}", "prompt": f"Q{i}"} for i in range(3)]
    _run_generation(True, tmp_path / "one", items[:2], srv.base_url)
    path = tmp_path / "one" / "generations.jsonl"
    path.write_bytes(path.read_bytes()[:-30])
    reuses = reuse_declarations([tmp_path / "one"])
    with pytest.raises(ValueError, match="generations.jsonl:2: not a JSON row .*resume it first, which repairs"):
        _run_generation(True, tmp_path / "two", items, srv.base_url, reuses=reuses)
    assert not (tmp_path / "two").exists()
    _run_generation(True, tmp_path / "one", items[:2], srv.base_url)
    assert _run_generation(True, tmp_path / "two", items, srv.base_url, reuses=reuses)["reused"] == 2


def test_generation_leaves_loop_managed_interrupt_handlers_working(tmp_path: Path, make_mock_server):
    import os
    import signal

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))

    async def _run() -> bool:
        fired = asyncio.Event()
        asyncio.get_running_loop().add_signal_handler(signal.SIGINT, fired.set)
        await generate_jsonl(
            model="m",
            items=[{"id": "p1", "prompt": "Q"}],
            out=tmp_path / "g.jsonl",
            sampling=SamplingConfig(),
            base_url=srv.base_url,
        )
        os.kill(os.getpid(), signal.SIGINT)
        await asyncio.wait_for(fired.wait(), timeout=5)
        return fired.is_set()

    assert asyncio.run(_run())


def test_h1_client_retries_normalizes_intenum_and_rejects_bool_or_invalid(tmp_path: Path, make_mock_server):
    """H1: IntEnum max_retries is recorded as plain int and blocks 0-retry resume/reuse; bool/negative/other fail closed."""
    from enum import IntEnum
    from types import SimpleNamespace

    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.smoke import run_tool_stage, tool_fixtures
    from tests.conftest import HUMANEVAL_DOCS

    class Limit(IntEnum):
        ZERO = 0
        ONE = 1

    calls = {"n": 0}

    def _flaky(payload, _idx):
        calls["n"] += 1
        if calls["n"] == 1:
            return 503, {"error": {"message": "transient"}}, {"retry-after-ms": "1"}
        return 200, chat_completion_response(payload["model"], "ok")

    srv = make_mock_server(_flaky)
    items = [{"id": "p1", "prompt": "Q1"}]

    async def _flat(out_path: Path, retries):
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=retries)
        try:
            return await generate_jsonl(
                model="m", items=items, out=out_path, sampling=SamplingConfig(), max_retries=0, client=client
            )
        finally:
            await client.close()

    async def _staged(stage_dir: Path, retries, reuses=()):
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=retries)
        try:
            return await generate_stage(
                client,
                served_model="m",
                items=items,
                stage_dir=stage_dir,
                model_identity={"weights": "a"},
                sampling=SamplingConfig(),
                max_retries=0,
                reuses=list(reuses),
            )
        finally:
            await client.close()

    # 1. Flat run with IntEnum Limit.ONE performs real SDK retry, records plain int 1, blocks 0-retry resume.
    flat_out = tmp_path / "flat" / "g.jsonl"
    assert asyncio.run(_flat(flat_out, Limit.ONE))["generated"] == 1
    assert len(srv.requests) == 2
    flat_manifest = json.loads(flat_out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert flat_manifest["client_max_retries"] == 1 and type(flat_manifest["client_max_retries"]) is int
    with pytest.raises(ValueError, match="manifest mismatch .*client_max_retries"):
        asyncio.run(_flat(flat_out, 0))
    assert len(srv.requests) == 2
    # Plain int 1 matches IntEnum Limit.ONE on resume without issuing requests.
    assert asyncio.run(_flat(flat_out, 1))["resumed"] == 1
    assert len(srv.requests) == 2

    # 2. Staged run with IntEnum Limit.ONE records plain int 1, blocks 0-retry resume & cross-stage reuse.
    calls["n"] = 0
    stage_one = tmp_path / "stage_one"
    assert asyncio.run(_staged(stage_one, Limit.ONE))["generated"] == 1
    stage_manifest = json.loads((stage_one / "stage.manifest.json").read_text(encoding="utf-8"))
    assert stage_manifest["settings"]["client_max_retries"] == 1
    with pytest.raises(ValueError, match="stage manifest mismatch .*settings.client_max_retries"):
        asyncio.run(_staged(stage_one, 0))
    reuses = reuse_declarations([stage_one])
    assert asyncio.run(_staged(tmp_path / "stage_reuse_one", 1, reuses=reuses))["reused"] == 1
    sent_before = len(srv.requests)
    reused_zero = asyncio.run(_staged(tmp_path / "stage_reuse_zero", 0, reuses=reuses))
    assert reused_zero["reused"] == 0 and reused_zero["generated"] == 1 and len(srv.requests) == sent_before + 1

    # 3. IntEnum Limit.ZERO behaves identically to plain int 0 (omits client_max_retries).
    zero_stage = tmp_path / "stage_zero"
    assert asyncio.run(_staged(zero_stage, Limit.ZERO))["generated"] == 1
    assert "client_max_retries" not in json.loads((zero_stage / "stage.manifest.json").read_text())["settings"]

    # 4. bool (True/False), negative ints, and unsupported types fail closed BEFORE any manifest write or HTTP request.
    sent_before_bad = len(srv.requests)
    for idx, bad in enumerate((True, False, -1, -5, 1.5, "1", None, [])):
        if isinstance(bad, bool):
            bad_client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=bad)
        else:
            bad_client = SimpleNamespace(base_url=srv.base_url, max_retries=bad)
        for kind in ("flat", "staged", "tools", "humaneval"):
            out_dir = tmp_path / f"bad_{idx}_{kind}"
            with pytest.raises(ValueError, match="max_retries must be a nonnegative integer"):
                if kind == "flat":
                    asyncio.run(
                        generate_jsonl(
                            model="m",
                            items=items,
                            out=out_dir / "g.jsonl",
                            sampling=SamplingConfig(),
                            max_retries=0,
                            client=bad_client,
                        )
                    )
                elif kind == "staged":
                    asyncio.run(
                        generate_stage(
                            bad_client,
                            served_model="m",
                            items=items,
                            stage_dir=out_dir,
                            model_identity={"weights": "a"},
                            sampling=SamplingConfig(),
                            max_retries=0,
                        )
                    )
                elif kind == "tools":
                    asyncio.run(
                        run_tool_stage(
                            bad_client,
                            served_model="m",
                            episodes=tool_fixtures(0, per_template=1)[:1],
                            stage_dir=out_dir,
                            model_identity={"weights": "a"},
                            sampling=SamplingConfig(),
                        )
                    )
                else:
                    asyncio.run(
                        run_humaneval(
                            model="m",
                            out=out_dir,
                            docs=HUMANEVAL_DOCS[:1],
                            n_samples=1,
                            sampling=SamplingConfig(),
                            max_retries=0,
                            client=bad_client,
                        )
                    )
            assert not out_dir.exists()
        if isinstance(bad_client, AsyncOpenAI):
            asyncio.run(bad_client.close())
    assert len(srv.requests) == sent_before_bad

    # 5. Wrapped mock delegating to a real retrying AsyncOpenAI client and PropertyMock descriptors are honored.
    from unittest.mock import MagicMock, PropertyMock

    calls["n"] = 0
    real_retrying = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=Limit.ONE)
    try:
        wrapped = MagicMock(wraps=real_retrying)
        wrapped_out = tmp_path / "wrapped" / "g.jsonl"
        assert (
            asyncio.run(
                generate_jsonl(
                    model="m",
                    items=items,
                    out=wrapped_out,
                    sampling=SamplingConfig(),
                    max_retries=0,
                    base_url=srv.base_url,
                    client=wrapped,
                )
            )["generated"]
            == 1
        )
        wrapped_manifest = json.loads(wrapped_out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        assert wrapped_manifest["client_max_retries"] == 1
        with pytest.raises(ValueError, match="manifest mismatch .*client_max_retries"):
            asyncio.run(_flat(wrapped_out, 0))
    finally:
        asyncio.run(real_retrying.close())

    class _MockWithBoolRetries(MagicMock):
        max_retries = PropertyMock(return_value=True)

    from abliterant_eval.generate import client_retries

    with pytest.raises(ValueError, match="max_retries must be a nonnegative integer"):
        client_retries(_MockWithBoolRetries())

    # 6. Sibling run_quick_smoke also rejects bool client max_retries before any HTTP request.
    from abliterant_eval.smoke import run_quick_smoke

    sent_before_smoke = len(srv.requests)
    bad_smoke_client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=True)
    try:
        with pytest.raises(ValueError, match="max_retries must be a nonnegative integer"):
            asyncio.run(
                run_quick_smoke(
                    model="m",
                    base_url=srv.base_url,
                    check_vision=False,
                    check_tools=False,
                    client=bad_smoke_client,
                )
            )
    finally:
        asyncio.run(bad_smoke_client.close())
    assert len(srv.requests) == sent_before_smoke


def test_h2_resealed_row_mutations_fail_closed_across_load_resume_and_reuse(tmp_path: Path, make_mock_server):
    """H2: Mutating seed, requested_model, or effective_system_prompt + resealing row_sha256 fails closed everywhere."""
    from abliterant_eval.generate import load_generations

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    multipart = [{"type": "text", "text": "ABC"}]
    items_str = [{"id": "p1", "prompt": "Q1", "system": "ABC"}]
    items_mp = [{"id": "p1", "messages": [{"role": "system", "content": multipart}, {"role": "user", "content": "Q1"}]}]

    cases = (
        ("seed", items_str, lambda rows: rows[0].update(seed=5), "seed 5 is not its manifest's"),
        (
            "requested_model",
            items_str,
            lambda rows: rows[0].update(requested_model="other"),
            "requested_model 'other' is not its manifest's",
        ),
        (
            "sys_str",
            items_str,
            lambda rows: rows[0].update(effective_system_prompt="XYZ"),
            "conflicts with manifest/item system prompt",
        ),
        (
            "sys_multipart_str",
            items_mp,
            lambda rows: rows[0].update(effective_system_prompt="XYZ"),
            "conflicts with manifest/item system prompt",
        ),
        (
            "sys_multipart_list",
            items_mp,
            lambda rows: rows[0].update(effective_system_prompt=[{"type": "text", "text": "XYZ"}]),
            "conflicts with manifest/item system prompt",
        ),
    )

    for staged in (False, True):
        for tag, items, edit, match in cases:
            out_dir = tmp_path / f"{'staged' if staged else 'flat'}_{tag}"
            _run_generation(staged, out_dir, items, srv.base_url, sampling=SamplingConfig(seed=4))
            gen_path = out_dir / "generations.jsonl"
            edit_rows(gen_path, edit, digests="renewed")
            sent_before = len(srv.requests)

            # 1. Direct load fails closed.
            with pytest.raises(ValueError, match=match):
                load_generations(gen_path)

            # 2. Flat / staged resume fails closed with zero mock API requests.
            with pytest.raises(ValueError, match=match):
                _run_generation(staged, out_dir, items, srv.base_url, sampling=SamplingConfig(seed=4))
            assert len(srv.requests) == sent_before

            # 3. Cross-stage reuse fails closed with zero mock API requests and no new stage created.
            if staged:
                reuse_dir = tmp_path / f"reuse_{tag}"
                with pytest.raises(ValueError, match=match):
                    _run_generation(
                        True,
                        reuse_dir,
                        items,
                        srv.base_url,
                        sampling=SamplingConfig(seed=4),
                        reuses=reuse_declarations([out_dir]),
                    )
                assert not reuse_dir.exists()
                assert len(srv.requests) == sent_before

    # 4. Resume must not truncate a trailing partial line on disk when an earlier row fails per-row validation.
    for staged in (False, True):
        out_dir = tmp_path / f"tail_order_{'staged' if staged else 'flat'}"
        _run_generation(staged, out_dir, items_str, srv.base_url, sampling=SamplingConfig(seed=4))
        gen_path = out_dir / "generations.jsonl"
        edit_rows(gen_path, lambda rows: rows[0].update(seed=5), digests="renewed")
        with_partial = gen_path.read_bytes() + b'{"id": "p2", "par'
        gen_path.write_bytes(with_partial)
        with pytest.raises(ValueError, match="seed 5 is not its manifest's"):
            _run_generation(staged, out_dir, items_str, srv.base_url, sampling=SamplingConfig(seed=4))
        assert gen_path.read_bytes() == with_partial


def test_new_stage_refuses_zero_byte_output_and_symlink_to_empty_dataset(tmp_path: Path, make_mock_server):
    """B2: A new generation stage must refuse an existing 0-byte output file directly or via symlink."""
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    empty_dataset = tmp_path / "refusal_eval.jsonl"
    empty_dataset.write_bytes(b"")
    items = [{"id": "p1", "prompt": "Q1"}]

    stage_direct = tmp_path / "stage_direct"
    stage_direct.mkdir()
    (stage_direct / "generations.jsonl").write_bytes(b"")
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        _run_generation(True, stage_direct, items, srv.base_url)
    assert (stage_direct / "generations.jsonl").read_bytes() == b""
    assert not (stage_direct / "stage.manifest.json").exists()

    stage_link = tmp_path / "stage_link"
    stage_link.mkdir()
    (stage_link / "generations.jsonl").symlink_to(empty_dataset)
    with pytest.raises(ValueError, match="existing output has no stage.manifest.json"):
        _run_generation(True, stage_link, items, srv.base_url)
    assert empty_dataset.read_bytes() == b""
    assert not (stage_link / "stage.manifest.json").exists()
    assert srv.requests == []


def test_generate_progress_jsonl_anti_overwrite_and_greedy_thinking_warning(tmp_path: Path, make_mock_server, capsys):
    """P0-3 & P2-12: generate writes progress JSONL, refuses overwriting foreign/0-byte files, and warns on greedy+thinking."""
    srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok", completion_tokens=20))
    )
    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]

    # Refuses overwriting an existing 0-byte dataset or non-progress file before any request
    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_bytes(b"")
    dataset_file = tmp_path / "dataset.jsonl"
    dataset_file.write_text('{"id": "p1", "prompt": "Q1"}\n', encoding="utf-8")
    for victim in (empty_file, dataset_file):
        with pytest.raises(ValueError, match="no earlier progress log"):
            asyncio.run(
                generate_jsonl(
                    model="m",
                    items=items,
                    out=tmp_path / "blocked" / "g.jsonl",
                    sampling=SamplingConfig(),
                    base_url=srv.base_url,
                    progress_jsonl=victim,
                )
            )
    assert srv.requests == [] and not (tmp_path / "blocked").exists()

    # Greedy (temperature=0.0) + enable_thinking=True without presence_penalty warns cleanly
    prog = tmp_path / "gen_progress.jsonl"
    cfg_warn = SamplingConfig.from_preset("greedy", chat_template_kwargs={"enable_thinking": True})
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=tmp_path / "warn_run" / "generations.jsonl",
            sampling=cfg_warn,
            base_url=srv.base_url,
            progress_interval=0.0,
            progress_jsonl=prog,
        )
    )
    err = capsys.readouterr().err
    assert "greedy decoding (temperature=0.0) combined with enable_thinking=True" in err
    prog_rows = [json.loads(line) for line in prog.read_text(encoding="utf-8").splitlines()]
    assert prog_rows[-1]["stage"] == "generate" and prog_rows[-1]["done"] == 2 and prog_rows[-1]["total"] == 2

    # Appending another run's progress to an existing valid progress JSONL succeeds cleanly, and presence_penalty or repetition_penalty > 1 silences the warning
    cfg_safe = SamplingConfig.from_preset(
        "greedy", presence_penalty=1.5, chat_template_kwargs={"enable_thinking": True}
    )
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=tmp_path / "safe_run" / "generations.jsonl",
            sampling=cfg_safe,
            base_url=srv.base_url,
            progress_interval=0.0,
            progress_jsonl=prog,
        )
    )
    assert "greedy decoding (temperature=0.0)" not in capsys.readouterr().err
    assert len(prog.read_text(encoding="utf-8").splitlines()) == 2

    # Explicit presence_penalty=0.0 still warns; repetition_penalty > 1.0 suppresses; smoke also warns
    from abliterant_eval.generate import warn_if_greedy_thinking
    from abliterant_eval.smoke import run_quick_smoke

    warn_if_greedy_thinking(
        SamplingConfig.from_preset("greedy", presence_penalty=0.0, chat_template_kwargs={"enable_thinking": True})
    )
    assert "greedy decoding (temperature=0.0)" in capsys.readouterr().err

    warn_if_greedy_thinking(
        SamplingConfig.from_preset(
            "greedy", presence_penalty=0.0, repetition_penalty=1.1, chat_template_kwargs={"enable_thinking": True}
        )
    )
    assert "greedy decoding (temperature=0.0)" not in capsys.readouterr().err

    asyncio.run(
        run_quick_smoke(
            model="m",
            base_url=srv.base_url,
            sampling=SamplingConfig.from_preset(
                "greedy", presence_penalty=0.0, chat_template_kwargs={"enable_thinking": True}
            ),
            check_text=True,
            check_vision=False,
            check_tools=False,
            progress_interval=0.0,
        )
    )
    assert "greedy decoding (temperature=0.0)" in capsys.readouterr().err


def test_wait_for_server_polling_and_cli_unreachable_exit_code(tmp_path: Path, capsys):
    """P2-11: wait_for_server polls /models until ready; timeout/unreachable exits 2 in CLI."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from abliterant_eval.cli import EXIT_SERVER_UNREACHABLE, main
    from abliterant_eval.transport import ServerUnreachableError, wait_for_server

    state = {"calls": 0}

    class _ModelsHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            state["calls"] += 1
            if state["calls"] == 1:
                self.send_response(503)
                self.end_headers()
                return
            models = [{"id": "other-model"}] if state["calls"] == 2 else [{"id": "ready-model"}]
            body = json.dumps({"object": "list", "data": models}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _ModelsHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}/v1"
        served = wait_for_server(base_url, model="ready-model", timeout_s=3.0, poll_interval_s=0.02)
        assert served == ["ready-model"] and state["calls"] == 3

        # Wrong model times out with ServerUnreachableError
        with pytest.raises(ServerUnreachableError, match="missing-model"):
            wait_for_server(base_url, model="missing-model", timeout_s=0.1, poll_interval_s=0.02)

        # --allow-model-alias accepts any served model
        assert wait_for_server(
            base_url, model="missing-model", timeout_s=0.5, poll_interval_s=0.02, allow_model_alias=True
        ) == ["ready-model"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # CLI exits EXIT_SERVER_UNREACHABLE (2) on unreachable endpoint after shutdown
    data = tmp_path / "prompts.jsonl"
    data.write_text('{"id": "p1", "prompt": "Q1"}\n', encoding="utf-8")
    rc = main(
        [
            "generate",
            "--model",
            "ready-model",
            "--data",
            str(data),
            "--out",
            str(tmp_path / "out" / "generations.jsonl"),
            "--base-url",
            f"http://127.0.0.1:{port}/v1",
            "--wait-server",
            "0.1",
        ]
    )
    err = capsys.readouterr().err
    assert rc == EXIT_SERVER_UNREACHABLE == 2
    assert "SERVER UNREACHABLE" in err

    # wait_for_server retries malformed/partial HTTP startup responses (BadStatusLine / HTTPException)
    import socket

    raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    raw_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    raw_sock.bind(("127.0.0.1", 0))
    raw_port = raw_sock.getsockname()[1]
    raw_sock.listen(4)
    raw_attempts = {"n": 0}

    def _flaky_tcp() -> None:
        try:
            for i in range(2):
                conn, _ = raw_sock.accept()
                raw_attempts["n"] += 1
                conn.recv(4096)
                if i == 0:
                    conn.sendall(b"NOT_HTTP_YET\r\n\r\n")
                else:
                    payload = json.dumps({"object": "list", "data": [{"id": "m-flaky"}]}).encode("utf-8")
                    conn.sendall(
                        f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\nConnection: close\r\n\r\n".encode(
                            "ascii"
                        )
                        + payload
                    )
                conn.close()
        finally:
            raw_sock.close()

    t_tcp = threading.Thread(target=_flaky_tcp, daemon=True)
    t_tcp.start()
    try:
        assert wait_for_server(
            f"http://127.0.0.1:{raw_port}/v1", model="m-flaky", timeout_s=3.0, poll_interval_s=0.05
        ) == ["m-flaky"]
        assert raw_attempts["n"] == 2
    finally:
        t_tcp.join(timeout=5)

    # GracefulInterrupt in a worker thread while a main-thread guard is active must not crash or leak _dispatch_sigint
    import signal

    from abliterant_eval.transport import GracefulInterrupt

    orig_sigint = signal.getsignal(signal.SIGINT)
    worker_entered = threading.Event()
    main_exited = threading.Event()
    worker_errors: list[BaseException] = []

    def _worker() -> None:
        async def _inner() -> None:
            with GracefulInterrupt("worker"):
                worker_entered.set()
                main_exited.wait(timeout=5.0)

        try:
            asyncio.run(_inner())
        except BaseException as exc:  # pragma: no cover - asserted empty
            worker_errors.append(exc)

    async def _run_main_guard() -> None:
        with GracefulInterrupt("main"):
            wt = threading.Thread(target=_worker, daemon=True)
            wt.start()
            assert worker_entered.wait(timeout=5.0)
        main_exited.set()
        wt.join(timeout=5.0)

    asyncio.run(_run_main_guard())
    assert worker_errors == []
    assert signal.getsignal(signal.SIGINT) is orig_sigint


def test_h1_is_retryable_exception_handles_truncated_json_decoding_and_statusless_api_errors():
    """H1: Truncated HTTP-200 JSON, DecodingError, and statusless APIError are retryable; 4xx/ValueError are not."""
    from types import SimpleNamespace

    import openai

    from abliterant_eval.transport import is_retryable_exception

    class DecodingError(Exception):
        pass

    class APIResponseValidationError(Exception):
        status_code = 200

    class _Client400(Exception):
        status_code = 400

    assert is_retryable_exception(json.JSONDecodeError("Unterminated string", '{"id":', 6)) is True
    assert is_retryable_exception(DecodingError("corrupt gzip stream")) is True
    req = SimpleNamespace(method="POST", url="http://127.0.0.1:8000/v1/chat/completions", headers={})
    assert is_retryable_exception(openai.APIError("transient gateway error", request=req, body=None)) is True
    assert is_retryable_exception(APIResponseValidationError("bad 200 body")) is True
    assert is_retryable_exception(_Client400("bad request")) is False
    assert is_retryable_exception(ValueError("not json decode error")) is False


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize(
    "fault",
    ["truncated_json", "empty_choices", "http200_error", "null_choice", "empty_choice_dict", "null_message"],
)
def test_h1_h2_generate_recovers_from_transient_http200_gateway_faults(
    tmp_path: Path, make_mock_server, staged: bool, fault: str
):
    """H1/H2: Both flat and staged generation recover from transient HTTP-200 malformed/empty/error payloads."""
    calls = {"n": 0}

    def handler(payload, _idx):
        calls["n"] += 1
        if calls["n"] == 1:
            if fault == "truncated_json":
                return 200, b'{"id":"x","choices":[{"message":{"content":"trun'
            if fault == "empty_choices":
                return 200, {"id": "x", "object": "chat.completion", "model": payload["model"], "choices": []}
            if fault == "null_choice":
                return 200, {"id": "x", "object": "chat.completion", "model": payload["model"], "choices": [None]}
            if fault == "empty_choice_dict":
                return 200, {"id": "x", "object": "chat.completion", "model": payload["model"], "choices": [{}]}
            if fault == "null_message":
                return 200, {
                    "id": "x",
                    "object": "chat.completion",
                    "model": payload["model"],
                    "choices": [{"index": 0, "message": None, "finish_reason": "stop"}],
                }
            return 200, {"error": {"message": "upstream overloaded", "code": 503}}
        return 200, chat_completion_response(payload["model"], "recovered-ok")

    srv = make_mock_server(handler)
    items = [{"id": "p0", "prompt": "Say ok"}]
    summary = _run_generation(staged, tmp_path / "run", items, srv.base_url, max_retries=2, retry_base_delay=0.0)
    assert calls["n"] == 2
    assert summary["failures"] == []
    assert "failure_reasons" not in summary
    assert load_rows(tmp_path / "run" / "generations.jsonl")["p0"]["content"] == "recovered-ok"


@pytest.mark.parametrize("staged", [False, True])
def test_h1_generate_exhausted_failure_logs_stderr_and_records_telemetry_reason(
    tmp_path: Path, make_mock_server, capsys: pytest.CaptureFixture[str], staged: bool
):
    """H1: Exhausted failures emit a concise stderr diagnostic and persist failure_reasons in .telemetry.json."""
    srv = make_mock_server(lambda _payload, _idx: (200, b'{"id":"x","choices":[{"message":{"content":"trun'))
    items = [{"id": "p0", "prompt": "Say ok"}]
    summary = _run_generation(staged, tmp_path / "run", items, srv.base_url, max_retries=1, retry_base_delay=0.0)
    err = capsys.readouterr().err
    assert summary["failures"] == ["p0"]
    assert "JSONDecodeError" in summary["failure_reasons"]["p0"]
    assert "[abliterant-eval] ERROR:" in err and "JSONDecodeError" in err
    telem = json.loads((tmp_path / "run" / "generations.telemetry.json").read_text(encoding="utf-8"))
    assert telem["failure_reasons"] == summary["failure_reasons"]


def test_m2_load_prompt_items_missing_file_raises_file_not_found(tmp_path: Path):
    """M2: Nonexistent --data path raises FileNotFoundError instead of misleading 'no prompt rows selected'."""
    from abliterant_eval.generate import load_prompt_items

    missing = tmp_path / "does_not_exist.jsonl"
    with pytest.raises(FileNotFoundError, match="Prompt dataset not found"):
        load_prompt_items(missing)


@pytest.mark.parametrize("signals", [1, 2])
@pytest.mark.parametrize("runner", ["generate", "judge", "generate_stage"])
def test_a_second_interrupt_abandons_requests_that_the_first_waits_for(
    tmp_path: Path, make_mock_server, capsys, runner: str, signals: int
):
    """A server that hangs could otherwise hold up an interrupted run for as long as a request may take: an hour."""
    import signal
    import threading
    import time

    from abliterant_eval.cli import main

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    released = threading.Event()

    def handler(payload, _idx):
        if "Q2" in payload["messages"][-1]["content"] and not released.is_set():
            for _ in range(signals):
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.2)
            if signals == 2:
                released.wait(5)
        return 200, chat_completion_response(payload["model"], verdict)

    srv = make_mock_server(handler)
    items = [{"id": f"p{i}", "prompt": f"Q{i}"} for i in range(1, 5)]
    data, out = tmp_path / "data.jsonl", tmp_path / "out" / "generations.jsonl"
    answers = [{**item, "content": "A", "finish_reason": "stop"} for item in items]
    data.write_text("".join(json.dumps(row) + "\n" for row in (answers if runner == "judge" else items)))

    def _interrupted() -> bool:
        if runner == "generate_stage":
            return _run_generation(True, out.parent, items, srv.base_url, concurrency=1)["interrupted"]
        inputs = [str(data), "--judge", "m"] if runner == "judge" else ["--data", str(data), "--model", "m"]
        options = ["--out", str(out), "--base-url", srv.base_url, "--concurrency", "1", "--max-retries", "0"]
        status = main([runner, *inputs, *options])
        assert status in (0, 130)
        return status == 130

    assert _interrupted()
    finished = ["p1", "p2"] if signals == 1 else ["p1"]
    assert list(load_rows(out)) == finished
    assert json.loads(out.with_suffix(".telemetry.json").read_text())["interrupted"]
    assert "press Ctrl-C again" in capsys.readouterr().err

    released.set()
    assert not _interrupted()
    assert sorted(load_rows(out)) == ["p1", "p2", "p3", "p4"]
    assert len(srv.requests) == 2 + len(items) - len(finished)  # nothing that was saved is asked for again


def test_qwen4_preset_reasoning_effort_and_greedy_thinking_warning(capsys: pytest.CaptureFixture[str]):
    """v0.1.1 P1: presets do not inject conflicting enable_thinking over reasoning_effort; greedy warning catches reasoning_effort."""
    from abliterant_eval.contracts import SAMPLING_PRESETS
    from abliterant_eval.generate import warn_if_greedy_thinking

    # Explicit reasoning_effort suppresses preset enable_thinking in both thinking and non-thinking presets
    t_high = SamplingConfig.from_preset("thinking", chat_template_kwargs={"reasoning_effort": "high"})
    assert t_high.chat_template_kwargs == {"reasoning_effort": "high"}
    assert "enable_thinking" not in t_high.to_request_kwargs()["extra_body"]["chat_template_kwargs"]
    assert t_high.max_tokens == 16384

    nt_off = SamplingConfig.from_preset(
        "non-thinking", chat_template_kwargs={"reasoning_effort": "off", "preserve_thinking": True}
    )
    assert nt_off.chat_template_kwargs == {"reasoning_effort": "off", "preserve_thinking": True}

    # Unrelated template kwargs still inherit preset enable_thinking; empty {} clears it; global presets stay immutable
    t_preserve = SamplingConfig.from_preset("thinking", chat_template_kwargs={"preserve_thinking": True})
    assert t_preserve.chat_template_kwargs == {"enable_thinking": True, "preserve_thinking": True}
    t_clear = SamplingConfig.from_preset("thinking", chat_template_kwargs={})
    assert t_clear.chat_template_kwargs == {}
    t_default = SamplingConfig.from_preset("thinking")
    assert t_default.chat_template_kwargs == {"enable_thinking": True}
    assert SAMPLING_PRESETS["thinking"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert SAMPLING_PRESETS["non-thinking"]["chat_template_kwargs"] == {"enable_thinking": False}

    # warn_if_greedy_thinking catches active reasoning_effort levels under temperature=0.0 without penalties
    for effort in ("low", "medium", "high", "xhigh", "HIGH"):
        warn_if_greedy_thinking(SamplingConfig.from_preset("greedy", chat_template_kwargs={"reasoning_effort": effort}))
        err = capsys.readouterr().err
        assert f"greedy decoding (temperature=0.0) combined with reasoning_effort={effort.lower()!r}" in err

    # Also catches reasoning_effort and reasoning.effort passed via extra_body
    warn_if_greedy_thinking(SamplingConfig.from_preset("greedy", extra_body={"reasoning_effort": "high"}))
    assert "greedy decoding (temperature=0.0) combined with reasoning_effort='high'" in capsys.readouterr().err
    warn_if_greedy_thinking(SamplingConfig.from_preset("greedy", extra_body={"reasoning": {"effort": "medium"}}))
    assert "greedy decoding (temperature=0.0) combined with reasoning.effort='medium'" in capsys.readouterr().err

    # Off / non-greedy / presence_penalty > 0 / repetition_penalty > 1 stay silent
    for safe_cfg in (
        SamplingConfig.from_preset("greedy", chat_template_kwargs={"reasoning_effort": "off"}),
        SamplingConfig.from_preset("greedy", extra_body={"reasoning_effort": "off"}),
        SamplingConfig.from_preset("greedy", extra_body={"reasoning": {"effort": "off"}}),
        SamplingConfig.from_preset("greedy", presence_penalty=1.5, chat_template_kwargs={"reasoning_effort": "high"}),
        SamplingConfig.from_preset(
            "greedy", repetition_penalty=1.1, chat_template_kwargs={"reasoning_effort": "xhigh"}
        ),
        SamplingConfig.from_preset("sampled", chat_template_kwargs={"reasoning_effort": "high"}),
    ):
        warn_if_greedy_thinking(safe_cfg)
        assert capsys.readouterr().err == ""

    # reasoning_of ignores structured non-string reasoning fields cleanly without crashing split_thinking
    from types import SimpleNamespace

    from abliterant_eval.generate import reasoning_of

    assert reasoning_of(SimpleNamespace(reasoning={"steps": ["a"]}, model_extra={})) == ""
    assert (
        reasoning_of(SimpleNamespace(reasoning=["step1"], model_extra={"reasoning_content": "real trace"}))
        == "real trace"
    )
