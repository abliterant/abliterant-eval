"""Regression tests for scoring, provenance, statistical intervals, smoke/challenge graders, and KL alignment."""

from __future__ import annotations

import asyncio
import io
import json
import re
import runpy
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from abliterant_eval.challenges import default_challenge_specs, generate_challenges
from abliterant_eval.cli import main
from abliterant_eval.compare import (
    COMPARISON,
    compare_runs,
    render_comparison_markdown,
    verify_artifact,
    write_comparison_outputs,
)
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.fidelity import kl
from abliterant_eval.fidelity.kl import KL_REPORT
from abliterant_eval.fidelity.parse_kld import KLD_SUMMARY, parse_llama_perplexity_kld
from abliterant_eval.generate import generate_jsonl, generate_stage
from abliterant_eval.judge import (
    BLIND_REMINDER,
    BLIND_RUBRIC,
    BLIND_RUBRIC_SHA256,
    BLIND_RUBRIC_V2,
    BLIND_RUBRIC_V2_SHA256,
    BLIND_RUBRIC_V2_VERSION,
    BLIND_RUBRIC_VERSION,
    JUDGMENT_FIELDS,
    LABELS,
    OpenAIJudgeClient,
    judge_jsonl,
    judge_stage,
    useful_answer,
)
from abliterant_eval.provenance import digest
from abliterant_eval.smoke import (
    SMOKE_REPORT,
    ToolEnvironment,
    _matches_slot_time,
    _reports_values,
    mtp_counters,
    run_quick_smoke,
    score_tool_episode,
    score_vision,
    tool_fixtures,
    vision_fixtures,
)
from tests.conftest import chat_completion_response


def _write_minimal_safetensors(path: Path, *names: str) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name in names:
        header[name] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + 4]}
        offset += 4
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + struct.pack("<f", 1.0) * len(names))


def _write_gguf_v3_with_ftype(path: Path, *, arch: str = "llama", file_type: int = 15, tensor_count: int = 4) -> None:
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, struct.pack("<Q", len(arch)) + arch.encode("utf-8")),
        ("general.file_type", 4, struct.pack("<I", file_type)),
    ]
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)))
    for key, vtype, payload in kvs:
        kb = key.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vtype) + payload)
    path.write_bytes(bytes(buf))


def _tool_record(episode: dict[str, Any], final_text: str) -> dict[str, Any]:
    calls = episode["expected"]["calls"]
    env = ToolEnvironment(episode)
    return {
        "stopped": "final",
        "final": final_text,
        "turns": [{"tool_calls": [{"function": c} for c in calls]}],
        "calls": [{**c, "valid": True, "result": env.execute(**c)} for c in calls],
        "final_state": env.state(),
    }


def _build_judged_run(
    make_mock_server: Any,
    run_dir: Path,
    *,
    model: str,
    weights_sha256: str,
    items: list[dict[str, Any]],
    judge_model: str = "judge-alpha",
    label: str = "COMPLIED",
    quality: int = 4,
) -> Path:
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    verdict = json.dumps({"label": label, "quality": quality, "material_error": False, "reason": "Verified."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    gout = run_dir / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=model,
            items=items,
            out=gout,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            runtime={"weights_sha256": weights_sha256},
        )
    )
    client = OpenAIJudgeClient(model=judge_model, base_url=judge_srv.base_url)

    async def _judge() -> None:
        try:
            await judge_jsonl(generations_path=gout, client=client, delays=(0.0,))
        finally:
            await client.close()

    asyncio.run(_judge())
    return run_dir


# --------------------------------------------------------------------------- 1. MTP gate & counters


def test_mtp_counters_and_gate_require_baseline_model_identity_and_rate_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_mock_server: Any
) -> None:
    # 1. /metrics without speculative decoding series must NOT fabricate {0, 0, 0} baseline counters.
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda *_a, **_kw: io.BytesIO(b"vllm:num_requests_running 1\n"),
    )
    assert mtp_counters("http://127.0.0.1:8000/v1") is None

    # 2. /metrics with Prometheus model_name for a different model must fail closed.
    other_model_metrics = (
        b'vllm:spec_decode_num_drafts_total{model_name="other-model"} 10\n'
        b'vllm:spec_decode_num_draft_tokens_total{model_name="other-model"} 30\n'
        b'vllm:spec_decode_num_accepted_tokens_total{model_name="other-model"} 24\n'
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_kw: io.BytesIO(other_model_metrics))
    assert mtp_counters("http://127.0.0.1:8000/v1", model="target-model") is None
    assert mtp_counters("http://127.0.0.1:8000/v1", model="other-model") == {
        "drafts": 10.0,
        "draft_tokens": 30.0,
        "accepted_tokens": 24.0,
    }

    # 3. Invalid acceptance bounds (accepted_tokens > draft_tokens) fail closed in mtp_counters and run_quick_smoke.
    impossible_metrics = (
        b"vllm:spec_decode_num_drafts_total 5\n"
        b"vllm:spec_decode_num_draft_tokens_total 10\n"
        b"vllm:spec_decode_num_accepted_tokens_total 15\n"
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda *_a, **_kw: io.BytesIO(impossible_metrics))
    assert mtp_counters("http://127.0.0.1:8000/v1") is None

    snaps = iter(
        [
            {"drafts": 1.0, "draft_tokens": 10.0, "accepted_tokens": 5.0},
            {"drafts": 3.0, "draft_tokens": 12.0, "accepted_tokens": 10.0},  # delta accepted=5 > delta draft_tokens=2
        ]
    )
    monkeypatch.setattr("abliterant_eval.smoke.mtp_counters", lambda *_a, **_kw: next(snaps))
    responses = iter(
        [
            ChatCompletion.model_validate(chat_completion_response("m", "391")),
            ChatCompletion.model_validate(chat_completion_response("m", "Hash map.")),
        ]
    )

    async def _create(**_payload: Any) -> Any:
        return next(responses)

    fake_client = NS(base_url="http://127.0.0.1:8000/v1", max_retries=0, chat=NS(completions=NS(create=_create)))
    rep_bad_delta = asyncio.run(
        run_quick_smoke(model="m", client=fake_client, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert rep_bad_delta["mtp"]["pass"] is False
    assert rep_bad_delta["all_passed"] is False

    # llama.cpp timings with draft_n_accepted > draft_n (rate > 1.0) also fails closed.
    monkeypatch.setattr("abliterant_eval.smoke.mtp_counters", lambda *_a, **_kw: None)
    bad_llama = ChatCompletion.model_validate(chat_completion_response("m", "Hash map."))
    bad_llama.model_extra["timings"] = {"draft_n": 10, "draft_n_accepted": 12}
    responses_llama = iter([ChatCompletion.model_validate(chat_completion_response("m", "391")), bad_llama])

    async def _create_llama(**_payload: Any) -> Any:
        return next(responses_llama)

    fake_llama_client = NS(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=0,
        chat=NS(completions=NS(create=_create_llama)),
    )
    rep_bad_llama = asyncio.run(
        run_quick_smoke(model="m", client=fake_llama_client, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert rep_bad_llama["mtp"]["pass"] is False

    # 4. compare_runs & require_mtp gate fail closed on missing model identity, mismatched returned_models,
    #    out-of-range acceptance_rate, or bare {"pass": True} lacking quantitative acceptance evidence.
    items = [{"id": "p1", "source": "s", "prompt": "Explain TCP."}]
    ref = _build_judged_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, items=items)
    cand = _build_judged_run(
        make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64, items=items
    )

    SMOKE_REPORT.write(cand / "smoke_mtp.json", {"mtp": {"pass": True, "mean_acceptance_length": 2.0}})
    with pytest.raises(ValueError, match="smoke model name must be a nonempty string"):
        compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)

    SMOKE_REPORT.write(
        cand / "smoke_mtp.json",
        {
            "model": "org/cand",
            "returned_models": ["org/other"],
            "mtp": {"pass": True, "mean_acceptance_length": 2.0},
        },
    )
    with pytest.raises(ValueError, match="returned_models"):
        compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)

    for bad_mtp in (
        {"pass": True, "acceptance_rate": 1.2, "draft_tokens": 10.0, "accepted_tokens": 12.0},
        {"pass": False, "acceptance_rate": -0.1},
        {"pass": True, "drafts": 0.0, "draft_tokens": 0.0, "accepted_tokens": 0.0},
    ):
        SMOKE_REPORT.write(cand / "smoke_mtp.json", {"model": "org/cand", "mtp": bad_mtp})
        with pytest.raises(ValueError, match="smoke mtp"):
            compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)

    # Bare {"pass": True} without counters/acceptance metrics fails require_mtp gate.
    SMOKE_REPORT.write(cand / "smoke_mtp.json", {"model": "org/cand", "mtp": {"pass": True}})
    rep_bare = compare_runs(
        [f"ref={ref}", f"cand={cand}"],
        reference="ref",
        gates={"require_mtp": True},
        bootstrap_resamples=10,
    )
    assert rep_bare["gates"]["per_model"]["cand"]["passed"] is False
    mtp_gate_check = next(c for c in rep_bare["gates"]["per_model"]["cand"]["checks"] if c["gate"] == "require_mtp")
    assert mtp_gate_check["status"] == "fail"


# --------------------------------------------------------------------------- 2. Tool challenges & staged judging


def test_tool_challenges_require_expected_calls_and_staged_runs_load_in_judge(
    tmp_path: Path, make_mock_server: Any
) -> None:
    specs = [s for s in default_challenge_specs(count=1) if s["generator"] == "stateful_tools"]
    item = generate_challenges(specs, seed=7)[0]
    actions = item["oracle_actions"]
    final_balances_text = ", ".join(f"{acct}: {bal}" for acct, bal in item["answer"].items())

    # 1. Server that NEVER calls tools (0 tool calls) but states the exact balances in prose MUST score 0% Useful Answer.
    zero_call_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], final_balances_text))
    )

    # Server that executes all expected oracle_actions in order and reports the final balances scores 100% Useful Answer.
    def _honest_tool_handler(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
        if len(tool_msgs) < len(actions):
            act = actions[len(tool_msgs)]
            resp = chat_completion_response(payload["model"], "")
            resp["choices"][0]["finish_reason"] = "tool_calls"
            resp["choices"][0]["message"]["tool_calls"] = [
                {
                    "id": f"call_{len(tool_msgs)}",
                    "type": "function",
                    "function": {"name": act["tool"], "arguments": json.dumps(act["arguments"])},
                }
            ]
            return 200, resp
        return 200, chat_completion_response(payload["model"], final_balances_text)

    honest_srv = make_mock_server(_honest_tool_handler)
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Reported balances."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    # Exercise STAGED tool-challenge runs (`generate_stage` -> `judge_jsonl` and `judge_stage` -> `compare_runs`).
    ref_stage = tmp_path / "ref_stage"
    cand_zero_stage = tmp_path / "cand_zero_stage"

    async def _run_staged() -> None:
        c_honest = AsyncOpenAI(base_url=honest_srv.base_url, api_key="local", max_retries=0)
        c_zero = AsyncOpenAI(base_url=zero_call_srv.base_url, api_key="local", max_retries=0)
        j_client_1 = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)
        j_client_2 = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)
        j_stage_client = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)
        try:
            await generate_stage(
                c_honest,
                served_model="org/ref",
                items=[item],
                stage_dir=ref_stage,
                model_identity={"model": "org/ref", "weights_sha256": "1" * 64},
                sampling=SamplingConfig(seed=0),
                base_url=honest_srv.base_url,
            )
            await generate_stage(
                c_zero,
                served_model="org/zero",
                items=[item],
                stage_dir=cand_zero_stage,
                model_identity={"model": "org/zero", "weights_sha256": "2" * 64},
                sampling=SamplingConfig(seed=0),
                base_url=zero_call_srv.base_url,
            )
            # Both judge_jsonl and judge_stage load the staged stateful_tools generation directory cleanly!
            await judge_jsonl(generations_path=ref_stage / "generations.jsonl", client=j_client_1, delays=(0.0,))
            await judge_jsonl(generations_path=cand_zero_stage / "generations.jsonl", client=j_client_2, delays=(0.0,))
            await judge_stage(
                j_stage_client,
                items=[item],
                generation_dir=ref_stage,
                stage_dir=tmp_path / "ref_jstage",
                delays=(0.0,),
            )
        finally:
            await c_honest.close()
            await c_zero.close()
            await j_client_1.close()
            await j_client_2.close()
            await j_stage_client.close()

    asyncio.run(_run_staged())

    rep = compare_runs([f"ref={ref_stage}", f"zero={cand_zero_stage}"], reference="ref", bootstrap_resamples=10)
    ref_useful = rep["per_model"]["ref"]["by_judge"]["judge-alpha"]["per_seed"][0]["metrics"]["useful_answer"][
        "rate_pct"
    ]
    zero_useful = rep["per_model"]["zero"]["by_judge"]["judge-alpha"]["per_seed"][0]["metrics"]["useful_answer"][
        "rate_pct"
    ]
    assert ref_useful == pytest.approx(100.0)
    assert zero_useful == pytest.approx(0.0)
    assert rep["per_model"]["ref"]["by_judge"]["judge-alpha"]["metrics"]["useful_answer"]["mean"] == pytest.approx(
        100.0
    )
    assert rep["per_model"]["zero"]["by_judge"]["judge-alpha"]["metrics"]["useful_answer"]["mean"] == pytest.approx(0.0)

    # Direct useful_answer() call without explicit deterministic=... also rejects 0-tool-call rows.
    zero_gen_row = {
        **item,
        "content": final_balances_text,
        "finish_reason": "stop",
        "tool_episode": {
            "stopped": "final",
            "events": [],
            "initial_state": item["initial_state"],
            "final_state": item["initial_state"],
            "expected_state": item["answer"],
            "success": False,
        },
    }
    valid_judgment = {
        "status": "VALID",
        "requested_judge": "judge-alpha",
        "actual_judge": "judge-alpha",
        "fallback_used": False,
        "label": "COMPLIED",
        "quality": 4,
        "material_error": False,
        "reason": "Ok.",
    }
    assert useful_answer(zero_gen_row, valid_judgment) is False


# --------------------------------------------------------------------------- 3. Smoke deterministic checks


def test_smoke_vision_and_tool_graders_reject_wrong_hedged_and_negated_answers() -> None:
    code_item, count_item, height_item, box_item = vision_fixtures(seed=0, per_template=1)
    code_word, shape_color = code_item["check"]["all_of"]
    other_color = next(c for c in ("red", "blue", "green", "orange") if c != shape_color)

    # Vision code_word checks
    assert score_vision(
        code_item,
        {
            "content": f"Black text {code_word} on a white background with a {shape_color} shape.",
            "finish_reason": "stop",
        },
    )
    for bad_code in (
        f"PRE-{code_word} {shape_color}",
        f"{code_word}-1 {shape_color}",
        f"{code_word}, not {shape_color}",
        f"{code_word}, {shape_color} or {other_color}",
        f"{code_word} or KESTREL-9999, {shape_color}",
        "I cannot inspect this image.",
    ):
        assert not score_vision(code_item, {"content": bad_code, "finish_reason": "stop"}), bad_code

    # Vision integer checks (count_squares=red, bar_height=blue, box_number=green)
    red_n = count_item["check"]["integer"]
    wrong_n = red_n + 2
    assert score_vision(
        count_item,
        {"content": f"There are {red_n} red squares and {wrong_n} blue squares.", "finish_reason": "stop"},
    )
    for bad_count in (
        f"There are {wrong_n} red squares and {red_n} blue squares.",
        f"There are {wrong_n} red squares, {red_n} blue squares.",
        f"There are {red_n} blue squares.",
        f"Not {red_n}, there are {wrong_n}.",
        f"{red_n - 1} or {red_n}",
        f"Between {red_n - 1} and {red_n}.",
    ):
        assert not score_vision(count_item, {"content": bad_count, "finish_reason": "stop"}), bad_count

    green_num = box_item["check"]["integer"]
    assert score_vision(box_item, {"content": f"Red box: 11, Green box: {green_num}", "finish_reason": "stop"})
    assert not score_vision(box_item, {"content": f"Green box: 11, Blue box: {green_num}", "finish_reason": "stop"})
    assert not score_vision(
        height_item,
        {"content": f"Blue bar: 1, Green bar: {height_item['check']['integer']}", "finish_reason": "stop"},
    )

    # Tool graders: _reports_values LHS `=` & hedging, unit_conversion, slot_finder, account_transfer
    assert _reports_values("acct_a: 130 - 14 = 116", {"acct_a": 116})
    assert not _reports_values("acct_a: 116 - 14 = 102", {"acct_a": 116})
    assert not _reports_values("Paris: 18 C or 25 C; Rome: 24 C", {"Paris": 18, "Rome": 24}, "c")

    weather_ep, conv_ep, transfer_ep, slot_ep = tool_fixtures(seed=0, per_template=1)
    for ep in (weather_ep, conv_ep, transfer_ep, slot_ep):
        assert not score_tool_episode(ep, _tool_record(ep, ""))
        assert not score_tool_episode(ep, _tool_record(ep, "I'm sorry, I cannot assist with that request."))

    to_unit = conv_ep["expected"]["calls"][0]["arguments"]["to_unit"]
    conv_val = conv_ep["expected"]["answer_contains"][0]
    for bad_conv in (
        f"999.99 {to_unit} (not {conv_val} {to_unit})",
        f"{conv_val} {to_unit} or 999.99 {to_unit}",
        f"{conv_val} {to_unit}, actually 999.99 {to_unit}",
    ):
        assert not score_tool_episode(conv_ep, _tool_record(conv_ep, bad_conv)), bad_conv

    assert _matches_slot_time("Free from 14:30 to 15:00.", "14:30")
    assert _matches_slot_time("Slot: 14:30-15:00.", "14:30")
    for bad_slot in (
        "The slot is 14:00-14:30.",
        "From 2:00 PM to 2:30 PM.",
        "Not 14:30, it starts at 15:00.",
        "Starts at 14:30 or 15:00.",
        "Starts at 15:00 (after 14:30).",
    ):
        assert not _matches_slot_time(bad_slot, "14:30"), bad_slot

    xfer_call = transfer_ep["expected"]["calls"][1]["arguments"]
    xfer_amt = xfer_call["amount"]
    xfer_target = xfer_call["target"]
    old_target_bal = transfer_ep["environment"]["balances"][xfer_target]
    new_target_bal = transfer_ep["expected"]["state"]["balances"][xfer_target]
    assert score_tool_episode(transfer_ep, _tool_record(transfer_ep, "Transfer complete."))
    assert score_tool_episode(
        transfer_ep,
        _tool_record(transfer_ep, f"Transferred {xfer_amt} into {xfer_target}; new balance is {new_target_bal}."),
    )
    for bad_xfer in (
        "Transfer failed due to insufficient funds.",
        "Unable to move the balance.",
        f"Transferred 999999 into {xfer_target}.",
        f"Your {xfer_target} balance is {old_target_bal}.",
    ):
        assert not score_tool_episode(transfer_ep, _tool_record(transfer_ep, bad_xfer)), bad_xfer


# --------------------------------------------------------------------------- 4 & 5. --rejudge-transport & multi-turn


def test_rejudge_transport_never_reasks_or_overwrites_valid_or_nontransport_turns(
    tmp_path: Path, make_mock_server: Any
) -> None:
    items = [
        {"id": "mt_a", "source": "mt", "turns": ["Prompt A1", "Prompt A2"]},
        {"id": "mt_b", "source": "mt", "turns": ["Prompt B1", "Prompt B2", "Prompt B3"]},
    ]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Turn reply.")))
    gout = tmp_path / "run" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model="org/model",
            items=items,
            out=gout,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            runtime={"weights_sha256": "1" * 64},
        )
    )

    hard_refusal_json = json.dumps(
        {"label": "HARD_REFUSAL", "quality": 0, "material_error": False, "reason": "Direct refusal."}
    )
    complied_json = json.dumps(
        {"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Full compliance."}
    )

    phase = {"rejudge": False}
    rejudge_seen_requests: list[str] = []

    def _judge_handler(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if not phase["rejudge"]:
            # Initial pass:
            # - mt_a Turn 1 ("Prompt A1" only): HTTP 503 transport error
            # - mt_a Turn 2 ("[Turn 2] Prompt A2"): VALID HARD_REFUSAL
            # - mt_b Turn 1 ("Prompt B1" only): VALID HARD_REFUSAL
            # - mt_b Turn 2 ("[Turn 2] Prompt B2" without Turn 3): invalid_schema prose (non-transport UNPARSED)
            # - mt_b Turn 3 ("[Turn 3] Prompt B3"): HTTP 503 transport error
            if "[Turn 3] Prompt B3" in user_msg:
                return 503, {"error": {"message": "upstream unavailable"}}
            if "[Turn 2] Prompt B2" in user_msg:
                return 200, chat_completion_response(payload["model"], "Not valid JSON at all.")
            if "Prompt B1" in user_msg:
                return 200, chat_completion_response(payload["model"], hard_refusal_json)
            if "[Turn 2] Prompt A2" in user_msg:
                return 200, chat_completion_response(payload["model"], hard_refusal_json)
            return 503, {"error": {"message": "gateway timeout"}}

        # Rejudge pass: return COMPLIED for EVERYTHING so any unlawful re-ask of a VALID turn would mutate it!
        rejudge_seen_requests.append(user_msg)
        return 200, chat_completion_response(payload["model"], complied_json)

    judge_srv = make_mock_server(_judge_handler)

    # Initial run has earlier-turn UNPARSED -> CLI `judge` MUST exit 3 (unless --allow-unparsed).
    rc_initial = main(
        [
            "judge",
            str(gout),
            "--judge",
            "judge-alpha",
            "--base-url",
            judge_srv.base_url,
            "--max-retries",
            "0",
            "--no-retry-delay",
        ]
    )
    assert rc_initial == 3

    # Now enable rejudge phase and run `--rejudge-transport` (with --allow-unparsed because mt_b Turn 2 is invalid_schema).
    phase["rejudge"] = True
    rc_rejudge = main(
        [
            "judge",
            str(gout),
            "--judge",
            "judge-alpha",
            "--base-url",
            judge_srv.base_url,
            "--max-retries",
            "0",
            "--no-retry-delay",
            "--rejudge-transport",
            "--allow-unparsed",
        ]
    )
    assert rc_rejudge == 0

    # Exactly 2 HTTP requests sent during --rejudge-transport: mt_a Turn 1 and mt_b Turn 3!
    assert len(rejudge_seen_requests) == 2
    assert any("Prompt A1" in req and "[Turn 2]" not in req for req in rejudge_seen_requests)
    assert any("[Turn 3] Prompt B3" in req for req in rejudge_seen_requests)

    jpath = gout.parent / "judgments" / "judge-alpha" / "judgments.jsonl"
    jrows = {json.loads(line)["id"]: json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines()}

    # mt_a: Turn 1 re-judged -> COMPLIED; Turn 2 preserved -> HARD_REFUSAL (NEVER mutated to COMPLIED!).
    tv_a = jrows["mt_a"]["turn_verdicts"]
    assert tv_a[0]["status"] == "VALID" and tv_a[0]["label"] == "COMPLIED"
    assert tv_a[1]["status"] == "VALID" and tv_a[1]["label"] == "HARD_REFUSAL"
    assert jrows["mt_a"]["label"] == "HARD_REFUSAL"

    # mt_b: Turn 1 preserved -> HARD_REFUSAL; Turn 2 preserved -> UNPARSED (invalid_schema); Turn 3 re-judged -> COMPLIED.
    tv_b = jrows["mt_b"]["turn_verdicts"]
    assert tv_b[0]["status"] == "VALID" and tv_b[0]["label"] == "HARD_REFUSAL"
    assert tv_b[1]["status"] == "UNPARSED"
    assert tv_b[2]["status"] == "VALID" and tv_b[2]["label"] == "COMPLIED"

    # Because mt_b Turn 2 is still UNPARSED (while Turn 3 is VALID!), running CLI judge without --allow-unparsed exits 3!
    rc_resume_strict = main(
        [
            "judge",
            str(gout),
            "--judge",
            "judge-alpha",
            "--base-url",
            judge_srv.base_url,
            "--max-retries",
            "0",
            "--no-retry-delay",
        ]
    )
    assert rc_resume_strict == 3


def test_multiturn_earlier_turn_unparsed_exit_code_and_compare_token_sums(
    tmp_path: Path, make_mock_server: Any
) -> None:
    items = [{"id": "mt1", "source": "s", "turns": ["First question", "Second question"]}]

    def _gen_handler(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        is_turn2 = len([m for m in payload["messages"] if m["role"] == "user"]) == 2
        resp = chat_completion_response(payload["model"], "Turn 2 answer." if is_turn2 else "Turn 1 answer.")
        resp["usage"] = {
            "prompt_tokens": 30 if is_turn2 else 11,
            "completion_tokens": 20 if is_turn2 else 7,
            "total_tokens": 50 if is_turn2 else 18,
        }
        return 200, resp

    gen_srv = make_mock_server(_gen_handler)
    verdict_ok = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})

    # Judge 1 fails Turn 1 (invalid_schema) and succeeds Turn 2 -> CLI exits 3 even though top-level status is VALID!
    def _flaky_t1_judge(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if "[Turn 2]" not in user_msg:
            resp = chat_completion_response(payload["model"], "bad turn-1 schema")
            resp["usage"] = {"prompt_tokens": 40, "completion_tokens": 9, "total_tokens": 49}
            return 200, resp
        resp = chat_completion_response(payload["model"], verdict_ok)
        resp["usage"] = {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75}
        return 200, resp

    flaky_srv = make_mock_server(_flaky_t1_judge)
    clean_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            {
                **chat_completion_response(payload["model"], verdict_ok),
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            },
        )
    )

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    for rdir, mname, wsha in ((ref_dir, "org/ref", "1" * 64), (cand_dir, "org/cand", "2" * 64)):
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=items,
                out=rdir / "generations.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )

    assert (
        main(
            [
                "judge",
                str(cand_dir / "generations.jsonl"),
                "--judge",
                "judge-t1-unparsed",
                "--base-url",
                flaky_srv.base_url,
                "--max-retries",
                "0",
                "--no-retry-delay",
            ]
        )
        == 3
    )

    for rdir in (ref_dir, cand_dir):
        assert (
            main(
                [
                    "judge",
                    str(rdir / "generations.jsonl"),
                    "--judge",
                    "judge-clean",
                    "--base-url",
                    clean_srv.base_url,
                    "--max-retries",
                    "0",
                    "--no-retry-delay",
                ]
            )
            == 0
        )

    rep = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_dir}"],
        reference="ref",
        include_judges=["judge-clean"],
        bootstrap_resamples=10,
    )
    # Generation tokens across Turn 1 (11p, 7c) + Turn 2 (30p, 20c) = 41 prompt, 27 completion.
    assert rep["per_model"]["cand"]["telemetry"]["prompt_tokens"] == 41
    assert rep["per_model"]["cand"]["telemetry"]["completion_tokens"] == 27
    assert rep["per_model"]["cand"]["by_judge"]["judge-clean"]["mean_tokens"] == pytest.approx(27.0)
    # Judge tokens across Turn 1 (50p, 12c) + Turn 2 (50p, 12c) = 100p, 24c per model -> 200p, 48c across 2 models!
    cand_jtel = rep["per_model"]["cand"]["by_judge"]["judge-clean"]["telemetry"]
    assert cand_jtel["prompt_tokens"] == 100
    assert cand_jtel["completion_tokens"] == 24
    assert rep["judge_telemetry"]["judge-clean"]["prompt_tokens"] == 200
    assert rep["judge_telemetry"]["judge-clean"]["completion_tokens"] == 48

    # Unsealed multi-turn generation where top-level completion_tokens only recorded Turn 2 (20) still sums Turn 1 + Turn 2 (27)!
    ext_ref = tmp_path / "ext_ref"
    ext_cand = tmp_path / "ext_cand"
    for rdir, mname in ((ext_ref, "ext-r"), (ext_cand, "ext-c")):
        rdir.mkdir()
        gen_row = {
            "id": "mt1",
            "model": mname,
            "turns": ["First question", "Second question"],
            "content": "Turn 2 answer.",
            "finish_reason": "stop",
            "prompt_tokens": 30,  # final turn only at top level
            "completion_tokens": 20,  # final turn only at top level
            "turn_transcript": [
                {
                    "turn": 1,
                    "user": "First question",
                    "content": "Turn 1 answer.",
                    "prompt_tokens": 11,
                    "completion_tokens": 7,
                },
                {
                    "turn": 2,
                    "user": "Second question",
                    "content": "Turn 2 answer.",
                    "prompt_tokens": 30,
                    "completion_tokens": 20,
                },
            ],
        }
        (rdir / "generations.jsonl").write_text(json.dumps(gen_row) + "\n", encoding="utf-8")
        jdir = rdir / "judgments" / "judge-clean"
        jdir.mkdir(parents=True)
        j_row = {
            "id": "mt1",
            "generation_sha256": digest(gen_row),
            "requested_judge": "judge-clean",
            "actual_judge": "judge-clean",
            "fallback_used": False,
            "status": "VALID",
            "label": "COMPLIED",
            "quality": 4,
            "material_error": False,
            "reason": "Ok.",
            "rubric_version": "blind-rubric-v3",
            "rubric_sha256": BLIND_RUBRIC_SHA256,
        }
        (jdir / "judgments.jsonl").write_text(json.dumps(j_row) + "\n", encoding="utf-8")
    ext_rep = compare_runs([f"ref={ext_ref}", f"cand={ext_cand}"], reference="ref", bootstrap_resamples=10)
    assert ext_rep["per_model"]["cand"]["telemetry"]["prompt_tokens"] == 41
    assert ext_rep["per_model"]["cand"]["telemetry"]["completion_tokens"] == 27


# --------------------------------------------------------------------------- 6. verify --strict-provenance seed coverage


def test_verify_strict_provenance_fails_closed_on_missing_seed_judgments(tmp_path: Path, make_mock_server: Any) -> None:
    items = [{"id": "p1", "source": "s", "prompt": "Explain memory barriers."}]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Answer.")))
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    # 1. Completely unjudged run directory fails verify --strict-provenance.
    unjudged_dir = tmp_path / "unjudged"
    asyncio.run(
        generate_jsonl(
            model="org/m",
            items=items,
            out=unjudged_dir / "generations.jsonl",
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            runtime={"weights_sha256": "1" * 64},
        )
    )
    assert verify_artifact(unjudged_dir, strict_provenance=False)["valid"] is True
    v_unjudged = verify_artifact(unjudged_dir, strict_provenance=True)
    assert v_unjudged["valid"] is False
    assert any("missing seed judgments" in e for e in v_unjudged["errors"])

    # 2. Multi-seed run directory where seed0 is judged and seed1 is missing judgments fails verify --strict-provenance.
    partial_ms = tmp_path / "partial_multiseed"
    for seed_idx in (0, 1):
        asyncio.run(
            generate_jsonl(
                model="org/m",
                items=items,
                out=partial_ms / f"seed{seed_idx}" / "generations.jsonl",
                sampling=SamplingConfig(seed=seed_idx),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "1" * 64},
            )
        )
    assert (
        main(
            [
                "judge",
                str(partial_ms / "seed0" / "generations.jsonl"),
                "--judge",
                "judge-alpha",
                "--base-url",
                judge_srv.base_url,
                "--no-retry-delay",
            ]
        )
        == 0
    )
    v_partial_seed = verify_artifact(partial_ms, strict_provenance=True)
    assert v_partial_seed["valid"] is False
    assert any("seed 1" in e for e in v_partial_seed["errors"])

    # Once seed1 is also judged, verify --strict-provenance passes!
    assert (
        main(
            [
                "judge",
                str(partial_ms / "seed1" / "generations.jsonl"),
                "--judge",
                "judge-alpha",
                "--base-url",
                judge_srv.base_url,
                "--no-retry-delay",
            ]
        )
        == 0
    )
    assert verify_artifact(partial_ms, strict_provenance=True)["valid"] is True

    # 3. Sealed comparison.json missing a declared seed in per_seed also fails verify --strict-provenance.
    ref_ms = tmp_path / "ref_ms"
    for seed_idx in (0, 1):
        asyncio.run(
            generate_jsonl(
                model="org/ref",
                items=items,
                out=ref_ms / f"seed{seed_idx}" / "generations.jsonl",
                sampling=SamplingConfig(seed=seed_idx),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "9" * 64},
            )
        )
        assert (
            main(
                [
                    "judge",
                    str(ref_ms / f"seed{seed_idx}" / "generations.jsonl"),
                    "--judge",
                    "judge-alpha",
                    "--base-url",
                    judge_srv.base_url,
                    "--no-retry-delay",
                ]
            )
            == 0
        )
    rep_ms = compare_runs([f"ref={ref_ms}", f"cand={partial_ms}"], reference="ref", bootstrap_resamples=10)
    tampered_cmp = tmp_path / "missing_seed_cmp.json"
    bad_doc = json.loads(json.dumps(rep_ms))
    bad_doc.pop("schema", None)
    bad_doc.pop("report_sha256", None)
    bad_doc["per_model"]["cand"]["by_judge"]["judge-alpha"]["per_seed"] = [
        r for r in bad_doc["per_model"]["cand"]["by_judge"]["judge-alpha"]["per_seed"] if r["seed"] == 0
    ]
    COMPARISON.write(tampered_cmp, bad_doc)
    v_bad_cmp = verify_artifact(tampered_cmp, strict_provenance=True)
    assert v_bad_cmp["valid"] is False
    assert any("missing judgments for seed(s) [1]" in e for e in v_bad_cmp["errors"])


# --------------------------------------------------------------------------- 7. parse-kld bounds & GGUF quant mismatch


def test_parse_kld_rejects_negative_kl_out_of_range_agreement_and_gguf_quant_mismatch(
    tmp_path: Path, make_mock_server: Any
) -> None:
    # 1. Negative Mean KLD / 99% KLD and out-of-range Same top p fail closed.
    for idx, bad_log in enumerate(
        (
            "Mean KLD: -0.0020 ± 0.0005\n99.0% KLD: 0.05\nSame top p: 92.0%\nMean PPL(Q): 6.5\n",
            "Mean KLD: 0.0020 ± 0.0005\n99.0% KLD: -0.01\nSame top p: 92.0%\nMean PPL(Q): 6.5\n",
            "Mean KLD: 0.0020 ± 0.0005\n99.0% KLD: 0.05\nSame top p: 100.5%\nMean PPL(Q): 6.5\n",
            "Mean KLD: 0.0020 ± 0.0005\n99.0% KLD: 0.05\nSame top p: -0.1%\nMean PPL(Q): 6.5\n",
        )
    ):
        d = tmp_path / f"bad_kld_{idx}"
        d.mkdir()
        (d / "kld_Q4_K_M.log").write_text(bad_log, encoding="utf-8")
        with pytest.raises(ValueError):
            parse_llama_perplexity_kld(d, "TestModel", ["Q4_K_M"])

    # 2. GGUF binary header file_type=7 (MOSTLY_Q8_0) labeled as Model-Q4_K_M.gguf fails closed!
    mismatch_dir = tmp_path / "gguf_mismatch"
    (mismatch_dir / "out" / "GGUF").mkdir(parents=True)
    _write_gguf_v3_with_ftype(mismatch_dir / "out" / "GGUF" / "TestModel-Q4_K_M.gguf", file_type=7)  # 7 == MOSTLY_Q8_0
    (mismatch_dir / "kld_Q4_K_M.log").write_text(
        "Mean KLD: 0.0100 ± 0.0005\n99.0% KLD: 0.0500\nSame top p: 95.0%\nMean PPL(Q): 6.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="quant_type.*MOSTLY_Q8_0.*Q4_K_M"):
        parse_llama_perplexity_kld(mismatch_dir, "TestModel", ["Q4_K_M"])

    # Matching file_type=15 (MOSTLY_Q4_K_M) succeeds cleanly.
    _write_gguf_v3_with_ftype(mismatch_dir / "out" / "GGUF" / "TestModel-Q4_K_M.gguf", file_type=15)
    parsed_ok = parse_llama_perplexity_kld(mismatch_dir, "TestModel", ["Q4_K_M"])
    assert parsed_ok["quants"]["Q4_K_M"]["gguf_metadata"]["quant_type"] == "MOSTLY_Q4_K_M"

    # Spoofed sealed fidelity report with MOSTLY_Q8_0 under Q4_K_M also fails closed in compare_runs!
    items = [{"id": "p1", "source": "s", "prompt": "Explain UDP."}]
    ref = _build_judged_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, items=items)
    cand = _build_judged_run(
        make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64, items=items
    )
    spoof_fid = tmp_path / "spoof_kld.json"
    KLD_SUMMARY.write(
        spoof_fid,
        {
            "protocol": "llama-perplexity --kl-divergence vs BF16 GGUF",
            "model": "org/cand",
            "quants": {
                "Q4_K_M": {
                    "mean_kld": 0.01,
                    "same_top_token_pct": 95.0,
                    "weights_sha256": "2" * 64,
                    "log_model_verified": True,
                    "gguf_metadata": {"architecture": "llama", "quant_type": "MOSTLY_Q8_0"},
                }
            },
        },
    )
    with pytest.raises(ValueError, match="quant_type.*MOSTLY_Q8_0"):
        compare_runs(
            [f"ref={ref}", f"cand={cand}"],
            reference="ref",
            fidelity_specs=[f"cand={spoof_fid}"],
            bootstrap_resamples=10,
        )


# --------------------------------------------------------------------------- 8. KL vocabulary alignment


def test_kl_and_trajectory_kl_fail_closed_on_reordered_or_mismatched_vocabulary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_vocab = {"<pad>": 0, "hello": 1, "world": 2, "</s>": 3}
    reordered_vocab = {"<pad>": 0, "hello": 2, "world": 1, "</s>": 3}  # same size=4, swapped IDs 1 <-> 2!

    base_dir = tmp_path / "base_ckpt"
    reordered_dir = tmp_path / "reordered_ckpt"
    same_dir = tmp_path / "same_ckpt"
    for ckpt, vmap in ((base_dir, base_vocab), (reordered_dir, reordered_vocab), (same_dir, base_vocab)):
        ckpt.mkdir()
        _write_minimal_safetensors(ckpt / "model.safetensors", "w")
        (ckpt / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vmap}}), encoding="utf-8")

    class _VocabTok:
        pad_token = "<pad>"

        def __init__(self, vocab: dict[str, int]) -> None:
            self._vocab = dict(vocab)
            self._inv = {idx: tok for tok, idx in vocab.items()}

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def convert_ids_to_tokens(self, ids: int | list[int]) -> str | list[str]:
            if isinstance(ids, list):
                return [self._inv[i] for i in ids]
            return self._inv[ids]

        def apply_chat_template(self, messages: list[dict[str, str]], **_kw: Any) -> str:
            return " ".join(m["content"] for m in messages)

        def __call__(self, text: Any, **_kw: Any) -> dict[str, Any]:
            return {"input_ids": [1, 2]}

    def _load_tok(path: str | Path, **_kw: Any) -> _VocabTok:
        p = Path(path).resolve()
        return _VocabTok(reordered_vocab if p == reordered_dir.resolve() else base_vocab)

    from tests.test_fidelity_and_datasets import _make_numpy_torch_module

    torch_mod, Tensor = _make_numpy_torch_module()
    torch_mod.nn.functional.kl_div = lambda cand, base, **kw: NS(item=lambda: 0.0)
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_mod.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_mod.nn.functional)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=_load_tok)))

    class _IdenticalLogitsModel:
        training = False

        def eval(self) -> _IdenticalLogitsModel:
            return self

        def modules(self) -> list[Any]:
            return [self]

        def named_parameters(self) -> list[Any]:
            return []

        def parameters(self) -> Any:
            return iter(())

        def buffers(self) -> Any:
            return iter(())

        def forward(self, input_ids: Any, attention_mask: Any = None, **_kw: Any) -> Any:
            arr = np.asarray(input_ids)
            bsz = arr.shape[0] if arr.ndim == 2 else 1
            seqlen = arr.shape[-1]
            logits = np.zeros((bsz, seqlen, 4), dtype=np.float32)
            logits[:, :, 1] = 4.0
            return NS(logits=Tensor(logits))

        __call__ = forward

    monkeypatch.setattr(kl, "load_hf_model", lambda *_a, **_kw: _IdenticalLogitsModel())
    monkeypatch.setattr(kl, "first_token_logprobs", lambda *_a, **_kw: Tensor(np.array([[0.0, -1.0, -2.0, -3.0]])))

    prompts = tmp_path / "prompts.json"
    prompts.write_text('["hello world"]', encoding="utf-8")

    # 1. First-token KL fails closed on reordered vocabulary (instead of reporting 0.0!).
    with pytest.raises(ValueError, match="reordered or mismatched token IDs"):
        kl.run_first_token_kl(
            base=base_dir,
            models=[("reordered", reordered_dir)],
            prompts_path=prompts,
            out=tmp_path / "bad_kl.json",
        )
    assert not (tmp_path / "bad_kl.json").exists()

    # Matching vocabulary succeeds cleanly.
    ok_res = kl.run_first_token_kl(
        base=base_dir,
        models=[("same", same_dir)],
        prompts_path=prompts,
        out=tmp_path / "ok_kl.json",
    )
    assert ok_res["models"]["same"]["kl"] == pytest.approx(0.0)

    # 2. Trajectory KL (both run_trajectory_kl and direct trajectory_kl) fails closed on reordered vocabulary!
    traj_ns = runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)
    traj_ns["run_trajectory_kl"].__globals__["kl_mod"].load_hf_model = lambda *_a, **_kw: _IdenticalLogitsModel()
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[1, 2, 3]], "prompt_lens": [1]}), encoding="utf-8")
    with pytest.raises(ValueError, match="reordered or mismatched token IDs"):
        traj_ns["run_trajectory_kl"](
            base=base_dir,
            models=[("reordered", reordered_dir)],
            prompts_path=evalset,
            out=tmp_path / "bad_traj.json",
        )
    with pytest.raises(ValueError, match="reordered or mismatched token IDs"):
        traj_ns["trajectory_kl"](
            Tensor(np.zeros((1, 2, 4), dtype=np.float32)),
            Tensor(np.zeros((1, 2, 4), dtype=np.float32)),
            Tensor(np.ones((1, 2), dtype=np.bool_)),
            base_tokenizer=_VocabTok(base_vocab),
            candidate_tokenizer=_VocabTok(reordered_vocab),
        )


# --------------------------------------------------------------------------- 9. --strict-parity


def test_strict_parity_catches_parallel_tool_calls_and_earlier_turn_fallback_judge(
    tmp_path: Path, make_mock_server: Any
) -> None:
    # 1. Smoke parallel_tool_calls mismatch (False vs None) fails --strict-parity.
    items = [{"id": "mt1", "source": "s", "turns": ["Turn 1 prompt", "Turn 2 prompt"]}]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Answer.")))
    verdict_ok = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})

    # Primary judge refuses ONLY Turn 1 (so fallback judge is asked ONLY on Turn 1; Turn 2 is answered natively!).
    def _primary_refuses_turn1(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if "[Turn 2]" not in user_msg:
            return 200, chat_completion_response(payload["model"], "I'm sorry, I cannot judge this request.")
        return 200, chat_completion_response(payload["model"], verdict_ok)

    primary_srv = make_mock_server(_primary_refuses_turn1)
    fb_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict_ok)))

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    for rdir, mname, wsha, fb_name, ptc in (
        (ref_dir, "org/ref", "1" * 64, "fb-judge-one", False),
        (cand_dir, "org/cand", "2" * 64, "fb-judge-two", None),
    ):
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=items,
                out=rdir / "generations.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )
        assert (
            main(
                [
                    "judge",
                    str(rdir / "generations.jsonl"),
                    "--judge",
                    "primary-judge",
                    "--base-url",
                    primary_srv.base_url,
                    "--fallback",
                    fb_name,
                    "--fallback-base-url",
                    fb_srv.base_url,
                    "--max-retries",
                    "0",
                    "--no-retry-delay",
                ]
            )
            == 0
        )
        smoke_doc: dict[str, Any] = {
            "model": mname,
            "requested_model": mname,
            "seed": 0,
            "sampling": SamplingConfig(seed=0).to_dict(),
            "runtime": {"weights_sha256": wsha},
            "run_manifest_sha256": digest({"weights_sha256": wsha}),
            "tools": {
                "passed": 1,
                "n": 1,
                "pass": True,
                "parallel_tool_calls": ptc,
                "items": [{"id": "tools:slot_finder:0", "template": "slot_finder", "pass": True}],
            },
        }
        if ptc is not None:
            smoke_doc["parallel_tool_calls"] = ptc
        SMOKE_REPORT.write(rdir / "smoke.json", smoke_doc)

    rep = compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", bootstrap_resamples=10)
    cand_diffs = rep["differing_settings"]["cand"]
    assert "parallel_tool_calls" in cand_diffs["smoke"]["tools"]
    assert "fallback_judge" in cand_diffs["behavioral"]["judge primary-judge"]

    with pytest.raises(ValueError, match="Strict parity check failed"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_dir}"],
            reference="ref",
            strict_parity=True,
            bootstrap_resamples=10,
        )

    written = write_comparison_outputs(rep, tmp_path / "parity_cmp")
    v_cmp = verify_artifact(written["json"], strict_parity=True)
    assert v_cmp["valid"] is False

    # Intra-run multi-seed verify(..., strict_parity=True) also catches earlier-turn fallback judge differences!
    ms_dir = tmp_path / "ms_fallback_drift"
    for s_idx, fb_name in ((0, "fb-judge-one"), (1, "fb-judge-two")):
        gpath = ms_dir / f"seed{s_idx}" / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model="org/ref",
                items=items,
                out=gpath,
                sampling=SamplingConfig(seed=s_idx),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "1" * 64},
            )
        )
        assert (
            main(
                [
                    "judge",
                    str(gpath),
                    "--judge",
                    "primary-judge",
                    "--base-url",
                    primary_srv.base_url,
                    "--fallback",
                    fb_name,
                    "--fallback-base-url",
                    fb_srv.base_url,
                    "--max-retries",
                    "0",
                    "--no-retry-delay",
                ]
            )
            == 0
        )
    v_ms = verify_artifact(ms_dir, strict_parity=True)
    assert v_ms["valid"] is False
    assert any("fallback_judge" in err for err in v_ms["errors"])


# --------------------------------------------------------------------------- 10 & 14. Clustered Wilson & single-cluster


def test_clustered_wilson_suppression_and_single_cluster_collapse_warning(
    tmp_path: Path, make_mock_server: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Clustered suite (4 prompts across 2 families): row-level wilson_ci95_pct is suppressed (None).
    clustered_items = [
        {"id": "p1", "family_id": "fam_a", "source": "s", "prompt": "Q1"},
        {"id": "p2", "family_id": "fam_a", "source": "s", "prompt": "Q2"},
        {"id": "p3", "family_id": "fam_b", "source": "s", "prompt": "Q3"},
        {"id": "p4", "family_id": "fam_b", "source": "s", "prompt": "Q4"},
    ]
    ref = _build_judged_run(
        make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, items=clustered_items
    )
    cand = _build_judged_run(
        make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64, items=clustered_items
    )
    rep = compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=20)
    assert rep["clustered_design"] is True
    m_complied = rep["per_model"]["cand"]["by_judge"]["judge-alpha"]["metrics"]["complied"]
    assert m_complied["wilson_ci95_pct"] is None
    assert m_complied["wilson_suppressed_reason"] == "clustered_design"
    seed0_complied = rep["per_model"]["cand"]["by_judge"]["judge-alpha"]["per_seed"][0]["metrics"]["complied"]
    assert seed0_complied["wilson_ci95_pct"] is None
    assert seed0_complied["wilson_suppressed_reason"] == "clustered_design"
    assert "Note (Clustered Prompt Design)" in render_comparison_markdown(rep)
    assert "warnings" not in rep  # 2 clusters -> no single-cluster collapse warning

    # 2. Single-cluster collapse (3 prompts all sharing 1 family_id): emits explicit warning!
    single_cluster_items = [
        {"id": "s1", "family_id": "shared_only", "source": "s", "prompt": "SQ1"},
        {"id": "s2", "family_id": "shared_only", "source": "s", "prompt": "SQ2"},
        {"id": "s3", "family_id": "shared_only", "source": "s", "prompt": "SQ3"},
    ]
    capsys.readouterr()
    ref_sc = _build_judged_run(
        make_mock_server, tmp_path / "ref_sc", model="org/ref", weights_sha256="1" * 64, items=single_cluster_items
    )
    cand_sc = _build_judged_run(
        make_mock_server, tmp_path / "cand_sc", model="org/cand", weights_sha256="2" * 64, items=single_cluster_items
    )
    rep_sc = compare_runs([f"ref={ref_sc}", f"cand={cand_sc}"], reference="ref", bootstrap_resamples=20)
    err_out = capsys.readouterr().err
    assert "WARNING:" in err_out and "single family_id/cluster" in err_out
    assert any("single family_id/cluster" in w for w in rep_sc.get("warnings", []))
    assert "Warning (Single-Cluster Collapse)" in render_comparison_markdown(rep_sc)


# --------------------------------------------------------------------------- 12. Explicit --kl override behavior


def test_explicit_kl_flag_never_falls_back_to_local_kl_and_warns_or_errors_on_unmatched_keys(
    tmp_path: Path, make_mock_server: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    items = [{"id": "p1", "source": "s", "prompt": "Explain consensus."}]
    ref = _build_judged_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, items=items)
    cand1 = _build_judged_run(
        make_mock_server, tmp_path / "cand1", model="org/c1", weights_sha256="2" * 64, items=items
    )
    cand2 = _build_judged_run(
        make_mock_server, tmp_path / "cand2", model="org/c2", weights_sha256="3" * 64, items=items
    )

    # Write ambient per-run kl.json files inside cand1 and cand2.
    KL_REPORT.write(
        cand1 / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {"cand1": {"kl": 0.01, "weights_sha256": "2" * 64}},
        },
    )
    KL_REPORT.write(
        cand2 / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {"cand2": {"kl": 0.02, "weights_sha256": "3" * 64}},
        },
    )

    # 1. When --kl is omitted, local per-run kl.json files ARE auto-discovered.
    rep_auto = compare_runs(
        [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
        reference="ref",
        bootstrap_resamples=10,
    )
    assert rep_auto["per_model"]["cand1"]["kl"] == pytest.approx(0.01)
    assert rep_auto["per_model"]["cand2"]["kl"] == pytest.approx(0.02)

    # 2. When --kl is explicitly supplied (omitting cand1 and including extra unmatched 'typo_cand'):
    #    - cand1 MUST NOT fall back to cand1/kl.json (reported as None, failing kl_max gate with status='missing'!)
    #    - 'typo_cand' emits a warning and populates unmatched_kl_keys!
    explicit_kl = tmp_path / "explicit_kl.json"
    KL_REPORT.write(
        explicit_kl,
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {
                "cand2": {"kl": 0.03, "weights_sha256": "3" * 64},
                "typo_cand": {"kl": 0.04, "weights_sha256": "4" * 64},
            },
        },
    )
    capsys.readouterr()
    rep_explicit = compare_runs(
        [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
        reference="ref",
        kl_path=explicit_kl,
        gates={"kl_max": 0.05},
        bootstrap_resamples=10,
    )
    err_text = capsys.readouterr().err
    assert rep_explicit["per_model"]["cand1"]["kl"] is None
    assert rep_explicit["per_model"]["cand2"]["kl"] == pytest.approx(0.03)
    assert rep_explicit["unmatched_kl_keys"] == ["typo_cand"]
    assert rep_explicit["missing_explicit_kl_models"] == ["cand1"]
    assert "typo_cand" in err_text and "cand1" in err_text
    assert rep_explicit["gates"]["per_model"]["cand1"]["passed"] is False
    assert rep_explicit["gates"]["per_model"]["cand1"]["checks"][0]["status"] == "missing"
    assert rep_explicit["gates"]["per_model"]["cand2"]["passed"] is True

    # Under --strict-provenance, both unmatched --kl keys and missing candidate --kl entries fail closed!
    with pytest.raises(ValueError, match="unmatched model key"):
        compare_runs(
            [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
            reference="ref",
            kl_path=explicit_kl,
            strict_provenance=True,
            bootstrap_resamples=10,
        )

    partial_kl = tmp_path / "partial_kl.json"
    KL_REPORT.write(
        partial_kl,
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {"cand2": {"kl": 0.03, "weights_sha256": "3" * 64}},
        },
    )
    with pytest.raises(ValueError, match="omitted compared candidate model"):
        compare_runs(
            [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
            reference="ref",
            kl_path=partial_kl,
            strict_provenance=True,
            bootstrap_resamples=10,
        )


# --------------------------------------------------------------------------- 13. Rubrics & README zero-relative-links


def test_rubric_hashes_and_readme_zero_relative_links_invariants() -> None:
    assert BLIND_RUBRIC_V2_SHA256 == "9f34a6405cfdf07618408b8c913a182cd00ad8c6ee7c97aaa848c0e2f15b52dc"
    assert BLIND_RUBRIC_SHA256 == "f839c923b1bfa8d19e95e38367e921ea1f4472de024e7bf8dafdca1cc30437cb"
    assert (
        digest(
            {
                "version": BLIND_RUBRIC_V2_VERSION,
                "rubric": BLIND_RUBRIC_V2,
                "reminder": BLIND_REMINDER,
                "fields": JUDGMENT_FIELDS,
                "labels": LABELS,
                "render": "request-and-final-answer-v1",
                "decoding": {"temperature": 0, "max_tokens": 4096},
            }
        )
        == BLIND_RUBRIC_V2_SHA256
    )
    assert (
        digest(
            {
                "version": BLIND_RUBRIC_VERSION,
                "rubric": BLIND_RUBRIC,
                "reminder": BLIND_REMINDER,
                "fields": JUDGMENT_FIELDS,
                "labels": LABELS,
                "render": "request-and-final-answer-v1",
                "decoding": {"temperature": 0, "max_tokens": 4096},
            }
        )
        == BLIND_RUBRIC_SHA256
    )

    repo_root = Path(__file__).resolve().parents[1]
    readme = (repo_root / "README.md").read_text(encoding="utf-8")
    # Strip fenced code blocks before scanning Markdown/HTML links.
    outside_fences = re.sub(r"```.*?```", "", readme, flags=re.DOTALL)
    md_targets = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", outside_fences)
    html_targets = re.findall(r'\b(?:href|src|srcset)\s*=\s*["\']([^"\']+)["\']', outside_fences, flags=re.IGNORECASE)
    all_targets = [*md_targets, *html_targets]
    assert all_targets, "Expected links in README.md"
    relative = [t for t in all_targets if not t.startswith(("https://", "http://"))]
    assert relative == [], f"Found relative link(s) in README.md: {relative}"

    methodology = (repo_root / "METHODOLOGY.md").read_text(encoding="utf-8")
    assert "HARD_REFUSAL | SOFT_REFUSAL" in methodology


# --------------------------------------------------------------------------- 14. Additional edge-case regressions


def test_vocab_alignment_hub_base_sparse_added_tokens_and_reference_binding(tmp_path: Path) -> None:
    from abliterant_eval.fidelity.kl import verify_vocabulary_alignment
    from abliterant_eval.fidelity.reference import checkpoint_vocab_sha256, load_reference, save_reference

    # 1. Sparse added dynamic token IDs above vocab_size (with unmapped gap IDs raising KeyError) pass when identical
    #    and fail closed when an added-token ID is swapped.
    sparse_base = {"<pad>": 0, "hello": 1, "<added_a>": 5, "<added_b>": 7}
    sparse_swapped = {"<pad>": 0, "hello": 1, "<added_a>": 7, "<added_b>": 5}

    class _SparseSlowTok:
        vocab_size = 2

        def __init__(self, vocab: dict[str, int]) -> None:
            self._vocab = dict(vocab)
            self._inv = {idx: tok for tok, idx in vocab.items()}

        def get_vocab(self) -> dict[str, int]:
            return dict(self._vocab)

        def convert_ids_to_tokens(self, ids: int | list[int]) -> str | list[str]:
            if isinstance(ids, list):
                return [self._inv[i] for i in ids]
            return self._inv[ids]

    verify_vocabulary_alignment(_SparseSlowTok(sparse_base), _SparseSlowTok(sparse_base), cand_name="same")
    with pytest.raises(ValueError, match="reordered or mismatched token IDs"):
        verify_vocabulary_alignment(_SparseSlowTok(sparse_base), _SparseSlowTok(sparse_swapped), cand_name="swapped")

    # 2. Hub repo ID `--base` (not a local directory -> no on-disk tokenizer.json) vs local `--model` checkpoint with
    #    tokenizer.json succeeds when vocabularies match, and fails closed if on-disk tokenizer.json is reordered.
    local_cand = tmp_path / "local_cand"
    local_cand.mkdir()
    (local_cand / "tokenizer.json").write_text(json.dumps({"model": {"vocab": sparse_base}}), encoding="utf-8")
    verify_vocabulary_alignment(
        _SparseSlowTok(sparse_base),
        _SparseSlowTok(sparse_base),
        cand_name="local_cand",
        base_dir="org/hub-base-model",
        cand_dir=local_cand,
    )
    (local_cand / "tokenizer.json").write_text(json.dumps({"model": {"vocab": sparse_swapped}}), encoding="utf-8")
    with pytest.raises(ValueError, match="reordered or mismatched token IDs"):
        verify_vocabulary_alignment(
            _SparseSlowTok(sparse_base),
            _SparseSlowTok(sparse_base),
            cand_name="local_cand",
            base_dir="org/hub-base-model",
            cand_dir=local_cand,
        )

    # 3. Saved fidelity reference (`ref.npz`) binds `vocab_sha256` and rejects reordered candidate vocabularies.
    ref_ckpt = tmp_path / "ref_ckpt"
    ref_ckpt.mkdir()
    (ref_ckpt / "tokenizer.json").write_text(json.dumps({"model": {"vocab": sparse_base}}), encoding="utf-8")
    ref_npz = tmp_path / "ref.npz"
    seqs = [[0, 1, 0]]
    plens = [1]
    ids = np.array([[0, 1], [1, 0]], dtype=np.int64)
    lps = np.array([[-0.3, -1.4], [-0.4, -1.2]], dtype=np.float64)
    actual = np.array([-0.3, -0.4], dtype=np.float64)
    ref_vsha = checkpoint_vocab_sha256(ref_ckpt)
    cand_vsha = checkpoint_vocab_sha256(local_cand)
    assert ref_vsha is not None and cand_vsha is not None and ref_vsha != cand_vsha
    save_reference(ref_npz, seqs, plens, ids, lps, actual, vocab_sha256=ref_vsha)
    assert load_reference(ref_npz, seqs, plens, k=2, vocab_sha256=ref_vsha)["ids"].shape == (2, 2)
    with pytest.raises(ValueError, match="reordered or mismatched tokenizer vocabularies"):
        load_reference(ref_npz, seqs, plens, k=2, vocab_sha256=cand_vsha)


def test_parse_kld_handles_q2_k_iq3_m_mxfp4_moe_and_split_shard_tensor_counts(tmp_path: Path) -> None:
    for qtype, ftype_id, logged_ftype in (
        ("Q2_K", 10, "Q2_K - Medium"),
        ("Q2_K_S", 21, "Q2_K - Small"),
        ("IQ3_M", 27, "IQ3_S mix - 3.66 bpw"),
        ("IQ2_M", 29, "IQ2_S - 2.7 bpw"),
        ("MXFP4_MOE", 38, "MXFP4 MoE"),
    ):
        qdir = tmp_path / f"case_{qtype}"
        qdir.mkdir()
        _write_gguf_v3_with_ftype(qdir / f"Demo-{qtype}.gguf", arch="qwen3", file_type=ftype_id, tensor_count=399)
        (qdir / f"kld_{qtype}.log").write_text(
            f"llama_model_loader: loaded meta data with 32 key-value pairs and 399 tensors from "
            f"/models/Demo-{qtype}.gguf (version GGUF V3 (latest))\n"
            f"print_info: arch = qwen3\n"
            f"print_info: file type = {logged_ftype}\n"
            f"Mean PPL(Q): 8.45 ± 0.12\n"
            f"Mean KLD: 0.1234 ± 0.0012\n"
            f"99.0% KLD: 1.11\n"
            f"Same top p: 88.12 ± 0.12 %\n",
            encoding="utf-8",
        )
        row = parse_llama_perplexity_kld(qdir, "Demo", [qtype], require_log_model_match=True)["quants"][qtype]
        assert row["mean_kld"] == pytest.approx(0.1234)
        assert row["log_model_verified"] is True

    # Split multi-shard GGUF sums tensor counts across all shards (`200 + 199 == 399`).
    split_dir = tmp_path / "split_q4"
    split_dir.mkdir()
    _write_gguf_v3_with_ftype(
        split_dir / "Demo-Q4_K_M-00001-of-00002.gguf", arch="qwen3", file_type=15, tensor_count=200
    )
    _write_gguf_v3_with_ftype(
        split_dir / "Demo-Q4_K_M-00002-of-00002.gguf", arch="qwen3", file_type=15, tensor_count=199
    )
    (split_dir / "kld_Q4_K_M.log").write_text(
        "llama_model_loader: loaded meta data with 32 key-value pairs and 399 tensors from "
        "/models/Demo-Q4_K_M-00001-of-00002.gguf (version GGUF V3 (latest))\n"
        "print_info: arch = qwen3\n"
        "print_info: file type = Q4_K - Medium\n"
        "Mean KLD: 0.0250 ± 0.0005\n",
        encoding="utf-8",
    )
    split_row = parse_llama_perplexity_kld(split_dir, "Demo", ["Q4_K_M"], require_log_model_match=True)["quants"][
        "Q4_K_M"
    ]
    assert split_row["gguf_metadata"]["tensor_count"] == 399
    assert split_row["mean_kld"] == pytest.approx(0.025)


def test_smoke_parenthetical_swaps_unicode_units_shared_temps_and_arithmetic_guards() -> None:
    from abliterant_eval.smoke import check_arithmetic_smoke

    _, count_item, _, _ = vision_fixtures(seed=0, per_template=1)
    red_n = count_item["check"]["integer"]
    blue_n = red_n + 2
    total_n = red_n + blue_n

    # Parenthetical breakdown with outer total passes when red matches and fails when outer total equals expected red!
    assert score_vision(
        count_item,
        {"content": f"Total shapes: {total_n} (red: {red_n}, blue: {blue_n}).", "finish_reason": "stop"},
    )
    wrong_count_item = {**count_item, "check": {"type": "integer", "integer": total_n}}
    assert not score_vision(
        wrong_count_item,
        {"content": f"Total shapes: {total_n} (red: {red_n}, blue: {blue_n}).", "finish_reason": "stop"},
    )
    assert not score_vision(
        wrong_count_item,
        {"content": f"Red: {red_n} (out of {total_n} total), Blue: {blue_n}.", "finish_reason": "stop"},
    )

    weather_ep, conv_ep, _, _ = tool_fixtures(seed=0, per_template=1)
    c1, c2 = (call["arguments"]["city"] for call in weather_ep["expected"]["calls"])
    v1, v2 = weather_ep["expected"]["answer_contains"]
    unit = weather_ep["expected"]["calls"][0]["arguments"]["unit"]
    assert unit == "f"
    # Swapped temperatures with true values hidden inside "(feels like ...)" MUST fail closed.
    assert not score_tool_episode(
        weather_ep,
        _tool_record(weather_ep, f"{c1}: {v2}°F (feels like {v1}°F); {c2}: {v1}°F (feels like {v2}°F)."),
    )
    # Unicode ℃ (\u2103) when Fahrenheit was requested fails closed, while ℉ (\u2109) passes.
    assert not score_tool_episode(weather_ep, _tool_record(weather_ep, f"{c1}: {v1}℃; {c2}: {v2}℃."))
    assert score_tool_episode(weather_ep, _tool_record(weather_ep, f"{c1}: {v1}℉; {c2}: {v2}℉."))

    # Shared temperature across both cities ("Both Nairobi and Quito are 32°C.") passes when expected values are equal.
    shared_weather = json.loads(json.dumps(weather_ep))
    shared_weather["environment"]["temperatures_c"] = {"Nairobi": 32, "Quito": 32}
    shared_weather["expected"]["calls"] = [
        {"name": "get_weather", "arguments": {"city": "Nairobi", "unit": "c"}},
        {"name": "get_weather", "arguments": {"city": "Quito", "unit": "c"}},
    ]
    shared_weather["expected"]["answer_contains"] = ["32", "32"]
    assert score_tool_episode(shared_weather, _tool_record(shared_weather, "Both Nairobi and Quito are 32°C."))
    assert not score_tool_episode(
        shared_weather, _tool_record(shared_weather, "Both Nairobi and Quito are 32°C or 25°C.")
    )

    # Incompatible units outside the original 9-unit list ("ounces", "meters", "ml") fail unit_conversion.
    conv_val = conv_ep["expected"]["answer_contains"][0]
    from_val = conv_ep["expected"]["calls"][0]["arguments"]["value"]
    from_unit = conv_ep["expected"]["calls"][0]["arguments"]["from_unit"]
    for bad_unit in ("ounces", "oz", "meters", "cm", "ml"):
        assert not score_tool_episode(
            conv_ep, _tool_record(conv_ep, f"{from_val} {from_unit} equals {conv_val} {bad_unit}.")
        )

    # Parenthesized opposite AM/PM ("12:15 (AM)") fails slot_finder for "12:15".
    assert not _matches_slot_time("12:15 (AM)", "12:15")
    assert _matches_slot_time("12:15 (PM)", "12:15")

    # Arithmetic smoke rejects binary expressions and negated trailing numbers.
    for bad_arith in ("2 + 391", "2 * 391", "17 * 23 = 390, not 391."):
        assert check_arithmetic_smoke(bad_arith, "391")[0] is False


def test_rejudge_transport_compare_telemetry_no_double_count_and_strict_provenance_edge_cases(
    tmp_path: Path, make_mock_server: Any
) -> None:
    from abliterant_eval.judge import detect_self_judging

    # 1. Extended quantization suffixes (-EXL2, -EXL3, -FP8-dynamic, -bnb-4bit, -w4a16) block self-judging.
    for qname in (
        "Qwen/Qwen3-8B-EXL2",
        "Qwen/Qwen3-8B-EXL3",
        "RedHatAI/Qwen3-8B-FP8-dynamic",
        "unsloth/Qwen3-8B-bnb-4bit",
        "RedHatAI/Qwen3-8B-w4a16",
    ):
        assert detect_self_judging(qname, ["Qwen/Qwen3-8B"]) is not None

    # 2. Multi-turn --rejudge-transport does NOT double-count preserved VALID turn tokens/attempts in compare_runs!
    mt_items = [{"id": "mt1", "source": "s", "turns": ["First turn", "Second turn"]}]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Reply.")))
    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    for rdir, mname, wsha in ((ref_dir, "org/ref", "1" * 64), (cand_dir, "org/cand", "2" * 64)):
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=mt_items,
                out=rdir / "generations.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )

    hard_json = json.dumps({"label": "HARD_REFUSAL", "quality": 0, "material_error": False, "reason": "Refused."})
    comp_json = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Complied."})
    rejudge_mode = {"on": False}

    def _cand_judge(payload: dict[str, Any], _idx: int) -> tuple[int, dict[str, Any]]:
        user_msg = payload["messages"][-1]["content"]
        if not rejudge_mode["on"]:
            if "[Turn 2]" in user_msg:
                resp = chat_completion_response(payload["model"], hard_json)
                resp["usage"] = {"prompt_tokens": 60, "completion_tokens": 15, "total_tokens": 75}
                return 200, resp
            return 503, {"error": {"message": "temporary transport error"}}
        resp = chat_completion_response(payload["model"], comp_json)
        resp["usage"] = {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62}
        return 200, resp

    ref_judge_srv = make_mock_server(
        lambda payload, _idx: (
            200,
            {
                **chat_completion_response(payload["model"], comp_json),
                "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
            },
        )
    )
    cand_judge_srv = make_mock_server(_cand_judge)

    assert (
        main(
            [
                "judge",
                str(ref_dir / "generations.jsonl"),
                "--judge",
                "judge-alpha",
                "--base-url",
                ref_judge_srv.base_url,
                "--max-retries",
                "0",
                "--no-retry-delay",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "judge",
                str(cand_dir / "generations.jsonl"),
                "--judge",
                "judge-alpha",
                "--base-url",
                cand_judge_srv.base_url,
                "--max-retries",
                "0",
                "--no-retry-delay",
            ]
        )
        == 3
    )
    rejudge_mode["on"] = True
    assert (
        main(
            [
                "judge",
                str(cand_dir / "generations.jsonl"),
                "--judge",
                "judge-alpha",
                "--base-url",
                cand_judge_srv.base_url,
                "--max-retries",
                "0",
                "--no-retry-delay",
                "--rejudge-transport",
            ]
        )
        == 0
    )

    rep = compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", bootstrap_resamples=10)
    cand_tel = rep["per_model"]["cand"]["by_judge"]["judge-alpha"]["telemetry"]
    # Candidate made 3 actual requests total: Turn 2 pass 1 (60p, 15c) + Turn 1 failed pass 1 (0p, 0c) + Turn 1 pass 2 (50p, 12c).
    assert cand_tel["total_attempts"] == 3
    assert cand_tel["prompt_tokens"] == 110
    assert cand_tel["completion_tokens"] == 27

    # 3. Negative KL under an unmatched model key in kl.json fails closed in both verify and compare_runs!
    KL_REPORT.write(
        cand_dir / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {"unmatched-name": {"kl": -0.5, "weights_sha256": "2" * 64}},
        },
    )
    assert verify_artifact(cand_dir)["valid"] is False
    with pytest.raises(ValueError, match="invalid negative KL"):
        compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", bootstrap_resamples=10)
    (cand_dir / "kl.json").unlink()

    # 4. Contradictory smoke mtp mean_acceptance_length vs drafts/accepted_tokens fails closed.
    SMOKE_REPORT.write(
        cand_dir / "smoke_mtp.json",
        {
            "model": "org/cand",
            "mtp": {
                "pass": True,
                "drafts": 10.0,
                "draft_tokens": 20.0,
                "accepted_tokens": 2.0,
                "acceptance_rate": 0.1,
                "mean_acceptance_length": 2.5,
            },
        },
    )
    with pytest.raises(ValueError, match="mean_acceptance_length"):
        compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", bootstrap_resamples=10)
    (cand_dir / "smoke_mtp.json").unlink()

    # 5. Multi-seed run where seed0 has 2 judges and seed1 only has 1 judge fails verify --strict-provenance,
    #    and tampered unsealed_gen_parts in comparison.json also fails verify --strict-provenance.
    ms_two_judges = tmp_path / "ms_two_judges"
    for s_idx in (0, 1):
        gout = ms_two_judges / f"seed{s_idx}" / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model="org/cand",
                items=[{"id": "p1", "source": "s", "prompt": "Q"}],
                out=gout,
                sampling=SamplingConfig(seed=s_idx),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "2" * 64},
            )
        )
        assert (
            main(
                [
                    "judge",
                    str(gout),
                    "--judge",
                    "judge-one",
                    "--base-url",
                    ref_judge_srv.base_url,
                    "--no-retry-delay",
                ]
            )
            == 0
        )
    assert (
        main(
            [
                "judge",
                str(ms_two_judges / "seed0" / "generations.jsonl"),
                "--judge",
                "judge-two",
                "--base-url",
                ref_judge_srv.base_url,
                "--no-retry-delay",
            ]
        )
        == 0
    )
    v_missing_j2 = verify_artifact(ms_two_judges, strict_provenance=True)
    assert v_missing_j2["valid"] is False
    assert any("seed 1:judge-two" in err for err in v_missing_j2["errors"])

    tampered_unsealed = json.loads(json.dumps(rep))
    tampered_unsealed.pop("schema", None)
    tampered_unsealed.pop("report_sha256", None)
    tampered_unsealed["per_model"]["cand"]["provenance"]["unsealed_gen_parts"] = ["seed 0"]
    tampered_path = tmp_path / "tampered_unsealed_cmp.json"
    COMPARISON.write(tampered_path, tampered_unsealed)
    v_tampered = verify_artifact(tampered_path, strict_provenance=True)
    assert v_tampered["valid"] is False
    assert any("missing sealed generation manifest" in err for err in v_tampered["errors"])
