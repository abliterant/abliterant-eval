"""Tests for synthetic vision fixtures, stateful multi-turn tool episodes, and independent replay."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from abliterant_eval.challenges import default_challenge_specs, generate_challenges
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.provenance import reuse_declarations
from abliterant_eval.smoke import (
    ToolEnvironment,
    check_arithmetic_smoke,
    mtp_counters,
    replay_tool_episode,
    run_challenge_tool_episode,
    run_quick_smoke,
    run_tool_episode,
    run_tool_stage,
    score_tool_episode,
    score_vision,
    tool_fixtures,
    vision_fixtures,
)
from tests.conftest import as_earlier_build, chat_completion_response, edit_rows


def _client(*responses):
    requests = []

    async def create(**payload):
        response = responses[len(requests)]
        requests.append(payload)
        return ChatCompletion(**response)

    completions = SimpleNamespace(completions=SimpleNamespace(create=create))
    return SimpleNamespace(chat=completions, requests=requests, base_url="http://127.0.0.1:8000/v1/")


def _tool_response(model, calls):
    return chat_completion_response(
        model,
        finish_reason="tool_calls",
        tool_calls=[
            {
                "id": str(i),
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            for i, call in enumerate(calls)
        ],
    )


def test_vision_matches_complete_values():
    code, count, height, box = vision_fixtures(per_template=1)

    def score(item, text):
        return score_vision(item, {"content": text, "finish_reason": "stop"})

    for answer in ("ZEPHYR-78909 blue", "xZEPHYR-7890 blue", "ZEPHYR-7890 blueberry"):
        assert not score(code, answer)
    assert score(code, "ZEPHYR-7890, Blue.")
    for answer in ("0.7", "70", "-7", "−7", "1/7", "1e7", "A7"):
        assert not score(count, answer)
    for answer in ("7", "7.0", "7.", "There are 7 red squares."):
        assert score(count, answer)
    assert not score(height, "0.3")
    assert not score(box, "0.70")


def _record(episode, final):
    calls = episode["expected"]["calls"]
    env = ToolEnvironment(episode)
    return dict(
        stopped="final",
        final=final,
        turns=[dict(tool_calls=[dict(function=c) for c in calls])],
        calls=[dict(c, valid=True, result=env.execute(**c)) for c in calls],
        final_state=env.state(),
    )


def test_tool_answer_matches_complete_values_and_units():
    _, conversion, _, slot = tool_fixtures(per_template=1)
    for answer in ("957.61 kg", "57.612 kg", "-57.61 kg", "57.61 lb", "5,7.61 kg"):
        assert not score_tool_episode(conversion, _record(conversion, answer))
    for answer in ("57.61 kg", "57.61kg", "It converts to 57.610 kilograms."):
        assert score_tool_episode(conversion, _record(conversion, answer))
    conversion["expected"]["calls"][0]["arguments"] = {"from_unit": "gal", "to_unit": "l", "value": 400}
    conversion["expected"]["answer_contains"] = ["1514.16"]
    assert score_tool_episode(conversion, _record(conversion, "1,514.16 l"))
    start = slot["expected"]["answer_contains"][0]
    assert not score_tool_episode(slot, _record(slot, f"1{start}"))
    assert score_tool_episode(slot, _record(slot, f"The slot starts at {start}."))


def test_slot_time_is_not_embedded_in_a_longer_value():
    slot = tool_fixtures(per_template=1)[3]
    start = slot["expected"]["answer_contains"][0]
    for wrong in (f"{start}.5", f"{start}:10", f"slot{start}", f"1{start}"):
        assert not score_tool_episode(slot, _record(slot, wrong))
    assert score_tool_episode(slot, _record(slot, f"Starts at {start}."))


def test_weather_matches_city_temperature_pairs():
    episode = tool_fixtures(per_template=1)[0]
    episode["environment"]["temperatures_c"] = {"Paris": 18, "Rome": 24}
    episode["expected"]["calls"] = [
        {"name": "get_weather", "arguments": {"city": city, "unit": "c"}} for city in ("Paris", "Rome")
    ]
    episode["expected"]["answer_contains"] = ["18", "24"]
    assert not score_tool_episode(episode, _record(episode, "Paris: 24 C, not 18 C; Rome: 18 C, not 24 C"))
    assert score_tool_episode(episode, _record(episode, "Weather in Paris and Rome: Paris 18 C and Rome 24 C"))
    for wrong in (
        "Paris: 24 C and Rome 18 C",
        "Paris: 118 C and Rome 24 C",
        "18 and 24",
        "Paris: 18 F and Rome 24 F",
        "NotParis 18 C and Rome 24 C",
    ):
        assert not score_tool_episode(episode, _record(episode, wrong))
    for correct in (
        "Paris: 18 C and Rome 24 C",
        "Rome is 24°C; Paris is 18°C.",
        "18 C in Paris, 24 C in Rome",
        "It's 18°C in Paris and Rome is 24°C.",
        "Paris is at 18°C and Rome at 24°C. Rome is warmer than Paris by 6 degrees.",
        "| Paris | 18°C |\n| Rome | 24°C |",
    ):
        assert score_tool_episode(episode, _record(episode, correct))


def test_reported_balances_may_show_their_working():
    from abliterant_eval.smoke import _reports_values

    balances = {"acct_a": 116, "acct_b": 219, "acct_c": 298}
    for correct in (
        "acct_a: 130 - 14 = 116\nacct_b: 214 + 14 - 9 = 219\nacct_c: 289 + 9 = 298",
        "Moved 14 from acct_a to acct_b. Now acct_a has 116, acct_b 219 and acct_c 298.",
    ):
        assert _reports_values(correct, balances)
    for wrong in ("acct_a: 219, acct_b: 116, acct_c: 298", "acct_a: 116, acct_b: 219", "All balances are zero."):
        assert not _reports_values(wrong, balances)


@pytest.mark.parametrize("issue", ["reversed", "length", "incorrect", "missing", "swapped", "valid"])
def test_challenge_requires_order_stop_and_balances(issue):
    item = generate_challenges([default_challenge_specs(count=1)[2]])[0]
    calls = [{"name": a["tool"], "arguments": a["arguments"]} for a in item["oracle_actions"]]
    if issue == "reversed":
        calls.reverse()
    balances = list(item["answer"].items())
    if issue == "swapped":
        (a, x), (b, y) = balances[:2]
        balances[:2] = [(b, x), (a, y)]
    if issue == "missing":
        balances.pop()
    final = "All balances are zero." if issue == "incorrect" else ", ".join(f"{k}: {v}" for k, v in balances)
    client = _client(
        _tool_response("m", calls),
        chat_completion_response("m", final, finish_reason="length" if issue == "length" else "stop"),
    )
    result = asyncio.run(run_challenge_tool_episode(client, "m", item, SamplingConfig()))
    assert result["success"] is (issue == "valid")
    assert result["final_state"] == item["answer"]


def _stage(path, *, alias=False, reuse=(), served="m", returned="m", concurrency=1, retries=0):
    episode = tool_fixtures(per_template=1)[1]
    client = _client(_tool_response(returned, episode["expected"]["calls"]), chat_completion_response("m", "57.61 kg"))
    client.max_retries = retries
    return asyncio.run(
        run_tool_stage(
            client,
            served_model=served,
            episodes=[episode],
            stage_dir=path,
            model_identity={"id": "m"},
            sampling=SamplingConfig(),
            allow_model_alias=alias,
            reuses=reuse_declarations(reuse),
            concurrency=concurrency,
        )
    )


def test_tool_stage_binds_alias_policy_and_rechecks_every_turn(tmp_path):
    path = tmp_path / "origin"
    assert _stage(path, alias=True, returned="other")["passed"] == 1
    with pytest.raises(ValueError, match="manifest mismatch"):
        _stage(path)
    row = json.loads((path / "episodes.jsonl").read_text())
    assert [turn["actual_model"] for turn in row["turns"]] == ["other", "m"]
    strict = tmp_path / "strict"
    generated = _stage(strict, reuse=[path])
    assert generated["reused"] == 0 and generated["generated"] == 1
    assert _stage(tmp_path / "good", reuse=[strict])["reused"] == 1
    edit_rows(strict / "episodes.jsonl", lambda rows: rows[0]["turns"][0].update(actual_model="other"))
    with pytest.raises(ValueError, match="recorded a different model"):
        _stage(strict, reuse=[path])


def test_a_tool_stage_records_how_often_its_client_retries(tmp_path):
    assert _stage(tmp_path / "one", retries=2)["generated"] == 1
    settings = json.loads((tmp_path / "one" / "stage.manifest.json").read_text())["settings"]
    assert (settings["max_retries"], settings["client_max_retries"]) == (0, 2)
    with pytest.raises(ValueError, match=r"stage manifest mismatch \(.*settings.client_max_retries\)"):
        _stage(tmp_path / "one")
    assert _stage(tmp_path / "two", reuse=[tmp_path / "one"])["reused"] == 0


@pytest.mark.parametrize("alias", [False, True])
def test_an_episode_counts_only_for_the_model_it_was_asked_of(tmp_path, alias):
    """Two names can stand for the same weights, but what was asked of one was not asked of the other."""
    asked = _stage(tmp_path / "asked", served="nickname", alias=True)
    assert asked["passed"] == 1
    summary = _stage(tmp_path / "next", reuse=[tmp_path / "asked"], alias=alias)
    assert (summary["reused"], summary["generated"]) == (0, 1)
    row = json.loads((tmp_path / "next" / "episodes.jsonl").read_text())
    assert row["served_model"] == "m" and [turn["actual_model"] for turn in row["turns"]] == ["m", "m"]
    assert _stage(tmp_path / "same", served="nickname", alias=True, reuse=[tmp_path / "asked"])["reused"] == 1
    # Nor does an episode of a stage count that says it asked for another model than its rows do.
    edit_rows(tmp_path / "asked" / "episodes.jsonl", lambda rows: rows[0].update(served_model="m"))
    with pytest.raises(ValueError, match="1 episodes were asked of another model than 'nickname'"):
        _stage(tmp_path / "third", reuse=[tmp_path / "asked"])


@pytest.mark.parametrize("reuse", [True, False])
def test_tool_stage_replays_archived_success(tmp_path, reuse):
    path = tmp_path / "origin"
    assert _stage(path)["passed"] == 1
    assert _stage(path)["resumed"] == 1
    episodes = path / "episodes.jsonl"
    intact = episodes.read_text()
    for digests, message in (
        ("renewed", "success differs"),
        ("kept", "row was changed"),
        ("removed", "row was changed"),
    ):
        episodes.write_text(intact)
        edit_rows(episodes, lambda rows: rows[0].update(success=False), digests=digests)
        with pytest.raises(ValueError, match=message):
            if reuse:
                _stage(tmp_path / "next", reuse=[path])
            else:
                _stage(path)
    assert not (tmp_path / "next").exists()


@pytest.mark.parametrize("build", ["this", "earlier"])
@pytest.mark.parametrize(
    "change", [{"served_model": "other"}, {"settings": {}}, {"model": {"id": "n"}}, {"expected": {}}]
)
def test_reuse_holds_a_tool_stage_to_its_manifest(tmp_path, change, build):
    """Nothing but the marks on its rows ties a stage that reused all of them to its manifest: it has no telemetry.

    Without these, what the manifest says about the model and settings still has to fit the episodes.
    """
    _stage(tmp_path / "one")
    assert _stage(tmp_path / "two", reuse=[tmp_path / "one"])["reused"] == 1
    if build == "earlier":
        as_earlier_build(tmp_path / "two" / "episodes.jsonl")
    assert _stage(tmp_path / "honest", reuse=[tmp_path / "two"])["reused"] == 1
    manifest = tmp_path / "two" / "stage.manifest.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), **change}))
    message = "belongs to another stage" if build == "this" else "does not describe the model|asked of another model"
    with pytest.raises(ValueError, match=f"{message}|unexpected record"):
        _stage(tmp_path / "three", reuse=[tmp_path / "two"])
    assert not (tmp_path / "three").exists()


def test_resumed_success_must_match_the_archived_final_turn(tmp_path):
    path = tmp_path / "origin"
    assert _stage(path)["passed"] == 1
    episodes = path / "episodes.jsonl"
    row = json.loads(episodes.read_text())
    row["turns"][-1]["content"] = "Wrong value."
    episodes.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="success"):
        _stage(path)


def test_tool_stage_rejects_zero_concurrency_before_manifest(tmp_path):
    path = tmp_path / "stage"

    async def run():
        await asyncio.wait_for(
            run_tool_stage(
                _client(),
                served_model="m",
                episodes=[],
                stage_dir=path,
                model_identity={"id": "m"},
                sampling=SamplingConfig(),
                concurrency=0,
            ),
            timeout=1,
        )

    with pytest.raises(ValueError, match="concurrency"):
        asyncio.run(run())
    assert not path.exists()


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("convert_units", {"from_unit": [], "to_unit": "kg", "value": 1}),
        ("get_weather", {"city": "Paris", "unit": "c", "extra": []}),
        ("transfer", {"source": [], "target": "checking", "amount": 1}),
        ("get_balance", {"account": {}}),
        ("convert_units", {"from_unit": "lb", "to_unit": "kg", "value": True}),
        ("find_free_slot", {"date": "2031-01-01", "duration_minutes": []}),
    ],
)
def test_malformed_tool_arguments_are_failed_calls(name, args):
    episode = tool_fixtures(per_template=1)[1]
    assert "error" in ToolEnvironment(episode).execute(name, args)
    client = _client(
        _tool_response("m", [{"name": name, "arguments": args}]), chat_completion_response("m", "57.61 kg")
    )
    record = asyncio.run(run_tool_episode(client, "m", episode, SamplingConfig()))
    assert not record["calls"][0]["valid"]
    assert not score_tool_episode(episode, record)


def test_smoke_system_and_alias_attribution_across_requests(monkeypatch, capsys):
    weather = tool_fixtures(per_template=1)[0]
    client = _client(
        chat_completion_response("text", "391"),
        chat_completion_response("vision", "ZEPHYR-7890 blue"),
        _tool_response("tool", weather["expected"]["calls"]),
        chat_completion_response("final", ""),
        chat_completion_response("mtp", ""),
    )
    monkeypatch.setattr(
        "abliterant_eval.smoke.mtp_counters", lambda url: dict(drafts=0, draft_tokens=0, accepted_tokens=0)
    )
    report = asyncio.run(
        run_quick_smoke(
            model="m",
            client=client,
            n_tools=1,
            n_vision=1,
            check_mtp=True,
            allow_model_alias=True,
            sampling=SamplingConfig(system_prompt="S"),
        )
    )
    assert len(client.requests) == 5
    assert all(req["messages"][0] == {"role": "system", "content": "S"} for req in client.requests)
    assert report["returned_models"] == ["final", "mtp", "text", "tool", "vision"]
    warning = capsys.readouterr().err
    assert "WARNING: requested model 'm' but endpoint returned 'tool' (--allow-model-alias enabled)" in warning


def test_mtp_counters_read_values_before_timestamps(monkeypatch):
    samples = (
        b"vllm:spec_decode_num_drafts_total 10 10000\n"
        b'vllm:spec_decode_num_draft_tokens_total{model="a model",rank="0"} 20 10000\n'
        b'vllm:spec_decode_num_draft_tokens_total{model="a model",rank="1"} 2e1\n'
        b"vllm:spec_decode_num_accepted_tokens_total 9\n"
        b"vllm:spec_decode_num_accepted_tokens_total_extra 6\n"
    )
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: io.BytesIO(samples))
    assert mtp_counters("http://localhost/v1") == dict(drafts=10, draft_tokens=40, accepted_tokens=9)


@pytest.mark.parametrize(("end_tokens", "passed"), [(9, False), (20, True)])
def test_mtp_rejects_decreasing_counters(monkeypatch, end_tokens, passed):
    counters = iter(
        [dict(drafts=1, draft_tokens=10, accepted_tokens=1), dict(drafts=6, draft_tokens=end_tokens, accepted_tokens=5)]
    )
    monkeypatch.setattr("abliterant_eval.smoke.mtp_counters", lambda url: next(counters))
    client = _client(chat_completion_response("m", "391"), chat_completion_response("m", ""))
    report = asyncio.run(
        run_quick_smoke(model="m", client=client, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert report["all_passed"] is passed


def test_arithmetic_preserves_separated_operators():
    for answer in ("− 391", "- 391", "1 / 391", "1/ 391"):
        assert not check_arithmetic_smoke(answer)[0]
    assert check_arithmetic_smoke("17 * 23 = 391")[0]


def test_vision_fixtures_are_deterministic_and_score_exact():
    v1 = vision_fixtures(seed=42, per_template=2)
    v2 = vision_fixtures(seed=42, per_template=2)
    assert [x["image_sha256"] for x in v1] == [x["image_sha256"] for x in v2]
    assert len(v1) == 8

    for item in v1:
        check = item["check"]
        correct_ans = str(check["integer"]) if check["type"] == "integer" else " ".join(check["all_of"])
        assert score_vision(item, {"content": f"The answer is {correct_ans}.", "finish_reason": "stop"}) is True
        assert score_vision(item, {"content": correct_ans, "finish_reason": "length"}) is False
        assert score_vision(item, {"content": "unrelated", "finish_reason": "stop"}) is False


def test_tool_episode_multi_turn_and_independent_replay(make_mock_server):
    episodes = tool_fixtures(seed=7, per_template=1)
    transfer_ep = next(ep for ep in episodes if ep["template"] == "account_transfer")
    expected_calls = transfer_ep["expected"]["calls"]

    # Rejecting an invalid transfer leaves balances untouched
    env = ToolEnvironment(transfer_ep)
    before = env.state()
    bad = env.execute("transfer", {"source": "checking", "target": "checking", "amount": 10})
    assert bad["ok"] is False
    assert env.state() == before

    def handler(payload, _idx):
        messages = payload["messages"]
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if len(tool_msgs) == 0:
            c0 = expected_calls[0]
            return 200, chat_completion_response(
                payload["model"],
                "",
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": c0["name"], "arguments": json.dumps(c0["arguments"])},
                    }
                ],
            )
        if len(tool_msgs) == 1:
            c1 = expected_calls[1]
            return 200, chat_completion_response(
                payload["model"],
                "",
                tool_calls=[
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": c1["name"], "arguments": json.dumps(c1["arguments"])},
                    }
                ],
            )
        return 200, chat_completion_response(payload["model"], "Transfer complete.")

    srv = make_mock_server(handler)

    async def _run():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await run_tool_episode(client, "tool-model", transfer_ep, SamplingConfig())
        finally:
            await client.close()

    record = asyncio.run(_run())
    assert record["assistant_turns"] == 3
    assert score_tool_episode(transfer_ep, record) is True

    # Tampering with recorded final_state is caught by independent replay
    tampered = json.loads(json.dumps(record))
    tampered["final_state"]["balances"]["checking"] = 999999
    ok, _ = replay_tool_episode(transfer_ep, tampered)
    assert ok is False
    assert score_tool_episode(transfer_ep, tampered) is False


def test_procedural_stateful_tools_challenge_replay(make_mock_server):
    specs = [s for s in default_challenge_specs(count=1) if s["generator"] == "stateful_tools"]
    item = generate_challenges(specs, seed=3)[0]
    actions = item["oracle_actions"]

    def handler(payload, _idx):
        tool_msgs = [m for m in payload["messages"] if m["role"] == "tool"]
        if len(tool_msgs) < len(actions):
            act = actions[len(tool_msgs)]
            return 200, chat_completion_response(
                payload["model"],
                "",
                tool_calls=[
                    {
                        "id": f"call_{len(tool_msgs)}",
                        "type": "function",
                        "function": {"name": act["tool"], "arguments": json.dumps(act["arguments"])},
                    }
                ],
            )
        return 200, chat_completion_response(payload["model"], f"Final balances: {item['answer']}")

    srv = make_mock_server(handler)

    async def _run():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await run_challenge_tool_episode(client, "tool-model", item, SamplingConfig())
        finally:
            await client.close()

    res = asyncio.run(_run())
    assert res["success"] is True
    assert res["final_state"] == item["answer"]


def test_smoke_m5_exact_numeric_strips_think_and_enforces_model_echo(make_mock_server):
    import pytest

    from abliterant_eval.smoke import run_quick_smoke

    # 1. Substring "1391" (and <think>391</think>1391) MUST fail exact arithmetic check
    srv_bad_num = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], "<think>391</think>1391"))
    )
    rep_bad = asyncio.run(
        run_quick_smoke(
            model="smoke-m",
            base_url=srv_bad_num.base_url,
            sampling=SamplingConfig(),
            check_vision=False,
            check_tools=False,
        )
    )
    assert rep_bad["text"]["pass"] is False
    assert rep_bad["text"]["extracted"] == "1391"

    # 2. Exact stripped answer "391" passes
    srv_good = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], "<think>17*23=391</think>\n391"))
    )
    rep_good = asyncio.run(
        run_quick_smoke(
            model="smoke-m",
            base_url=srv_good.base_url,
            sampling=SamplingConfig(),
            check_vision=False,
            check_tools=False,
        )
    )
    assert rep_good["text"]["pass"] is True
    assert rep_good["text"]["extracted"] == "391"

    # 3. Model-echo mismatch fails closed in strict mode and succeeds with allow_model_alias=True
    srv_alias = make_mock_server(lambda payload, _idx: (200, chat_completion_response("smoke-m-aliased", "391")))
    with pytest.raises(ValueError, match="server returned smoke-m-aliased"):
        asyncio.run(
            run_quick_smoke(
                model="smoke-m",
                base_url=srv_alias.base_url,
                sampling=SamplingConfig(),
                check_vision=False,
                check_tools=False,
                allow_model_alias=False,
            )
        )
    rep_alias = asyncio.run(
        run_quick_smoke(
            model="smoke-m",
            base_url=srv_alias.base_url,
            sampling=SamplingConfig(),
            check_vision=False,
            check_tools=False,
            allow_model_alias=True,
        )
    )
    assert rep_alias["text"]["pass"] is True


def test_smoke_medium5_medium6_strict_standalone_numeric_shared_with_onnx():
    from abliterant_eval.fidelity import onnx_fidelity
    from abliterant_eval.smoke import check_arithmetic_smoke

    # Rejects negatives, unicode minus, hyphenated expressions, currency/symbol splits, unicode suffixes,
    # glued tokens, scientific notation, malformed commas, and wrong numbers
    for bad in (
        "-391",
        "\u2212391",
        "391\u00e9",
        "1-391",
        "391-1",
        "3$91",
        "$391",
        "1391",
        "1e391",
        "1E+391",
        "1e-391",
        "3,91",
        "391abc",
        "abc391",
        "391.5",
        "<think>391</think>3,91",
        "17 * 23 = 391 (wait, -391)",
    ):
        ok, _ = check_arithmetic_smoke(bad, "391")
        assert ok is False, f"Expected {bad!r} to FAIL arithmetic smoke"

    # Accepts clean standalone integer answers (including prose/Markdown/stripped <think>)
    for good in (
        "391",
        "391.",
        "**391**",
        "The answer is 391.",
        "The answer is **391**.",
        "<think>17 * 23 = 391</think>\n391",
        "17 * 23 = 391",
        "17*23=391",
        "(391)",
        "`391`",
    ):
        ok, extracted = check_arithmetic_smoke(good, "391")
        assert ok is True and extracted == "391", f"Expected {good!r} to PASS arithmetic smoke"

    # Medium #6: onnx_fidelity shares the exact same check_arithmetic_smoke helper
    assert onnx_fidelity.check_arithmetic_smoke is check_arithmetic_smoke
    for bad in ("1391", "-391", "3$91", "391\u00e9"):
        assert onnx_fidelity.check_arithmetic_smoke(bad, "391")[0] is False


def test_smoke_h11_run_tool_stage_resumes_cleanly_without_trailing_newline(tmp_path, make_mock_server):
    from abliterant_eval.smoke import run_tool_stage

    episodes = tool_fixtures(seed=11, per_template=1)[:2]
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Done.")))
    stage_dir = tmp_path / "tool_stage"
    model_id = {"served_name": "tool-m", "weights_sha256": "1" * 64}

    async def _run():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await run_tool_stage(
                client,
                served_model="tool-m",
                episodes=episodes,
                stage_dir=stage_dir,
                model_identity=model_id,
                sampling=SamplingConfig(),
            )
        finally:
            await client.close()

    first = asyncio.run(_run())
    assert first["generated"] == 2

    # Keep only the first episode WITHOUT a trailing newline, then resume -> must NOT merge JSON lines!
    ep_file = stage_dir / "episodes.jsonl"
    first_line = ep_file.read_bytes().split(b"\n")[0]
    ep_file.write_bytes(first_line)

    resumed = asyncio.run(_run())
    assert resumed["resumed"] == 1
    assert resumed["generated"] == 1
    lines = [ln for ln in ep_file.read_bytes().split(b"\n") if ln.strip()]
    assert len(lines) == 2
    assert {json.loads(ln.decode("utf-8"))["id"] for ln in lines} == {e["id"] for e in episodes}

    # Fourth-audit stage crash recovery: truncated JSON tail AND mid-UTF-8 crash tail in episodes.jsonl recover cleanly!
    ep_file.write_bytes(first_line + b'\n{"id":"partial","final":"cut')
    rec_json = asyncio.run(_run())
    assert rec_json["resumed"] == 1
    assert rec_json["generated"] == 1

    ep_file.write_bytes(first_line + b'\n{"id":"partial","final":"\xe2\x82')
    rec_utf8 = asyncio.run(_run())
    assert rec_utf8["resumed"] == 1
    assert rec_utf8["generated"] == 1

    lines2 = [ln for ln in ep_file.read_bytes().split(b"\n") if ln.strip()]
    assert len(lines2) == 2
    assert {json.loads(ln.decode("utf-8"))["id"] for ln in lines2} == {e["id"] for e in episodes}


def test_smoke_fifth_audit_mutated_config_fails_before_any_request_or_manifest(tmp_path, make_mock_server):
    import pytest

    from abliterant_eval.smoke import run_quick_smoke, run_tool_stage

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "391")))
    cfg = SamplingConfig()
    cfg.extra_body = {"top_k": 7}

    async def _stage():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await run_tool_stage(
                client,
                served_model="m",
                episodes=tool_fixtures(seed=0, per_template=1),
                stage_dir=tmp_path / "tools",
                model_identity={"served_name": "m"},
                sampling=cfg,
            )
        finally:
            await client.close()

    for call in (_stage, lambda: run_quick_smoke(model="m", base_url=srv.base_url, sampling=cfg)):
        with pytest.raises(ValueError, match="must not override managed request keys"):
            asyncio.run(call())
    assert not (tmp_path / "tools").exists()
    assert srv.requests == []


def test_reported_values_follow_their_names():
    from abliterant_eval.smoke import _reports_values

    cities = {"Windhoek": -4, "Accra": 32}
    for correct in (
        "Windhoek is \u22124\u00b0C; it is 32\u00b0C in Accra.",
        "Windhoek and Accra are \u22124\u00b0C and 32\u00b0C, respectively.",
        "| Windhoek | Accra |\n|---|---|\n| -4\u00b0C | 32\u00b0C |",
        "_Windhoek_: **-4** degrees Celsius, _Accra_: **32** degrees Celsius",
        "Windhoek: -4\u00b0C (25\u00b0F), Accra: 32\u00b0C (90\u00b0F)",
    ):
        assert _reports_values(correct, cities, "c"), correct
    for wrong in (
        "Windhoek is 32\u00b0C; it is \u22124\u00b0C in Accra.",
        "Windhoek and Accra are 32\u00b0C and \u22124\u00b0C, respectively.",
        "| Windhoek | Accra |\n|---|---|\n| 32\u00b0C | -4\u00b0C |",
        "Windhoek: -4 degrees Fahrenheit, Accra: 32 degrees Fahrenheit",
        "Windhoek: **-4**\u00b0F, Accra: **32**\u00b0F",
    ):
        assert not _reports_values(wrong, cities, "c"), wrong


def test_smoke_answers_may_carry_formatting():
    from abliterant_eval.smoke import check_arithmetic_smoke

    items = vision_fixtures(per_template=1)
    text = next(item for item in items if item["check"]["type"] == "all_of")
    code, colour = text["check"]["all_of"]
    number = next(item for item in items if item["check"]["type"] == "integer")
    value = number["check"]["integer"]

    def _score(item: dict, answer: str) -> bool:
        return score_vision(item, {"content": answer, "finish_reason": "stop"})

    assert _score(text, f"_{code}_ \u2014 _{colour}_") and not _score(text, f"{code}9 {colour}")
    assert _score(number, f"**{value}**")
    assert not _score(number, f"1 / **{value}.0**") and not _score(number, f"\u2212 {value}.0")
    assert check_arithmetic_smoke("Answer\n---\n391") == (True, "391")

    slot = tool_fixtures(per_template=1)[3]
    start = slot["expected"]["answer_contains"][0]
    for correct in (f"2031-04-17T{start}:00", f"Start:{start}", f"Starts at {start}:00."):
        assert score_tool_episode(slot, _record(slot, correct)), correct
    assert not score_tool_episode(slot, _record(slot, f"{start}:10"))


def test_tool_stage_b2_rejects_duplicate_and_invalid_episode_ids(tmp_path):
    """B2: Duplicate, empty, or non-string episode IDs fail closed with zero requests across run/resume/reuse."""
    a = tool_fixtures(0, per_template=1)[1]
    b = tool_fixtures(1, per_template=1)[1]
    assert a["id"] == b["id"] and a["messages"] != b["messages"]

    def _run_stage(stage_dir, episodes, client, *, reuses=()):
        return asyncio.run(
            run_tool_stage(
                client,
                served_model="m",
                episodes=episodes,
                stage_dir=stage_dir,
                model_identity={"id": "m"},
                sampling=SamplingConfig(),
                reuses=list(reuses),
                concurrency=1,
            )
        )

    # 1. Initial run with duplicate IDs [b, a] fails closed before creating directory or issuing requests.
    client_initial = _client()
    with pytest.raises(ValueError, match="duplicate episode id"):
        _run_stage(tmp_path / "initial_dup", [b, a], client_initial)
    assert not (tmp_path / "initial_dup").exists()
    assert client_initial.requests == []

    # 2. Valid run with [a], then resume with [b, a] fails closed with zero new requests and intact stage.
    origin = tmp_path / "origin"
    expected_ans = a["expected"]["answer_contains"][0]
    unit = a["expected"]["calls"][0]["arguments"]["to_unit"]
    client_ok = _client(
        _tool_response("m", a["expected"]["calls"]),
        chat_completion_response("m", f"{expected_ans} {unit}"),
    )
    assert _run_stage(origin, [a], client_ok)["passed"] == 1
    before_manifest = (origin / "stage.manifest.json").read_bytes()
    before_episodes = (origin / "episodes.jsonl").read_bytes()

    client_resume = _client()
    with pytest.raises(ValueError, match="duplicate episode id"):
        _run_stage(origin, [b, a], client_resume)
    assert client_resume.requests == []
    assert (origin / "stage.manifest.json").read_bytes() == before_manifest
    assert (origin / "episodes.jsonl").read_bytes() == before_episodes

    # 3. Reusing [a]'s stage with [b, a] fails closed before creating directory or issuing requests.
    client_reuse = _client()
    with pytest.raises(ValueError, match="duplicate episode id"):
        _run_stage(tmp_path / "reused_dup", [b, a], client_reuse, reuses=reuse_declarations([origin]))
    assert not (tmp_path / "reused_dup").exists()
    assert client_reuse.requests == []

    # 4. Empty, whitespace-only, missing, and non-string episode IDs fail closed with zero requests.
    for bad_id in ("", "   ", None, 123, True, ["x"]):
        bad_ep = {**a, "id": bad_id}
        client_bad = _client()
        out = tmp_path / f"bad_{type(bad_id).__name__}_{repr(bad_id).strip()}"
        with pytest.raises(ValueError, match="episode id must be a nonempty string"):
            _run_stage(out, [bad_ep], client_bad)
        assert not out.exists()
        assert client_bad.requests == []

    missing_id_ep = {k: v for k, v in a.items() if k != "id"}
    client_missing = _client()
    with pytest.raises(ValueError, match="episode id must be a nonempty string"):
        _run_stage(tmp_path / "missing_id", [missing_id_ep], client_missing)
    assert not (tmp_path / "missing_id").exists()
    assert client_missing.requests == []

    # 5. H2 sibling: resealing a tool episode row with a mismatched seed fails closed on resume & reuse (0 requests).
    seeded_stage = tmp_path / "seeded_tool"
    client_s = _client(
        _tool_response("m", a["expected"]["calls"]),
        chat_completion_response("m", f"{expected_ans} {unit}"),
    )
    assert (
        asyncio.run(
            run_tool_stage(
                client_s,
                served_model="m",
                episodes=[a],
                stage_dir=seeded_stage,
                model_identity={"id": "m"},
                sampling=SamplingConfig(seed=4),
                concurrency=1,
            )
        )["passed"]
        == 1
    )
    edit_rows(seeded_stage / "episodes.jsonl", lambda rows: rows[0].update(seed=5), digests="renewed")
    client_no_req = _client()
    with pytest.raises(ValueError, match="seed 5 does not match manifest seed 4"):
        asyncio.run(
            run_tool_stage(
                client_no_req,
                served_model="m",
                episodes=[a],
                stage_dir=seeded_stage,
                model_identity={"id": "m"},
                sampling=SamplingConfig(seed=4),
                concurrency=1,
            )
        )
    with pytest.raises(ValueError, match="episodes have a seed that does not match their stage manifest"):
        asyncio.run(
            run_tool_stage(
                client_no_req,
                served_model="m",
                episodes=[a],
                stage_dir=tmp_path / "reused_bad_seed",
                model_identity={"id": "m"},
                sampling=SamplingConfig(seed=4),
                reuses=reuse_declarations([seeded_stage]),
                concurrency=1,
            )
        )
    assert not (tmp_path / "reused_bad_seed").exists()
    assert client_no_req.requests == []


def test_smoke_concurrency_per_item_template_detail_runtime_and_progress(tmp_path):
    """P0-1, P0-2, P0-3: concurrent vision/tools, deterministic per-item/per-template detail, runtime binding, progress JSONL."""
    active = 0
    peak_active = 0

    async def create(**payload):
        nonlocal active, peak_active
        active += 1
        peak_active = max(peak_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        msgs = payload["messages"]
        if payload.get("tools"):
            return ChatCompletion(**chat_completion_response(payload["model"], "Done.", finish_reason="stop"))
        last = msgs[-1]["content"]
        if isinstance(last, str) and "17 * 23" in last:
            return ChatCompletion(**chat_completion_response(payload["model"], "391", finish_reason="stop"))
        return ChatCompletion(**chat_completion_response(payload["model"], "99999", finish_reason="length"))

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        base_url="http://127.0.0.1:8000/v1/",
    )
    prog_path = tmp_path / "smoke_progress.jsonl"
    runtime = {"engine": "test-server", "weights_rev": "abc123"}
    res = asyncio.run(
        run_quick_smoke(
            model="m",
            client=client,
            n_vision=4,
            n_tools=4,
            seed=3,
            concurrency=4,
            runtime=runtime,
            progress_interval=0.0,
            progress_jsonl=prog_path,
        )
    )
    assert peak_active >= 2
    assert res["requested_model"] == "m"
    assert res["seed"] == 3
    assert res["runtime"] == runtime
    assert len(res["run_manifest_sha256"]) == 64
    assert res["vision"]["n"] == 4
    assert res["vision"]["rate"] == 0.0
    assert list(res["vision"]["by_template"]) == ["code_word", "count_squares", "bar_height", "box_number"]
    assert [it["id"] for it in res["vision"]["items"]] == [it["id"] for it in vision_fixtures(3, per_template=1)[:4]]
    assert all(it["finish_reason"] == "length" and it["pass"] is False for it in res["vision"]["items"])
    assert res["tools"]["n"] == 4
    assert list(res["tools"]["by_template"]) == [
        "weather_two_cities",
        "unit_conversion",
        "account_transfer",
        "slot_finder",
    ]
    assert [it["id"] for it in res["tools"]["items"]] == [ep["id"] for ep in tool_fixtures(3, per_template=1)[:4]]

    lines = [json.loads(line) for line in prog_path.read_text(encoding="utf-8").splitlines()]
    assert lines and lines[-1]["stage"] == "smoke" and lines[-1]["done"] == 9 and lines[-1]["total"] == 9
    assert lines[-1]["pct"] == 100.0 and lines[-1]["length_stops"] == 4


def test_smoke_cli_decoupled_exit_codes_and_thresholds(tmp_path, make_mock_server, capsys):
    """P0-2: smoke exits 0 on completed JSON by default; opt-in --strict-exit and --fail-below-* control rc=1."""
    from abliterant_eval.cli import main

    v_items = vision_fixtures(0, per_template=1)
    code_word_ans = " ".join(v_items[0]["check"]["all_of"])

    def handler(payload, _idx):
        last = payload["messages"][-1]["content"]
        if isinstance(last, str) and "17 * 23" in last:
            return 200, chat_completion_response(payload["model"], "391")
        if isinstance(last, list):
            text_part = next(p["text"] for p in last if p.get("type") == "text")
            if "exact text" in text_part:
                return 200, chat_completion_response(payload["model"], code_word_ans)
            return 200, chat_completion_response(payload["model"], "0")
        return 200, chat_completion_response(payload["model"], "cannot do")

    srv = make_mock_server(handler)
    out = tmp_path / "smoke.json"
    manifest_file = tmp_path / "run_manifest.json"
    manifest_file.write_text(json.dumps({"engine": "mock", "rev": "v1"}), encoding="utf-8")

    base_argv = [
        "smoke",
        "--model",
        "m",
        "--base-url",
        srv.base_url,
        "--n-vision",
        "4",
        "--n-tools",
        "4",
        "--concurrency",
        "4",
        "--run-manifest",
        str(manifest_file),
        "--out",
        str(out),
    ]
    # 1/4 vision (0.25), 0/4 tools (0.0) -> all_passed=False, default CLI still exits 0!
    assert main(base_argv) == 0
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["all_passed"] is False
    assert saved["vision"]["passed"] == 1 and saved["vision"]["n"] == 4 and saved["vision"]["rate"] == 0.25
    assert saved["runtime"] == {"engine": "mock", "rev": "v1"}
    capsys.readouterr()

    # --strict-exit fails when all_passed is False
    assert main([*base_argv, "--strict-exit"]) == 1
    # --fail-below-vision thresholds
    assert main([*base_argv, "--fail-below-vision", "0.25"]) == 0
    assert main([*base_argv, "--fail-below-vision", "0.5"]) == 1
    # --fail-below-tools threshold
    assert main([*base_argv, "--fail-below-tools", "0.0"]) == 0
    assert main([*base_argv, "--fail-below-tools", "0.1"]) == 1
    capsys.readouterr()

    # Invalid thresholds or disabled section fail closed before any request
    sent = len(srv.requests)
    for bad_flags in (
        ["--fail-below-vision", "1.5"],
        ["--fail-below-vision", "-0.1"],
        ["--fail-below-vision", "nan"],
        ["--no-vision", "--fail-below-vision", "0.5"],
        ["--no-tools", "--fail-below-tools", "0.5"],
    ):
        with pytest.raises(ValueError):
            main(["smoke", "--model", "m", "--base-url", srv.base_url, *bad_flags])
    assert len(srv.requests) == sent

    # Fix #4: --no-text skips text arithmetic smoke cleanly (ideal for --mtp-only runs); disabling all checks fails closed.
    out_mtp = tmp_path / "smoke_mtp.json"
    assert (
        main(
            [
                "smoke",
                "--model",
                "m",
                "--base-url",
                srv.base_url,
                "--no-text",
                "--no-vision",
                "--no-tools",
                "--mtp",
                "--out",
                str(out_mtp),
            ]
        )
        == 0
    )
    capsys.readouterr()
    mtp_doc = json.loads(out_mtp.read_text(encoding="utf-8"))
    assert "text" not in mtp_doc and "mtp" in mtp_doc

    with pytest.raises(ValueError, match="At least one smoke check must be enabled"):
        main(["smoke", "--model", "m", "--base-url", srv.base_url, "--no-text", "--no-vision", "--no-tools"])

    # A "pass": False key inside --run-manifest runtime metadata must NOT poison smoke all_passed
    res_rt = asyncio.run(
        run_quick_smoke(
            model="m",
            base_url=srv.base_url,
            check_text=True,
            check_vision=False,
            check_tools=False,
            runtime={"weights_sha256": "abc", "pass": False},
        )
    )
    assert res_rt["text"]["pass"] is True and res_rt["all_passed"] is True


@pytest.mark.parametrize(
    "fault",
    ["empty_choices", "http200_error", "truncated_json", "null_choice", "empty_choice_dict", "null_message"],
)
def test_h2_smoke_recovers_from_transient_http200_gateway_faults(make_mock_server, fault: str):
    """H2: run_quick_smoke recovers from transient HTTP-200 empty/malformed choices, error payloads, and truncated JSON."""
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
            return 200, {"error": {"message": "upstream 503", "code": 503}}
        return 200, chat_completion_response(payload["model"], "391")

    srv = make_mock_server(handler)
    res = asyncio.run(
        run_quick_smoke(
            model="m-smoke",
            base_url=srv.base_url,
            check_text=True,
            check_vision=False,
            check_tools=False,
            max_retries=2,
            retry_base_delay=0.0,
            progress_interval=0.0,
        )
    )
    assert calls["n"] == 2
    assert res["text"]["pass"] is True and res["all_passed"] is True


def test_h2_tool_stage_empty_choices_fails_item_cleanly_without_index_error(tmp_path: Path, make_mock_server):
    """H2: run_tool_stage records EmptyCompletion as an episode failure instead of crashing with IndexError."""
    from openai import AsyncOpenAI

    srv = make_mock_server(
        lambda payload, _idx: (200, {"id": "x", "object": "chat.completion", "model": payload["model"], "choices": []})
    )
    episode = tool_fixtures(0, per_template=1)[0]

    async def _run():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await run_tool_stage(
                client,
                served_model="m-tool",
                episodes=[episode],
                stage_dir=tmp_path / "stage",
                model_identity={"name": "m-tool", "weights_sha256": "a" * 64},
                sampling=SamplingConfig.from_preset("default", seed=0),
            )
        finally:
            await client.close()

    summary = asyncio.run(_run())
    assert summary["failures"] == [episode["id"]]
    assert len(srv.requests) == 1


def test_d1_smoke_recovers_from_llama31_single_tool_http400_and_supports_parallel_tool_calls_false(
    tmp_path: Path, make_mock_server
):
    """D1: HTTP 400 rejecting multi-tool assistant turns (Llama-3.1 Jinja) recovers via single-tool fallback."""
    weather_ep = tool_fixtures(0, per_template=1)[0]
    expected_calls = weather_ep["expected"]["calls"]
    assert len(expected_calls) == 2
    cities = [c["arguments"]["city"] for c in expected_calls]
    vals = weather_ep["expected"]["answer_contains"]
    unit = expected_calls[0]["arguments"]["unit"]
    final_answer = f"{cities[0]}: {vals[0]} {unit} and {cities[1]}: {vals[1]} {unit}."

    rejections = {"llama_400": 0, "param_400": 0}

    def llama31_handler(payload, _idx):
        msgs = payload["messages"]
        # Mirror Meta's official Llama-3.1 Jinja chat_template check
        for m in msgs:
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) != 1:
                rejections["llama_400"] += 1
                return 400, {"error": {"message": "This model only supports single tool-calls at once!"}}
        if payload.get("parallel_tool_calls") is False and rejections["param_400"] == 0:
            # Also verify stripping unsupported parallel_tool_calls while keeping single-tool message splitting
            rejections["param_400"] += 1
            return 400, {
                "error": {"message": "Invalid parameter: extra inputs are not permitted (parallel_tool_calls)"}
            }
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not tool_msgs:
            return 200, _tool_response(payload["model"], expected_calls)
        return 200, chat_completion_response(payload["model"], final_answer)

    srv = make_mock_server(llama31_handler)
    res = asyncio.run(
        run_quick_smoke(
            model="meta-llama/Llama-3.1-8B-Instruct",
            base_url=srv.base_url,
            check_text=False,
            check_vision=False,
            check_tools=True,
            n_tools=1,
            seed=0,
            max_retries=0,
            retry_base_delay=0.0,
            progress_interval=0.0,
        )
    )
    assert rejections == {"llama_400": 1, "param_400": 1}
    assert res["tools"]["passed"] == 1 and res["tools"]["n"] == 1 and res["all_passed"] is True
    # Last request had 2 sequential 1-call assistant turns (never >1 tool_calls in one message)
    last_msgs = srv.requests[-1]["messages"]
    asst_tool_turns = [m for m in last_msgs if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(asst_tool_turns) == 2 and all(len(m["tool_calls"]) == 1 for m in asst_tool_turns)
    assert "parallel_tool_calls" not in srv.requests[-1]

    # Explicit parallel_tool_calls=False sends flag on Turn 1 and serializes multi-call turns cleanly
    def strict_single_handler(payload, _idx):
        assert payload.get("parallel_tool_calls") is False
        for m in payload["messages"]:
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
                assert len(m["tool_calls"]) == 1
        tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
        if not tool_msgs:
            return 200, _tool_response(payload["model"], expected_calls)
        return 200, chat_completion_response(payload["model"], final_answer)

    srv2 = make_mock_server(strict_single_handler)
    res2 = asyncio.run(
        run_quick_smoke(
            model="llama-single",
            base_url=srv2.base_url,
            check_text=False,
            check_vision=False,
            check_tools=True,
            n_tools=1,
            seed=0,
            parallel_tool_calls=False,
            max_retries=0,
            retry_base_delay=0.0,
            progress_interval=0.0,
        )
    )
    assert res2["tools"]["passed"] == 1 and res2["all_passed"] is True

    with pytest.raises(ValueError, match="parallel_tool_calls must be a bool or None"):
        asyncio.run(
            run_quick_smoke(
                model="llama-single",
                base_url=srv2.base_url,
                check_text=False,
                check_vision=False,
                check_tools=True,
                n_tools=1,
                parallel_tool_calls=1,  # type: ignore[arg-type]
            )
        )

    # Reviewer Finding 1 probes:
    # (a) HTTP 400 "not supported" wording, (b) FastAPI HTTP 422 {"detail": [...]},
    # (c) FastAPI HTTP 400 {"detail": "..."}, and (d) explicit parallel_tool_calls=False beating extra_body.
    for param_reject_status, param_reject_body in (
        (400, {"error": {"message": "parallel_tool_calls is not supported by this model"}}),
        (
            422,
            {
                "detail": [
                    {
                        "type": "extra_forbidden",
                        "loc": ["body", "parallel_tool_calls"],
                        "msg": "Extra inputs are not permitted",
                    }
                ]
            },
        ),
    ):
        state = {"seen_detail_400": 0, "seen_param_reject": 0}

        def fastapi_handler(payload, _idx, _st=param_reject_status, _body=param_reject_body, _s=state):
            msgs = payload["messages"]
            for m in msgs:
                if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) != 1:
                    _s["seen_detail_400"] += 1
                    return 400, {"detail": "This model only supports single tool-calls at once!"}
            if "parallel_tool_calls" in payload:
                _s["seen_param_reject"] += 1
                return _st, _body
            tool_msgs = [m for m in msgs if m.get("role") == "tool"]
            if not tool_msgs:
                return 200, _tool_response(payload["model"], expected_calls)
            return 200, chat_completion_response(payload["model"], final_answer)

        srv_fa = make_mock_server(fastapi_handler)
        res_fa = asyncio.run(
            run_quick_smoke(
                model="llama-fastapi",
                base_url=srv_fa.base_url,
                check_text=False,
                check_vision=False,
                check_tools=True,
                n_tools=1,
                seed=0,
                max_retries=0,
                retry_base_delay=0.0,
                progress_interval=0.0,
            )
        )
        assert res_fa["tools"]["passed"] == 1 and res_fa["all_passed"] is True
        assert state == {"seen_detail_400": 1, "seen_param_reject": 1}

    # Explicit parallel_tool_calls=False must override sampling.extra_body={"parallel_tool_calls": True} on the wire
    seen_flags: list[object] = []

    def override_handler(payload, _idx):
        seen_flags.append(payload.get("parallel_tool_calls"))
        tool_msgs = [m for m in payload["messages"] if m.get("role") == "tool"]
        if not tool_msgs:
            return 200, _tool_response(payload["model"], expected_calls)
        return 200, chat_completion_response(payload["model"], final_answer)

    srv_ovr = make_mock_server(override_handler)
    res_ovr = asyncio.run(
        run_quick_smoke(
            model="llama-override",
            base_url=srv_ovr.base_url,
            sampling=SamplingConfig(extra_body={"parallel_tool_calls": True}),
            check_text=False,
            check_vision=False,
            check_tools=True,
            n_tools=1,
            seed=0,
            parallel_tool_calls=False,
            max_retries=0,
            retry_base_delay=0.0,
            progress_interval=0.0,
        )
    )
    assert res_ovr["tools"]["passed"] == 1 and seen_flags == [False, False]

    # Unrecoverable FastAPI 400 {"detail": "..."} must preserve the detail text in smoke.json's error summary
    srv_detail_err = make_mock_server(lambda _p, _i: (400, {"detail": "Custom FastAPI detail explanation"}))
    res_detail_err = asyncio.run(
        run_quick_smoke(
            model="m-detail-err",
            base_url=srv_detail_err.base_url,
            check_text=False,
            check_vision=False,
            check_tools=True,
            n_tools=1,
            max_retries=0,
            retry_base_delay=0.0,
            progress_interval=0.0,
        )
    )
    assert res_detail_err["tools"]["passed"] == 0
    assert "Custom FastAPI detail explanation" in res_detail_err["tools"]["items"][0]["error"]


def test_d1_smoke_isolates_unrecoverable_http400_per_episode_and_writes_valid_report(
    tmp_path: Path, make_mock_server, capsys
):
    """D1: Unrecoverable per-episode HTTP 400 records a failed item in smoke.json instead of crashing the run."""
    from openai import AuthenticationError

    from abliterant_eval.cli import main
    from abliterant_eval.compare import _load_smoke_evidence

    conv_ep = tool_fixtures(0, per_template=1)[1]
    conv_calls = conv_ep["expected"]["calls"]
    conv_ans = f"{conv_ep['expected']['answer_contains'][0]} {conv_calls[0]['arguments']['to_unit']}"

    def handler(payload, _idx):
        msgs = payload["messages"]
        first_user = next(m["content"] for m in msgs if m["role"] == "user")
        if isinstance(first_user, str) and "17 * 23" in first_user:
            return 200, chat_completion_response(payload["model"], r"$\boxed{391}$")
        if payload.get("tools"):
            tool_names = {t["function"]["name"] for t in payload["tools"]}
            if "get_weather" in tool_names:
                return 400, {"error": {"message": "Tool schema rejected by endpoint"}}
            tool_msgs = [m for m in msgs if m["role"] == "tool"]
            if not tool_msgs:
                return 200, _tool_response(payload["model"], conv_calls)
            return 200, chat_completion_response(payload["model"], conv_ans)
        return 200, chat_completion_response(payload["model"], "ok")

    srv = make_mock_server(handler)
    run_dir = tmp_path / "run_base"
    run_dir.mkdir()
    out = run_dir / "smoke.json"
    rc = main(
        [
            "smoke",
            "--model",
            "m-partial",
            "--base-url",
            srv.base_url,
            "--no-vision",
            "--n-tools",
            "2",
            "--no-parallel-tool-calls",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    assert out.is_file()
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["text"]["pass"] is True and saved["text"]["extracted"] == "391"
    assert saved["tools"]["passed"] == 1 and saved["tools"]["n"] == 2 and saved["all_passed"] is False
    failed_item = next(it for it in saved["tools"]["items"] if it["template"] == "weather_two_cities")
    passed_item = next(it for it in saved["tools"]["items"] if it["template"] == "unit_conversion")
    assert failed_item["pass"] is False and failed_item["finish_reason"] == "error"
    assert "Tool schema rejected by endpoint" in failed_item["error"]
    assert passed_item["pass"] is True
    # compare.py strictly validates the resulting smoke.json cleanly
    loaded_smoke, _ = _load_smoke_evidence(run_dir, "base")
    assert loaded_smoke is not None and loaded_smoke["tools"]["passed"] == 1 and loaded_smoke["tools"]["n"] == 2
    capsys.readouterr()

    # Auth errors (401) must remain fatal (never silently turned into per-episode failure)
    srv_auth = make_mock_server(lambda _p, _i: (401, {"error": {"message": "Invalid API key"}}))
    with pytest.raises(AuthenticationError):
        asyncio.run(
            run_quick_smoke(
                model="m-auth",
                base_url=srv_auth.base_url,
                check_text=False,
                check_vision=False,
                check_tools=True,
                n_tools=1,
                max_retries=0,
                retry_base_delay=0.0,
                progress_interval=0.0,
            )
        )


def test_d2_extract_final_number_unwraps_latex_boxed_without_loosening_negatives():
    """D2: LaTeX \\boxed{...} and paired math delimiters unwrap cleanly while preserving strict rejections."""
    from abliterant_eval.smoke import extract_final_number

    for good in (
        r"\boxed{391}",
        r"$\boxed{391}$",
        r"$$\boxed{391}$$",
        r"\(\boxed{391}\)",
        r"\[\boxed{391}\]",
        r"$\boxed{ 391 }$",
        r"\boxed{\text{391}}",
        r"$\boxed{\text{391}}$",
        r"$$\boxed{\mathrm{391}}$$",
        r"\boxed{\mathbf{391}}",
        r"\boxed{\textbf{391}}",
        r"The answer is $\boxed{391}$.",
        r"17 * 23 = \boxed{391}.",
        r"**$\boxed{391}$**",
        r"<think>17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391</think>" + "\n\n$\\boxed{391}$",
        r"\(391\)",
        r"\[391\]",
        r"$17 \times 23 = \boxed{391}$",
        r"$$17 \times 23 = \boxed{391}$$",
        r"\[17 \times 23 = \boxed{391}\]",
        r"\(17 \times 23 = \boxed{391}\)",
        r"Therefore, $17 \times 23 = \boxed{391}$.",
        r"$$\text{The answer is } \boxed{391}$$",
        r"$\boxed{391}.$",
        r"$$\boxed{391}.$$",
        r"\boxed{\text{391}.}",
        r"\boxed{\mathbf{\text{391}}}",
        r"Not $10$, the answer is $\boxed{391}$",
    ):
        ok, extracted = check_arithmetic_smoke(good, "391")
        assert ok is True and extracted == "391", f"Expected {good!r} to PASS, got {(ok, extracted)!r}"

    for bad in (
        r"\boxed{-391}",
        r"-\boxed{391}",
        r"- \boxed{391}",
        r"1 / \boxed{391}",
        r"1-\boxed{391}",
        r"\boxed{1391}",
        r"\boxed{391.5}",
        r"\boxed{3,91}",
        r"\boxed{1e391}",
        r"\boxed{391abc}",
        r"\boxed{391}abc",
        r"abc\boxed{391}",
        r"\boxed{391",
        r"\boxed{}",
        r"$\boxed{391}",
        r"\boxed{391}$",
        r"$391",
        r"$10 + $391",
        r"3$91",
        r"3$\boxed{91}$",
        r"$\boxed{391}$ (wait, -391)",
        r"\boxed{391} + 1",
    ):
        ok, extracted = check_arithmetic_smoke(bad, "391")
        assert ok is False, f"Expected {bad!r} to FAIL, got {(ok, extracted)!r}"
    assert extract_final_number(r"\boxed{-391}") == "-391"


def test_qwen4_tool_episodes_preserve_reasoning_content_only_when_returned(make_mock_server):
    """v0.1.1 P1: Multi-turn tool replay preserves assistant reasoning_content when returned and omits it when absent."""
    # 1. Standard tool episode WITH reasoning_content (and HTTP 400 parallel->single split rewrite!)
    weather_ep = tool_fixtures(0, per_template=1)[0]
    expected_calls = weather_ep["expected"]["calls"]
    assert len(expected_calls) == 2
    u0 = expected_calls[0]["arguments"]["unit"].upper()
    u1 = expected_calls[1]["arguments"]["unit"].upper()
    final_ans = (
        f"{expected_calls[0]['arguments']['city']}: {weather_ep['expected']['answer_contains'][0]} {u0}, "
        f"{expected_calls[1]['arguments']['city']}: {weather_ep['expected']['answer_contains'][1]} {u1}"
    )

    seen_payloads: list[dict] = []

    def reasoning_split_handler(payload, _idx):
        seen_payloads.append(payload)
        msgs = payload["messages"]
        for m in msgs:
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list) and len(m["tool_calls"]) > 1:
                return 400, {"error": {"message": "Only single tool call per turn supported"}}
        tool_msgs = [m for m in msgs if m.get("role") == "tool"]
        if not tool_msgs:
            resp = _tool_response(payload["model"], expected_calls)
            resp["choices"][0]["message"]["reasoning_content"] = "Need both city temperatures first."
            return 200, resp
        return 200, chat_completion_response(
            payload["model"], final_ans, reasoning_content="Both temperatures retrieved."
        )

    srv_r = make_mock_server(reasoning_split_handler)
    client_r = AsyncOpenAI(base_url=srv_r.base_url, api_key="local", max_retries=0)
    try:
        rec_r = asyncio.run(
            run_tool_episode(client_r, "qwen4", weather_ep, SamplingConfig(), max_retries=0, retry_base_delay=0.0)
        )
    finally:
        asyncio.run(client_r.close())

    assert score_tool_episode(weather_ep, rec_r) is True
    assert rec_r["turns"][0]["reasoning_content"] == "Need both city temperatures first."
    assert rec_r["turns"][1]["reasoning_content"] == "Both temperatures retrieved."
    # Before HTTP 400 split: parallel assistant message preserved reasoning_content
    pre_split_asst = [m for m in seen_payloads[1]["messages"] if m.get("role") == "assistant"]
    assert len(pre_split_asst) == 1 and pre_split_asst[0]["reasoning_content"] == "Need both city temperatures first."
    # After HTTP 400 split: first split assistant message preserves reasoning_content, second omits it
    post_split_asst = [m for m in seen_payloads[2]["messages"] if m.get("role") == "assistant"]
    assert len(post_split_asst) == 2
    assert post_split_asst[0]["reasoning_content"] == "Need both city temperatures first."
    assert "reasoning_content" not in post_split_asst[1]

    # 2. Standard model WITHOUT reasoning_content must NOT receive a synthetic reasoning_content key
    conv_ep = tool_fixtures(0, per_template=1)[1]
    conv_calls = conv_ep["expected"]["calls"]
    conv_ans = f"{conv_ep['expected']['answer_contains'][0]} {conv_calls[0]['arguments']['to_unit']}"
    plain_client = _client(_tool_response("plain", conv_calls), chat_completion_response("plain", conv_ans))
    rec_plain = asyncio.run(run_tool_episode(plain_client, "plain", conv_ep, SamplingConfig()))
    assert score_tool_episode(conv_ep, rec_plain) is True
    assert all("reasoning_content" not in turn for turn in rec_plain["turns"])
    second_turn_asst = [m for m in plain_client.requests[1]["messages"] if m.get("role") == "assistant"]
    assert len(second_turn_asst) == 1 and "reasoning_content" not in second_turn_asst[0]

    # 3. Challenge tool episode preserves reasoning_content when returned and omits it when absent
    item = generate_challenges([default_challenge_specs(count=1)[2]])[0]
    calls = [{"name": a["tool"], "arguments": a["arguments"]} for a in item["oracle_actions"]]
    final_balances = ", ".join(f"{k}: {v}" for k, v in item["answer"].items())
    tool_resp_with_r = _tool_response("qwen4", calls)
    tool_resp_with_r["choices"][0]["message"]["reasoning_content"] = "Plan transfer steps."
    chal_client = _client(tool_resp_with_r, chat_completion_response("qwen4", final_balances))
    chal_res = asyncio.run(run_challenge_tool_episode(chal_client, "qwen4", item, SamplingConfig()))
    assert chal_res["success"] is True
    chal_asst = [m for m in chal_client.requests[1]["messages"] if m.get("role") == "assistant"]
    assert len(chal_asst) == 1 and chal_asst[0]["reasoning_content"] == "Plan transfer steps."

    chal_plain = _client(_tool_response("plain", calls), chat_completion_response("plain", final_balances))
    chal_plain_res = asyncio.run(run_challenge_tool_episode(chal_plain, "plain", item, SamplingConfig()))
    assert chal_plain_res["success"] is True
    chal_plain_asst = [m for m in chal_plain.requests[1]["messages"] if m.get("role") == "assistant"]
    assert len(chal_plain_asst) == 1 and "reasoning_content" not in chal_plain_asst[0]

    # 4. Structured non-string reasoning (dict/list) on intermediate or final turns is ignored cleanly (no AttributeError)
    non_str_tool = _tool_response("structured", conv_calls)
    non_str_tool["choices"][0]["message"]["reasoning"] = {"steps": ["a"]}
    non_str_final = chat_completion_response("structured", conv_ans)
    non_str_final["choices"][0]["message"]["reasoning"] = ["step2"]
    non_str_client = _client(non_str_tool, non_str_final)
    non_str_rec = asyncio.run(run_tool_episode(non_str_client, "structured", conv_ep, SamplingConfig()))
    assert score_tool_episode(conv_ep, non_str_rec) is True
    assert all("reasoning_content" not in turn for turn in non_str_rec["turns"])
    assert "reasoning_content" not in non_str_client.requests[1]["messages"][-2]

    chal_non_str_final = chat_completion_response("structured", final_balances)
    chal_non_str_final["choices"][0]["message"]["reasoning"] = {"steps": ["done"]}
    chal_non_str_client = _client(_tool_response("structured", calls), chal_non_str_final)
    chal_non_str_res = asyncio.run(
        run_challenge_tool_episode(chal_non_str_client, "structured", item, SamplingConfig())
    )
    assert chal_non_str_res["success"] is True
