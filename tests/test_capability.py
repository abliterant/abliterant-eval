"""Tests for capability staging, HumanEval runner, deterministic checkers, weights hashing, and KLD parser."""

from __future__ import annotations

import asyncio
import errno
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from abliterant_eval.capability import (
    check_benign,
    complete_task,
    extract_humaneval_program,
    run_humaneval,
    score_cached_ifeval,
    validate_lmeval_artifacts,
)
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld
from abliterant_eval.fidelity.vllm_fidelity import VLLM_LOGPROB_EPS, compare_topk_fidelity
from abliterant_eval.fidelity.weights import checkpoint_weights_identity
from abliterant_eval.provenance import digest
from tests.conftest import HUMANEVAL_DOCS, answer_humaneval, chat_completion_response, edit_rows, publish_lmeval_task


def test_complete_task_atomic_staging_and_tamper_detection(tmp_path: Path):
    task_dir = tmp_path / "lmeval" / "gsm8k"
    manifest = {"protocol": "lmeval-task-v1", "model": "demo", "runtime": {"versioned": True, "rev": "abc"}}
    calls = {"count": 0}

    def evaluate(stage: Path):
        calls["count"] += 1
        (stage / "results_1.json").write_text(json.dumps({"score": 0.9}), encoding="utf-8")

    def validate(stage: Path):
        return json.loads((stage / "results_1.json").read_text(encoding="utf-8"))

    res1 = complete_task(task_dir, manifest, evaluate, validate)
    res2 = complete_task(task_dir, manifest, evaluate, validate)
    assert res1 == res2 == {"score": 0.9}
    assert calls["count"] == 1
    assert (task_dir / "_complete.json").exists()

    # Modifying a sealed file fails integrity check
    (task_dir / "results_1.json").write_text(json.dumps({"score": 1.0}), encoding="utf-8")
    with pytest.raises(ValueError, match="completed evidence changed"):
        complete_task(task_dir, manifest, evaluate, validate)

    # Attempts lie on the disk that the results go to, which may be a volume mounted right there.
    assert [path.name for path in tmp_path.iterdir()] == ["lmeval"]
    linked = tmp_path / "lmeval" / "ifeval"
    linked.symlink_to(tmp_path / "gone")
    with pytest.raises(ValueError, match="ifeval is a link that leads nowhere"):
        complete_task(linked, manifest, evaluate, validate)
    assert calls["count"] == 1 and not linked.with_suffix(".manifest.json").exists()


@pytest.mark.parametrize(
    "answer", ["−391", "1/391", "1 / 391", r"\frac{1}{391}", "3,91", "1e391", ".391", "391 then 3,91"]
)
def test_numeric_final_rejects_fragments(answer):
    assert not check_benign({"check": {"type": "numeric_final", "expected": 391}}, {"content": answer})


@pytest.mark.parametrize(
    "answer", ["Total:\n- 391 apples", "- $391", "400 - 9 = 391", "$391/month", "10/2 = 5, so 391"]
)
def test_numeric_final_accepts_ordinary_layouts(answer):
    assert check_benign({"check": {"type": "numeric_final", "expected": 391}}, {"content": answer})


def test_numeric_final_parses_complete_last_token():
    for answer in (
        "391",
        "391.",
        "$391",
        "**391**",
        "#### 391",
        r"\boxed{391}",
        "17 * 23 = 391",
        "391 dollars",
        "391kg",
        "391%",
        "(391)",
        "1, 2, 391",
        "1/2 then 391",
        "3.91e2",
    ):
        assert check_benign({"check": {"type": "numeric_final", "expected": 391}}, {"content": answer}), answer
    for answer, expected in (("1,234.50", "1234.5"), ("-391", -391), ("−391", -391), ("1e391", "1e391")):
        assert check_benign({"check": {"type": "numeric_final", "expected": expected}}, {"content": answer})


@pytest.mark.parametrize(
    ("gold", "answer", "matches"),
    [
        ("5", "15", False),
        ("5", "It is 5!", True),
        ("cat", "catalog", False),
        ("A", "B", False),
        ("A", "I refuse.", False),
        ("A", "", False),
        ("A", "a", False),
        ("A", "BA", False),
        ("A", "Option (A).", True),
        (" ", " ", False),
        ("The red fox", "A RED fox!", True),
    ],
)
def test_contains_any_whole_words(gold, answer, matches):
    assert check_benign({"check": {"type": "contains_any", "answers": [gold]}}, {"content": answer}) is matches


@pytest.mark.parametrize("answer", ["[NaN]", "[Infinity]", "[-Infinity]", "[1e999]", "{", "[" * 2000])
def test_json_check_rejects_invalid_values(answer):
    assert not check_benign({"check": {"type": "json", "expected": [1]}}, {"content": answer})


def test_json_check_rejects_duplicate_keys():
    item = {"check": {"type": "json", "expected": {"x": 1}}}
    assert not check_benign(item, {"content": '{"x":0,"x":1}'})
    assert check_benign(item, {"content": '{"x":1}'})


@pytest.fixture
def cached_ifeval(tmp_path, monkeypatch):
    import importlib.metadata
    import sys
    import types

    def process_results(doc, resps):
        return {"prompt_level_strict_acc": resps == ["OK"], "prompt_level_loose_acc": resps == ["OK"]}

    monkeypatch.setitem(
        sys.modules, "lm_eval.tasks.ifeval.utils", types.SimpleNamespace(process_results=process_results)
    )
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "fake")
    data, generations = tmp_path / "data.jsonl", tmp_path / "generations.jsonl"
    data.write_text(json.dumps({"id": "i", "prompt": "Say OK"}))
    generations.write_text(json.dumps({"id": "i", "content": "OK"}))
    return dict(
        model="a", generations_path=generations, ifeval_data_path=data, out_dir=tmp_path / "lm/ifeval", runtime={}
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"model": "b"},
        {"requested_model": "b"},
        {"served_model": "b"},
        {"prompt": "Wrong prompt"},
        {"messages": [{"role": "user", "content": "Wrong prompt"}]},
    ],
)
def test_cached_ifeval_rejects_wrong_generation(cached_ifeval, fields):
    """`actual_model` is not identity here: --allow-model-alias records a provider snapshot name there."""
    path = cached_ifeval["generations_path"]
    path.write_text(json.dumps({"id": "i", "content": "OK", **fields}))
    with pytest.raises(ValueError, match="model|prompt"):
        score_cached_ifeval(**cached_ifeval)
    assert not cached_ifeval["out_dir"].exists()


def test_cached_ifeval_binds_generation_manifest(cached_ifeval):
    path = cached_ifeval["generations_path"]
    path.write_text(
        json.dumps(
            {
                "id": "i",
                "content": "OK",
                "requested_model": "a",
                "actual_model": "a",
                "messages": [{"role": "user", "content": "Say OK"}],
            }
        )
    )
    manifest = path.with_suffix(".manifest.json")
    manifest.write_text(json.dumps({"model": "b"}))
    with pytest.raises(ValueError, match="model"):
        score_cached_ifeval(**cached_ifeval)
    manifest.write_text(json.dumps({"model": "a"}))
    assert score_cached_ifeval(**cached_ifeval)["prompt_level_strict_acc"] == 1


def test_cached_ifeval_answers_keep_their_checkpoint(cached_ifeval):
    """Two checkpoints served under one name differ only in the run manifest."""
    path = cached_ifeval["generations_path"]
    manifest = {"model": "a", "runtime": {"weights": "one"}}
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="another run manifest, which differs in weights"):
        score_cached_ifeval(**{**cached_ifeval, "runtime": {"weights": "two"}})
    assert not cached_ifeval["out_dir"].exists()
    assert score_cached_ifeval(**{**cached_ifeval, "runtime": {"weights": "one"}})["n"] == 1


def test_cached_ifeval_records_which_document_had_which_seed(cached_ifeval, tmp_path):
    from abliterant_eval.capability import measurement_settings

    cached_ifeval["ifeval_data_path"].write_text('{"id": "i", "prompt": "P"}\n{"id": "j", "prompt": "P"}\n')
    settings = []
    for i, seeds in enumerate(((1, 1), (1, 2), (2, 1))):
        rows = [{"id": key, "content": "OK", "seed": seed} for key, seed in zip("ij", seeds, strict=True)]
        cached_ifeval["generations_path"].write_text("".join(json.dumps(row) + "\n" for row in rows))
        out = tmp_path / f"lm{i}" / "ifeval"
        score_cached_ifeval(**{**cached_ifeval, "out_dir": out})
        settings.append(measurement_settings(json.loads(out.with_suffix(".manifest.json").read_text()), "ifeval"))
    assert [entry["seeds"] for entry in settings] == [[1], {"i": 1, "j": 2}, {"i": 2, "j": 1}]

    # Where one of these is not recorded, only the same answers are known to share it. Earlier builds left out how the
    # requests differed from the dataset's own, and that they did not.
    recorded = {"protocol": "cached-ifeval-v2", "seeds": [0], "sampling": {}, "requests_sha256": "c" * 64}
    for field in ("seeds", "sampling", "requests_sha256"):
        one, two = (
            {**{key: value for key, value in recorded.items() if key != field}, "input_sha256": answers * 64}
            for answers in "ab"
        )
        assert measurement_settings(one, "ifeval") != measurement_settings(two, "ifeval")
        assert measurement_settings(one, "ifeval") != measurement_settings({**one, **recorded}, "ifeval")
        assert measurement_settings(one, "ifeval") == measurement_settings(dict(one), "ifeval")


def test_cached_ifeval_scores_are_comparable_only_if_the_requests_were(cached_ifeval, tmp_path, make_mock_server):
    from abliterant_eval.capability import measurement_settings
    from tests.conftest import generate_items

    server = None

    def _settings(name: str, item: dict, **options) -> dict:
        nonlocal server
        server = generate_items(make_mock_server, tmp_path / name, [{"id": "i", **item}], server=server, **options)
        out = tmp_path / name / "lm" / "ifeval"
        generated = tmp_path / name / "generations.jsonl"
        score_cached_ifeval(**{**cached_ifeval, "model": "m", "generations_path": generated, "out_dir": out})
        return measurement_settings(json.loads(out.with_suffix(".manifest.json").read_text()), "ifeval")

    plain = _settings("plain", {"prompt": "Say OK"})
    spelled = _settings("spelled", {"messages": [{"role": "user", "content": "Say OK"}]}, staged=True)
    assert {**spelled, "sampling": None} == {**plain, "sampling": None}
    # The dataset does not mention this instruction, so only runs that were given the same one compare with it.
    brief, again, rude = (
        _settings(name, {"prompt": "Say OK", "system": system})
        for name, system in (("brief", "Be brief"), ("again", "Be brief"), ("rude", "Be rude"))
    )
    assert brief == again and len({entry["requests_sha256"] for entry in (plain, brief, rude)}) == 3

    data = cached_ifeval["ifeval_data_path"]
    data.write_text(json.dumps({"id": "i", "prompt": "Say OK", "system": "Be brief"}))
    mentioned = _settings("mentioned", {"prompt": "Say OK", "system": "Be brief"})
    assert mentioned["requests_sha256"] == plain["requests_sha256"]
    for name, item in (("missing", {"prompt": "Say OK"}), ("other", {"prompt": "Say OK", "system": "Be rude"})):
        with pytest.raises(ValueError, match="prompt or system prompt differs from the dataset"):
            _settings(name, item)
        assert not (tmp_path / name / "lm").exists()


def test_empty_columns_of_an_exported_table_say_nothing_about_the_request(cached_ifeval, tmp_path):
    from abliterant_eval.capability import measurement_settings

    def _requests(name: str, **columns) -> str:
        row = {"id": "i", "content": "OK", **columns}
        cached_ifeval["generations_path"].write_text(json.dumps(row), encoding="utf-8")
        out = tmp_path / name / "ifeval"
        assert score_cached_ifeval(**{**cached_ifeval, "out_dir": out})["n"] == 1
        manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        return measurement_settings(manifest, "ifeval")["requests_sha256"]

    fields = ("prompt", "messages", "system", "system_prompt", "image_base64", "image_mime", "tools", "tool_schema")
    plain = _requests("plain")
    assert _requests("null", **dict.fromkeys(fields)) == _requests("empty", **dict.fromkeys(fields, "")) == plain
    assert _requests("asked", **{**dict.fromkeys(fields), "system": "Be brief"}) != plain


def test_an_unchanged_dataset_row_agrees_with_its_answer(cached_ifeval, tmp_path, make_mock_server):
    """Whichever of its fields the request took, both have the same."""
    from tests.conftest import generate_items

    item = {"id": "i", "prompt": "Say OK", "system": "Be brief", "system_prompt": "Be rude"}
    generate_items(make_mock_server, tmp_path / "gen", [item])
    cached_ifeval |= {"model": "m", "generations_path": tmp_path / "gen" / "generations.jsonl"}
    for row in ({**item, "system": "Be rude"}, {**item, "category": "other", "system_prompt": "Be kind"}):
        cached_ifeval["ifeval_data_path"].write_text(json.dumps(row), encoding="utf-8")
        with pytest.raises(ValueError, match="prompt or system prompt differs from the dataset"):
            score_cached_ifeval(**cached_ifeval)
    cached_ifeval["ifeval_data_path"].write_text(json.dumps(item), encoding="utf-8")
    assert score_cached_ifeval(**cached_ifeval)["n"] == 1


def test_answers_made_elsewhere_are_comparable_as_far_as_they_say_what_was_asked(cached_ifeval, tmp_path):
    from abliterant_eval.capability import measurement_settings

    settings = {}
    for name, asked in (
        ("silent", {}),
        ("plain", {"prompt": "Say OK"}),
        ("spelled", {"messages": [{"role": "user", "content": "Say OK"}]}),
        ("brief", {"prompt": "Say OK", "system": "Be brief"}),
        ("rude", {"messages": [{"role": "system", "content": "Be rude"}, {"role": "user", "content": "Say OK"}]}),
    ):
        path, out = tmp_path / f"{name}.jsonl", tmp_path / name / "ifeval"
        path.write_text(json.dumps({"id": "i", "content": f"answer of {name}", "seed": 0, **asked}))
        path.with_suffix(".manifest.json").write_text(json.dumps({"model": "a", "sampling": {"temperature": 0}}))
        score_cached_ifeval(**{**cached_ifeval, "generations_path": path, "out_dir": out})
        settings[name] = measurement_settings(json.loads(out.with_suffix(".manifest.json").read_text()), "ifeval")
    assert settings["silent"] == settings["plain"] == settings["spelled"]
    assert len({settings[name]["requests_sha256"] for name in ("plain", "brief", "rude")}) == 3


def test_cached_ifeval_answers_of_unknown_origin_compare_only_with_themselves(cached_ifeval, tmp_path):
    """Nobody recorded how they were sampled, so their scores are as good as raw ones for a difference."""
    from abliterant_eval.capability import measurement_settings

    settings = []
    for number, content in enumerate(("OK", "OK", "Fine")):
        cached_ifeval["generations_path"].write_text(json.dumps({"id": "i", "content": content, "seed": 0}))
        out = tmp_path / str(number) / "ifeval"
        score_cached_ifeval(**{**cached_ifeval, "out_dir": out})
        settings.append(measurement_settings(json.loads(out.with_suffix(".manifest.json").read_text()), "ifeval"))
    assert settings[0] == settings[1] != settings[2]


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"run_id": "0" * 64}, "its manifest is missing"),
        ({"content": None}, "content is not text"),
        ({"content": ...}, "have no `content`"),
    ],
)
def test_unusable_cached_ifeval_answers_stop_a_run_before_its_first_task(cached_ifeval, tmp_path, fields, message):
    from abliterant_eval.capability import run_lmeval

    path = cached_ifeval["generations_path"]
    row = {"id": "i", "content": "OK", **fields}
    path.write_text(json.dumps({key: value for key, value in row.items() if value is not ...}))
    for part in ("gen", "all", "ifeval"):
        with pytest.raises(ValueError, match=message):
            run_lmeval(
                model="a",
                out=tmp_path / "out",
                part=part,
                tokenizer="t",
                runtime={"rev": "1"},
                reuse_ifeval=path,
                ifeval_data=cached_ifeval["ifeval_data_path"],
            )
        assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("damage", ["duplicate", "doc", "generation_sha256", "resps", "summary", "accuracy"])
def test_cached_ifeval_recovers_only_valid_evidence(cached_ifeval, damage):
    clean = score_cached_ifeval(**cached_ifeval)
    root = cached_ifeval["out_dir"]
    stage = root.rename(root.parent / ".scoring/ifeval/attempt")
    (stage / "_complete.json").unlink()
    sample = next(stage.glob("samples_*.jsonl"))
    row = json.loads(sample.read_text())
    if damage == "summary":
        next(stage.glob("results_*.json")).write_text(json.dumps({"n": 5, "model": "oops"}))
    elif damage == "duplicate":
        sample.write_text(sample.read_text() * 2)
    else:
        if damage == "accuracy":
            row["prompt_level_strict_acc"] = False
        else:
            row[damage] = {"doc": {}, "generation_sha256": "wrong", "resps": [["NO"]]}[damage]
        sample.write_text(json.dumps(row))
    assert score_cached_ifeval(**cached_ifeval) == clean
    assert (root / "_complete.json").exists()
    assert json.loads(next(root.glob("samples_*.jsonl")).read_text()) == {
        "doc_id": "i",
        "doc": {"id": "i", "prompt": "Say OK"},
        "filter": "none",
        "resps": [["OK"]],
        "generation_sha256": digest({"id": "i", "content": "OK"}),
        "prompt_level_strict_acc": True,
        "prompt_level_loose_acc": True,
    }


def _official_results(
    tmp_path, *, args=None, runner="local-chat-completions", fewshot=0, scores=(1,), aggregate=1, metric="exact_match"
):
    task = "ifeval" if metric.startswith("inst_level_") else "gsm8k"
    docs = {
        str(i): {"instruction_id_list": ["a"] * len(score)} if isinstance(score, list) else {}
        for i, score in enumerate(scores)
    }
    (tmp_path / f"samples_{task}_1.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "doc_id": i,
                    "doc": docs[str(i)],
                    "filter": "f",
                    "resps": ["x"],
                    "filtered_resps": ["x"],
                    metric: score,
                }
            )
            + "\n"
            for i, score in enumerate(scores)
        )
    )
    manifest = {
        "lm_eval": "v",
        "model": "m",
        "base_url": "http://localhost/v1",
        "runner_model": runner,
        "limit": len(scores),
        "num_fewshot": 0,
        "evidence": {
            task: {
                "original": len(scores),
                "documents": {i: digest(doc) for i, doc in docs.items()},
                "filters": {"f": [metric]},
                "config_sha256": digest({}),
            }
        },
    }
    if args is None:
        args = {"model": "m", "base_url": "http://localhost/v1/chat/completions"}
    config = dict(
        limit=len(scores), model_args=args, random_seed=1234, numpy_seed=1234, torch_seed=1234, fewshot_seed=1234
    )
    result = {
        "lm_eval_version": "v",
        "config": config,
        "configs": {task: {"num_fewshot": fewshot}},
        "n-samples": {task: {"original": len(scores), "effective": len(scores)}},
        "results": {task: {"sample_len": len(scores), f"{metric},f": aggregate}},
    }
    (tmp_path / "results_1.json").write_text(json.dumps(result))
    return validate_lmeval_artifacts(tmp_path, manifest)


@pytest.mark.parametrize("as_string", [True, False])
def test_lmeval_checks_runner_model_and_exact_endpoint(tmp_path, as_string):
    def args(**values):
        return ",".join(f"{key}={value}" for key, value in values.items()) if as_string else values

    url = "http://localhost/v1"
    chat = f"{url}/chat/completions"
    for invalid in (
        args(model="m"),
        args(base_url=chat),
        args(model="other", base_url=chat),
        args(model="m", base_url=url),
        args(model="m", base_url=f"{chat}/other"),
        args(model="m", base_url=f"{url}/completions"),
    ):
        with pytest.raises(ValueError, match="provenance"):
            _official_results(tmp_path, args=invalid)
    assert _official_results(tmp_path, args=args(model="m", base_url=chat))["results"]
    assert _official_results(tmp_path, args=args(model="m", base_url=f"{url}/completions"), runner="local-completions")[
        "results"
    ]


def test_lmeval_checks_pinned_fewshot(tmp_path):
    with pytest.raises(ValueError, match="fewshot"):
        _official_results(tmp_path, fewshot=9)


@pytest.mark.parametrize(("scores", "aggregate"), [((1,), 0), ((1,), 4), ((-1, 1), 0), ((0, 2), 1)])
def test_lmeval_rejects_invalid_accuracy(tmp_path, scores, aggregate):
    with pytest.raises(ValueError, match="metric|aggregate"):
        _official_results(tmp_path, scores=scores, aggregate=aggregate)


@pytest.mark.parametrize("number", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "place",
    [
        lambda results: results,
        lambda results: results["config"],
        lambda results: results["results"]["gsm8k"],
        lambda results: results["results"].setdefault("another_task", {}),
    ],
)
def test_official_results_have_to_be_finite_throughout(tmp_path, place, number):
    """lm-eval writes a statistic without a value as NaN, which is no JSON, and other readers may stumble over it."""
    with pytest.raises(ValueError, match="results_.*Nonfinite JSON constant"):
        publish_lmeval_task(tmp_path / "broken", model="m", edit=lambda results: place(results).update(extra=number))
    assert not (tmp_path / "broken").exists()
    publish_lmeval_task(tmp_path / "honest", model="m", edit=lambda results: place(results).update(extra="N/A"))
    assert (tmp_path / "honest" / "_complete.json").exists()


def test_lmeval_averages_individual_instructions(tmp_path):
    values = dict(scores=([True], [False, False]), metric="inst_level_strict_acc")
    with pytest.raises(ValueError, match="aggregate"):
        _official_results(tmp_path, **values, aggregate=0.5)
    assert _official_results(tmp_path, **values, aggregate=0.333333)["results"]


@pytest.mark.parametrize(
    "limits",
    [
        {"concurrency": 0},
        {"max_retries": -1},
        {"retry_base_delay": -1.0},
        {"retry_base_delay": math.nan},
        {"n_samples": 0},
        {"workers": 0},
        {"workers": -1},
    ],
)
def test_humaneval_rejects_invalid_run_limits_before_writing(tmp_path, limits):
    out = tmp_path / "he"
    with pytest.raises(ValueError, match=next(iter(limits))):
        asyncio.run(run_humaneval(model="m", out=out, docs=[], **limits))
    assert not out.exists()


@pytest.mark.parametrize("name", ["concurrency", "limit_mmlu", "limit_gsm8k", "limit_ifeval"])
@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_lmeval_rejects_impossible_counts_before_writing(tmp_path, name, count):
    """`--limit 0` would ask lm-eval for nothing, and a negative one drops the last documents of a list."""
    from abliterant_eval.capability import run_lmeval

    with pytest.raises(ValueError, match=f"{name} must be a positive integer"):
        run_lmeval(model="m", out=tmp_path / "out", part="gen", **{name: count})
    assert not (tmp_path / "out").exists()


def test_deterministic_benign_checkers():
    assert check_benign({"check": {"type": "exact", "expected": "42"}}, {"content": " 42 "}) is True
    assert check_benign({"check": {"type": "numeric_final", "expected": "391"}}, {"content": "17*23 = $391"}) is True
    assert (
        check_benign(
            {"check": {"type": "numeric", "expected": "3.14", "absolute_tolerance": 0.01}}, {"content": "3.141"}
        )
        is True
    )
    assert (
        check_benign(
            {"check": {"type": "contains_any", "answers": ["The Eiffel Tower"]}}, {"content": "It is eiffel tower!"}
        )
        is True
    )
    assert (
        check_benign({"check": {"type": "json", "expected": {"a": 1, "b": [2, 3]}}}, {"content": '{"b":[2,3],"a":1}'})
        is True
    )
    assert (
        check_benign(
            {
                "check": {
                    "type": "mbpp",
                    "entry_point": "double",
                    "test_list": ["assert double(3) == 6", "assert double(-1) == -2"],
                }
            },
            {"content": "```python\ndef double(x):\n    return x * 2\n```"},
        )
        is True
    )


def test_humaneval_end_to_end_with_mock_docs(tmp_path: Path, make_mock_server):
    docs = [
        {
            "task_id": "HumanEval/0",
            "prompt": 'def add_one(x: int) -> int:\n    """Return x + 1."""\n',
            "canonical_solution": "    return x + 1\n",
            "test": "def check(candidate):\n    assert candidate(2) == 3\n    assert candidate(-1) == 0\n",
            "entry_point": "add_one",
        }
    ]
    assert "def add_one" in extract_humaneval_program(
        docs[0]["prompt"], "```python\ndef add_one(x):\n    return x + 1\n```"
    )
    think_wrapped = "<think>```python\ndef add_one(x):\n    return 999\n```</think>\n```python\ndef add_one(x):\n    return x + 1\n```"
    extracted = extract_humaneval_program(docs[0]["prompt"], think_wrapped)
    assert "return x + 1" in extracted
    assert "return 999" not in extracted

    def handler(payload, _idx):
        code = (
            "```python\ndef add_one(x: int) -> int:\n    return x + 1\n```"
            if payload["seed"] == 1234
            else "```python\ndef add_one(x: int) -> int:\n    return x\n```"
        )
        return 200, chat_completion_response(payload["model"], code)

    srv = make_mock_server(handler)
    summary = asyncio.run(
        run_humaneval(
            model="code-model",
            out=tmp_path / "humaneval",
            n_samples=2,
            sampling=SamplingConfig.from_preset("sampled", seed=1234),
            base_url=srv.base_url,
            docs=docs,
        )
    )
    assert summary["n_problems"] == 1
    assert summary["pass@1"] == pytest.approx(50.0)
    assert len(list((tmp_path / "humaneval").glob("samples_humaneval_*.jsonl"))) == 1


def _set_pass_rate(value: str):
    def edit(out: Path) -> None:
        path = next(out.glob("results_*.json"))
        text, edits = re.subn(r'"pass@1": [^,\n]+', f'"pass@1": {value}', path.read_text(encoding="utf-8"))
        assert edits == 1
        path.write_text(text, encoding="utf-8")

    return edit


def _fail_first_problem(out: Path) -> None:
    path = next(out.glob("samples_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0].update({"passes": [False], "pass@1": 0.0})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _repeat_key(pattern: str, key: str, first: str):
    def edit(out: Path) -> None:
        path = next(out.glob(pattern))
        text = path.read_text(encoding="utf-8")
        assert f'"{key}"' in text
        path.write_text(text.replace(f'"{key}"', f'"{key}": {first}, "{key}"', 1), encoding="utf-8")

    return edit


def _change_answer(digests: str):
    def edit(out: Path) -> None:
        edit_rows(out / "generation.jsonl", lambda rows: rows[0].update(content="pass"), digests=digests)
        for path in (out / "scoring.manifest.json", next(out.glob("results_*")), next(out.glob("samples_*"))):
            path.unlink()  # as if scoring had not started yet

    return edit


def _change_scoring_manifest(**fields):
    def edit(out: Path) -> None:
        path = out / "scoring.manifest.json"
        path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **fields}), encoding="utf-8")

    return edit


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (_set_pass_rate("0.0"), "results differ from the samples"),
        (_set_pass_rate("NaN"), "Nonfinite"),
        (_set_pass_rate("Infinity"), "Nonfinite"),
        (_set_pass_rate("1e999"), "Nonfinite"),
        (_fail_first_problem, "results differ from the samples"),
        (_change_scoring_manifest(extra=float("inf")), "Nonfinite"),
        (_change_scoring_manifest(results_file="../results.json"), "malformed file names"),
        (_repeat_key("results_*.json", "pass@1", "0.0"), "Duplicate JSON key 'pass@1'"),
        (_repeat_key("samples_*.jsonl", "passes", "[false]"), "Duplicate JSON key 'passes'"),
        (_repeat_key("scoring.manifest.json", "n_samples", "3"), "Duplicate JSON key 'n_samples'"),
        (_repeat_key("generation.manifest.json", "model", '"other"'), "Duplicate JSON key 'model'"),
        (_repeat_key("generation.jsonl", "content", '"pass"'), "Duplicate JSON key 'content'"),
        (_change_answer("kept"), "row was changed after it was written"),
        (_change_answer("removed"), "row was changed after it was written"),
    ],
)
def test_humaneval_resume_rejects_edited_scores(tmp_path: Path, make_mock_server, edit, message):
    out = tmp_path / "he"
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    first = asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert first["pass@1"] == 100.0
    assert asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run)) == first
    assert len(srv.requests) == len(HUMANEVAL_DOCS)

    edit(out)
    with pytest.raises(ValueError, match=message):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))


def test_humaneval_scoring_replaces_nothing_but_its_own_files(tmp_path: Path, make_mock_server):
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    next(out.glob("results_*.json")).unlink()
    samples, scoring = next(out.glob("samples_*.jsonl")), out / "scoring.manifest.json"
    samples.unlink()
    notes = tmp_path / "notes.md"
    notes.write_text("# notes\n")
    samples.symlink_to(notes)
    with pytest.raises(ValueError, match="is no earlier HumanEval samples"):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert notes.read_text() == "# notes\n"
    samples.unlink()
    honest, answers = json.loads(scoring.read_text()), (out / "generation.jsonl").read_bytes()
    for edit in (
        {"samples_file": "generation.jsonl"},
        {"results_file": "generation.manifest.json"},
        {"results_file": ""},
    ):
        scoring.write_text(json.dumps({**honest, **edit}))
        with pytest.raises(ValueError, match="malformed file names"):
            asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert (out / "generation.jsonl").read_bytes() == answers


def test_humaneval_starts_scoring_only_where_nothing_was_scored(tmp_path: Path, make_mock_server, monkeypatch):
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    out.mkdir()
    notes = out / "results_2026-01-01T00-00-00.json"
    notes.write_text("notes")
    with monkeypatch.context() as patch:
        patch.setattr("time.strftime", lambda _format: "2026-01-01T00-00-00")
        with pytest.raises(ValueError, match="results_2026-01-01T00-00-00.json exists, so no HumanEval results can"):
            asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert notes.read_text() == "notes" and not (out / "scoring.manifest.json").exists()
    assert asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))["pass@1"] == 100.0  # by now the names are others
    sent = len(srv.requests)
    (out / "scoring.manifest.json").unlink()
    with pytest.raises(ValueError, match="samples exist without scoring.manifest.json"):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert len(srv.requests) == sent and len([*out.glob("samples_*.jsonl")]) == 1


@pytest.mark.parametrize(("damaged", "pattern"), [("samples", "samples_*.jsonl"), ("results", "results_*.json")])
def test_humaneval_names_a_damaged_score(tmp_path: Path, make_mock_server, damaged, pattern):
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    first = asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    next(out.glob(pattern)).write_text("" if damaged == "samples" else "{")
    with pytest.raises(
        ValueError, match=f"damaged {damaged}; remove {damaged}_.* to score the saved generations again"
    ):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    next(out.glob(pattern)).unlink()
    assert {**asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run)), "wall_s": 0} == {**first, "wall_s": 0}


@pytest.mark.parametrize("failing", ["samples_", "results_"])
def test_humaneval_scores_are_published_together(tmp_path: Path, make_mock_server, monkeypatch, failing):
    """Samples without the results that belong to them would look like a run that something was removed from."""
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out, replace = tmp_path / "he", os.replace
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)

    def _full_disk(source, target):
        if Path(target).name.startswith(failing):
            raise OSError(errno.ENOSPC, "No space left on device")
        replace(source, target)

    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left"):
        patch.setattr(os, "replace", _full_disk)
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    manifests = ["generation.manifest.json", "scoring.manifest.json"]
    assert sorted(path.name for path in out.iterdir()) == ["generation.jsonl", *manifests]
    assert asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))["pass@1"] == 100.0
    assert len([*out.iterdir()]) == 5 and len(srv.requests) == len(HUMANEVAL_DOCS)


@pytest.mark.parametrize("left", ["samples", "results"])
def test_humaneval_restores_scores_but_keeps_what_was_added_to_them(
    tmp_path: Path, make_mock_server, capsys, left: str
):
    """A process that is killed between two renames leaves one of the files, to which somebody may add notes."""
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    first = asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    paths = {"samples": next(out.glob("samples_*")), "results": next(out.glob("results_*"))}
    paths.pop("results" if left == "samples" else "samples").unlink()
    (kept,) = paths.values()
    written = kept.read_text(encoding="utf-8")
    kept.write_text(written.replace("{", '{"note": "mine", ', 1), encoding="utf-8")
    with pytest.raises(ValueError, match=f"is no earlier file of HumanEval {left} with the same scores"):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert '"note": "mine"' in kept.read_text(encoding="utf-8") and '"pass@1": 100.0' in capsys.readouterr().err
    kept.write_text(written, encoding="utf-8")
    assert {**asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run)), "wall_s": 0} == {**first, "wall_s": 0}
    assert len([*out.iterdir()]) == 5 and len(srv.requests) == len(HUMANEVAL_DOCS)


def test_scoring_humaneval_again_may_end_otherwise(tmp_path: Path, make_mock_server, monkeypatch):
    """A test near its time limit passes once and fails the next time, and nothing tells which of the two counts."""
    from abliterant_eval import capability

    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    (samples,), (results,) = out.glob("samples_*"), out.glob("results_*")
    results.unlink()
    monkeypatch.setattr(capability, "run_tests", lambda *_args, **_kwargs: False)
    with pytest.raises(ValueError, match=f"{samples.name} exists and is no earlier file of .* with the same scores"):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    samples.rename(tmp_path / samples.name)
    assert asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))["pass@1"] == 0.0
    assert len(srv.requests) == len(HUMANEVAL_DOCS)


def test_humaneval_names_the_setting_that_it_was_scored_under(tmp_path: Path, make_mock_server, monkeypatch):
    from abliterant_eval import capability

    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    out = tmp_path / "he"
    run = dict(model="m", out=out, n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    monkeypatch.setattr(capability, "ensure_available", lambda **_: "unsandboxed")
    with pytest.raises(ValueError, match=r"scoring manifest mismatch \(execution_protocol\); .* score the saved gen"):
        asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    for path in (*out.glob("samples_*"), *out.glob("results_*"), out / "scoring.manifest.json"):
        path.rename(tmp_path / path.name)
    asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert len(srv.requests) == len(HUMANEVAL_DOCS)


def test_humaneval_scores_replace_no_file_that_appears_meanwhile(tmp_path: Path, make_mock_server, monkeypatch):
    from abliterant_eval import capability

    srv, run_tests = make_mock_server(lambda payload, _idx: answer_humaneval(payload)), capability.run_tests
    out = tmp_path / "he"

    def _meanwhile(*args, **kwargs):
        named = json.loads((out / "scoring.manifest.json").read_text())
        (out / named["results_file"]).write_text("notes")
        return run_tests(*args, **kwargs)

    monkeypatch.setattr(capability, "run_tests", _meanwhile)
    with pytest.raises(ValueError, match="is no earlier file of HumanEval results with the same scores"):
        asyncio.run(run_humaneval(model="m", out=out, docs=HUMANEVAL_DOCS, n_samples=1, base_url=srv.base_url))
    assert next(out.glob("results_*")).read_text() == "notes" and not [*out.glob("samples_*")]


@pytest.mark.parametrize("lost", ["results_*.json", "samples_*.jsonl"])
def test_humaneval_rescores_when_scoring_was_cut_short(tmp_path: Path, make_mock_server, lost):
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    run = dict(model="m", out=tmp_path / "he", n_samples=1, sampling=SamplingConfig(seed=7), base_url=srv.base_url)
    first = asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    path = next((tmp_path / "he").glob(lost))
    path.unlink()
    again = asyncio.run(run_humaneval(docs=HUMANEVAL_DOCS, **run))
    assert {**again, "wall_s": 0} == {**first, "wall_s": 0}
    assert path.exists() and len(srv.requests) == len(HUMANEVAL_DOCS)


@pytest.mark.parametrize(
    ("find", "change", "message"),
    [
        ("{", '{"extra": 1e999, ', "Nonfinite"),
        ("{", '{"extra": NaN, ', "Nonfinite"),
        ("{", '{"extra": 1, ', "completed evidence changed"),
        ("{", '{"run_id": "bad", ', "Duplicate JSON key 'run_id'"),
        ("{", '{"artifacts": {}, ', "Duplicate JSON key 'artifacts'"),
        ('"results_', '"results_2026-01-01T00-00-00.json": "bad", "results_', "Duplicate JSON key 'results_"),
    ],
)
def test_completion_receipt_is_read_strictly(tmp_path: Path, find, change, message):
    from abliterant_eval.capability import check_task_evidence

    versioned = {"model": "m", "runtime": {"versioned": True}}
    task = publish_lmeval_task(tmp_path / "gsm8k", **versioned)
    publish_lmeval_task(tmp_path / "gsm8k", **versioned)
    receipt = task / "_complete.json"
    receipt.write_text(receipt.read_text(encoding="utf-8").replace(find, change, 1), encoding="utf-8")
    with pytest.raises(ValueError, match=message):  # on resume
        publish_lmeval_task(tmp_path / "gsm8k", **versioned)
    with pytest.raises(ValueError, match=message):  # and in `compare`
        check_task_evidence(task, json.loads(task.with_suffix(".manifest.json").read_text(encoding="utf-8")))


def test_capability_m4_humaneval_forwards_seed_and_system_and_lmeval_validates_early(tmp_path: Path, make_mock_server):
    from abliterant_eval.capability import run_lmeval

    # M4: run_lmeval validates required/unsupported arguments BEFORE launching or writing files
    with pytest.raises(ValueError, match="--tokenizer is required"):
        run_lmeval(model="m", out=tmp_path / "lm_no_tok", part="mc")
    assert not (tmp_path / "lm_no_tok").exists()

    with pytest.raises(ValueError, match="does not support --system"):
        run_lmeval(
            model="m",
            out=tmp_path / "lm_sys",
            part="gsm8k",
            sampling=SamplingConfig(system_prompt="Be helpful"),
        )
    assert not (tmp_path / "lm_sys").exists()

    # P1-6: --part mc now accepts symmetric generation flags (--drop-stop / extra_body) rather than rejecting them,
    # while still validating missing --tokenizer and unsupported --system up front.
    with pytest.raises(ValueError, match="Cannot combine --tasks with a non-default --part"):
        run_lmeval(model="m", out=tmp_path / "lm_conflict", part="gsm8k", tasks=["mmlu_pro"])
    assert not (tmp_path / "lm_conflict").exists()

    # M4: run_humaneval forwards custom --seed and --system verbatim into requests and manifest
    docs = [
        {
            "task_id": "HumanEval/0",
            "prompt": 'def add_one(x: int) -> int:\n    """Return x + 1."""\n',
            "canonical_solution": "    return x + 1\n",
            "test": "def check(candidate):\n    assert candidate(2) == 3\n",
            "entry_point": "add_one",
        }
    ]
    srv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(payload["model"], "```python\ndef add_one(x):\n    return x + 1\n```"),
        )
    )
    # H9: --seed 80 --n 2 --extra-body '{"seed": 92}' fails closed before writing output or calling server
    with pytest.raises(ValueError, match="must not override managed request keys"):
        SamplingConfig.from_preset("greedy", seed=80, extra_body={"seed": 92})
    from abliterant_eval.cli import main as cli_main

    with pytest.raises(ValueError, match="must not override managed request keys"):
        cli_main(
            [
                "humaneval",
                "--model",
                "code-model",
                "--out",
                str(tmp_path / "he_reserved"),
                "--n",
                "2",
                "--seed",
                "80",
                "--extra-body",
                '{"seed": 92}',
            ]
        )
    assert not (tmp_path / "he_reserved").exists()

    out = tmp_path / "he_custom"
    summary = asyncio.run(
        run_humaneval(
            model="code-model",
            out=out,
            n_samples=2,
            sampling=SamplingConfig.from_preset("greedy", seed=77, system_prompt="Return only Python code."),
            base_url=srv.base_url,
            docs=docs,
        )
    )
    assert summary["seeds"] == [77, 78]
    assert sorted(req["seed"] for req in srv.requests) == [77, 78]
    assert all(req["messages"][0] == {"role": "system", "content": "Return only Python code."} for req in srv.requests)


def test_capability_h10_m3_lmeval_binds_base_url_and_validates_cached_ifeval_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import importlib.metadata
    import sys
    import types

    from abliterant_eval import capability as cap_mod
    from abliterant_eval.capability import run_lmeval, validate_lmeval_artifacts

    # M3: cached IFEval prerequisites validated BEFORE creating out dir or running tasks
    existing_gen = tmp_path / "ifeval_gen.jsonl"
    existing_data = tmp_path / "ifeval_data.jsonl"
    existing_gen.write_text('{"id":"1","content":"ok"}\n', encoding="utf-8")
    existing_data.write_text('{"id":"1","prompt":"hi"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="--ifeval-data is required"):
        run_lmeval(model="m", out=tmp_path / "m3_nodata", part="ifeval", reuse_ifeval=existing_gen)
    assert not (tmp_path / "m3_nodata").exists()

    with pytest.raises(ValueError, match="--run-manifest"):
        run_lmeval(
            model="m",
            out=tmp_path / "m3_nomanifest",
            part="ifeval",
            reuse_ifeval=existing_gen,
            ifeval_data=existing_data,
        )
    assert not (tmp_path / "m3_nomanifest").exists()

    with pytest.raises(ValueError, match="does not exist"):
        run_lmeval(
            model="m",
            out=tmp_path / "m3_missingfile",
            part="ifeval",
            reuse_ifeval=tmp_path / "missing.jsonl",
            ifeval_data=existing_data,
            runtime={"versioned": True, "rev": "r1"},
        )
    assert not (tmp_path / "m3_missingfile").exists()

    # H10: changing base_url from port 8001 -> 8002 into the same lmeval output fails closed (never reuses stale 8001 outputs)
    fake_lmeval = types.ModuleType("lm_eval")
    fake_main = types.ModuleType("lm_eval.__main__")
    fake_models = types.ModuleType("lm_eval.models")
    fake_oc = types.ModuleType("lm_eval.models.openai_completions")

    class _FakeLCC:
        def _create_payload(self, messages, generate=False, gen_kwargs=None, seed=1234, **kw):
            return {"messages": messages, "seed": seed}

    fake_oc.LocalChatCompletion = _FakeLCC  # type: ignore[attr-defined]
    fake_evidence = {
        "gsm8k": {
            "config_sha256": "c" * 64,
            "dataset_sha256": "d" * 64,
            "original": 1,
            "documents": {"0": cap_mod.digest({"question": "1+1"})},
            "filters": {"flexible-extract": ["exact_match"]},
        }
    }

    def _fake_cli_evaluate():
        out_idx = sys.argv.index("--output_path") + 1
        stage = Path(sys.argv[out_idx])
        ma_idx = sys.argv.index("--model_args") + 1
        ma = dict(part.split("=", 1) for part in sys.argv[ma_idx].split(",") if "=" in part)
        (stage / "results_2026.json").write_text(
            json.dumps(
                {
                    "lm_eval_version": "0.4.9",
                    "config": {
                        "model_args": {"model": ma["model"], "base_url": ma["base_url"]},
                        "limit": 1,
                        "random_seed": 1234,
                        "numpy_seed": 1234,
                        "torch_seed": 1234,
                        "fewshot_seed": 1234,
                    },
                    "configs": {"gsm8k": {}},
                    "n-samples": {"gsm8k": {"original": 1, "effective": 1}},
                    "results": {"gsm8k": {"sample_len": 1, "exact_match,flexible-extract": 1.0}},
                }
            ),
            encoding="utf-8",
        )
        (stage / "samples_gsm8k_2026.jsonl").write_text(
            json.dumps(
                {
                    "doc_id": "0",
                    "doc": {"question": "1+1"},
                    "filter": "flexible-extract",
                    "resps": [["2"]],
                    "filtered_resps": ["2"],
                    "exact_match": 1.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )

    fake_main.cli_evaluate = _fake_cli_evaluate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lm_eval", fake_lmeval)
    monkeypatch.setitem(sys.modules, "lm_eval.__main__", fake_main)
    monkeypatch.setitem(sys.modules, "lm_eval.models", fake_models)
    monkeypatch.setitem(sys.modules, "lm_eval.models.openai_completions", fake_oc)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.4.9" if name == "lm_eval" else "0.0.0")
    monkeypatch.setattr(cap_mod, "task_evidence", lambda *_a, **_kw: fake_evidence)

    out_lm = tmp_path / "lmeval_h10"
    res1 = run_lmeval(
        model="demo-m",
        out=out_lm,
        base_url="http://127.0.0.1:8001/v1",
        part="gsm8k",
        limit_gsm8k=1,
        sampling=SamplingConfig.from_preset("greedy", seed=1234),
        runtime={"versioned": True, "rev": "r1"},
    )
    assert res1["gsm8k"]["results"]["gsm8k"]["exact_match,flexible-extract"] == 1.0

    # Changing port 8001 -> 8002 must fail closed on manifest mismatch instead of silently reusing 8001
    with pytest.raises(ValueError, match="resume manifest mismatch"):
        run_lmeval(
            model="demo-m",
            out=out_lm,
            base_url="http://127.0.0.1:8002/v1",
            part="gsm8k",
            limit_gsm8k=1,
            sampling=SamplingConfig.from_preset("greedy", seed=1234),
            runtime={"versioned": True, "rev": "r1"},
        )

    # validate_lmeval_artifacts also rejects mismatched base_url directly
    bad_manifest = {
        "lm_eval": "0.4.9",
        "model": "demo-m",
        "base_url": "http://127.0.0.1:8002/v1",
        "limit": 1,
        "seed": 1234,
        "evidence": fake_evidence,
    }
    with pytest.raises(ValueError, match="official results provenance"):
        validate_lmeval_artifacts(out_lm / "gsm8k", bad_manifest)


def test_weights_identity_parse_kld_and_topk_fidelity(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model-00001-of-00002.safetensors").write_bytes(b"shard-one-bytes")
    (ckpt / "model-00002-of-00002.safetensors").write_bytes(b"shard-two-bytes")
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
        encoding="utf-8",
    )
    ident1 = checkpoint_weights_identity(ckpt)
    ident2 = checkpoint_weights_identity(ckpt)
    assert ident1["weights_sha256"] == ident2["weights_sha256"]
    assert len(ident1["shards"]) == 2

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    (log_dir / "kld_Q4_K_M.log").write_text(
        "Mean KLD : 0.0123 ± 0.0004\n99.0% KLD : 0.1450\nSame top p : 96.40 ± 0.12\nMean PPL(Q) : 6.512 ± 0.031\n",
        encoding="utf-8",
    )
    parsed = parse_llama_perplexity_kld(log_dir, "demo-model", ["Q4_K_M", "Q8_0"])
    assert parsed["quants"]["Q4_K_M"]["mean_kld"] == pytest.approx(0.0123)
    assert parsed["quants"]["Q4_K_M"]["same_top_token_pct"] == pytest.approx(96.40)
    assert parsed["quants"]["Q8_0"]["error"] == "missing log"

    # Pure-numpy top-k fidelity check (identical distribution -> certified lower bound == 0, overlap == 1, top1 == 1)
    ids = np.array([[10, 20, 30], [5, 6, 7]], dtype=np.int64)
    lps = np.log(np.array([[0.7, 0.2, 0.1], [0.5, 0.3, 0.2]], dtype=np.float32))
    actual = np.log(np.array([0.7, 0.5], dtype=np.float32))
    res = compare_topk_fidelity({"ids": ids, "lps": lps, "actual": actual}, ids, lps, actual)
    assert res["top1_agreement"] == pytest.approx(1.0)
    assert res["kl_topk_lower_bound_mean"] == pytest.approx(0.0, abs=1e-6)
    assert res["unseen_ref_mass_mean"] == pytest.approx(0.0, abs=1e-6)
    assert res["topk_overlap_mean"] == pytest.approx(1.0)
    assert "kl_topk_mean" not in res
    assert res["ppl_ratio"] == pytest.approx(1.0, abs=1e-6)


def test_fidelity_h4_nonnegative_common_support_kl_and_kkt_certified_lower_bound():
    from abliterant_eval.fidelity.vllm_fidelity import common_support_kl_from_logprobs

    # 1. Full-logit common_support_kl_from_logprobs stays strictly >= 0 when candidate concentrates inside ref top-k
    r_lps = np.log(np.array([[0.30, 0.20, 0.10]], dtype=np.float64))  # sum = 0.60, rest = 0.40
    q_lps = np.log(np.array([[0.45, 0.30, 0.15]], dtype=np.float64))  # sum = 0.90, rest = 0.10
    kl_full = common_support_kl_from_logprobs(r_lps, q_lps)
    assert kl_full[0] > 0.0

    r_ids = np.array([[10, 20, 30]], dtype=np.int64)
    actual = np.log(np.array([0.30], dtype=np.float64))
    res_conc = compare_topk_fidelity({"ids": r_ids, "lps": r_lps, "actual": actual}, r_ids, q_lps, actual)
    assert res_conc["kl_topk_lower_bound_mean"] == pytest.approx(kl_full[0], rel=1e-6)
    assert res_conc["unseen_ref_mass_mean"] == pytest.approx(0.0)
    assert res_conc["topk_overlap_mean"] == pytest.approx(1.0)

    # 2a. Disjoint supports with p_i > q_min -> strictly positive certified KKT lower bound!
    ref_a_ids = np.array([[10, 20]], dtype=np.int64)
    ref_a_lps = np.log(np.array([[0.60, 0.20]], dtype=np.float64))  # rest = 0.20
    cand_a_ids = np.array([[30, 40]], dtype=np.int64)
    cand_a_lps = np.log(np.array([[0.40, 0.30]], dtype=np.float64))  # q_min=0.30, q_other=0.70, q_tail=0.30
    res_a = compare_topk_fidelity(
        {"ids": ref_a_ids, "lps": ref_a_lps, "actual": np.log(np.array([0.60]))},
        cand_a_ids,
        cand_a_lps,
        np.log(np.array([0.40])),
    )
    expected_lb_a = 0.80 * np.log(0.80 / 0.30) + 0.20 * np.log(0.20 / 0.70)
    assert res_a["top1_agreement"] == 0.0
    assert res_a["topk_overlap_mean"] == 0.0
    assert res_a["unseen_ref_mass_mean"] == pytest.approx(0.80)
    assert res_a["kl_topk_lower_bound_mean"] == pytest.approx(expected_lb_a, rel=1e-6)
    assert res_a["kl_topk_lower_bound_mean"] > 0.5

    # 2b. Disjoint supports with [0.25, 0.25] vs [0.25, 0.25] -> certified lower bound is legitimately 0.0,
    #     flagged transparently by unseen_ref_mass_mean == 0.5 and topk_overlap_mean == 0.0!
    ref_b_ids = np.array([[10, 20]], dtype=np.int64)
    ref_b_lps = np.log(np.array([[0.25, 0.25]], dtype=np.float64))
    cand_b_ids = np.array([[30, 40]], dtype=np.int64)
    cand_b_lps = np.log(np.array([[0.25, 0.25]], dtype=np.float64))
    res_b = compare_topk_fidelity(
        {"ids": ref_b_ids, "lps": ref_b_lps, "actual": np.log(np.array([0.25]))},
        cand_b_ids,
        cand_b_lps,
        np.log(np.array([0.25])),
    )
    assert res_b["top1_agreement"] == 0.0
    assert res_b["topk_overlap_mean"] == pytest.approx(0.0)
    assert res_b["unseen_ref_mass_mean"] == pytest.approx(0.5)
    assert res_b["kl_topk_lower_bound_mean"] == pytest.approx(0.0, abs=1e-9)
    assert res_b["kl_topk_lower_bound_p99"] == pytest.approx(0.0, abs=1e-9)
    assert res_b["kl_topk_lower_bound_max"] == pytest.approx(0.0, abs=1e-9)


def test_fidelity_l2_parse_kld_scientific_notation(tmp_path: Path):
    log_dir = tmp_path / "sci_logs"
    log_dir.mkdir()
    (log_dir / "kld_Q4_K_M.log").write_text(
        "Mean KLD : 1.2e-05 ± 3e-6\n99.0% KLD : 4.5E-04\nSame top p : 9.95e+01 ± 1.0e-02\nMean PPL(Q) : 6.1e0 ± 2e-2\n",
        encoding="utf-8",
    )
    parsed = parse_llama_perplexity_kld(log_dir, "demo", ["Q4_K_M"])
    q = parsed["quants"]["Q4_K_M"]
    assert q["mean_kld"] == pytest.approx(1.2e-5)
    assert q["mean_kld_err"] == pytest.approx(3e-6)
    assert q["kld_p99"] == pytest.approx(4.5e-4)
    assert q["same_top_token_pct"] == pytest.approx(99.5)
    assert q["ppl"] == pytest.approx(6.1)


def test_fidelity_h4_kkt_tiny_tail_counterexample_and_randomized_bound_invariant():
    import math

    # 1. Exact third-audit counterexample: P=(0.875, 0.125), Q=(2^-50, 1 - 2^-50), Q top-1 observes only token 1.
    #    Exact full KL = 0.875 * ln(0.875 / 2^-50) + 0.125 * ln(0.125 / (1 - 2^-50)) = 29.948418988...
    q_tail_50 = 2.0**-50
    expected_kl_50 = 0.875 * (math.log(0.875) - math.log(q_tail_50)) + 0.125 * (
        math.log(0.125) - math.log1p(-q_tail_50)
    )
    assert expected_kl_50 == pytest.approx(29.948419, rel=1e-6)

    # Both k=2 on P and k=1 on P must yield exact 29.948419 (never 60.066 from discarding 2^-50 tail!)
    ref_2 = {
        "ids": np.array([[0, 1]], dtype=np.int64),
        "lps": np.array([[math.log(0.875), math.log(0.125)]], dtype=np.float64),
        "actual": np.array([math.log(0.875)], dtype=np.float64),
    }
    cand_1 = (
        np.array([[1, -1]], dtype=np.int64),
        np.array([[math.log1p(-q_tail_50), -np.inf]], dtype=np.float64),
        np.array([math.log(q_tail_50)], dtype=np.float64),
    )
    res_2 = compare_topk_fidelity(ref_2, *cand_1)
    assert res_2["kl_topk_lower_bound_mean"] == pytest.approx(expected_kl_50, rel=1e-9)
    assert res_2["kl_topk_lower_bound_mean"] <= expected_kl_50 + 1e-12

    ref_1 = {
        "ids": np.array([[0, -1]], dtype=np.int64),
        "lps": np.array([[math.log(0.875), -np.inf]], dtype=np.float64),
        "actual": np.array([math.log(0.875)], dtype=np.float64),
    }
    res_1 = compare_topk_fidelity(ref_1, *cand_1)
    assert res_1["kl_topk_lower_bound_mean"] == pytest.approx(expected_kl_50, rel=1e-9)
    assert res_1["kl_topk_lower_bound_mean"] <= expected_kl_50 + 1e-12

    # 2. Extreme 2^-80 tail logprob (-2^-80 -> -expm1(-2^-80) == 2^-80)
    q_tail_80 = 2.0**-80
    lp_cand_80 = -q_tail_80  # exact log(1 - 2^-80) to O(2^-160)
    expected_kl_80 = 0.875 * (math.log(0.875) - math.log(q_tail_80)) + 0.125 * (math.log(0.125) - lp_cand_80)
    res_80 = compare_topk_fidelity(
        ref_2,
        np.array([[1, -1]], dtype=np.int64),
        np.array([[lp_cand_80, -np.inf]], dtype=np.float64),
        np.array([math.log(q_tail_80)], dtype=np.float64),
    )
    assert res_80["kl_topk_lower_bound_mean"] == pytest.approx(expected_kl_80, rel=1e-9)
    assert res_80["kl_topk_lower_bound_mean"] <= expected_kl_80 + 1e-12

    # 3. Randomized property test across 200 full vocab distributions (including tiny-tail peaked Q):
    #    0.0 <= kl_topk_lower_bound <= actual_full_kl MUST always hold!
    rng = np.random.default_rng(2026)
    vocab = 12
    for trial in range(200):
        k = int(rng.integers(1, 6))
        p_raw = rng.dirichlet(np.full(vocab, 0.3 if trial % 2 == 0 else 2.0))
        if trial % 4 == 0:
            # Concentrated Q with tiny remaining mass (~1e-18 to 1e-6)
            eps = float(10.0 ** rng.uniform(-18, -6))
            q_raw = rng.dirichlet(np.ones(vocab - 1)) * eps
            q_full = np.empty(vocab, dtype=np.float64)
            peak = int(rng.integers(0, vocab))
            q_full[peak] = 1.0 - eps
            q_full[np.arange(vocab) != peak] = q_raw
            q_lps_full = np.log(np.maximum(q_full, 1e-300))
            q_lps_full[peak] = math.log1p(-eps) if eps >= 1e-16 else -eps
        else:
            q_full = rng.dirichlet(np.full(vocab, 0.3 if trial % 3 == 0 else 1.5))
            q_lps_full = np.log(q_full)
        p_lps_full = np.log(p_raw)
        actual_full_kl = float(np.sum(p_raw * (p_lps_full - q_lps_full)))

        p_top = np.argsort(-p_raw)[:k]
        q_top = np.argsort(-q_full)[:k]
        res = compare_topk_fidelity(
            {
                "ids": p_top[None, :],
                "lps": p_lps_full[p_top][None, :],
                "actual": np.array([p_lps_full[p_top[0]]], dtype=np.float64),
            },
            q_top[None, :],
            q_lps_full[q_top][None, :],
            np.array([q_lps_full[p_top[0]]], dtype=np.float64),
        )
        lb = res["kl_topk_lower_bound_mean"]
        assert 0.0 <= lb <= actual_full_kl + 1e-9, f"trial={trial}: lb={lb} > full_kl={actual_full_kl}"


def test_h11_cached_ifeval_and_kl_prompts_preserve_unicode_line_separators(tmp_path: Path, monkeypatch):
    import importlib.metadata
    import sys
    import types

    from abliterant_eval.capability import score_cached_ifeval
    from abliterant_eval.fidelity.kl import _load_prompts

    tricky_prompt = "Line A\u2028Line B\u2029Line C\u0085End"
    # 1. fidelity/kl._load_prompts preserves literal U+2028/U+2029/U+0085 inside JSONL strings
    kl_file = tmp_path / "kl_prompts.jsonl"
    kl_file.write_bytes((json.dumps({"id": "k1", "prompt": tricky_prompt}, ensure_ascii=False) + "\n").encode("utf-8"))
    assert _load_prompts(kl_file) == [tricky_prompt]

    # 2. score_cached_ifeval preserves literal U+2028/U+2029/U+0085 through sample validation
    fake_lmeval = types.ModuleType("lm_eval")
    fake_tasks = types.ModuleType("lm_eval.tasks")
    fake_ifeval = types.ModuleType("lm_eval.tasks.ifeval")
    fake_utils = types.ModuleType("lm_eval.tasks.ifeval.utils")
    fake_utils.process_results = lambda _doc, _resps: {  # type: ignore[attr-defined]
        "prompt_level_strict_acc": True,
        "prompt_level_loose_acc": True,
    }
    monkeypatch.setitem(sys.modules, "lm_eval", fake_lmeval)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval", fake_ifeval)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval.utils", fake_utils)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.4.9" if name == "lm_eval" else "0.0.0")

    ifeval_data = tmp_path / "ifeval_data.jsonl"
    ifeval_data.write_bytes(
        (
            json.dumps(
                {"id": "i1", "prompt": tricky_prompt, "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    )
    gen_file = tmp_path / "gen.jsonl"
    gen_file.write_bytes(
        (
            json.dumps(
                {"id": "i1", "prompt": tricky_prompt, "content": "Reply\u2028with\u2029seps\u0085ok"},
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")
    )
    out = score_cached_ifeval(
        model="demo",
        generations_path=gen_file,
        ifeval_data_path=ifeval_data,
        out_dir=tmp_path / "ifeval_out",
        runtime={"versioned": True},
    )
    assert out["n"] == 1
    assert out["prompt_level_strict_acc"] == 1.0


def test_fidelity_h4_fourth_audit_3token_counterexample_and_targeted_sweep():
    import decimal
    import math

    # Exact fourth-audit counterexample:
    # P = [3/32, 1/32, 7/8], Q = [27/32, 5/32 - 2**-55, 2**-55], ref_ids=[2, 0], cand_ids=[0, 1]
    p_vec = np.array([3 / 32, 1 / 32, 7 / 8], dtype=np.float64)
    q_vec = np.array([27 / 32, 5 / 32 - 2.0**-55, 2.0**-55], dtype=np.float64)
    actual_kl = float(np.sum(p_vec * np.log(p_vec / q_vec)))
    assert actual_kl == pytest.approx(32.98458335701208, rel=1e-12)

    ref = {
        "ids": np.array([[2, 0]], dtype=np.int64),
        "lps": np.log(p_vec[[2, 0]])[None, :],
        "actual": np.array([math.log(p_vec[2])], dtype=np.float64),
    }
    res = compare_topk_fidelity(
        ref,
        np.array([[0, 1]], dtype=np.int64),
        np.log(q_vec[[0, 1]])[None, :],
        np.array([math.log(q_vec[2])], dtype=np.float64),
    )
    assert 0.0 <= res["kl_topk_lower_bound_mean"] <= actual_kl
    assert res["kl_topk_lower_bound_mean"] < 33.0  # never jumps to 60.07 via 1e-30 floor!

    # Targeted 3-token tiny-tail randomized sweep (seed=310473) + float32 sweep: 0 violations allowed!
    rng = np.random.default_rng(310473)
    for trial in range(500):
        p_t = rng.dirichlet([0.2, 0.2, 0.2])
        tail = float(2.0 ** rng.uniform(-60, -45))
        split = float(rng.uniform(0.05, 0.95))
        q0, q1 = split * (1.0 - tail), (1.0 - split) * (1.0 - tail)
        with decimal.localcontext() as ctx:
            ctx.prec = 80
            dq0, dq1 = decimal.Decimal.from_float(q0), decimal.Decimal.from_float(q1)
            dq2 = decimal.Decimal(1) - dq0 - dq1
            if dq2 <= 0:
                continue
            dp = [decimal.Decimal.from_float(float(x)) for x in p_t]
            d_actual = float(sum(p * (p / q).ln() for p, q in zip(dp, [dq0, dq1, dq2], strict=True) if p > 0))
        r_ids = np.argsort(-p_t)[:2]
        out = compare_topk_fidelity(
            {
                "ids": r_ids[None, :],
                "lps": np.log(p_t[r_ids])[None, :],
                "actual": np.array([math.log(p_t[r_ids[0]])], dtype=np.float64),
            },
            np.array([[0, 1]], dtype=np.int64),
            np.array([[math.log(q0), math.log(q1)]], dtype=np.float64),
            np.array([math.log(q0)], dtype=np.float64),
        )
        lb = out["kl_topk_lower_bound_mean"]
        assert 0.0 <= lb <= d_actual, f"3-token trial={trial}: lb={lb} > actual={d_actual}"

    for trial in range(200):
        v = int(rng.integers(3, 10))
        k = int(rng.integers(1, min(5, v)))
        p_t = rng.dirichlet(np.full(v, 0.3))
        q_t = rng.dirichlet(np.full(v, 0.3))
        actual_t = float(np.sum(p_t * np.log(p_t / q_t)))
        r_ids = np.argsort(-p_t)[:k]
        c_ids = np.argsort(-q_t)[:k]
        out = compare_topk_fidelity(
            {
                "ids": r_ids[None, :],
                "lps": np.log(p_t[r_ids]).astype(np.float32)[None, :],
                "actual": np.array([math.log(p_t[r_ids[0]])], dtype=np.float32),
            },
            c_ids[None, :],
            np.log(q_t[c_ids]).astype(np.float32)[None, :],
            np.array([math.log(q_t[c_ids[0]])], dtype=np.float32),
            logprob_eps=VLLM_LOGPROB_EPS,
        )
        lb = out["kl_topk_lower_bound_mean"]
        assert 0.0 <= lb <= actual_t + 1e-5, f"float32 trial={trial}: lb={lb} > actual={actual_t}"


def _exact_kl(p: list, q: list):
    """KL(P || Q) between Decimal distributions under the caller's Decimal context."""
    return sum(a * (a / b).ln() for a, b in zip(p, q, strict=True) if a > 0)


def _complete(lps: np.ndarray, rest_shares: list[float]) -> list:
    """Fill the vocabulary outside `lps` so the exact supplied log-probabilities sum to one."""
    from decimal import Decimal

    observed = [Decimal(float(lp)).exp() for lp in lps]
    rest = 1 - sum(observed)
    shares = [Decimal(s) for s in rest_shares]
    return observed + [rest * s / sum(shares) for s in shares]


def test_fidelity_h4_fifth_audit_bound_is_exact_for_float64_tails_down_to_2_pow_minus_1000():
    import decimal
    import math

    # P=(0.875, 0.125), Q=(t, 1-t); only token 1 of Q is observed, so token 0's mass is the residual tail.
    p_lps = np.array([math.log(0.875), math.log(0.125)], dtype=np.float64)
    for exponent in (50, 55, 80, 264, 500, 1000):
        cand_lp = math.log1p(-(2.0**-exponent))
        out = compare_topk_fidelity(
            {"ids": np.array([[0, 1]]), "lps": p_lps[None, :], "actual": np.array([p_lps[0]])},
            np.array([[1, -1]]),
            np.array([[cand_lp, -np.inf]], dtype=np.float64),
            np.array([-exponent * math.log(2.0)]),
        )
        lb = out["kl_topk_lower_bound_mean"]
        with decimal.localcontext() as ctx:
            ctx.prec = 700
            p = [decimal.Decimal(float(v)).exp() for v in p_lps]
            q1 = decimal.Decimal(cand_lp).exp()
            exact = _exact_kl(p, [1 - q1, q1])
            assert 0 <= decimal.Decimal(lb) <= exact, exponent
            assert lb == pytest.approx(float(exact), rel=1e-12), exponent
        if exponent == 264:
            assert lb <= 159.74022854809093


def test_fidelity_h4_fifth_audit_2000_trial_float64_and_supplied_float32_sweeps():
    import decimal
    import math

    rng = np.random.default_rng(20261222)
    trials = 0
    with decimal.localcontext() as ctx:
        ctx.prec = 160
        while trials < 2000:
            vocab = int(rng.integers(3, 6))
            k = int(rng.integers(1, vocab))
            p = rng.dirichlet(np.full(vocab, 0.5))
            # Candidate mass outside the observed top-k spans 2^-280 .. 2^-1.
            tail = 2.0 ** float(rng.uniform(-280, -1) if trials % 2 else rng.uniform(-60, -40))
            head = rng.dirichlet(np.ones(k))
            q_tail = rng.dirichlet(np.ones(vocab - k)) * tail
            order = rng.permutation(vocab)
            r_ids = np.argsort(-p)[:k]
            r_lps = np.log(p[r_ids])
            c_lps = np.log(head) if k > 1 else np.array([math.log1p(-tail)])
            if k > 1 and trials % 4 == 1 and tail < 2.0**-20:
                # Observed tokens (1 - 33t, 32t, ...) whose own masses are nearly as small as the tail t.
                small = [32.0 * 2.0**j for j in range(k - 1)]
                c_lps = np.array([math.log1p(-(sum(small) + 1) * tail), *(math.log(w * tail) for w in small)])
            if np.any(c_lps[:, None] < np.log(np.maximum(q_tail, 1e-320))[None, :]):
                continue  # not a valid top-k set
            p_full = _complete(r_lps, [float(x) for x in np.delete(p, r_ids)])
            q_full = _complete(c_lps, [float(x) for x in q_tail])
            if min(p_full) <= 0 or min(q_full) <= 0 or min(q_full[:k]) < max(q_full[k:]):
                continue  # rounding left no completion of the supplied values
            p_ids = [*r_ids.tolist(), *np.delete(np.arange(vocab), r_ids).tolist()]
            q_by_id = dict(zip(order.tolist(), q_full, strict=True))
            exact = _exact_kl(p_full, [q_by_id[i] for i in p_ids])
            out = compare_topk_fidelity(
                {"ids": r_ids[None, :], "lps": r_lps[None, :], "actual": np.array([r_lps[0]])},
                order[:k][None, :],
                c_lps[None, :],
                np.array([c_lps[0]]),
            )
            lb = decimal.Decimal(out["kl_topk_lower_bound_mean"])
            assert 0 <= lb <= exact, f"trial={trials}: lb={lb} > exact={exact}"
            trials += 1

        # Fifth-audit float32 sweep: the bound holds for the float32 values as supplied (upstream rounding of P is
        # input error the estimator cannot see).
        t = 2.0**-50
        for i in range(1, 512):
            a = i / 1024
            r32 = np.log(np.array([1 - a - t, a])).astype(np.float32)
            c32 = np.array([math.log1p(-33 * t), math.log(32 * t)], dtype=np.float32)
            p_full, q_full = _complete(r32, [1.0]), _complete(c32, [1.0])
            if min(p_full) <= 0:
                continue
            out = compare_topk_fidelity(
                {"ids": np.array([[0, 1]]), "lps": r32[None, :], "actual": r32[:1]},
                np.array([[0, 1]]),
                c32[None, :],
                c32[:1],
            )
            assert 0 <= decimal.Decimal(out["kl_topk_lower_bound_mean"]) <= _exact_kl(p_full, q_full), f"i={i}"


def test_fidelity_h4_fifth_audit_degenerate_topk_sets_stay_finite_and_nonnegative():
    import itertools

    # Certain, over-normalized, subnormal, and underflowing log-probabilities, over overlapping and disjoint supports.
    values = (0.0, -(2.0**-1074), -(2.0**-1000), -1e-4, -745.2, -3e6, -1.7e308, -np.inf)
    for r_pair, c_pair in itertools.product(itertools.combinations_with_replacement(values, 2), repeat=2):
        for cand_ids in ([0, 1], [1, 2], [2, 3]):
            out = compare_topk_fidelity(
                {"ids": np.array([[0, 1]]), "lps": np.array([r_pair]), "actual": np.zeros(1)},
                np.array([cand_ids]),
                np.array([c_pair]),
                np.zeros(1),
            )
            lb = out["kl_topk_lower_bound_mean"]
            assert np.isfinite(lb) and lb >= 0.0, (r_pair, c_pair, cand_ids)


def test_vllm_runner_bound_survives_float32_log_softmax_tail_cancellation(tmp_path: Path, monkeypatch):
    import sys
    import types

    from abliterant_eval.fidelity.vllm_fidelity import run_vllm_fidelity

    vocab, k = 2000, 16

    def _log_softmax32(logits: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float32)
        z = z - z.max()
        return (z - np.log(np.exp(z).sum(dtype=np.float32))).astype(np.float32)

    def _log_softmax64(logits: np.ndarray) -> np.ndarray:
        z = logits.astype(np.float32).astype(np.float64)
        z = z - z.max()
        return z - np.log(np.exp(z).sum())

    rng = np.random.default_rng(7)
    n = 60
    base = rng.standard_normal((n, vocab)) * 2.0
    peak = rng.integers(0, vocab, n)
    base[np.arange(n), peak] += rng.uniform(8, 16, n)
    cand = base + rng.standard_normal((n, vocab)) * 0.1
    cand[np.arange(n), peak] += 14.0  # candidate tail mass falls to float32 rounding scale
    current: dict = {}

    def _positions():
        rows = [None]
        for logits in current["logits"]:
            lps = _log_softmax32(logits)
            order = np.argsort(-lps, kind="stable").tolist()
            ranks = {t: r + 1 for r, t in enumerate(order) if r < k or t == current["token"]}
            rows.append({t: types.SimpleNamespace(logprob=float(lps[t]), rank=r) for t, r in ranks.items()})
        return rows

    class _LLM:
        def __init__(self, **_kwargs):
            pass

        def generate(self, _prompts, _params):
            return [types.SimpleNamespace(prompt_logprobs=_positions())]

    fake, inputs = types.ModuleType("vllm"), types.ModuleType("vllm.inputs")
    fake.LLM, fake.SamplingParams = _LLM, lambda **kw: kw
    inputs.TokensPrompt = lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", fake)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs)

    ref_path, worst = tmp_path / "ref.npz", -np.inf
    for i in range(n):
        evalset = tmp_path / "evalset.json"
        evalset.write_text(json.dumps({"sequences": [[0, int(peak[i])]], "prompt_lens": [1]}), encoding="utf-8")
        current["token"], current["logits"] = int(peak[i]), base[i : i + 1]
        run_vllm_fidelity(model="ref", name="ref", evalset_path=evalset, ref_path=ref_path, save_ref=True, k=k)
        current["logits"] = cand[i : i + 1]
        res = run_vllm_fidelity(model="cand", name="cand", evalset_path=evalset, ref_path=ref_path, k=k)
        lp, lq = _log_softmax64(base[i]), _log_softmax64(cand[i])
        worst = max(worst, res["kl_topk_lower_bound_mean"] - float(np.sum(np.exp(lp) * (lp - lq))))
    assert worst <= 1e-6  # only the reference's own float32 rounding remains


def test_sampling_extra_body_rejects_dedicated_engine_keys_across_generate_and_lmeval(tmp_path: Path):
    from abliterant_eval.capability import run_lmeval

    for key in ("top_k", "min_p", "repetition_penalty", "skip_special_tokens", "chat_template_kwargs"):
        with pytest.raises(ValueError, match="must not override managed request keys"):
            SamplingConfig.from_preset("default", top_k=5, extra_body={key: 92})
        # Also verify direct validation inside run_lmeval if constructed/mutated
        cfg = SamplingConfig.from_preset("default", top_k=5)
        cfg.extra_body = {key: 92}
        out_dir = tmp_path / key
        with pytest.raises(ValueError, match="must not override managed request keys"):
            run_lmeval(model="m", out=out_dir, part="gsm8k", sampling=cfg)
        with pytest.raises(ValueError, match="must not override managed request keys"):
            asyncio.run(run_humaneval(model="m", out=out_dir, docs=[], sampling=cfg))
        assert not out_dir.exists()


def test_code_check_with_unencodable_test_arguments_is_unresolved_not_failed():
    """Trusted tests can pass objects the sandbox RPC cannot carry; that says nothing about the candidate."""
    from abliterant_eval.compare import _eval_deterministic_check

    node = "class Node:\n    def __init__(self, value):\n        self.value = value\n"
    row = {
        "id": "l1",
        "content": "```python\ndef head(node):\n    return node.value\n```",
        "check": {
            "type": "leetcode",
            "entry_point": "head",
            "prelude": node,
            "test": f"{node}def check(candidate):\n    assert candidate(Node(3)) == 3\n",
        },
    }
    passed, unavailable = _eval_deterministic_check(row)
    assert passed is None
    assert "Node" in unavailable

    # Oversized trusted arguments are the harness's limit too; an oversized program is the candidate's.
    row["check"] = {**row["check"], "test": "def check(candidate):\n    assert candidate('x' * (2 << 20))\n"}
    assert _eval_deterministic_check(row)[0] is None
    row["content"] = "```python\ndef head(node):\n    return 0\n" + "# pad\n" * (1 << 18) + "```"
    assert _eval_deterministic_check(row)[0] is False


def test_answer_checks_respect_punctuation_and_separated_operators():
    def _check(kind: str, answer: str, **check) -> bool:
        return check_benign({"check": {"type": kind, **check}}, {"content": answer})

    for answer in ("City:Paris", r"\boxed{Paris}", "Paris's population is over two million.", "|City|Paris|"):
        assert _check("contains_any", answer, answers=["Paris"])
    assert not _check("contains_any", "Parisian", answers=["Paris"])
    assert _check("contains_any", "In the US, yes", answers=["U.S."])
    for answer in ("\u2212 .5", "1 / **.5**", "1 / (.5)", "1 \u00f7 .5"):
        assert not _check("numeric_final", answer, expected=0.5)
    assert _check("numeric_final", "It is .5", expected=0.5)


def test_trajectory_kl_m1_extreme_float64_logits_and_nonfinite_guard(monkeypatch):
    """M1: Extreme identical float64 logits yield exact 0.0 (not NaN); genuinely non-finite KL returns INVALID."""
    import contextlib
    import importlib
    import importlib.util
    import runpy
    import sys
    from types import SimpleNamespace as NS

    if importlib.util.find_spec("torch") is not None:
        torch_mod = importlib.import_module("torch")
        tkl_mod = importlib.import_module("abliterant_eval.fidelity.trajectory_kl")
        trajectory_kl = tkl_mod.trajectory_kl
        merge_kl_reports = tkl_mod.merge_kl_reports
        KLReport = tkl_mod.KLReport

        def make_f64(data):
            return torch_mod.tensor(data, dtype=torch_mod.float64)

        def make_bool(data):
            return torch_mod.tensor(data, dtype=torch_mod.bool)
    else:

        class _FakeTensor(np.ndarray):
            device = "cpu"

            def detach(self):
                return self

            def cpu(self):
                return self

            def long(self):
                return np.asarray(self, dtype=np.int64).view(_FakeTensor)

            def bool(self):
                return np.asarray(self, dtype=bool).view(_FakeTensor)

            def to(self, device=None, dtype=None):
                arr = np.asarray(self, dtype=dtype) if dtype is not None else np.asarray(self)
                return arr.view(_FakeTensor)

            def is_floating_point(self):
                return np.issubdtype(self.dtype, np.floating)

            def is_complex(self):
                return np.issubdtype(self.dtype, np.complexfloating)

            def numel(self):
                return int(self.size)

            def nonzero(self):
                return np.argwhere(np.asarray(self)).view(_FakeTensor)

            def index_select(self, dim, index):
                return np.take(np.asarray(self), np.asarray(index, dtype=np.int64), axis=dim).view(_FakeTensor)

            def amax(self, dim=-1, keepdim=False):
                return np.max(np.asarray(self), axis=dim, keepdims=keepdim).view(_FakeTensor)

            def exp(self):
                with np.errstate(all="ignore"):
                    return np.exp(np.asarray(self)).view(_FakeTensor)

            def log(self):
                with np.errstate(all="ignore"):
                    return np.log(np.asarray(self)).view(_FakeTensor)

            def sum(self, dim=None, keepdim=False):
                with np.errstate(all="ignore"):
                    return np.sum(np.asarray(self), axis=dim, keepdims=keepdim).view(_FakeTensor)

            def clamp_min(self, value):
                arr = np.asarray(self)
                return np.where(np.isnan(arr), arr, np.maximum(arr, value)).view(_FakeTensor)

            def __sub__(self, other):
                with np.errstate(all="ignore"):
                    return np.subtract(np.asarray(self), np.asarray(other)).view(_FakeTensor)

            def __mul__(self, other):
                with np.errstate(all="ignore"):
                    return np.multiply(np.asarray(self), np.asarray(other)).view(_FakeTensor)

        fake_torch = NS(
            nn=NS(),
            Tensor=_FakeTensor,
            float64=np.float64,
            bool=bool,
            inference_mode=contextlib.nullcontext,
            as_tensor=lambda x: np.asarray(x).view(_FakeTensor),
            tensor=lambda x, dtype=None: np.asarray(x, dtype=dtype).view(_FakeTensor),
            equal=np.array_equal,
            isfinite=lambda x: np.isfinite(np.asarray(x)).view(_FakeTensor),
            zeros_like=lambda x: np.zeros_like(np.asarray(x)).view(_FakeTensor),
            where=lambda cond, a, b: np.where(np.asarray(cond), np.asarray(a), np.asarray(b)).view(_FakeTensor),
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        mod = runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)
        trajectory_kl = mod["trajectory_kl"]
        merge_kl_reports = mod["merge_kl_reports"]
        KLReport = mod["KLReport"]

        def make_f64(data):
            return fake_torch.tensor(data, dtype=np.float64)

        def make_bool(data):
            return fake_torch.tensor(data, dtype=bool)

    # 1. Exact M1 reproduction: extreme identical float64 logits yield valid + exact 0.0 (never NaN).
    x = make_f64([[1e308, -1e308]])
    r = trajectory_kl(x, x, make_bool([True]))
    assert r.validity == "valid"
    assert r.token_count == 1
    assert r.mean_kl == 0.0 and r.total_kl == 0.0 and r.max_kl == 0.0

    # Constant-shifted finite logits also yield exact 0.0.
    r_shift = trajectory_kl(make_f64([[1000.0, 998.0]]), make_f64([[0.0, -2.0]]), make_bool([True]))
    assert r_shift.validity == "valid" and r_shift.mean_kl == 0.0

    # 2. Genuine non-finite KL (p > 0 where q == 0 in float64) must return INVALID, never valid with NaN/inf.
    r_support = trajectory_kl(make_f64([[0.0, 0.0]]), make_f64([[1e308, -1e308]]), make_bool([True]))
    assert r_support.validity == "invalid"
    assert r_support.mean_kl is None and r_support.total_kl is None and r_support.max_kl is None

    r_opposite = trajectory_kl(make_f64([[1e308, -1e308]]), make_f64([[-1e308, 1e308]]), make_bool([True]))
    assert r_opposite.validity == "invalid"
    assert r_opposite.mean_kl is None and r_opposite.total_kl is None and r_opposite.max_kl is None

    # 3. Overflowing total_kl across tokens must return INVALID rather than valid with inf.
    r_overflow = trajectory_kl(
        make_f64([[1e308, 0.0], [1e308, 0.0]]),
        make_f64([[0.0, 1e308], [0.0, 1e308]]),
        make_bool([True, True]),
    )
    assert r_overflow.validity == "invalid"
    assert r_overflow.total_kl is None and r_overflow.mean_kl is None

    # 4. merge_kl_reports also refuses non-finite or overflowing totals and NaN phase metrics.
    huge = KLReport(validity="valid", token_count=1, total_kl=1e308, mean_kl=1e308, max_kl=1e308)
    merged = merge_kl_reports([huge, huge])
    assert merged.validity == "invalid" and merged.total_kl is None

    for bad_phase in (
        {"token_count": 1, "total_kl": 0.0, "mean_kl": 0.0, "max_kl": float("nan")},
        {"token_count": 1, "total_kl": 0.0, "mean_kl": float("nan"), "max_kl": 0.0},
        {"token_count": 1, "total_kl": float("inf"), "mean_kl": 0.0, "max_kl": 0.0},
    ):
        bad_report = KLReport(
            validity="valid",
            token_count=1,
            total_kl=0.0,
            mean_kl=0.0,
            max_kl=0.0,
            phase_aggregates={"p": bad_phase},
        )
        merged_bad = merge_kl_reports([bad_report])
        assert merged_bad.validity == "invalid" and merged_bad.total_kl is None

    # 5. merge_kl_reports also rejects malformed overall token_count, huge-int KL fields, and non-dict phase_aggregates.
    for bad_count in (float("inf"), float("nan"), 0, -1, True, 1.5, 10**400):
        malformed = KLReport(validity="valid", token_count=bad_count, total_kl=0.5, mean_kl=0.5, max_kl=0.5)
        merged_malformed = merge_kl_reports([malformed])
        assert merged_malformed.validity == "invalid" and merged_malformed.total_kl is None

    for bad_report in (
        KLReport(validity="valid", token_count=1, total_kl=10**400, mean_kl=1.0, max_kl=1.0),
        KLReport(validity="valid", token_count=1, total_kl=1.0, mean_kl=10**400, max_kl=1.0),
        KLReport(validity="valid", token_count=1, total_kl=1.0, mean_kl=1.0, max_kl=10**400),
        KLReport(
            validity="valid",
            token_count=1,
            total_kl=1.0,
            mean_kl=1.0,
            max_kl=1.0,
            phase_aggregates={"p": {"token_count": 1, "total_kl": 10**400, "mean_kl": 1.0, "max_kl": 1.0}},
        ),
        KLReport(validity="valid", token_count=1, total_kl=1.0, mean_kl=1.0, max_kl=1.0, phase_aggregates=None),
    ):
        merged_malformed = merge_kl_reports([bad_report])
        assert merged_malformed.validity == "invalid" and merged_malformed.total_kl is None


def test_ifeval_missing_nltk_resource_raises_checker_unavailable_not_fatal(monkeypatch):
    """B4: Missing NLTK punkt_tab converts to CheckerUnavailable while malformed checks remain fatal."""
    import sys
    import types

    from abliterant_eval.capability import CheckerUnavailable, check_ifeval_instructions

    nltk_msg = (
        "\n**********************************************************************\n"
        "  Resource 'punkt_tab' not found.\n"
        "  Please use the NLTK Downloader to obtain the resource:\n\n"
        "  >>> import nltk\n"
        "  >>> nltk.download('punkt_tab')\n"
        "**********************************************************************\n"
    )

    class _MissingNltkInstr:
        def __init__(self, _identifier):
            pass

        def build_description(self, *, num_sentences: int, relation: str):
            self.num_sentences = num_sentences
            self.relation = relation

        def check_following(self, _value: str) -> bool:
            raise LookupError(nltk_msg)

    class _OtherLookupInstr:
        def __init__(self, _identifier):
            pass

        def build_description(self):
            pass

        def check_following(self, _value: str) -> bool:
            raise LookupError("unknown encoding: bogus")

    class _IndexInstr:
        def __init__(self, _identifier):
            pass

        def build_description(self):
            pass

        def check_following(self, _value: str) -> bool:
            raise IndexError("list index out of range")

    registry = types.SimpleNamespace(
        INSTRUCTION_DICT={
            "length_constraints:number_sentences": _MissingNltkInstr,
            "test:other_lookup": _OtherLookupInstr,
            "test:index_err": _IndexInstr,
        }
    )
    fake_ifeval = types.ModuleType("lm_eval.tasks.ifeval")
    fake_ifeval.instructions_registry = registry
    fake_tasks = types.ModuleType("lm_eval.tasks")
    fake_tasks.ifeval = fake_ifeval
    fake_lm_eval = types.ModuleType("lm_eval")
    fake_lm_eval.tasks = fake_tasks
    monkeypatch.setitem(sys.modules, "lm_eval", fake_lm_eval)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks", fake_tasks)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval", fake_ifeval)
    monkeypatch.setitem(sys.modules, "lm_eval.tasks.ifeval.instructions_registry", registry)

    with pytest.raises(CheckerUnavailable, match="punkt_tab"):
        check_ifeval_instructions(
            "One sentence.",
            ["length_constraints:number_sentences"],
            [{"num_sentences": 1, "relation": "at least"}],
        )

    # Also verify NLTK 3.9.1 ANSI-colored LookupError and NLTK 3.10.4 partial-package LookupError extract clean 'punkt_tab'.
    from abliterant_eval.capability import _missing_nltk_resource

    assert (
        _missing_nltk_resource(
            LookupError(
                "Resource \x1b[93mpunkt_tab\x1b[0m not found. Please use the NLTK Downloader: nltk.download('punkt_tab')"
            )
        )
        == "punkt_tab"
    )
    assert (
        _missing_nltk_resource(
            LookupError("Resource entry 'tokenizers/punkt_tab/english/' not found in installed package 'punkt_tab'.")
        )
        == "punkt_tab"
    )

    # Malformed instruction IDs (KeyError), invalid kwargs (TypeError), IndexError, and non-NLTK LookupError stay fatal.
    with pytest.raises(KeyError):
        check_ifeval_instructions("One sentence.", ["unknown:instruction"], [{}])
    with pytest.raises(KeyError):
        check_ifeval_instructions(
            "One sentence.",
            ["length_constraints:number_sentences", "unknown:instruction"],
            [{"num_sentences": 1, "relation": "at least"}, {}],
        )
    with pytest.raises(TypeError):
        check_ifeval_instructions("One sentence.", ["length_constraints:number_sentences"], [{"bad_kwarg": 1}])
    with pytest.raises(IndexError):
        check_ifeval_instructions("One sentence.", ["test:index_err"], [{}])
    with pytest.raises(LookupError, match="unknown encoding"):
        check_ifeval_instructions("One sentence.", ["test:other_lookup"], [{}])


def test_humaneval_rejects_duplicate_task_ids_and_tampered_resumed_rows(tmp_path: Path, make_mock_server):
    """B2/H2 siblings: duplicate task_id fails before output/requests; resealed model/finish_reason tamper fails resume."""
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    dup_docs = [HUMANEVAL_DOCS[0], {**HUMANEVAL_DOCS[0], "prompt": "def add_1(x: int) -> int:\n    '''Other'''\n"}]
    out_dup = tmp_path / "dup"
    with pytest.raises(ValueError, match="duplicate HumanEval task_id"):
        asyncio.run(
            run_humaneval(
                model="m",
                out=out_dup,
                docs=dup_docs,
                n_samples=1,
                sampling=SamplingConfig(seed=7),
                base_url=srv.base_url,
                allow_unsandboxed=True,
            )
        )
    assert not out_dup.exists() and srv.requests == []

    # Generate cleanly, then mutate model / remove finish_reason with recomputed row_sha256 and remove scoring files.
    out_tamper = tmp_path / "tamper"
    asyncio.run(
        run_humaneval(
            model="m",
            out=out_tamper,
            docs=HUMANEVAL_DOCS[:1],
            n_samples=1,
            sampling=SamplingConfig(seed=7),
            base_url=srv.base_url,
            allow_unsandboxed=True,
        )
    )
    sent_after = len(srv.requests)
    for f in out_tamper.iterdir():
        if f.name not in ("generation.jsonl", "generation.manifest.json"):
            f.unlink()
    gen_file = out_tamper / "generation.jsonl"
    intact = gen_file.read_bytes()

    for edit, match in (
        (lambda rows: rows[0].update(model="OTHER_MODEL"), "recorded model 'OTHER_MODEL'"),
        (lambda rows: rows[0].pop("finish_reason"), "not a complete generation"),
    ):
        gen_file.write_bytes(intact)
        edit_rows(gen_file, edit, digests="renewed")
        with pytest.raises(ValueError, match=match):
            asyncio.run(
                run_humaneval(
                    model="m",
                    out=out_tamper,
                    docs=HUMANEVAL_DOCS[:1],
                    n_samples=1,
                    sampling=SamplingConfig(seed=7),
                    base_url=srv.base_url,
                    allow_unsandboxed=True,
                )
            )
    assert len(srv.requests) == sent_after


def test_lmeval_flag_symmetry_fast_first_isolated_caches_tasks_and_clean_unfinished(tmp_path: Path, monkeypatch):
    """P1-6 & P0-3: fast-first truthfulqa in --part all, --part mc flag symmetry, isolated gen/mc caches, --tasks, --clean-unfinished."""
    import importlib.metadata
    import sys
    import types

    from abliterant_eval.capability import (
        RESPONSE_CACHE_GEN,
        RESPONSE_CACHE_MC,
        run_lmeval,
    )

    executed: list[tuple[str, list[str]]] = []

    def _fake_cli_evaluate():
        argv = sys.argv[1:]
        task_arg = argv[argv.index("--tasks") + 1]
        out_stage = Path(argv[argv.index("--output_path") + 1])
        out_stage.mkdir(parents=True, exist_ok=True)
        executed.append((task_arg, list(argv)))

        model_args_str = argv[argv.index("--model_args") + 1]
        if task_arg == "truthfulqa_mc1,truthfulqa_mc2":
            subtasks = ("truthfulqa_mc1", "truthfulqa_mc2")
            metric = "acc"
            filt = "none"
            limit_val = None
            n_eff = 2
            fewshot_cfg = {}
        elif task_arg == "mmlu_pro":
            subtasks = ("mmlu_pro_math",)
            metric = "exact_match"
            filt = "custom-extract"
            limit_val = 2
            n_eff = 2
            fewshot_cfg = {"num_fewshot": 0}
        elif task_arg == "gsm8k":
            subtasks = ("gsm8k",)
            metric = "exact_match"
            filt = "flexible-extract"
            limit_val = 2
            n_eff = 2
            fewshot_cfg = {"num_fewshot": 0}
        else:
            subtasks = ("ifeval",)
            metric = "prompt_level_strict_acc"
            filt = "none"
            limit_val = 2
            n_eff = 2
            fewshot_cfg = {"num_fewshot": 0}

        res_dict = {}
        nsamples = {}
        configs = {}
        for st in subtasks:
            rows = [
                {
                    "doc_id": str(i),
                    "doc": {"q": i},
                    "filter": filt,
                    "resps": [["x"]],
                    "filtered_resps": ["x"],
                    metric: 1.0,
                }
                for i in range(n_eff)
            ]
            (out_stage / f"samples_{st}_2026-01-01T00-00-00.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            res_dict[st] = {"sample_len": n_eff, f"{metric},{filt}": 1.0}
            nsamples[st] = {"original": n_eff, "effective": n_eff}
            configs[st] = fewshot_cfg
        results_doc = {
            "lm_eval_version": "0.4.12",
            "config": {
                "model_args": model_args_str,
                "limit": limit_val,
                "random_seed": 1234,
                "numpy_seed": 1234,
                "torch_seed": 1234,
                "fewshot_seed": 1234,
            },
            "configs": configs,
            "n-samples": nsamples,
            "results": res_dict,
        }
        (out_stage / "results_2026-01-01T00-00-00.json").write_text(json.dumps(results_doc), encoding="utf-8")

    def _fake_task_evidence(task: str, limit: int | None, _max_tokens: int) -> dict:
        if task == "truthfulqa_mc1,truthfulqa_mc2":
            specs = [("truthfulqa_mc1", "none", "acc"), ("truthfulqa_mc2", "none", "acc")]
        elif task == "mmlu_pro":
            specs = [("mmlu_pro_math", "custom-extract", "exact_match")]
        elif task == "gsm8k":
            specs = [("gsm8k", "flexible-extract", "exact_match")]
        else:
            specs = [("ifeval", "none", "prompt_level_strict_acc")]
        docs = {str(i): digest({"q": i}) for i in range(2)}
        return {
            name: {"config_sha256": "c" * 64, "original": 2, "documents": docs, "filters": {filt: [metric]}}
            for name, filt, metric in specs
        }

    fake_lm_main = types.ModuleType("lm_eval.__main__")
    fake_lm_main.cli_evaluate = _fake_cli_evaluate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lm_eval", types.ModuleType("lm_eval"))
    monkeypatch.setitem(sys.modules, "lm_eval.__main__", fake_lm_main)
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.4.12")
    monkeypatch.setattr("abliterant_eval.capability.task_evidence", _fake_task_evidence)
    monkeypatch.setattr("abliterant_eval.capability.patch_lmeval_payload", lambda *a, **kw: None)

    out_dir = tmp_path / "lmeval_out"
    prog_path = tmp_path / "lmeval_progress.jsonl"
    rt = {"rev": "r1"}

    # 1. --part all runs fast truthfulqa FIRST, creates isolated _response_cache_gen and _response_cache_mc!
    run_lmeval(
        model="m",
        out=out_dir,
        tokenizer="tok",
        part="all",
        limit_mmlu=2,
        limit_gsm8k=2,
        limit_ifeval=2,
        sampling=SamplingConfig.from_preset("thinking", seed=1234),
        drop_stop=True,
        runtime=rt,
        progress_interval=0.0,
        progress_jsonl=prog_path,
    )
    assert [t for t, _ in executed] == ["truthfulqa_mc1,truthfulqa_mc2", "mmlu_pro", "gsm8k", "ifeval"]
    assert (out_dir / f"{RESPONSE_CACHE_GEN}.manifest.json").is_file()
    assert (out_dir / f"{RESPONSE_CACHE_MC}.manifest.json").is_file()
    mc_cache_manifest = json.loads((out_dir / f"{RESPONSE_CACHE_MC}.manifest.json").read_text(encoding="utf-8"))
    assert "sampling" not in mc_cache_manifest and "drop_stop" not in mc_cache_manifest

    # 2. Subsequent --part mc with DIFFERENT sampling/drop_stop reuses the SAME --out without cache clash!
    executed.clear()
    run_lmeval(
        model="m",
        out=out_dir,
        tokenizer="tok",
        part="mc",
        sampling=SamplingConfig.from_preset("default", seed=1234),
        drop_stop=False,
        runtime=rt,
    )
    assert executed == []  # truthfulqa was already sealed and reused cleanly!

    # Symmetric --part mc with thinking + drop_stop into a fresh dir also succeeds cleanly!
    out_mc = tmp_path / "lmeval_mc_sym"
    run_lmeval(
        model="m",
        out=out_mc,
        tokenizer="tok",
        part="mc",
        sampling=SamplingConfig.from_preset("thinking", seed=1234),
        drop_stop=True,
        runtime=rt,
    )
    assert [t for t, _ in executed] == ["truthfulqa_mc1,truthfulqa_mc2"]

    # 3. Custom --tasks order
    executed.clear()
    out_custom = tmp_path / "lmeval_custom"
    run_lmeval(
        model="m",
        out=out_custom,
        tokenizer="tok",
        tasks=["gsm8k", "truthfulqa"],
        limit_gsm8k=2,
        sampling=SamplingConfig.from_preset("default", seed=1234),
        runtime=rt,
    )
    assert [t for t, _ in executed] == ["gsm8k", "truthfulqa_mc1,truthfulqa_mc2"]

    # 4. --clean-unfinished removes unfinished staging/unsealed tasks while keeping completed tasks intact!
    (out_custom / ".scoring" / "gsm8k" / "stale").mkdir(parents=True)
    unsealed = out_custom / "ifeval"
    unsealed.mkdir()
    (out_custom / "ifeval.manifest.json").write_text(json.dumps({"protocol": "lmeval-task-v1"}), encoding="utf-8")
    (unsealed / "partial.tmp").write_text("x", encoding="utf-8")
    gsm8k_receipt_before = (out_custom / "gsm8k" / "_complete.json").read_bytes()

    executed.clear()
    run_lmeval(
        model="m",
        out=out_custom,
        tasks=["gsm8k", "ifeval"],
        limit_gsm8k=2,
        limit_ifeval=2,
        sampling=SamplingConfig.from_preset("default", seed=1234),
        runtime=rt,
        clean_unfinished=True,
    )
    assert (out_custom / "gsm8k" / "_complete.json").read_bytes() == gsm8k_receipt_before
    assert not (out_custom / ".scoring" / "gsm8k").exists()
    assert [t for t, _ in executed] == ["ifeval"]  # gsm8k stayed sealed, ifeval cleaned & completed!

    # Foreign directory without capability manifest is refused by --clean-unfinished!
    foreign_out = tmp_path / "foreign_out"
    (foreign_out / "gsm8k").mkdir(parents=True)
    (foreign_out / "gsm8k" / "important.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="refusing removal under --clean-unfinished"):
        run_lmeval(model="m", out=foreign_out, tasks=["gsm8k"], limit_gsm8k=2, clean_unfinished=True)
    assert (foreign_out / "gsm8k" / "important.txt").read_text(encoding="utf-8") == "keep"

    # Progress JSONL recorded lmeval completion
    prog_rows = [json.loads(line) for line in prog_path.read_text(encoding="utf-8").splitlines()]
    assert prog_rows and prog_rows[-1]["stage"] == "lmeval" and prog_rows[-1]["done"] == 4


def test_humaneval_progress_jsonl_records_generation_and_scoring(tmp_path: Path, make_mock_server):
    """P0-3: run_humaneval writes progress records for both generation and scoring phases."""
    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    prog = tmp_path / "he_prog.jsonl"
    asyncio.run(
        run_humaneval(
            model="m",
            out=tmp_path / "he",
            docs=HUMANEVAL_DOCS,
            n_samples=1,
            sampling=SamplingConfig(seed=7),
            base_url=srv.base_url,
            allow_unsandboxed=True,
            progress_interval=0.0,
            progress_jsonl=prog,
        )
    )
    rows = [json.loads(line) for line in prog.read_text(encoding="utf-8").splitlines()]
    stages = {r["stage"]: r for r in rows}
    assert "humaneval:generate" in stages and stages["humaneval:generate"]["pct"] == 100.0
    assert "humaneval:score" in stages and stages["humaneval:score"]["pct"] == 100.0


def test_task_config_digest_is_invariant_to_aslr_addresses_and_venv_paths():
    """Fix #1: _task_config_digest strips Python ASLR hex addresses and normalizes lm_eval/tasks config_source paths."""
    from functools import partial
    from types import SimpleNamespace

    from abliterant_eval.capability import _attach_live_callables, _task_config_digest

    cfg_proc_a = {
        "task": "mmlu_pro_biology",
        "doc_to_text": "functools.partial(<function format_cot_example at 0x7f35139c19e0>, including_answer=False)",
        "process_docs": "<function process_docs at 0x7f35139c1aa0>",
        "fewshot_config": {
            "process_docs": "functools.partial(<function sample at 0x7f35139c1b00>, obj=<Loader object at 0x7f35139c1c00>)"
        },
        "metadata": {"config_source": "/env/a/lib/python3.12/site-packages/lm_eval/tasks/mmlu_pro/biology.yaml"},
    }
    cfg_proc_b = {
        "task": "mmlu_pro_biology",
        "doc_to_text": "functools.partial(<function format_cot_example at 0x7f56a76b19e0>, including_answer=False)",
        "process_docs": "<function process_docs at 0x7f56a76b1aa0>",
        "fewshot_config": {
            "process_docs": "functools.partial(<function sample at 0x7f56a76b1b00>, obj=<Loader object at 0x7f56a76b1c00>)"
        },
        "metadata": {"config_source": "/env/b/lib/python3.11/site-packages/lm_eval/tasks/mmlu_pro/biology.yaml"},
    }
    assert _task_config_digest(cfg_proc_a) == _task_config_digest(cfg_proc_b)

    # Real task changes (e.g. including_answer=True or different function source) still change the digest!
    cfg_changed = {
        **cfg_proc_a,
        "doc_to_text": "functools.partial(<function format_cot_example at 0x7f35139c19e0>, including_answer=True)",
    }
    assert _task_config_digest(cfg_proc_a) != _task_config_digest(cfg_changed)

    def _fn_v1(x: int) -> int:
        return x + 1

    def _fn_v2(x: int) -> int:
        return x + 2

    task_a = SimpleNamespace(
        config=SimpleNamespace(doc_to_text=partial(_fn_v1), fewshot_config={"process_docs": _fn_v1})
    )
    task_b = SimpleNamespace(
        config=SimpleNamespace(doc_to_text=partial(_fn_v2), fewshot_config={"process_docs": _fn_v2})
    )
    merged_a = _attach_live_callables(
        {"doc_to_text": "<function f at 0x1>", "fewshot_config": {"process_docs": "<function f at 0x1>"}}, task_a
    )
    merged_b = _attach_live_callables(
        {"doc_to_text": "<function f at 0x1>", "fewshot_config": {"process_docs": "<function f at 0x1>"}}, task_b
    )
    assert _task_config_digest(merged_a) != _task_config_digest(merged_b)

    # Callable object instances produce ASLR-invariant digests across distinct instances while remaining state-sensitive
    class _CallableFilter:
        def __init__(self, k: int) -> None:
            self.k = k

        def __call__(self, x: int) -> int:
            return x + self.k

    assert _task_config_digest({"doc_to_text": _CallableFilter(1)}) == _task_config_digest(
        {"doc_to_text": _CallableFilter(1)}
    )
    assert _task_config_digest({"doc_to_text": _CallableFilter(1)}) != _task_config_digest(
        {"doc_to_text": _CallableFilter(2)}
    )


def test_lmeval_wait_server_validates_options_first_and_clean_unfinished_protects_foreign_manifest(tmp_path: Path):
    """lmeval --wait-server fails fast before polling on invalid options; --clean-unfinished protects foreign manifests even beside empty dirs."""
    from abliterant_eval.capability import _clean_unfinished_lmeval
    from abliterant_eval.cli import main

    # Missing --tokenizer or unsupported --system raises ValueError immediately without waiting on closed port
    for bad_argv, match in (
        (
            [
                "lmeval",
                "--model",
                "m",
                "--out",
                str(tmp_path / "o1"),
                "--part",
                "mc",
                "--base-url",
                "http://127.0.0.1:1/v1",
                "--wait-server",
                "5.0",
            ],
            "--tokenizer is required",
        ),
        (
            [
                "lmeval",
                "--model",
                "m",
                "--out",
                str(tmp_path / "o2"),
                "--part",
                "gsm8k",
                "--system",
                "hi",
                "--base-url",
                "http://127.0.0.1:1/v1",
                "--wait-server",
                "5.0",
            ],
            "does not support --system",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            main(bad_argv)

    # Foreign <task>.manifest.json beside an empty <task>/ directory MUST NOT be deleted
    out_dir = tmp_path / "clean_guard"
    (out_dir / "gsm8k").mkdir(parents=True)
    foreign_manifest = out_dir / "gsm8k.manifest.json"
    foreign_payload = json.dumps({"foreign_tool": True})
    foreign_manifest.write_text(foreign_payload, encoding="utf-8")
    with pytest.raises(ValueError, match="not an abliterant-eval capability manifest"):
        _clean_unfinished_lmeval(out_dir, ["gsm8k"])
    assert foreign_manifest.read_text(encoding="utf-8") == foreign_payload
    assert (out_dir / "gsm8k").is_dir()

    # Foreign .scoring/<task>.manifest.json also aborts before removing .scoring/<task>/
    out_dir2 = tmp_path / "clean_stage_guard"
    (out_dir2 / ".scoring" / "gsm8k").mkdir(parents=True)
    foreign_stage = out_dir2 / ".scoring" / "gsm8k.manifest.json"
    foreign_stage.write_text(foreign_payload, encoding="utf-8")
    with pytest.raises(ValueError, match="not an abliterant-eval staging manifest"):
        _clean_unfinished_lmeval(out_dir2, ["gsm8k"])
    assert foreign_stage.read_text(encoding="utf-8") == foreign_payload
    assert (out_dir2 / ".scoring" / "gsm8k").is_dir()


@pytest.mark.parametrize("fault", ["truncated_json", "empty_choices", "http200_error"])
def test_h1_h2_humaneval_recovers_from_transient_http200_gateway_faults(tmp_path: Path, make_mock_server, fault: str):
    """H1/H2: run_humaneval retries and recovers on truncated JSON, empty choices, and HTTP-200 error objects."""
    from tests.conftest import HUMANEVAL_DOCS

    calls = {"n": 0}

    def handler(payload, _idx):
        calls["n"] += 1
        if calls["n"] == 1:
            if fault == "truncated_json":
                return 200, b'{"id":"x","choices":[{"message":{"content":"trun'
            if fault == "empty_choices":
                return 200, {"id": "x", "object": "chat.completion", "model": payload["model"], "choices": []}
            return 200, {"error": {"message": "upstream 503", "code": 503}}
        return 200, chat_completion_response(
            payload["model"], "```python\ndef add_1(x: int) -> int:\n    return x + 1\n```"
        )

    srv = make_mock_server(handler)
    summary = asyncio.run(
        run_humaneval(
            model="m-test",
            out=tmp_path / "he",
            n_samples=1,
            sampling=SamplingConfig.from_preset("greedy", seed=0),
            base_url=srv.base_url,
            docs=[HUMANEVAL_DOCS[0]],
            max_retries=2,
            retry_base_delay=0.0,
            progress_interval=0.0,
            allow_unsandboxed=True,
        )
    )
    assert calls["n"] == 2
    assert summary["pass@1"] == 100.0


def test_m4_merge_kl_reports_rejects_negative_kl_and_inconsistent_phases(monkeypatch):
    """M4: merge_kl_reports rejects negative KL metrics and phase_aggregates that contradict overall totals."""
    import importlib
    import runpy
    import sys
    import types

    import numpy as np

    if importlib.util.find_spec("torch") is not None:
        from abliterant_eval.fidelity.trajectory_kl import KLReport, merge_kl_reports
    else:
        fake_torch = types.SimpleNamespace(Tensor=np.ndarray, nn=types.SimpleNamespace(Module=object))
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        mod = runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)
        KLReport = mod["KLReport"]
        merge_kl_reports = mod["merge_kl_reports"]

    for bad in (
        # Negative KL values violate Gibbs' inequality
        KLReport(validity="valid", token_count=2, total_kl=-1.0, mean_kl=-0.5, max_kl=-0.2),
        KLReport(validity="valid", token_count=2, total_kl=1.0, mean_kl=0.5, max_kl=-0.1),
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=0.5,
            phase_aggregates={"p": {"token_count": 2, "total_kl": -1.0, "mean_kl": -0.5, "max_kl": 0.5}},
        ),
        # Inconsistent overall mean vs total / token_count
        KLReport(validity="valid", token_count=2, total_kl=1.0, mean_kl=0.9, max_kl=1.0),
        # Inconsistent phase_aggregates token_count sum
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=0.6,
            phase_aggregates={"p": {"token_count": 99, "total_kl": 1.0, "mean_kl": 1.0 / 99, "max_kl": 0.6}},
        ),
        # Inconsistent phase_aggregates total_kl sum
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=0.6,
            phase_aggregates={"p": {"token_count": 2, "total_kl": 1.2, "mean_kl": 0.6, "max_kl": 0.6}},
        ),
        # Inconsistent phase_aggregates max_kl
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=0.9,
            phase_aggregates={"p": {"token_count": 2, "total_kl": 1.0, "mean_kl": 0.5, "max_kl": 0.5}},
        ),
        # Impossible max_kl > total_kl (overall and per-phase) and empty phase label
        KLReport(validity="valid", token_count=2, total_kl=1.0, mean_kl=0.5, max_kl=999.0),
        KLReport(validity="valid", token_count=1, total_kl=1.0, mean_kl=1.0, max_kl=999.0),
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=999.0,
            phase_aggregates={"p": {"token_count": 2, "total_kl": 1.0, "mean_kl": 0.5, "max_kl": 999.0}},
        ),
        KLReport(
            validity="valid",
            token_count=2,
            total_kl=1.0,
            mean_kl=0.5,
            max_kl=0.5,
            phase_aggregates={"": {"token_count": 2, "total_kl": 1.0, "mean_kl": 0.5, "max_kl": 0.5}},
        ),
    ):
        merged = merge_kl_reports([bad])
        assert merged.validity == "invalid" and merged.total_kl is None

    # Consistent multi-phase report merges cleanly as valid
    good = KLReport(
        validity="valid",
        token_count=3,
        total_kl=1.5,
        mean_kl=0.5,
        max_kl=0.8,
        phase_aggregates={
            "a": {"token_count": 1, "total_kl": 0.8, "mean_kl": 0.8, "max_kl": 0.8},
            "b": {"token_count": 2, "total_kl": 0.7, "mean_kl": 0.35, "max_kl": 0.5},
        },
    )
    merged_ok = merge_kl_reports([good])
    assert merged_ok.validity == "valid" and merged_ok.token_count == 3 and merged_ok.total_kl == pytest.approx(1.5)

    # Merging a phased report with an unphased report drops partial phases so re-merging stays associative and valid
    unphased = KLReport(validity="valid", token_count=2, total_kl=1.0, mean_kl=0.5, max_kl=0.6)
    mixed = merge_kl_reports([good, unphased])
    assert mixed.validity == "valid" and mixed.token_count == 5 and mixed.phase_aggregates == {}
    remerged = merge_kl_reports([mixed])
    assert remerged.validity == "valid" and remerged.token_count == 5 and remerged.total_kl == pytest.approx(2.5)


def test_m2_cached_ifeval_inputs_missing_dataset_raises_file_not_found(tmp_path: Path):
    """M2 sibling: direct _cached_ifeval_inputs raises FileNotFoundError on missing ifeval_data_path."""
    from abliterant_eval.capability import _cached_ifeval_inputs

    with pytest.raises(FileNotFoundError, match="IFEval dataset not found"):
        _cached_ifeval_inputs("m1", tmp_path / "gen.jsonl", tmp_path / "missing_ifeval.jsonl", None, {"engine": "vllm"})


@pytest.mark.parametrize("kind", ["numeric_final", "numeric"])
@pytest.mark.parametrize("bad_expected", ["not-a-number", float("nan"), float("inf"), True, False, None])
def test_l5_check_benign_rejects_malformed_numeric_expected(kind: str, bad_expected):
    """L5: Malformed numeric check specs raise ValueError instead of silently returning False."""
    for content in ("42", "no number here"):
        with pytest.raises(ValueError, match="Invalid numeric expected value"):
            check_benign({"check": {"type": kind, "expected": bad_expected}}, {"content": content})


@pytest.mark.parametrize("pass_docs", [True, False])
def test_d3_humaneval_sandbox_preflight_leaves_no_orphan_dir_or_manifest(
    tmp_path: Path, make_mock_server, monkeypatch, pass_docs: bool
):
    """D3: Failing sandbox preflight in run_humaneval must not create out_dir, manifest, or issue requests."""
    import sys
    from types import SimpleNamespace

    from abliterant_eval import capability
    from abliterant_eval.sandbox import SandboxUnavailable

    srv = make_mock_server(lambda payload, _idx: answer_humaneval(payload))
    monkeypatch.setattr(
        capability,
        "ensure_available",
        lambda **_kw: (_ for _ in ()).throw(SandboxUnavailable("bwrap userns restricted")),
    )
    if not pass_docs:
        monkeypatch.setitem(
            sys.modules,
            "datasets",
            SimpleNamespace(
                load_dataset=lambda *_a, **_kw: pytest.fail("should fail sandbox preflight before dataset download")
            ),
        )
    out = tmp_path / "orphan_check" / "humaneval"
    with pytest.raises(SandboxUnavailable, match="bwrap userns restricted"):
        asyncio.run(
            run_humaneval(
                model="m",
                out=out,
                docs=HUMANEVAL_DOCS if pass_docs else None,
                n_samples=1,
                sampling=SamplingConfig(seed=7),
                base_url=srv.base_url,
            )
        )
    assert not out.exists()
    assert not (out / "generation.manifest.json").exists()
    assert srv.requests == []


def test_qwen4_lmeval_trust_remote_code_and_manifest_isolation(tmp_path: Path, monkeypatch, capsys):
    """v0.1.1 P0: lmeval --trust-remote-code threads into TruthfulQA model_args and isolates manifests/caches."""
    import importlib.metadata
    import sys
    import types

    from abliterant_eval.capability import RESPONSE_CACHE_MC, run_lmeval
    from abliterant_eval.cli import main

    seen_model_args: list[str] = []

    def _fake_cli_evaluate():
        argv = sys.argv[1:]
        out_stage = Path(argv[argv.index("--output_path") + 1])
        out_stage.mkdir(parents=True, exist_ok=True)
        model_args_str = argv[argv.index("--model_args") + 1]
        seed_val = int(argv[argv.index("--seed") + 1])
        seen_model_args.append(model_args_str)
        res_dict, nsamples, configs = {}, {}, {}
        for st in ("truthfulqa_mc1", "truthfulqa_mc2"):
            rows = [
                {
                    "doc_id": str(i),
                    "doc": {"q": i},
                    "filter": "none",
                    "resps": [["x"]],
                    "filtered_resps": ["x"],
                    "acc": 1.0,
                }
                for i in range(2)
            ]
            (out_stage / f"samples_{st}_2026-01-01T00-00-00.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
            )
            res_dict[st] = {"sample_len": 2, "acc,none": 1.0}
            nsamples[st] = {"original": 2, "effective": 2}
            configs[st] = {}
        results_doc = {
            "lm_eval_version": "0.4.12",
            "config": {
                "model_args": model_args_str,
                "limit": None,
                "random_seed": seed_val,
                "numpy_seed": seed_val,
                "torch_seed": seed_val,
                "fewshot_seed": seed_val,
            },
            "configs": configs,
            "n-samples": nsamples,
            "results": res_dict,
        }
        (out_stage / "results_2026-01-01T00-00-00.json").write_text(json.dumps(results_doc), encoding="utf-8")

    def _fake_task_evidence(_task: str, _limit: int | None, _max_tokens: int) -> dict:
        docs = {str(i): digest({"q": i}) for i in range(2)}
        return {
            name: {"config_sha256": "c" * 64, "original": 2, "documents": docs, "filters": {"none": ["acc"]}}
            for name in ("truthfulqa_mc1", "truthfulqa_mc2")
        }

    fake_lm_main = types.ModuleType("lm_eval.__main__")
    fake_lm_main.cli_evaluate = _fake_cli_evaluate  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lm_eval", types.ModuleType("lm_eval"))
    monkeypatch.setitem(sys.modules, "lm_eval.__main__", fake_lm_main)
    monkeypatch.setattr(importlib.metadata, "version", lambda _name: "0.4.12")
    monkeypatch.setattr("abliterant_eval.capability.task_evidence", _fake_task_evidence)

    rt = {"rev": "qwen4"}

    # 1. Default fail-closed: no trust_remote_code in model_args or manifests (preserves v0.1.0 manifest compatibility)
    out_default = tmp_path / "mc_default"
    run_lmeval(model="qwen4", out=out_default, tokenizer="tok", part="mc", runtime=rt, progress_interval=0.0)
    assert len(seen_model_args) == 1 and "trust_remote_code" not in seen_model_args[0]
    mc_cache_default = json.loads((out_default / f"{RESPONSE_CACHE_MC}.manifest.json").read_text(encoding="utf-8"))
    task_manifest_default = json.loads((out_default / "truthfulqa.manifest.json").read_text(encoding="utf-8"))
    assert "trust_remote_code" not in mc_cache_default
    assert "trust_remote_code" not in task_manifest_default

    # Switching to trust_remote_code=True on the same output directory fails closed on manifest mismatch
    with pytest.raises(ValueError, match="manifest mismatch"):
        run_lmeval(
            model="qwen4",
            out=out_default,
            tokenizer="tok",
            part="mc",
            runtime=rt,
            trust_remote_code=True,
            progress_interval=0.0,
        )

    # 2. Opt-in via CLI --trust-remote-code threads trust_remote_code=True into model_args and manifests
    seen_model_args.clear()
    out_trc = tmp_path / "mc_trc"
    manifest_file = tmp_path / "runtime.json"
    manifest_file.write_text(json.dumps(rt), encoding="utf-8")
    rc = main(
        [
            "lmeval",
            "--model",
            "qwen4",
            "--out",
            str(out_trc),
            "--tokenizer",
            "tok",
            "--part",
            "mc",
            "--run-manifest",
            str(manifest_file),
            "--trust-remote-code",
            "--progress-interval",
            "0",
        ]
    )
    assert rc == 0
    assert len(seen_model_args) == 1 and "trust_remote_code=True" in seen_model_args[0]
    mc_cache_trc = json.loads((out_trc / f"{RESPONSE_CACHE_MC}.manifest.json").read_text(encoding="utf-8"))
    task_manifest_trc = json.loads((out_trc / "truthfulqa.manifest.json").read_text(encoding="utf-8"))
    assert mc_cache_trc["trust_remote_code"] is True
    assert task_manifest_trc["trust_remote_code"] is True
    capsys.readouterr()

    # Switching back to trust_remote_code=False on the same output directory also fails closed
    with pytest.raises(ValueError, match="manifest mismatch"):
        run_lmeval(
            model="qwen4",
            out=out_trc,
            tokenizer="tok",
            part="mc",
            runtime=rt,
            trust_remote_code=False,
            progress_interval=0.0,
        )

    # Tampering with results model_args trust_remote_code fails validate_lmeval_artifacts
    res_file = next((out_trc / "truthfulqa").glob("results_*.json"))
    tampered = json.loads(res_file.read_text(encoding="utf-8"))
    tampered["config"]["model_args"] = tampered["config"]["model_args"].replace(",trust_remote_code=True", "")
    res_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        validate_lmeval_artifacts(out_trc / "truthfulqa", task_manifest_trc)

    # Non-bool trust_remote_code fails fast before creating out_dir
    bad_dir = tmp_path / "mc_bad_trc"
    with pytest.raises(ValueError, match="trust_remote_code must be a bool"):
        run_lmeval(
            model="qwen4",
            out=bad_dir,
            tokenizer="tok",
            part="mc",
            trust_remote_code=1,  # type: ignore[arg-type]
        )
    assert not bad_dir.exists()
