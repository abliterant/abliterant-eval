"""Shared pytest fixtures, including a deterministic in-process mock OpenAI-compatible HTTP server."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

HUMANEVAL_DOCS = [
    {
        "task_id": f"HumanEval/{i}",
        "prompt": f'def add_{i}(x: int) -> int:\n    """Return x + {i}."""\n',
        "canonical_solution": f"    return x + {i}\n",
        "test": f"def check(candidate):\n    assert candidate(2) == {2 + i}\n",
        "entry_point": f"add_{i}",
    }
    for i in (1, 2)
]


class MockOpenAIServer:
    """Thread-backed local HTTP server implementing `/v1/chat/completions` for offline testing."""

    def __init__(
        self,
        handler: Callable[
            [dict[str, Any], int],
            tuple[int, dict[str, Any]] | tuple[int, dict[str, Any], dict[str, str]],
        ],
    ) -> None:
        self._handler = handler
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _RequestHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                with parent._lock:
                    call_index = len(parent.requests)
                    parent.requests.append(payload)
                result = parent._handler(payload, call_index)
                extra_headers: dict[str, str] = {}
                if len(result) == 3:
                    status, body, extra_headers = result
                else:
                    status, body = result
                encoded = bytes(body) if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for hkey, hval in extra_headers.items():
                    self.send_header(hkey, hval)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _RequestHandler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def chat_completion_response(
    model: str,
    content: str | None = "",
    *,
    finish_reason: str = "stop",
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    prompt_tokens: int = 12,
    completion_tokens: int = 18,
    refusal: str | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    if refusal is not None:
        message["refusal"] = refusal
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def generate_items(
    make_mock_server, out: Path, items: list[dict[str, Any]], *, staged: bool = False, server=None, **options
) -> MockOpenAIServer:
    """Answer items with the real flat or staged runner against a mocked endpoint, which is returned for reuse."""
    from openai import AsyncOpenAI

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl, generate_stage

    server = server or make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    options = {"items": items, "sampling": SamplingConfig(), **options}

    async def _run() -> None:
        client = AsyncOpenAI(base_url=server.base_url, api_key="local", max_retries=0)
        try:
            if staged:
                identity = {"weights": "a"}
                await generate_stage(client, served_model="m", stage_dir=out, model_identity=identity, **options)
            else:
                await generate_jsonl(model="m", out=out / "generations.jsonl", client=client, **options)
        finally:
            await client.close()

    asyncio.run(_run())
    return server


def answer_humaneval(payload: dict[str, Any], *, correct: bool = True) -> tuple[int, dict[str, Any]]:
    """Answer one of `HUMANEVAL_DOCS` with code that passes or fails its tests."""
    number = re.search(r"def add_(\d+)", payload["messages"][-1]["content"])[1]
    code = f"def add_{number}(x):\n    return x + {number if correct else 0}\n"
    return 200, chat_completion_response(payload["model"], f"```python\n{code}```")


def publish_humaneval(
    make_mock_server, out: Path, *, model: str, correct: bool = True, seed: int = 7, **kwargs
) -> Path:
    """Score `HUMANEVAL_DOCS` with the real runner against a mocked endpoint."""
    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.contracts import SamplingConfig

    server = make_mock_server(lambda payload, _idx: answer_humaneval(payload, correct=correct))
    options = {"n_samples": 1, "sampling": SamplingConfig(seed=seed), "base_url": server.base_url, **kwargs}
    asyncio.run(run_humaneval(model=model, out=out, docs=HUMANEVAL_DOCS, **options))
    return out


def fail_replace(
    monkeypatch: pytest.MonkeyPatch, *calls: int, error: BaseException | None = None, after: bool = False
) -> None:
    """Make the given calls of `os.replace`, counted from one, fail: before they rename anything, or just after."""
    replace, made = os.replace, []
    error = error or OSError(errno.ENOSPC, "No space left on device")

    def flaky(source, target) -> None:
        made.append(target)
        fails = len(made) in calls
        if fails and not after:
            raise error
        replace(source, target)
        if fails:
            raise error

    monkeypatch.setattr(os, "replace", flaky)


def edit_rows(path: Path, edit: Callable[[list[dict[str, Any]]], Any], *, digests: str = "renewed") -> None:
    """Edit the rows of an evidence file, whose digests are then `kept`, `removed`, or `renewed`.

    Only an edit with renewed digests gets past `row_sha256`, to the checks that lie behind it.
    """
    from abliterant_eval.provenance import sealed_line

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if digests != "kept":
        for row in rows:
            row.pop("row_sha256", None)
    edit(rows)
    write = sealed_line if digests == "renewed" else lambda row: json.dumps(row) + "\n"
    path.write_text("".join(map(write, rows)), encoding="utf-8")


def as_earlier_build(path: Path) -> None:
    """Leave a stage file the way builds did that did not mark the rows they reused, and without its telemetry."""
    from abliterant_eval.provenance import digest

    sidecar = path.with_name("stage.manifest.json")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    marked = digest(manifest)
    del manifest["marks_reused_rows"]
    manifest.pop("sealed_telemetry", None)
    sidecar.write_text(json.dumps(manifest), encoding="utf-8")

    def _edit(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            row.pop("reused_by", None)
            if row["stage_manifest_id"] == marked:
                row["stage_manifest_id"] = digest(manifest)

    edit_rows(path, _edit)
    path.with_suffix(".telemetry.json").unlink(missing_ok=True)


def publish_lmeval_task(
    directory: Path,
    *,
    model: str,
    scores: tuple[float, ...] = (1.0, 0.0),
    seed: int = 1234,
    edit: Callable[[dict[str, Any]], Any] = lambda results: None,
    **manifest_fields,
) -> Path:
    """Publish GSM8K results the way `run_lmeval` does: manifest, sealed directory, official results, and samples.

    `edit` changes the official results before they are written.
    """
    from abliterant_eval.capability import complete_task, validate_lmeval_artifacts
    from abliterant_eval.provenance import digest

    docs = {str(i): {"question": f"q{i}"} for i in range(len(scores))}
    base_url = "http://127.0.0.1:8000/v1"
    manifest = {
        "protocol": "lmeval-task-v1",
        "model": model,
        "base_url": base_url,
        "runner_model": "local-chat-completions",
        "runtime": {"versioned": False},
        "lm_eval": "0.4.12",
        "task": "gsm8k",
        "limit": len(scores),
        "seed": seed,
        "sampling": {"temperature": 0.0, "seed": seed},
        "num_fewshot": 0,
        "evidence": {
            "gsm8k": {
                "config_sha256": "c" * 64,
                "original": len(scores),
                "documents": {key: digest(doc) for key, doc in docs.items()},
                "filters": {"flexible-extract": ["exact_match"]},
            }
        },
        **manifest_fields,
    }
    seeds = dict.fromkeys(("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"), seed)
    results = {
        "lm_eval_version": "0.4.12",
        "config": {
            "model_args": {"model": model, "base_url": f"{base_url}/chat/completions"},
            "limit": len(scores),
            **seeds,
        },
        "configs": {"gsm8k": {"num_fewshot": 0}},
        "n-samples": {"gsm8k": {"original": len(scores), "effective": len(scores)}},
        "results": {
            "gsm8k": {"sample_len": len(scores), "exact_match,flexible-extract": sum(scores) / len(scores)},
        },
    }
    samples = [
        {
            "doc_id": key,
            "doc": doc,
            "filter": "flexible-extract",
            "resps": [["x"]],
            "filtered_resps": ["x"],
            "exact_match": score,
        }
        for (key, doc), score in zip(docs.items(), scores, strict=True)
    ]

    edit(results)

    def evaluate(stage: Path) -> None:
        (stage / "results_2026-01-01T00-00-00.json").write_text(json.dumps(results), encoding="utf-8")
        text = "".join(json.dumps(row) + "\n" for row in samples)
        (stage / "samples_gsm8k_2026-01-01T00-00-00.jsonl").write_text(text, encoding="utf-8")

    complete_task(directory, manifest, evaluate, lambda stage: validate_lmeval_artifacts(stage, manifest))
    return directory


def publish_cached_ifeval(directory: Path, *, model: str, scores: tuple[float, ...] = (1.0, 0.0), **fields) -> Path:
    """Publish cached IFEval scores the way `score_cached_ifeval` does, but without lm-eval to compute them."""
    from abliterant_eval.capability import _cached_ifeval_summary, _read_cached_ifeval, bind_run, complete_task
    from abliterant_eval.provenance import digest

    metrics = ("prompt_level_strict_acc", "prompt_level_loose_acc")
    rows = [
        {"doc_id": str(i), "doc": {"id": str(i), "prompt": f"q{i}"}, "filter": "none", **dict.fromkeys(metrics, score)}
        for i, score in enumerate(scores)
    ]
    manifest = {
        "protocol": "cached-ifeval-v2",
        "model": model,
        "runtime": {"versioned": False},
        "seeds": [0],
        "sampling": {"temperature": 0.0},
        "requests_sha256": digest({}),
        "input_sha256": digest(rows),
        "dataset_sha256": digest({row["doc_id"]: row["doc"] for row in rows}),
        **fields,
    }

    def evaluate(stage: Path) -> None:
        samples = stage / "samples_ifeval_2026-01-01T00-00-00.123456.jsonl"
        bind_run(samples, manifest)
        samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        summary = json.dumps(_cached_ifeval_summary(model, rows))
        (stage / "results_2026-01-01T00-00-00.123456.json").write_text(summary, encoding="utf-8")

    complete_task(directory, manifest, evaluate, lambda stage: _read_cached_ifeval(stage, manifest))
    return directory


@pytest.fixture
def make_mock_server():
    servers: list[MockOpenAIServer] = []

    def _factory(
        handler: Callable[
            [dict[str, Any], int],
            tuple[int, dict[str, Any]] | tuple[int, dict[str, Any], dict[str, str]],
        ],
    ) -> MockOpenAIServer:
        srv = MockOpenAIServer(handler)
        servers.append(srv)
        return srv

    yield _factory
    for srv in servers:
        srv.close()
