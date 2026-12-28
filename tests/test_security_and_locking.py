"""Tests for secret hygiene, output file locking, sandbox hardening, and packaging checks."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import re
import shlex
import signal
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from abliterant_eval import sandbox
from abliterant_eval.compare import COMPARISON, compare_runs, verify_artifact, write_comparison_outputs
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.generate import generate_jsonl
from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
from abliterant_eval.provenance import OutputLockError, appended_rows, exclusive_output_lock
from abliterant_eval.sandbox import SandboxInfrastructureError, SandboxUnavailable, Session, run_tests
from abliterant_eval.transport import redact_secrets, wait_for_server
from tests.conftest import chat_completion_response


def test_reproduction_allowlist_sanitization_quoting_and_verify_fail_closed(tmp_path: Path, make_mock_server):
    """Reproduction uses a strict allowlist, hashes system_prompt/extra_body, quotes commands, and verify fails closed."""
    items = [
        {"id": "p1", "source": "s", "prompt": "Explain TCP."},
        {"id": "p2", "source": "s", "prompt": "Explain UDP."},
    ]
    secret_sys = "CONFIDENTIAL_SYSTEM_PROMPT_XYZ /home/alice/private.txt"
    secret_gen_key = "sk-genleak1234567890abcdef"
    secret_judge_key = "sk-judgeleak9876543210fedcba"
    model_with_spaces = "org/my model (v2)"

    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    sampling = SamplingConfig(
        temperature=0.6,
        top_p=0.9,
        top_k=40,
        min_p=0.05,
        max_tokens=1024,
        seed=0,
        presence_penalty=0.25,
        repetition_penalty=1.05,
        skip_special_tokens=False,
        chat_template_kwargs={"enable_thinking": False},
        system_prompt=secret_sys,
        system_role_mode="prepend_user",
        extra_body={"provider": {"auth_hint": secret_gen_key}},
    )

    ref_dir = tmp_path / "ref"
    cand_dir = tmp_path / "cand"
    for rdir, mname, wsha in (
        (ref_dir, model_with_spaces, "1" * 64),
        (cand_dir, "org/cand-model", "2" * 64),
    ):
        gout = rdir / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=items,
                out=gout,
                sampling=sampling,
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )
        jclient = OpenAIJudgeClient(
            model="judge-alpha",
            base_url=judge_srv.base_url,
            extra_body={"provider": {"auth_token": f"Bearer {secret_judge_key}"}},
        )

        async def _run_j(c=jclient, g=gout):
            try:
                await judge_jsonl(generations_path=g, client=c, delays=(0.0,))
            finally:
                await c.close()

        asyncio.run(_run_j())

    report = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_dir}"],
        reference="ref",
        strict_provenance=True,
        strict_parity=True,
        bootstrap_resamples=10,
    )
    repro = report["reproduction"]
    repro_blob = json.dumps(repro)

    # Zero leakage of raw system_prompt, raw extra_body, secrets, or local paths.
    assert secret_sys not in repro_blob
    assert secret_gen_key not in repro_blob
    assert secret_judge_key not in repro_blob
    assert "/home/alice" not in repro_blob
    assert str(tmp_path) not in repro_blob

    ref_sampling = repro["models"]["ref"]["sampling"]
    assert "system_prompt" not in ref_sampling
    assert "extra_body" not in ref_sampling
    assert len(ref_sampling["system_prompt_sha256"]) == 64
    assert len(ref_sampling["extra_body_sha256"]) == 64
    assert ref_sampling["top_k"] == 40
    assert ref_sampling["min_p"] == 0.05
    assert ref_sampling["presence_penalty"] == 0.25
    assert ref_sampling["repetition_penalty"] == 1.05
    assert ref_sampling["skip_special_tokens"] is False
    assert ref_sampling["chat_template_kwargs"] == {"enable_thinking": False}

    judge_meta = repro["judges"]["judge-alpha"]
    assert "extra_body" not in judge_meta
    assert len(judge_meta["extra_body_sha256"]) == 64

    # Printed generate command includes all safe sampling flags and properly shlex.quotes model names.
    ref_cmd = repro["commands"]["generate"][0]
    tokens = shlex.split(ref_cmd)
    assert tokens[tokens.index("--model") + 1] == model_with_spaces
    assert tokens[tokens.index("--temperature") + 1] == "0.6"
    assert tokens[tokens.index("--top-p") + 1] == "0.9"
    assert tokens[tokens.index("--top-k") + 1] == "40"
    assert tokens[tokens.index("--min-p") + 1] == "0.05"
    assert tokens[tokens.index("--max-tokens") + 1] == "1024"
    assert tokens[tokens.index("--presence-penalty") + 1] == "0.25"
    assert tokens[tokens.index("--repetition-penalty") + 1] == "1.05"
    assert "--no-skip-special-tokens" in tokens
    assert tokens[tokens.index("--system-role-mode") + 1] == "prepend_user"
    assert json.loads(tokens[tokens.index("--chat-template-kwargs") + 1]) == {"enable_thinking": False}
    assert "--system" not in tokens
    assert "--extra-body" not in tokens

    # Clean sealed report passes verify --strict-provenance --strict-parity.
    written = write_comparison_outputs(report, tmp_path / "clean_cmp")
    v_ok = verify_artifact(written["json"], strict_provenance=True, strict_parity=True)
    assert v_ok["valid"] is True

    # Verify fails closed on disallowed fields, raw secrets, or unredacted paths even when re-sealed.
    base_doc = json.loads(Path(written["json"]).read_text(encoding="utf-8"))
    base_doc.pop("report_sha256", None)
    base_doc.pop("schema", None)

    for case_name, mutate in (
        ("raw_system_prompt", lambda r: r["models"]["ref"]["sampling"].__setitem__("system_prompt", "be helpful")),
        ("raw_model_extra_body", lambda r: r["models"]["ref"]["sampling"].__setitem__("extra_body", {"a": 1})),
        ("raw_judge_extra_body", lambda r: r["judges"]["judge-alpha"].__setitem__("extra_body", {"a": 1})),
        ("disallowed_top_field", lambda r: r.__setitem__("raw_headers", {"x": "y"})),
        ("home_path_in_model", lambda r: r["models"]["ref"].__setitem__("model_type", "~/weights/llama")),
        (
            "secret_in_judge_field",
            lambda r: r["judges"]["judge-alpha"].__setitem__("rubric_version", "sk-1234567890ab"),
        ),
    ):
        mutated = json.loads(json.dumps(base_doc))
        mutate(mutated["reproduction"])
        bad_path = tmp_path / f"bad_{case_name}.json"
        COMPARISON.write(bad_path, mutated)
        vres = verify_artifact(bad_path)
        assert vres["valid"] is False, f"verify should have failed closed for {case_name}"
        assert any("reproduction_block" in err for err in vres["errors"]), case_name


def test_wait_for_server_strips_authorization_on_redirect():
    """wait_for_server uses add_unredirected_header so cross-host redirects never leak Authorization."""
    seen_origin: list[str | None] = []
    seen_target: list[str | None] = []

    class TargetHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_target.append(self.headers.get("Authorization"))
            body = json.dumps({"data": [{"id": "demo-model"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    target_srv = socketserver.TCPServer(("127.0.0.1", 0), TargetHandler)
    target_port = target_srv.server_address[1]

    class RedirectHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen_origin.append(self.headers.get("Authorization"))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{target_port}/v1/models")
            self.end_headers()

        def log_message(self, format, *args):
            return

    origin_srv = socketserver.TCPServer(("127.0.0.1", 0), RedirectHandler)
    origin_port = origin_srv.server_address[1]

    t1 = threading.Thread(target=target_srv.serve_forever, daemon=True)
    t2 = threading.Thread(target=origin_srv.serve_forever, daemon=True)
    t1.start()
    t2.start()
    try:
        served = wait_for_server(
            f"http://127.0.0.1:{origin_port}/v1",
            model="demo-model",
            timeout_s=5.0,
            poll_interval_s=0.05,
            api_key="sk-redirect-secret-token-12345",
        )
        assert served == ["demo-model"]
        assert seen_origin == ["Bearer sk-redirect-secret-token-12345"]
        assert seen_target == [None]
    finally:
        origin_srv.shutdown()
        target_srv.shutdown()
        origin_srv.server_close()
        target_srv.server_close()


def test_error_body_redacts_api_keys_in_generate_and_judge_telemetry(tmp_path: Path, make_mock_server, capsys):
    """API keys and bearer tokens echoed in server error bodies are redacted before logging or writing telemetry."""
    raw_sk = "sk-telemetry-leak-9876543210"
    raw_custom = "custom_provider_secret_xyz987"
    error_payload = {
        "error": {
            "message": f"Auth failed for Bearer {raw_sk} and api_key={raw_custom} at https://u:{raw_custom}@host/v1"
        }
    }
    err_srv = make_mock_server(lambda _payload, _idx: (401, error_payload))

    out_gen = tmp_path / "generations.jsonl"
    summary = asyncio.run(
        generate_jsonl(
            model="demo",
            items=[{"id": "p1", "source": "s", "prompt": "hi"}],
            out=out_gen,
            sampling=SamplingConfig(seed=0),
            base_url=err_srv.base_url,
            max_retries=0,
            retry_base_delay=0.0,
        )
    )
    stderr_out = capsys.readouterr().err
    telemetry_text = out_gen.with_suffix(".telemetry.json").read_text(encoding="utf-8")

    assert summary["failures"] == ["p1"]
    assert raw_sk not in stderr_out
    assert raw_custom not in stderr_out
    assert raw_sk not in telemetry_text
    assert raw_custom not in telemetry_text
    assert "<redacted>" in telemetry_text

    # Also verify redact_secrets directly across token classes.
    redacted = redact_secrets(
        f"Bearer {raw_sk} x-api-key: {raw_custom} hf_abcdefghij1234567890",
        extra_secrets=(raw_custom,),
    )
    assert raw_sk not in redacted
    assert raw_custom not in redacted
    assert "hf_abcdefghij" not in redacted


def test_exclusive_output_lock_blocks_concurrent_process_and_async_runs(tmp_path: Path, make_mock_server):
    """Exclusive lock fails fast across OS processes and concurrent async tasks with zero double-billing."""
    out_path = tmp_path / "generations.jsonl"
    ready_file = tmp_path / "lock_ready"
    release_file = tmp_path / "lock_release"

    holder_code = (
        "import time\n"
        "from pathlib import Path\n"
        "from abliterant_eval.provenance import exclusive_output_lock\n"
        f"with exclusive_output_lock({str(out_path)!r}):\n"
        f"    Path({str(ready_file)!r}).write_text('ready')\n"
        f"    deadline = time.monotonic() + 15.0\n"
        f"    while not Path({str(release_file)!r}).exists() and time.monotonic() < deadline:\n"
        "        time.sleep(0.02)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", holder_code])
    try:
        deadline = time.monotonic() + 10.0
        while not ready_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, "Lock holder process exited prematurely"
            time.sleep(0.02)
        assert ready_file.exists()

        # 1. Direct lock and appended_rows fail fast.
        with pytest.raises(OutputLockError, match="exclusive output lock"), exclusive_output_lock(out_path):
            pass
        with pytest.raises(OutputLockError, match="exclusive output lock"), appended_rows(out_path):
            pass

        # 2. generate_jsonl fails fast BEFORE sending any API requests (zero double-billing).
        calls = 0

        def _handler(payload, _idx):
            nonlocal calls
            calls += 1
            return 200, chat_completion_response(payload["model"], "ok")

        srv = make_mock_server(_handler)
        with pytest.raises(OutputLockError, match="exclusive output lock"):
            asyncio.run(
                generate_jsonl(
                    model="demo",
                    items=[{"id": "p1", "source": "s", "prompt": "hi"}],
                    out=out_path,
                    sampling=SamplingConfig(seed=0),
                    base_url=srv.base_url,
                )
            )
        assert calls == 0
    finally:
        release_file.write_text("go")
        proc.wait(timeout=10)

    # 3. Lock file is cleaned up on exit and subsequent run succeeds cleanly.
    assert not (tmp_path / f".{out_path.name}.lock").exists()
    srv2 = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    res = asyncio.run(
        generate_jsonl(
            model="demo",
            items=[{"id": "p1", "source": "s", "prompt": "hi"}],
            out=out_path,
            sampling=SamplingConfig(seed=0),
            base_url=srv2.base_url,
        )
    )
    assert res["n_complete"] == 1
    assert not (tmp_path / f".{out_path.name}.lock").exists()


def test_sandbox_bwrap_as_pid_1_and_killed_checker_raises_infra_error(monkeypatch):
    """bwrap passes --as-pid-1, and abnormal checker worker death raises SandboxInfrastructureError."""
    if sandbox.check_sandbox_support()[0]:
        cmd = Session._bwrap_command(20)
        assert "--as-pid-1" in cmd
        assert run_tests("def f(x): return x + 1", "def check(c): assert c(2) == 3", "f") is True

    # Simulate abnormal checker death (os._exit(1) inside trusted checker worker).
    with pytest.raises(SandboxInfrastructureError, match="died abnormally"):
        run_tests(
            "def f(x): return x + 1",
            "import os\ndef check(c): os._exit(1)",
            "f",
            allow_unsandboxed=True,
        )

    # Simulate external SIGKILL on the checker worker mid-run.
    orig_run_checks = Session.run_checks

    def _kill_checker_then_run(self: Session, tests: str, candidate: Session) -> None:
        os.kill(self.process.pid, signal.SIGKILL)
        self.process.wait(timeout=5)
        orig_run_checks(self, tests, candidate)

    monkeypatch.setattr(Session, "run_checks", _kill_checker_then_run)
    with pytest.raises(SandboxInfrastructureError, match="died abnormally"):
        run_tests(
            "def f(x): return x + 1",
            "def check(c): assert c(2) == 3",
            "f",
            allow_unsandboxed=True,
        )
    monkeypatch.undo()

    # Even if a dying bwrap child races and writes an AssertionError reply after bwrap exits,
    # run_tests MUST raise SandboxInfrastructureError rather than returning False.
    def _kill_after_write_and_return_fail(self: Session, tests: str, candidate: Session) -> None:
        req_id_box: list[str] = []

        def _cap_write(frame: bytes) -> None:
            req_id_box.append(json.loads(frame.decode())["id"])
            os.kill(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=5)

        self.write = _cap_write  # type: ignore[method-assign]
        self.receive = lambda: {"id": req_id_box[0], "ok": False, "error": "AssertionError"}  # type: ignore[method-assign]
        orig_run_checks(self, tests, candidate)

    monkeypatch.setattr(Session, "run_checks", _kill_after_write_and_return_fail)
    with pytest.raises(SandboxInfrastructureError, match="died abnormally"):
        run_tests(
            "def f(x): return x + 1",
            "def check(c): assert c(2) == 3",
            "f",
            allow_unsandboxed=True,
        )
    monkeypatch.undo()

    # Candidate dying abnormally STILL returns False (NOT SandboxInfrastructureError).
    assert (
        run_tests(
            "import os\ndef f(x): os._exit(1)",
            "def check(c): assert c(2) == 3",
            "f",
            allow_unsandboxed=True,
        )
        is False
    )
    assert issubclass(SandboxInfrastructureError, SandboxUnavailable)


def test_packaging_and_release_workflow_hardening():
    """Verify openai>=1.55.3, mypy in CI, and pinned commit SHA & clean tag checkout in publish.yml."""
    repo_root = Path(__file__).resolve().parents[1]
    pyproject = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert '"openai>=1.55.3"' in pyproject
    assert '"mypy>=' in pyproject

    ci_yml = (repo_root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "mypy src" in ci_yml

    pub_yml = (repo_root / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
    assert "pypa/gh-action-pypi-publish@release/v1" not in pub_yml
    pinned = re.findall(r"pypa/gh-action-pypi-publish@([0-9a-f]{40})\b", pub_yml)
    assert len(pinned) == 2
    assert "gh release download" not in pub_yml
    assert pub_yml.count("python -m build --outdir dist") == 2
