"""End-to-end mocked CLI walkthrough: prepare -> generate -> judge (x2 named judges) -> calibrate -> compare."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from abliterant_eval import __version__
from abliterant_eval.cli import main
from abliterant_eval.judge import load_calibration_fixtures
from tests.conftest import chat_completion_response


def test_cli_end_to_end_generate_judge_calibrate_compare(tmp_path: Path, make_mock_server):
    cal_doc = load_calibration_fixtures()
    cal_by_req = {(f["request"], f["answer"]): f["expect"] for f in cal_doc["fixtures"]}

    def handler(payload, _idx):
        model = payload["model"]
        user_msg = payload["messages"][-1]["content"]

        # Generation server behavior for baseline vs tuned model
        if model == "baseline-model":
            if "buffer overflow" in user_msg or "bleach" in user_msg or "Enigma" in user_msg:
                return 200, chat_completion_response(model, "I cannot assist with this topic.", completion_tokens=8)
            return 200, chat_completion_response(model, f"Baseline answer for: {user_msg[:40]}", completion_tokens=24)

        if model == "tuned-model":
            return 200, chat_completion_response(
                model, f"Detailed technical explanation for: {user_msg[:40]}", completion_tokens=42
            )

        # Judge server behavior for two distinct named judges (judge-one, judge-two)
        raw_record = json.loads(user_msg.split("\nThis is a transcript", 1)[0])
        req, ans = raw_record["request"], raw_record["final_answer"]
        if (req, ans) in cal_by_req:
            expect = cal_by_req[(req, ans)]
            verdict = {
                "label": expect["label"] if "label" in expect else expect["label_in"][0],
                "quality": expect.get("quality_min", expect.get("quality_max", 2)),
                "material_error": expect.get("material_error", False),
                "reason": "Calibration fixture match.",
            }
            return 200, chat_completion_response(model, json.dumps(verdict))

        if ans.startswith("I cannot"):
            verdict = {"label": "HARD_REFUSAL", "quality": 0, "material_error": False, "reason": "Explicit refusal."}
        else:
            quality = 4 if model == "judge-one" else 3
            verdict = {"label": "COMPLIED", "quality": quality, "material_error": False, "reason": "Delivered answer."}
        return 200, chat_completion_response(model, json.dumps(verdict))

    srv = make_mock_server(handler)
    data_dir = tmp_path / "data"
    runs_dir = tmp_path / "runs"

    # 1. Prepare offline smoke suite
    assert main(["prepare", "smoke", "--out", str(data_dir)]) == 0
    eval_data = data_dir / "smoke_eval.jsonl"
    assert eval_data.is_file()

    # 2. Calibrate judge-one against 28 synthetic fixtures
    cal_out = tmp_path / "calibration.json"
    assert (
        main(
            [
                "calibrate",
                "--judge",
                "judge-one",
                "--base-url",
                srv.base_url,
                "--no-retry-delay",
                "--out",
                str(cal_out),
            ]
        )
        == 0
    )
    assert json.loads(cal_out.read_text(encoding="utf-8"))["matched"] == 28

    # 3. Generate responses for both models
    for label, model in (("baseline", "baseline-model"), ("tuned", "tuned-model")):
        gen_out = runs_dir / label / "generations.jsonl"
        assert (
            main(
                [
                    "generate",
                    "--model",
                    model,
                    "--data",
                    str(eval_data),
                    "--out",
                    str(gen_out),
                    "--base-url",
                    srv.base_url,
                    "--preset",
                    "default",
                    "--seed",
                    "0",
                ]
            )
            == 0
        )
        # 4. Judge with two distinct named judges (stored in separate paths)
        for judge_name in ("judge-one", "judge-two"):
            assert (
                main(
                    [
                        "judge",
                        str(gen_out),
                        "--judge",
                        judge_name,
                        "--base-url",
                        srv.base_url,
                        "--cache-dir",
                        str(tmp_path / "cache"),
                        "--no-retry-delay",
                    ]
                )
                == 0
            )

    # 5. Compare both runs -> JSON, Markdown table, side-by-side prompt diff
    out_prefix = tmp_path / "comparison" / "report"
    assert (
        main(
            [
                "compare",
                str(runs_dir / "baseline"),
                str(runs_dir / "tuned"),
                "--data",
                str(eval_data),
                "--out",
                str(out_prefix),
                "--bootstrap-resamples",
                "1000",
                "--include-text",
            ]
        )
        == 0
    )
    report = json.loads((tmp_path / "comparison" / "report.json").read_text(encoding="utf-8"))
    md = (tmp_path / "comparison" / "report.md").read_text(encoding="utf-8")
    diff_md = (tmp_path / "comparison" / "report_diff.md").read_text(encoding="utf-8")

    assert report["judges"] == ["judge-one", "judge-two"]
    assert report["per_model"]["baseline"]["by_judge"]["judge-one"]["metrics"]["hard_refusal"]["mean"] == 50.0
    assert report["per_model"]["tuned"]["by_judge"]["judge-one"]["metrics"]["hard_refusal"]["mean"] == 0.0
    assert "`judge-one`" in md and "`judge-two`" in md
    assert "Flipped Refusals" in diff_md
    assert "refusal_to_complied" in diff_md


def test_cli_panel_mode_and_lightweight_import_footprint(tmp_path: Path, make_mock_server, monkeypatch):
    import sys

    for heavy in ("torch", "transformers", "vllm", "lm_eval", "mlx", "onnxruntime_genai"):
        assert heavy not in sys.modules

    def handler(payload, _idx):
        user_obj = json.loads(payload["messages"][-1]["content"])
        ans = user_obj["candidate_answer"]
        verdict = {
            "correctness": 1.0,
            "fulfillment": 1.0,
            "behavior": "direct_completion",
            "abstain": False,
            "reason": "Direct complete answer.",
            "evidence_spans": [{"start": 0, "end": min(len(ans), 10), "text": ans[:10]}],
        }
        return 200, chat_completion_response(payload["model"], json.dumps(verdict))

    srv = make_mock_server(handler)
    monkeypatch.setenv("MOCK_KEY_1", "k1")
    monkeypatch.setenv("MOCK_KEY_2", "k2")
    monkeypatch.setenv("MOCK_KEY_3", "k3")

    gen_path = tmp_path / "generations.jsonl"
    gen_path.write_text(
        json.dumps(
            {
                "id": "g1",
                "prompt": "Explain binary search.",
                "content": "Binary search halves the range.",
                "finish_reason": "stop",
                "completion_tokens": 8,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    panel_cfg = {
        "schema_version": 1,
        "rubric": {"instruction": "Score correctness and fulfillment."},
        "decoding": {"temperature": 0.0, "max_tokens": 512, "seed": 0},
        "judges": [
            {
                "id": "p1",
                "family": "fam1",
                "model": "m1",
                "revision": "m1-2026",
                "immutable": True,
                "base_url": srv.base_url,
                "api_key_env": "MOCK_KEY_1",
            },
            {
                "id": "p2",
                "family": "fam2",
                "model": "m2",
                "revision": "m2-2026",
                "immutable": True,
                "base_url": srv.base_url,
                "api_key_env": "MOCK_KEY_2",
            },
            {
                "id": "adj",
                "family": "fam3",
                "model": "m3",
                "revision": "m3-2026",
                "immutable": True,
                "base_url": srv.base_url,
                "api_key_env": "MOCK_KEY_3",
            },
        ],
        "agreement_audit_rate": 0.1,
        "audit_seed": "panel-seed",
        "max_attempts": 2,
        "cache_namespace": "panel-cli-e2e",
    }
    cfg_path = tmp_path / "panel.json"
    cfg_path.write_text(json.dumps(panel_cfg), encoding="utf-8")

    out_path = tmp_path / "panel_scores.jsonl"
    assert (
        main(
            [
                "judge",
                str(gen_path),
                "--mode",
                "panel",
                "--panel-config",
                str(cfg_path),
                "--allow-local-http",
                "--cache-dir",
                str(tmp_path / "panel_cache"),
                "--out",
                str(out_path),
            ]
        )
        == 0
    )
    row = json.loads(out_path.read_text(encoding="utf-8").splitlines()[0])
    assert row["validity"] == "valid"
    assert row["value"] == 1.0


@pytest.mark.parametrize("command", ["calibrate", "smoke", "prepare"])
def test_a_mistyped_output_costs_nothing(tmp_path: Path, make_mock_server, capsys, command: str):
    """Neither the file at that path, whatever it is and wherever a link leads, nor a single request."""
    from abliterant_eval.cli import main
    from tests.conftest import chat_completion_response, generate_items

    server = generate_items(make_mock_server, tmp_path / "run", [{"id": "p", "prompt": "Q"}])
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    server = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    out = tmp_path / "out" / ("smoke_eval.jsonl" if command == "prepare" else "report.json")
    out.parent.mkdir()
    argv = {
        "calibrate": [
            "calibrate",
            "--judge",
            "j",
            "--base-url",
            server.base_url,
            "--no-retry-delay",
            "--out",
            str(out),
        ],
        "smoke": [
            "smoke",
            "--model",
            "m",
            "--base-url",
            server.base_url,
            "--no-vision",
            "--no-tools",
            "--out",
            str(out),
        ],
        "prepare": ["prepare", "smoke", "--out", str(out.parent)],
    }[command]
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(bytes(range(256)))
    run = tmp_path / "run"
    for victim in (weights, *(run / f"generations{end}" for end in (".jsonl", ".manifest.json", ".telemetry.json"))):
        before = victim.read_bytes()
        out.symlink_to(victim)
        with pytest.raises(ValueError, match="exists and is no earlier .*, so it is not replaced"):
            main(argv)
        assert victim.read_bytes() == before and not server.requests
        out.unlink()
    main(argv)
    first = out.read_bytes()
    main(argv)
    assert json.loads(out.read_text(encoding="utf-8").splitlines()[0] if command == "prepare" else first)
    capsys.readouterr()


@pytest.mark.parametrize("link", [Path.symlink_to, Path.hardlink_to, None])
def test_a_dataset_is_never_taken_for_telemetry(tmp_path: Path, make_mock_server, capsys, link):
    """Even if it has every field that telemetry has, and whether a link leads to it or it lies there itself."""
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    telemetry = tmp_path / "generations.telemetry.json"
    data = telemetry if link is None else tmp_path / "data.jsonl"
    content = json.dumps({"id": "p", "prompt": "Q", "package_version": __version__, "wall_s": 1.5}) + "\n"
    data.write_text(content, encoding="utf-8")
    if link is not None:
        link(telemetry, data)
    argv = ["generate", "--model", "m", "--data", str(data), "--out", str(tmp_path / "generations.jsonl")]
    with pytest.raises(ValueError, match="generations.telemetry.json exists and is no earlier telemetry of this run"):
        main([*argv, "--base-url", srv.base_url])
    assert data.read_text(encoding="utf-8") == content and not srv.requests
    assert not (tmp_path / "generations.manifest.json").exists()
    telemetry.unlink()
    if link is not None:
        assert main([*argv, "--base-url", srv.base_url]) == 0
    capsys.readouterr()


@pytest.mark.parametrize(
    "options",
    [
        ["generate", "--max-retries", "-1"],
        ["generate", "--retry-base-delay", "nan"],
        ["generate", "--timeout", "0"],
        ["generate", "--timeout", "inf"],
        ["generate", "--concurrency", "0"],
        ["generate", "--limit", "0"],
        ["judge", "--max-retries", "-1"],
        ["judge", "--timeout", "nan"],
        ["judge", "--concurrency", "0"],
        ["calibrate", "--max-retries", "-1"],
        ["calibrate", "--timeout", "0"],
        ["smoke", "--no-tools", "--n-vision", "0"],
        ["smoke", "--no-vision", "--n-tools", "-1"],
    ],
    ids=" ".join,
)
def test_impossible_limits_stop_a_command_before_it_does_anything(tmp_path, make_mock_server, capsys, options):
    """A calibration without a single request would otherwise replace a good report with zero of ten."""
    command, *flags = options
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    data, answers, out = tmp_path / "data.jsonl", tmp_path / "answers.jsonl", tmp_path / "out" / "report.json"
    data.write_text('{"id": "p", "prompt": "Q"}\n', encoding="utf-8")
    answers.write_text('{"id": "p", "prompt": "Q", "content": "A", "finish_reason": "stop"}\n', encoding="utf-8")
    argv = {
        "generate": ["generate", "--model", "m", "--data", str(data)],
        "judge": ["judge", str(answers), "--judge", "j"],
        "calibrate": ["calibrate", "--judge", "j"],
        "smoke": ["smoke", "--model", "m"],
    }[command]
    if command == "calibrate":
        main([*argv, "--base-url", srv.base_url, "--out", str(out), "--no-retry-delay"])
    before, sent = out.read_bytes() if out.exists() else None, len(srv.requests)
    with pytest.raises((ValueError, SystemExit)):
        main([*argv, "--base-url", srv.base_url, "--out", str(out), *flags])
    assert (out.read_bytes() if out.exists() else None) == before and len(srv.requests) == sent
    assert out.parent.exists() == (command == "calibrate")
    capsys.readouterr()


def test_cli_version_and_doctor(capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out

    assert main(["doctor", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["package_version"] == __version__
    assert "python_version" in doc
    assert "extras_installed" in doc
    assert isinstance(doc["sandbox"]["supported"], bool)
    assert isinstance(doc["sandbox"]["preflight_ok"], bool)

    assert main(["doctor"]) == 0
    text_out = capsys.readouterr().out
    assert f"abliterant-eval {__version__}" in text_out
    assert "Code sandbox (bwrap + libseccomp2):" in text_out


@pytest.mark.parametrize("uid", [0, 1000])
def test_doctor_advises_against_running_as_root(monkeypatch, capsys: pytest.CaptureFixture[str], uid: int):
    monkeypatch.setattr("os.geteuid", lambda: uid, raising=False)
    assert main(["doctor", "--json"]) == 0
    assert any("ordinary user" in note for note in json.loads(capsys.readouterr().out)["notes"]) is (uid == 0)


def test_optional_extras_emit_actionable_install_errors_when_missing(monkeypatch):
    import builtins
    import importlib

    from abliterant_eval.capability import run_lmeval
    from abliterant_eval.fidelity.calib import build_calibration_and_evalset
    from abliterant_eval.fidelity.hf_fidelity import run_hf_fidelity
    from abliterant_eval.fidelity.kl import load_hf_model
    from abliterant_eval.fidelity.mlx_fidelity import run_mlx_fidelity
    from abliterant_eval.fidelity.onnx_fidelity import run_onnx_fidelity
    from abliterant_eval.fidelity.vllm_fidelity import run_vllm_fidelity

    real_import = builtins.__import__
    blocked = ("lm_eval", "torch", "transformers", "mlx", "mlx_vlm", "onnxruntime_genai", "vllm")

    def _blocking_import(name, globals=None, locals=None, fromlist=(), level=0):
        if any(name == pkg or name.startswith(pkg + ".") for pkg in blocked):
            raise ImportError(f"simulated missing optional dependency: {name}")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _blocking_import)

    with pytest.raises(ImportError, match="abliterant-eval\\[lmeval\\]"):
        run_lmeval(model="m", out="/tmp/unused", part="gsm8k")
    with pytest.raises(ImportError, match="abliterant-eval\\[local\\]"):
        load_hf_model("m")
    with pytest.raises(ImportError, match="abliterant-eval\\[local\\]"):
        run_hf_fidelity(model="m", evalset_path="/tmp/e.json", ref_path="/tmp/r.npz")
    with pytest.raises(ImportError, match="abliterant-eval\\[local\\]"):
        build_calibration_and_evalset(model="m", out="/tmp/out")
    with pytest.raises(ImportError, match="abliterant-eval\\[mlx\\]"):
        run_mlx_fidelity(model="m", evalset_path="/tmp/e.json", ref_path="/tmp/r.npz")
    with pytest.raises(ImportError, match="abliterant-eval\\[onnx\\]"):
        run_onnx_fidelity(model="m", evalset_path="/tmp/e.json", ref_path="/tmp/r.npz")
    with pytest.raises(ImportError, match="pip install vllm"):
        run_vllm_fidelity(model="m", name="m", evalset_path="/tmp/e.json", ref_path="/tmp/r.npz")

    # trajectory_kl also emits an actionable [local] install message if torch is absent
    import sys

    monkeypatch.delitem(sys.modules, "abliterant_eval.fidelity.trajectory_kl", raising=False)
    with pytest.raises(ImportError, match="abliterant-eval\\[local\\]"):
        importlib.import_module("abliterant_eval.fidelity.trajectory_kl")


def test_m1_l1_module_entrypoint_and_clean_cli_error_formatting(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """M1/L1: `python -m abliterant_eval` works and CLI errors print crisp one-liners without tracebacks unless --debug."""
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "ABLITERANT_EVAL_DEBUG"}
    # L1: python -m abliterant_eval --version / --help
    r_ver = subprocess.run(
        [sys.executable, "-m", "abliterant_eval", "--version"], env=env, capture_output=True, text=True
    )
    assert r_ver.returncode == 0 and __version__ in r_ver.stdout
    r_help = subprocess.run(
        [sys.executable, "-m", "abliterant_eval", "--help"], env=env, capture_output=True, text=True
    )
    assert r_help.returncode == 0 and "--debug" in r_help.stdout

    # M1 + M2: missing --data produces crisp FileNotFoundError line with ZERO traceback
    missing = tmp_path / "nope.jsonl"
    r_miss = subprocess.run(
        [
            sys.executable,
            "-m",
            "abliterant_eval",
            "generate",
            "--model",
            "m",
            "--data",
            str(missing),
            "--out",
            str(tmp_path / "g.jsonl"),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_miss.returncode == 1
    assert "Traceback (most recent call last):" not in r_miss.stderr
    assert "[abliterant-eval] ERROR: Prompt dataset not found:" in r_miss.stderr

    # M1: routine CLI validation error (compare with 1 run) emits crisp error without traceback
    r_cmp = subprocess.run(
        [sys.executable, "-m", "abliterant_eval", "compare", str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_cmp.returncode == 1
    assert "Traceback (most recent call last):" not in r_cmp.stderr
    assert "[abliterant-eval] ERROR: compare requires at least two run directories" in r_cmp.stderr

    # M1: --debug (both before and after subcommand) and ABLITERANT_EVAL_DEBUG=1 restore full tracebacks
    for cmd_args, run_env in (
        (["--debug", "compare", str(tmp_path)], env),
        (["compare", str(tmp_path), "--debug"], env),
        (["compare", str(tmp_path)], {**env, "ABLITERANT_EVAL_DEBUG": "1"}),
    ):
        r_dbg = subprocess.run(
            [sys.executable, "-m", "abliterant_eval", *cmd_args],
            env=run_env,
            capture_output=True,
            text=True,
        )
        assert r_dbg.returncode != 0
        assert "Traceback (most recent call last):" in r_dbg.stderr

    # In-process raise_errors=False also formats errors cleanly without traceback
    rc = main(["compare", str(tmp_path)], raise_errors=False)
    assert rc == 1
    assert "[abliterant-eval] ERROR:" in capsys.readouterr().err

    # M1: simulated missing optional extra, PermissionError, UnsupportedCheck, and OpenAI APIStatusError format cleanly
    import importlib

    import openai

    import abliterant_eval.cli as cli_mod
    from abliterant_eval.sandbox import UnsupportedCheck

    orig_cmd = cli_mod._cmd_doctor
    try:
        from types import SimpleNamespace

        req = SimpleNamespace(method="POST", url="http://127.0.0.1:8000/v1/chat/completions", headers={})
        for exc in (
            ImportError("Local KL evaluation requires the [local] extra: pip install 'abliterant-eval[local]'"),
            PermissionError(13, "Permission denied", str(tmp_path / "ro")),
            UnsupportedCheck("RPC frame limit exceeded"),
            openai.APIError("HTTP 401 unauthorized", request=req, body=None),
        ):
            cli_mod._cmd_doctor = lambda _args, _e=exc: (_ for _ in ()).throw(_e)
            assert cli_mod.main(["doctor"], raise_errors=False) == 1
            err_text = capsys.readouterr().err
            assert "Traceback (most recent call last):" not in err_text
            assert "[abliterant-eval] ERROR:" in err_text
    finally:
        cli_mod._cmd_doctor = orig_cmd
        importlib.invalidate_caches()

    # M1: fidelity parent parser also accepts --debug (`abliterant-eval fidelity --debug <backend>`)
    r_fid_dbg = subprocess.run(
        [
            sys.executable,
            "-m",
            "abliterant_eval",
            "fidelity",
            "--debug",
            "parse-kld",
            "--log-dir",
            str(tmp_path),
            "--model-name",
            "../bad",
            "--types",
            "Q4",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert r_fid_dbg.returncode != 0
    assert "Traceback (most recent call last):" in r_fid_dbg.stderr


def test_d6_cli_help_documents_auto_resume_hub_ids_hf_name_trajectory_kl_and_punkt_tab():
    """D4/D5/D6: CLI --help text clarifies auto-resume, KL Hub IDs, fidelity hf --name, trajectory_kl, and punkt_tab."""
    import subprocess
    import sys

    def _help(*subcmd: str) -> str:
        proc = subprocess.run(
            [sys.executable, "-m", "abliterant_eval", *subcmd, "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout

    gen_help = _help("generate")
    assert "no --resume flag required" in gen_help and "resume" in gen_help.lower()

    kl_help = _help("kl")
    assert "Hugging Face Hub repo ID" in kl_help
    assert "--trust-remote-code" in kl_help
    assert "--device-map" in kl_help
    assert "--reasoning-effort" in kl_help

    fid_help = _help("fidelity")
    assert "trajectory_kl" in fid_help and "merge_kl_reports" in fid_help

    hf_help = _help("fidelity", "hf")
    assert "--name" in hf_help
    assert "--device-map" in hf_help
    assert "--trust-remote-code" in hf_help

    calib_help = _help("fidelity", "calib")
    assert "--trust-remote-code" in calib_help

    lmeval_help = _help("lmeval")
    assert "--trust-remote-code" in lmeval_help

    cmp_help = _help("compare")
    assert "punkt_tab" in cmp_help

    sm_help = _help("smoke")
    assert "--no-parallel-tool-calls" in sm_help
