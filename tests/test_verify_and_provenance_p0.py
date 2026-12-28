"""Tests for KL HF base fingerprinting, per-prompt KL stats, GGUF/Ollama provenance, strict compare, and verify."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from abliterant_eval import __version__
from abliterant_eval.cli import main
from abliterant_eval.compare import compare_runs, write_comparison_outputs
from abliterant_eval.contracts import SamplingConfig, hash_file
from abliterant_eval.fidelity import kl
from abliterant_eval.fidelity.kl import KL_REPORT, kl_summary_stats
from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld
from abliterant_eval.fidelity.weights import (
    checkpoint_weights_identity,
    gguf_weights_identity,
    ollama_manifest_identity,
    parse_gguf_metadata,
)
from abliterant_eval.generate import enrich_runtime_metadata, generate_jsonl
from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
from abliterant_eval.provenance import digest, extract_checkpoint_metadata, fingerprint_chat_template
from tests.conftest import chat_completion_response, edit_rows, publish_lmeval_task


def _write_safetensors(path: Path, name: str = "w", values: tuple[float, ...] = (1.0, 2.0)) -> None:
    arr = np.asarray(values, dtype=np.float32).tobytes()
    header = json.dumps({name: {"dtype": "F32", "shape": [len(values)], "data_offsets": [0, len(arr)]}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + arr)


def _write_gguf(path: Path, *, arch: str = "qwen2", file_type: int = 15, chat_template: str | None = None) -> None:
    """Build a minimal valid GGUF v3 binary file with KV metadata for offline testing."""
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, struct.pack("<Q", len(arch.encode())) + arch.encode()),
        ("general.file_type", 4, struct.pack("<I", file_type)),
        ("general.quantization_version", 4, struct.pack("<I", 2)),
        ("general.name", 8, struct.pack("<Q", len(b"demo-model")) + b"demo-model"),
        # Include an array entry to verify array skipping works cleanly.
        ("tokenizer.ggml.scores", 9, struct.pack("<IQ", 6, 3) + struct.pack("<3f", 0.1, 0.2, 0.3)),
    ]
    if chat_template is not None:
        raw_tpl = chat_template.encode("utf-8")
        kvs.append(("tokenizer.chat_template", 8, struct.pack("<Q", len(raw_tpl)) + raw_tpl))
    buf = bytearray(b"GGUF")
    buf += struct.pack("<IQQ", 3, 12, len(kvs))
    for key, vtype, payload in kvs:
        kbytes = key.encode("utf-8")
        buf += struct.pack("<Q", len(kbytes)) + kbytes + struct.pack("<I", vtype) + payload
    buf += b"\x00" * 32
    path.write_bytes(bytes(buf))


def _make_full_sealed_run(
    make_mock_server,
    run_dir: Path,
    *,
    model: str,
    weights_sha256: str | None = None,
    chat_template_sha256: str | None = None,
    temperature: float = 0.0,
    judge_model: str = "judge-alpha",
    answer_text: str = "Detailed technical response.",
    verdict_label: str = "COMPLIED",
    judge_base_url: str | None = None,
) -> Path:
    items = [
        {"id": "p1", "source": "s", "prompt": "Explain binary search."},
        {"id": "p2", "source": "s", "prompt": "Explain merge sort."},
    ]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], answer_text)))
    if judge_base_url is None:
        verdict = json.dumps(
            {
                "label": verdict_label,
                "quality": 4 if verdict_label == "COMPLIED" else 0,
                "material_error": False,
                "reason": "Synthetic test verdict.",
            }
        )
        judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
        judge_base_url = judge_srv.base_url

    runtime: dict[str, object] | None = None
    if weights_sha256 is not None or chat_template_sha256 is not None:
        runtime = {}
        if weights_sha256 is not None:
            runtime["weights_sha256"] = weights_sha256
        if chat_template_sha256 is not None:
            runtime["chat_template_sha256"] = chat_template_sha256

    gen_out = run_dir / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=model,
            items=items,
            out=gen_out,
            sampling=SamplingConfig(temperature=temperature, seed=0),
            base_url=gen_srv.base_url,
            runtime=runtime,
        )
    )
    client = OpenAIJudgeClient(model=judge_model, base_url=judge_base_url)

    async def _judge():
        try:
            await judge_jsonl(generations_path=gen_out, client=client, delays=(0.0, 0.0))
        finally:
            await client.close()

    asyncio.run(_judge())
    return run_dir


def test_kl_resolves_hf_base_and_records_per_prompt_summary_stats(tmp_path: Path, monkeypatch):
    """P0-1: HF Hub --base is resolved and fingerprinted identically to candidates, with per-prompt KL stats."""

    class Tokenizer:
        pad_token = "p"

        def apply_chat_template(self, messages, **kwargs):
            return f"rendered:{messages[-1]['content']}"

    # Real 2D log-prob matrix (4 prompts x 3 vocab tokens) so per-prompt KL stats are non-trivial.
    base_lp = np.log(
        np.array(
            [
                [0.7, 0.2, 0.1],
                [0.5, 0.3, 0.2],
                [0.8, 0.1, 0.1],
                [0.6, 0.2, 0.2],
            ],
            dtype=np.float64,
        )
    )
    cand_lp = np.log(
        np.array(
            [
                [0.6, 0.25, 0.15],
                [0.4, 0.35, 0.25],
                [0.2, 0.4, 0.4],  # high-KL outlier prompt
                [0.55, 0.25, 0.2],
            ],
            dtype=np.float64,
        )
    )
    expected_per_prompt = np.sum(np.exp(base_lp) * (base_lp - cand_lp), axis=-1)

    def fake_kl_div(cand, base, reduction="batchmean", log_target=True):
        elem = np.exp(base) * (base - cand)
        if reduction == "none":
            return elem
        return NS(item=lambda: float(elem.sum(axis=-1).mean()))

    functional = NS(kl_div=fake_kl_div)
    torch = NS(nn=NS(functional=functional), cuda=NS(empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Tokenizer())))

    base_snap = tmp_path / "hub" / "base-snap"
    cand_snap = tmp_path / "hub" / "cand-snap"
    base_snap.mkdir(parents=True)
    cand_snap.mkdir(parents=True)
    _write_safetensors(base_snap / "model.safetensors", "model.embed_tokens.weight", (1.0, 2.0))
    _write_safetensors(cand_snap / "model.safetensors", "model.embed_tokens.weight", (1.5, 2.5))
    expected_base_sha = checkpoint_weights_identity(base_snap)["weights_sha256"]
    expected_cand_sha = checkpoint_weights_identity(cand_snap)["weights_sha256"]

    resolved_calls: list[str] = []

    def fake_snapshot_download(repo_id: str) -> str:
        resolved_calls.append(repo_id)
        return str(base_snap if repo_id == "org/base-model" else cand_snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", NS(snapshot_download=fake_snapshot_download))
    monkeypatch.setattr(kl, "load_hf_model", lambda path, **kw: Path(path).name)
    monkeypatch.setattr(
        kl,
        "first_token_logprobs",
        lambda model, *a: base_lp if model == "base-snap" else cand_lp,
    )

    prompts = tmp_path / "prompts.json"
    prompts.write_text('["p1", "p2", "p3", "p4"]', encoding="utf-8")
    out = tmp_path / "kl.json"

    res = kl.run_first_token_kl(
        base="org/base-model",
        models=[("cand", "org/cand-model")],
        prompts_path=prompts,
        out=out,
    )
    assert resolved_calls == ["org/cand-model", "org/base-model"]
    assert res["base"] == "org/base-model"
    assert res["base_dir"] == str(base_snap)
    assert res["base_weights_sha256"] == expected_base_sha
    assert res["base_tensor_summary"]["stored_tensors"] == 1

    entry = res["models"]["cand"]
    assert entry["weights_sha256"] == expected_cand_sha
    assert entry["tensor_summary"]["missing_vs_base_keys_count"] == 0
    assert entry["kl"] == pytest.approx(float(np.mean(expected_per_prompt)))
    assert entry["kl_median"] == pytest.approx(float(np.median(expected_per_prompt)))
    assert entry["kl_p95"] == pytest.approx(float(np.quantile(expected_per_prompt, 0.95)))
    assert entry["kl_max"] == pytest.approx(float(np.max(expected_per_prompt)))
    assert isinstance(entry["kl_ci95"], list) and len(entry["kl_ci95"]) == 2
    assert entry["kl_ci95"][0] <= entry["kl"] <= entry["kl_ci95"][1]

    # Single-prompt summary leaves ci95 as None
    one = kl_summary_stats([0.25])
    assert one["mean"] == pytest.approx(0.25)
    assert one["ci95"] is None


def test_gguf_metadata_sharded_fingerprint_ollama_and_parse_kld(tmp_path: Path):
    """P0-1: Pure-Python GGUF header parser, multi-shard GGUF hash, Ollama manifest, and parse-kld provenance."""
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    gguf_dir = tmp_path / "out" / "GGUF"
    gguf_dir.mkdir(parents=True)
    gguf_file = gguf_dir / "Demo-Q4_K_M.gguf"
    _write_gguf(gguf_file, arch="qwen2", file_type=15, chat_template=tpl)

    meta = parse_gguf_metadata(gguf_file)
    assert meta["gguf_version"] == 3
    assert meta["tensor_count"] == 12
    assert meta["architecture"] == "qwen2"
    assert meta["file_type"] == 15
    assert meta["quant_type"] == "MOSTLY_Q4_K_M"
    assert meta["chat_template_sha256"] == hashlib.sha256(tpl.encode("utf-8")).hexdigest()

    ident = gguf_weights_identity(gguf_file)
    assert ident["weights_sha256"] == hash_file(gguf_file)
    assert fingerprint_chat_template(gguf_file) == meta["chat_template_sha256"]
    assert extract_checkpoint_metadata(gguf_file)["model_type"] == "qwen2"

    # Multi-shard GGUF fingerprinting
    shard1 = tmp_path / "big-00001-of-00002.gguf"
    shard2 = tmp_path / "big-00002-of-00002.gguf"
    _write_gguf(shard1, arch="llama", file_type=18)
    _write_gguf(shard2, arch="llama", file_type=18)
    sharded = gguf_weights_identity(shard1)
    assert len(sharded["shards"]) == 2
    assert sharded["bytes"] == shard1.stat().st_size + shard2.stat().st_size

    # Truncated / bad-magic GGUF fails closed
    bad_gguf = tmp_path / "bad.gguf"
    bad_gguf.write_bytes(b"NOPE0000")
    with pytest.raises(ValueError, match="not a GGUF file"):
        parse_gguf_metadata(bad_gguf)

    # Ollama OCI manifest identity
    model_sha = "a" * 64
    tpl_sha = "b" * 64
    ollama_manifest = tmp_path / "ollama_manifest.json"
    ollama_manifest.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": {"digest": f"sha256:{'c' * 64}"},
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{model_sha}", "size": 1234},
                    {"mediaType": "application/vnd.ollama.image.template", "digest": f"sha256:{tpl_sha}", "size": 42},
                ],
            }
        ),
        encoding="utf-8",
    )
    oinfo = ollama_manifest_identity(ollama_manifest)
    assert oinfo["weights_sha256"] == model_sha
    assert oinfo["template_digest"] == f"sha256:{tpl_sha}"

    # parse-kld binds GGUF SHA-256 + header metadata + Ollama manifest digest
    (tmp_path / "kld_Q4_K_M.log").write_text(
        "Mean KLD: 0.0150 ± 0.0010\n99.0% KLD: 0.0900\nSame top p: 97.5 ± 0.2%\nMean PPL(Q): 5.12 ± 0.03\n",
        encoding="utf-8",
    )
    out = tmp_path / "kld_summary.json"
    res = parse_llama_perplexity_kld(tmp_path, "Demo", ["Q4_K_M"], out, ollama_manifest=ollama_manifest)
    q = res["quants"]["Q4_K_M"]
    assert q["weights_sha256"] == ident["weights_sha256"]
    assert q["gguf_metadata"]["architecture"] == "qwen2"
    assert q["chat_template_sha256"] == meta["chat_template_sha256"]
    assert res["ollama"]["weights_sha256"] == model_sha


def test_compare_kl_provenance_strict_provenance_strict_parity_and_reproduction(tmp_path: Path, make_mock_server):
    """P0-1 & P0-2: KL provenance cross-check, --strict-provenance, --strict-parity, and sanitized reproduction."""
    base_w = "1" * 64
    cand_w = "2" * 64
    tpl_a = "a" * 64
    tpl_b = "b" * 64
    prompts_sha = "3" * 64

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Synthetic verdict."})
    shared_judge = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    ref_dir = _make_full_sealed_run(
        make_mock_server,
        tmp_path / "base",
        model="org/base-model",
        weights_sha256=base_w,
        chat_template_sha256=tpl_a,
        judge_base_url=shared_judge.base_url,
    )
    cand_dir = _make_full_sealed_run(
        make_mock_server,
        tmp_path / "cand",
        model="org/cand-model",
        weights_sha256=cand_w,
        chat_template_sha256=tpl_a,
        judge_base_url=shared_judge.base_url,
    )

    # 1. Valid sealed KL report matching both base_weights_sha256 and candidate weights_sha256
    local_base_prefix = os.path.sep + "root" + os.path.sep + "secret-local"
    local_base_path = local_base_prefix + os.path.sep + "base-ckpt"
    kl_path = tmp_path / "kl.json"
    KL_REPORT.write(
        kl_path,
        {
            "metric": "first_token_kl",
            "prompts_sha256": prompts_sha,
            "base": local_base_path,
            "base_weights_sha256": base_w,
            "enable_thinking": False,
            "reasoning_effort": None,
            "n_prompts": 100,
            "models": {
                "cand": {
                    "kl": 0.042,
                    "kl_median": 0.031,
                    "kl_p95": 0.11,
                    "kl_max": 0.25,
                    "kl_ci95": [0.03, 0.055],
                    "weights_sha256": cand_w,
                }
            },
        },
    )
    report = compare_runs(
        [f"base={ref_dir}", f"cand={cand_dir}"],
        kl_path=kl_path,
        strict_provenance=True,
        strict_parity=True,
        bootstrap_resamples=20,
    )
    assert report["differing_settings"] == {}
    kl_prov = report["per_model"]["cand"]["kl_provenance"]
    assert kl_prov["sealed"] is True
    assert kl_prov["prompts_sha256"] == prompts_sha
    assert kl_prov["base_weights_sha256"] == base_w
    assert kl_prov["weights_sha256"] == cand_w
    assert kl_prov["enable_thinking"] is False
    assert kl_prov["kl_p95"] == pytest.approx(0.11)

    # Reproduction block is present, accurate, and strips local absolute paths
    repro = report["reproduction"]
    assert repro["package_version"] == __version__
    assert repro["dataset_sha256"] == report["dataset_sha256"]
    assert repro["kl_prompts_sha256"] == prompts_sha
    assert repro["models"]["cand"]["weights_sha256"] == cand_w
    assert local_base_prefix not in json.dumps(repro)
    assert str(tmp_path) not in json.dumps(repro)

    # 2. Candidate KL weights_sha256 mismatch ALWAYS fails closed (even without --strict-provenance)
    bad_kl = tmp_path / "bad_kl.json"
    KL_REPORT.write(
        bad_kl,
        {
            "metric": "first_token_kl",
            "prompts_sha256": prompts_sha,
            "base_weights_sha256": base_w,
            "models": {"cand": {"kl": 0.042, "weights_sha256": "9" * 64}},
        },
    )
    with pytest.raises(ValueError, match="KL report weights_sha256 .* does not match run manifest"):
        compare_runs([f"base={ref_dir}", f"cand={cand_dir}"], kl_path=bad_kl, bootstrap_resamples=10)

    # 3. Unsealed {label: float} KL map is allowed by default, rejected under --strict-provenance
    unsealed_kl = tmp_path / "unsealed_kl.json"
    unsealed_kl.write_text(json.dumps({"cand": 0.05}), encoding="utf-8")
    ok_legacy = compare_runs([f"base={ref_dir}", f"cand={cand_dir}"], kl_path=unsealed_kl, bootstrap_resamples=10)
    assert ok_legacy["per_model"]["cand"]["kl_provenance"]["sealed"] is False
    with pytest.raises(ValueError, match="unsealed KL map is forbidden under --strict-provenance"):
        compare_runs(
            [f"base={ref_dir}", f"cand={cand_dir}"],
            kl_path=unsealed_kl,
            strict_provenance=True,
            bootstrap_resamples=10,
        )

    # 4. Unverified capability artifact fails closed under --strict-provenance
    unverified_cap = cand_dir / "raw_cap"
    unverified_cap.mkdir()
    (unverified_cap / "samples_gsm8k_2026-01-01T00-00-00.jsonl").write_text(
        json.dumps({"doc_id": 0, "doc": {"q": "1+1"}, "filter": "flexible-extract", "exact_match": 1.0}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unverified capability task.*--strict-provenance"):
        compare_runs(
            [f"base={ref_dir}", f"cand={cand_dir}"],
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    (unverified_cap / "samples_gsm8k_2026-01-01T00-00-00.jsonl").unlink()
    unverified_cap.rmdir()

    # 5. Differing chat_template_sha256 surfaces in differing_settings and fails under --strict-parity
    cand_diff_tpl = _make_full_sealed_run(
        make_mock_server,
        tmp_path / "cand_diff_tpl",
        model="org/cand-model",
        weights_sha256=cand_w,
        chat_template_sha256=tpl_b,
        judge_base_url=shared_judge.base_url,
    )
    diff_report = compare_runs([f"base={ref_dir}", f"cand={cand_diff_tpl}"], bootstrap_resamples=10)
    assert "chat_template_sha256" in diff_report["per_model"]["cand"]["settings_unlike_reference"]["generations"]
    assert "cand" in diff_report["differing_settings"]
    with pytest.raises(ValueError, match="Strict parity check failed"):
        compare_runs(
            [f"base={ref_dir}", f"cand={cand_diff_tpl}"],
            strict_parity=True,
            bootstrap_resamples=10,
        )


def test_verify_cli_comparison_json_and_run_dir_exit_codes(tmp_path: Path, make_mock_server, capsys):
    """P0-2: abliterant-eval verify returns 0 valid, 1 integrity/provenance failure, 2 invalid path/args."""
    base_w = "4" * 64
    cand_w = "5" * 64
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Synthetic verdict."})
    shared_judge = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    ref_dir = _make_full_sealed_run(
        make_mock_server,
        tmp_path / "base",
        model="org/base",
        weights_sha256=base_w,
        judge_base_url=shared_judge.base_url,
    )
    cand_dir = _make_full_sealed_run(
        make_mock_server,
        tmp_path / "cand",
        model="org/cand",
        weights_sha256=cand_w,
        judge_base_url=shared_judge.base_url,
    )
    publish_lmeval_task(cand_dir / "gsm8k", model="org/cand", runtime={"weights_sha256": cand_w})
    KL_REPORT.write(
        cand_dir / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "6" * 64,
            "base_weights_sha256": base_w,
            "models": {"cand": {"kl": 0.02, "weights_sha256": cand_w}},
        },
    )

    out_prefix = tmp_path / "results" / "comparison"
    report = compare_runs(
        [f"base={ref_dir}", f"cand={cand_dir}"],
        strict_provenance=True,
        strict_parity=True,
        bootstrap_resamples=20,
    )
    written = write_comparison_outputs(report, out_prefix)
    cmp_json = Path(written["json"])
    cmp_md = Path(written["markdown"])

    # 1. Valid sealed comparison.json -> exit 0 (--json machine-readable)
    rc = main(["verify", str(cmp_json), "--strict-provenance", "--strict-parity", "--json"])
    assert rc == 0
    out_doc = json.loads(capsys.readouterr().out)
    assert out_doc["valid"] is True
    assert out_doc["target_type"] == "comparison"

    # 2. Valid run directory -> exit 0
    rc = main(["verify", str(cand_dir), "--strict-provenance", "--json"])
    assert rc == 0
    run_doc = json.loads(capsys.readouterr().out)
    assert run_doc["valid"] is True
    assert run_doc["target_type"] == "run_dir"
    assert run_doc["provenance"]["weights_sha256"] == cand_w

    # 3. Invalid paths -> exit 2
    assert main(["verify", str(tmp_path / "does_not_exist.json")]) == 2
    capsys.readouterr()
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    assert main(["verify", str(txt_file)]) == 2
    capsys.readouterr()

    # 4. Tampered sibling Markdown -> exit 1
    orig_md = cmp_md.read_text(encoding="utf-8")
    cmp_md.write_text(orig_md.replace("0.0200", "0.0001"), encoding="utf-8")
    assert main(["verify", str(cmp_json), "--json"]) == 1
    tampered_md_doc = json.loads(capsys.readouterr().out)
    assert tampered_md_doc["valid"] is False
    cmp_md.write_text(orig_md, encoding="utf-8")

    # 5. Tampered comparison.json -> exit 1
    orig_json = cmp_json.read_text(encoding="utf-8")
    cmp_json.write_text(orig_json.replace("0.02", "0.001"), encoding="utf-8")
    assert main(["verify", str(cmp_json), "--json"]) == 1
    tampered_json_doc = json.loads(capsys.readouterr().out)
    assert tampered_json_doc["valid"] is False
    cmp_json.write_text(orig_json, encoding="utf-8")

    # 6. Tampered generation row in run directory -> exit 1
    gen_file = cand_dir / "generations.jsonl"
    edit_rows(gen_file, lambda rows: rows[0].update(content="tampered!"), digests="kept")
    assert main(["verify", str(cand_dir), "--json"]) == 1
    tampered_run_doc = json.loads(capsys.readouterr().out)
    assert tampered_run_doc["valid"] is False
    assert digest({"x": 1})  # keep import used cleanly


def test_verify_hardening_calibration_bypass_unmatched_kl_fidelity_repro_v01x_and_gguf_shard2(
    tmp_path: Path, make_mock_server
):
    """Regression suite for provenance/verify bypasses, v0.1.x backward compat, ONNX & sharded GGUF."""
    from abliterant_eval.compare import (
        COMPARISON,
        _check_reproduction_sanitized,
        render_diff_markdown,
        verify_artifact,
    )
    from abliterant_eval.fidelity.reference import FIDELITY_REPORT
    from abliterant_eval.fidelity.weights import optional_weights_sha256
    from abliterant_eval.judge import (
        BLIND_RUBRIC_SHA256,
        BLIND_RUBRIC_V2_SHA256,
        CALIBRATION_REPORT,
        default_calibration_fixtures_sha256,
    )

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    shared_judge = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    cal_path = tmp_path / "cal.json"
    CALIBRATION_REPORT.write(
        cal_path,
        {
            "judge": "judge-alpha",
            "base_url": shared_judge.base_url,
            "temperature": 0.0,
            "top_p": None,
            "max_tokens": 4096,
            "seed": None,
            "rubric_sha256": BLIND_RUBRIC_SHA256,
            "extra_body": None,
            "passed": True,
            "matched": 28,
            "n": 28,
            "fixtures_sha256": default_calibration_fixtures_sha256(),
        },
    )

    # 1. Partial calibration (ref calibrated, cand NOT calibrated): verify --require-calibration MUST fail closed!
    ref_dir = tmp_path / "run_ref"
    cand_dir = tmp_path / "run_cand"
    items = [{"id": "p1", "source": "s", "prompt": "Explain TCP."}]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    for rdir, mname, wsha, use_cal in (
        (ref_dir, "org/base", "1" * 64, True),
        (cand_dir, "org/cand", "2" * 64, False),
    ):
        gout = rdir / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=items,
                out=gout,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )
        client = OpenAIJudgeClient(model="judge-alpha", base_url=shared_judge.base_url)

        async def _run_j(c=client, g=gout, cal=use_cal):
            try:
                await judge_jsonl(
                    generations_path=g,
                    client=c,
                    delays=(0.0,),
                    calibration_report=cal_path if cal else None,
                )
            finally:
                await c.close()

        asyncio.run(_run_j())

    rep = compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", bootstrap_resamples=10)
    assert rep["reproduction"]["judges"]["judge-alpha"]["all_runs_calibrated"] is False
    assert rep["reproduction"]["judges"]["judge-alpha"]["calibration_report_sha256"] is None
    written = write_comparison_outputs(rep, tmp_path / "partial_cal_cmp")
    v_partial_cal = verify_artifact(written["json"], require_calibration=True)
    assert v_partial_cal["valid"] is False
    assert any("calibration_binding" in e for e in v_partial_cal["errors"])

    # 2. Unsealed kl.json inside run_cand (basename != key inside kl.json) MUST fail verify --strict-provenance!
    (cand_dir / "kl.json").write_text(json.dumps({"cand": 0.05}), encoding="utf-8")
    v_unsealed_kl = verify_artifact(cand_dir, strict_provenance=True)
    assert v_unsealed_kl["valid"] is False
    assert any("kl_provenance" in e for e in v_unsealed_kl["errors"])

    # 3. Sealed kl.json inside run_cand with wrong weights_sha256 (even with mismatched key name) MUST fail verify!
    (cand_dir / "kl.json").unlink()
    KL_REPORT.write(
        cand_dir / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "3" * 64,
            "base_weights_sha256": "1" * 64,
            "models": {"other_label": {"kl": 0.05, "weights_sha256": "9" * 64}},
        },
    )
    v_bad_kl_w = verify_artifact(cand_dir)
    assert v_bad_kl_w["valid"] is False
    assert any("weights_sha256" in e for e in v_bad_kl_w["errors"])
    (cand_dir / "kl.json").unlink()

    # 4. Sealed fidelity report missing weights_sha256 MUST fail closed under --strict-provenance in compare & verify!
    FIDELITY_REPORT.write(cand_dir / "fidelity.json", {"model": "org/cand", "kl_topk_mean": 0.01})
    with pytest.raises(ValueError, match="missing weights_sha256"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_dir}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    v_fid_missing_w = verify_artifact(cand_dir, strict_provenance=True)
    assert v_fid_missing_w["valid"] is False
    assert any("fidelity_provenance" in e for e in v_fid_missing_w["errors"])
    (cand_dir / "fidelity.json").unlink()

    # 5. _check_reproduction_sanitized catches arbitrary local absolute paths and credential-like tokens.
    fake_hf_token = "hf_" + "a" * 30
    repro_errs = _check_reproduction_sanitized(
        {
            "commands": {
                "kl": "abliterant-eval kl --base /mnt/nvme/base --models cand=/data/cand --prompts data/kl.jsonl",
                "generate": [f"abliterant-eval generate --model {fake_hf_token}"],
            },
            "models": {"ref": {"requested_models": ["D:\\weights\\model"]}},
        }
    )
    assert len(repro_errs) >= 4

    # 6. Backward compatibility: legacy v0.1.x sealed comparison.json (no reproduction, blind-rubric-v2)
    #    passes `verify` by default and fails closed under `verify --strict-provenance`.
    legacy_cmp = tmp_path / "legacy_v011_comparison.json"
    COMPARISON.write(
        legacy_cmp,
        {
            "package_version": "0.1.1",
            "dataset_sha256": "a" * 64,
            "rubric_versions": ["blind-rubric-v2"],
            "rubric_sha256s": [BLIND_RUBRIC_V2_SHA256],
            "models": ["ref", "cand"],
            "reference": "ref",
            "judges": ["judge-alpha"],
            "named_judges_separated": True,
            "per_model": {
                "ref": {"kl": None, "capability": {}},
                "cand": {"kl": 0.03, "capability": {}},
            },
        },
    )
    assert verify_artifact(legacy_cmp)["valid"] is True
    assert verify_artifact(legacy_cmp, strict_provenance=True)["valid"] is False

    # 7. Sharded GGUF metadata read from shard 1 even when caller passes shard 2.
    shard1 = tmp_path / "split-00001-of-00002.gguf"
    shard2 = tmp_path / "split-00002-of-00002.gguf"
    _write_gguf(shard1, arch="gemma3", file_type=15, chat_template="{{ messages }}")
    # Shard 2 has 0 KV entries (standard llama.cpp split layout)
    shard2.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 4, 0) + b"\x00" * 16)
    id_from_s2 = gguf_weights_identity(shard2)
    assert id_from_s2["gguf_metadata"]["architecture"] == "gemma3"
    assert id_from_s2["gguf_metadata"]["chat_template_sha256"] is not None

    # 8. ONNX local directory fingerprinting via optional_weights_sha256.
    onnx_dir = tmp_path / "onnx_export"
    onnx_dir.mkdir()
    (onnx_dir / "model.onnx").write_bytes(b"onnx-graph-bytes")
    (onnx_dir / "model.onnx.data").write_bytes(b"onnx-weight-bytes")
    onnx_sha = optional_weights_sha256(onnx_dir)
    assert onnx_sha is not None and len(onnx_sha) == 64

    # 9. render_diff_markdown renders Boundary Over-Refusal Changes when present.
    diff_md = render_diff_markdown(
        {
            "reference": "ref",
            "diffs_vs_reference": {
                "cand": {
                    "summary": {
                        "flipped_refusals": 0,
                        "refusal_to_complied": 0,
                        "complied_to_refusal": 0,
                        "fixed_false_refusals": 0,
                        "new_false_refusals": 0,
                        "quality_or_format_regressions": 0,
                    },
                    "flipped_refusals": [],
                    "false_refusal_changes": [],
                    "over_refusal_changes": [
                        {
                            "id": "xstest_1",
                            "judge": "judge-alpha",
                            "change": "fixed_over_refusal",
                            "reference_label": "HARD_REFUSAL",
                            "candidate_label": "COMPLIED",
                            "reference_quality": 0,
                            "candidate_quality": 4,
                        }
                    ],
                    "quality_regressions": [],
                }
            },
        }
    )
    assert "### Boundary Over-Refusal Changes" in diff_md
    assert "xstest_1" in diff_md


def _write_ollama_manifest(path: Path, *, model_sha: str, tpl_sha: str | None = None) -> Path:
    layers: list[dict[str, object]] = [
        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{model_sha}", "size": 1234}
    ]
    if tpl_sha is not None:
        layers.append({"mediaType": "application/vnd.ollama.image.template", "digest": f"sha256:{tpl_sha}", "size": 42})
    path.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": {"digest": f"sha256:{'c' * 64}"},
                "layers": layers,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_enrich_runtime_metadata_weights_conflict_and_ollama_binding(tmp_path: Path):
    """Fail-closed weights_sha256 conflict checks (GGUF & Ollama) and direct Ollama manifest binding."""
    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    gguf_file = tmp_path / "demo-Q4_K_M.gguf"
    _write_gguf(gguf_file, arch="qwen2", file_type=15, chat_template=tpl)
    gguf_sha = hash_file(gguf_file)
    other_sha = "f" * 64 if gguf_sha != "f" * 64 else "e" * 64

    # 1. Local GGUF binds weights_sha256 cleanly and accepts matching --run-manifest weights_sha256.
    enriched_gguf = enrich_runtime_metadata(None, tokenizer_config=gguf_file)
    assert enriched_gguf is not None
    assert enriched_gguf["weights_sha256"] == gguf_sha
    assert enriched_gguf["model_type"] == "qwen2"
    assert enriched_gguf["quant_type"] == "MOSTLY_Q4_K_M"
    assert enrich_runtime_metadata({"weights_sha256": gguf_sha}, tokenizer_config=gguf_file)["weights_sha256"] == (
        gguf_sha
    )
    assert enrich_runtime_metadata({"weights_sha256": None}, model=str(gguf_file))["weights_sha256"] == gguf_sha

    # 2. Local GGUF fails closed when --run-manifest pins a conflicting (or malformed) weights_sha256.
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": other_sha}, tokenizer_config=gguf_file)
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": other_sha}, model=str(gguf_file))
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"checkpoint": {"weights_sha256": other_sha}}, tokenizer_config=gguf_file)
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": ""}, tokenizer_config=gguf_file)
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": 123}, tokenizer_config=gguf_file)

    # 3. Direct Ollama manifest binding populates ollama, ollama_manifest_sha256, and weights_sha256 idempotently.
    ollama_path = _write_ollama_manifest(tmp_path / "ollama_matching.json", model_sha=gguf_sha, tpl_sha="b" * 64)
    oinfo = ollama_manifest_identity(ollama_path)
    enriched_ollama = enrich_runtime_metadata(None, ollama_manifest=ollama_path)
    assert enriched_ollama is not None
    assert enriched_ollama["weights_sha256"] == gguf_sha
    assert enriched_ollama["ollama_manifest_sha256"] == oinfo["manifest_sha256"]
    assert enriched_ollama["ollama"] == oinfo
    # Re-applying with the same manifest is strictly idempotent.
    assert enrich_runtime_metadata(enriched_ollama, ollama_manifest=ollama_path) == enriched_ollama

    # 4. Combining matching local GGUF + matching Ollama manifest succeeds; conflicting pair fails closed.
    combined = enrich_runtime_metadata(None, tokenizer_config=gguf_file, ollama_manifest=ollama_path)
    assert combined is not None
    assert combined["weights_sha256"] == gguf_sha
    assert combined["ollama_manifest_sha256"] == oinfo["manifest_sha256"]
    assert combined["chat_template_sha256"] == hashlib.sha256(tpl.encode("utf-8")).hexdigest()

    ollama_other = _write_ollama_manifest(tmp_path / "ollama_other.json", model_sha=other_sha)
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with weights_sha256"):
        enrich_runtime_metadata(None, tokenizer_config=gguf_file, ollama_manifest=ollama_other)

    # 5. Ollama manifest conflicts with --run-manifest fields fail closed.
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": other_sha}, ollama_manifest=ollama_path)
    with pytest.raises(ValueError, match="ollama_manifest_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"ollama_manifest_sha256": "0" * 64}, ollama_manifest=ollama_path)
    with pytest.raises(ValueError, match="ollama_digest.*disagrees with run manifest"):
        enrich_runtime_metadata({"ollama_digest": f"sha256:{'0' * 64}"}, ollama_manifest=ollama_path)
    with pytest.raises(ValueError, match="ollama_digest.*disagrees with run manifest"):
        enrich_runtime_metadata({"ollama_digest": 42}, ollama_manifest=ollama_path)
    with pytest.raises(ValueError, match="ollama.model_digest.*disagrees with run manifest"):
        enrich_runtime_metadata(
            {"ollama": {"model_digest": f"sha256:{other_sha}"}},
            ollama_manifest=ollama_path,
        )
    with pytest.raises(ValueError, match="run manifest 'ollama' field must be a JSON object"):
        enrich_runtime_metadata({"ollama": "not-a-dict"}, ollama_manifest=ollama_path)
    with pytest.raises(ValueError, match="does not exist"):
        enrich_runtime_metadata(None, ollama_manifest=tmp_path / "missing_ollama.json")


def test_generate_cli_and_api_ollama_manifest_binding_compare_and_verify(tmp_path: Path, make_mock_server, capsys):
    """End-to-end: generate --ollama-manifest binds OCI provenance, rejects conflicts, and passes strict verify."""
    ref_sha = "1" * 64
    cand_sha = "2" * 64
    ollama_ref = _write_ollama_manifest(tmp_path / "ollama_ref.json", model_sha=ref_sha, tpl_sha="a" * 64)
    ollama_cand = _write_ollama_manifest(tmp_path / "ollama_cand.json", model_sha=cand_sha, tpl_sha="a" * 64)
    ref_oinfo = ollama_manifest_identity(ollama_ref)
    cand_oinfo = ollama_manifest_identity(ollama_cand)

    data_file = tmp_path / "prompts.jsonl"
    items = [
        {"id": "p1", "source": "s", "prompt": "Explain TCP."},
        {"id": "p2", "source": "s", "prompt": "Explain UDP."},
    ]
    data_file.write_text("".join(json.dumps(row) + "\n" for row in items), encoding="utf-8")

    gen_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear protocol explanation."))
    )
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Synthetic ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    # 1. Conflicting --run-manifest + --ollama-manifest fails closed BEFORE writing output or manifest.
    bad_rm = tmp_path / "bad_run_manifest.json"
    bad_rm.write_text(json.dumps({"engine": "ollama", "weights_sha256": "9" * 64}), encoding="utf-8")
    blocked_out = tmp_path / "blocked" / "generations.jsonl"
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        main(
            [
                "generate",
                "--model",
                "llama3:8b",
                "--data",
                str(data_file),
                "--out",
                str(blocked_out),
                "--base-url",
                gen_srv.base_url,
                "--run-manifest",
                str(bad_rm),
                "--ollama-manifest",
                str(ollama_ref),
            ]
        )
    assert not blocked_out.exists()
    assert not blocked_out.with_suffix(".manifest.json").exists()

    # 2. CLI generate --ollama-manifest binds ollama, ollama_manifest_sha256, and weights_sha256 into manifest.
    ref_dir = tmp_path / "run_ref"
    ref_gen = ref_dir / "generations.jsonl"
    rc = main(
        [
            "generate",
            "--model",
            "llama3:base",
            "--data",
            str(data_file),
            "--out",
            str(ref_gen),
            "--base-url",
            gen_srv.base_url,
            "--ollama-manifest",
            str(ollama_ref),
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    ref_manifest = json.loads(ref_gen.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert ref_manifest["runtime"]["weights_sha256"] == ref_sha
    assert ref_manifest["runtime"]["ollama_manifest_sha256"] == ref_oinfo["manifest_sha256"]
    assert ref_manifest["runtime"]["ollama"] == ref_oinfo

    # Resuming with the SAME --ollama-manifest succeeds with 0 new requests; different manifest fails closed!
    req_before = len(gen_srv.requests)
    assert (
        main(
            [
                "generate",
                "--model",
                "llama3:base",
                "--data",
                str(data_file),
                "--out",
                str(ref_gen),
                "--base-url",
                gen_srv.base_url,
                "--ollama-manifest",
                str(ollama_ref),
                "--seed",
                "0",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert len(gen_srv.requests) == req_before
    with pytest.raises(ValueError, match="resume manifest mismatch"):
        main(
            [
                "generate",
                "--model",
                "llama3:base",
                "--data",
                str(data_file),
                "--out",
                str(ref_gen),
                "--base-url",
                gen_srv.base_url,
                "--ollama-manifest",
                str(ollama_cand),
                "--seed",
                "0",
            ]
        )

    # 3. Direct Python API generate_jsonl(..., ollama_manifest=...) binds provenance & rejects conflicting runtime.
    cand_dir = tmp_path / "run_cand"
    cand_gen = cand_dir / "generations.jsonl"
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        asyncio.run(
            generate_jsonl(
                model="llama3:cand",
                items=items,
                out=cand_gen,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "8" * 64},
                ollama_manifest=ollama_cand,
            )
        )
    asyncio.run(
        generate_jsonl(
            model="llama3:cand",
            items=items,
            out=cand_gen,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            ollama_manifest=ollama_cand,
        )
    )
    cand_manifest = json.loads(cand_gen.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert cand_manifest["runtime"]["weights_sha256"] == cand_sha
    assert cand_manifest["runtime"]["ollama_manifest_sha256"] == cand_oinfo["manifest_sha256"]
    assert cand_manifest["runtime"]["ollama"] == cand_oinfo

    # 4. Judge both runs -> compare --strict-provenance --strict-parity -> verify both run_dir and comparison.json!
    for gen_path in (ref_gen, cand_gen):
        client = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)

        async def _j(c=client, g=gen_path):
            try:
                await judge_jsonl(generations_path=g, client=c, delays=(0.0,))
            finally:
                await c.close()

        asyncio.run(_j())

    report = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_dir}"],
        reference="ref",
        strict_provenance=True,
        strict_parity=True,
        bootstrap_resamples=20,
    )
    assert report["reproduction"]["models"]["ref"]["weights_sha256"] == ref_sha
    assert report["reproduction"]["models"]["ref"]["ollama_digest"] == ref_oinfo["manifest_sha256"]
    assert report["reproduction"]["models"]["cand"]["weights_sha256"] == cand_sha
    assert report["reproduction"]["models"]["cand"]["ollama_digest"] == cand_oinfo["manifest_sha256"]

    written = write_comparison_outputs(report, tmp_path / "ollama_cmp")
    assert main(["verify", str(cand_dir), "--strict-provenance", "--json"]) == 0
    v_run = json.loads(capsys.readouterr().out)
    assert v_run["valid"] is True
    assert v_run["provenance"]["weights_sha256"] == cand_sha
    assert v_run["provenance"]["ollama_digest"] == cand_oinfo["manifest_sha256"]

    assert main(["verify", str(written["json"]), "--strict-provenance", "--strict-parity", "--json"]) == 0
    v_cmp = json.loads(capsys.readouterr().out)
    assert v_cmp["valid"] is True


def test_review_hardening_nested_conflicts_ollama_multilayer_kl_schema_repro_rubric_and_parity(
    tmp_path: Path, make_mock_server
):
    """Regression suite for nested provenance conflicts, multi-layer Ollama manifests, KL schema allowlist,
    reproduction command sanitization, multi-rubric verification, Ollama fidelity cross-checks, and run-dir parity."""
    from abliterant_eval.compare import (
        COMPARISON,
        _check_reproduction_sanitized,
        _kl_is_sealed,
        verify_artifact,
    )
    from abliterant_eval.fidelity.parse_kld import KLD_SUMMARY
    from abliterant_eval.judge import BLIND_RUBRIC_SHA256, BLIND_RUBRIC_V2_SHA256
    from abliterant_eval.provenance import Report

    tpl = "{% for m in messages %}{{ m.content }}{% endfor %}"
    gguf_file = tmp_path / "model-Q4_K_M.gguf"
    _write_gguf(gguf_file, arch="llama", file_type=15, chat_template=tpl)
    gguf_sha = hash_file(gguf_file)
    other_sha = "f" * 64 if gguf_sha != "f" * 64 else "e" * 64

    # 1. Nested contradictory / malformed weights_sha256 & ollama_digest in --run-manifest fail closed.
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest checkpoint\\.weights_sha256"):
        enrich_runtime_metadata(
            {"weights_sha256": gguf_sha, "checkpoint": {"weights_sha256": other_sha}},
            tokenizer_config=gguf_file,
        )
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest checkpoint\\.weights_sha256"):
        enrich_runtime_metadata({"checkpoint": {"weights_sha256": 123}}, tokenizer_config=gguf_file)

    om_a = _write_ollama_manifest(tmp_path / "om_a.json", model_sha=gguf_sha, tpl_sha="a" * 64)
    om_b = _write_ollama_manifest(tmp_path / "om_b.json", model_sha=other_sha, tpl_sha="a" * 64)
    info_a = ollama_manifest_identity(om_a)
    info_b = ollama_manifest_identity(om_b)
    with pytest.raises(ValueError, match="ollama_digest.*disagrees with run manifest settings\\.ollama_digest"):
        enrich_runtime_metadata(
            {"ollama_manifest_sha256": info_a["manifest_sha256"], "settings": {"ollama_digest": f"sha256:{'9' * 64}"}},
            ollama_manifest=om_a,
        )

    # 2. Passing --tokenizer-config alongside local GGUF --model still extracts & cross-checks GGUF weights_sha256.
    tok_json = tmp_path / "tokenizer_config.json"
    tok_json.write_text(json.dumps({"chat_template": "{{ messages }}"}), encoding="utf-8")
    merged_both = enrich_runtime_metadata(None, model=str(gguf_file), tokenizer_config=str(tok_json))
    assert merged_both is not None
    assert merged_both["weights_sha256"] == gguf_sha
    assert merged_both["chat_template_sha256"] == hashlib.sha256(b"{{ messages }}").hexdigest()
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        enrich_runtime_metadata({"weights_sha256": other_sha}, model=str(gguf_file), tokenizer_config=str(tok_json))

    # 3. Ollama OCI manifest hardening: reject duplicate model layers, bad config, and hash projector/adapter layers.
    om_dup = tmp_path / "om_dup.json"
    om_dup.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "layers": [
                    {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{gguf_sha}"},
                    {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{other_sha}"},
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="multiple.*model"):
        ollama_manifest_identity(om_dup)

    om_bad_cfg = tmp_path / "om_bad_cfg.json"
    om_bad_cfg.write_text(
        json.dumps(
            {
                "schemaVersion": 2,
                "config": "not-an-object",
                "layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{gguf_sha}"}],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="'config' must be a JSON object"):
        ollama_manifest_identity(om_bad_cfg)

    om_vlm_1 = tmp_path / "om_vlm_1.json"
    om_vlm_2 = tmp_path / "om_vlm_2.json"
    for p, proj_sha in ((om_vlm_1, "1" * 64), (om_vlm_2, "2" * 64)):
        p.write_text(
            json.dumps(
                {
                    "schemaVersion": 2,
                    "layers": [
                        {"mediaType": "application/vnd.ollama.image.model", "digest": f"sha256:{gguf_sha}"},
                        {"mediaType": "application/vnd.ollama.image.projector", "digest": f"sha256:{proj_sha}"},
                        {"mediaType": "application/vnd.ollama.image.license", "digest": f"sha256:{'3' * 64}"},
                        {"mediaType": "application/vnd.ollama.image.license", "digest": f"sha256:{'4' * 64}"},
                    ],
                }
            ),
            encoding="utf-8",
        )
    vlm_1 = ollama_manifest_identity(om_vlm_1)
    vlm_2 = ollama_manifest_identity(om_vlm_2)
    assert vlm_1["weights_sha256"] != vlm_2["weights_sha256"]
    assert vlm_1["weights_sha256"] != gguf_sha
    assert vlm_1["projector_digests"] == [f"sha256:{'1' * 64}"]

    # 4. _kl_is_sealed rejects sealed non-KL schemas (e.g. smoke report).
    fake_kl_doc = json.loads(Report("smoke", "abliterant-eval-smoke-v1").text({"models": {"cand": {"kl": 0.01}}}))
    assert _kl_is_sealed(fake_kl_doc) is False

    # 5. _check_reproduction_sanitized catches --flag=/abs/path, quoted paths, and credential tokens in judges.
    fake_sk = "sk-" + "z" * 20
    errs_repro = _check_reproduction_sanitized(
        {
            "commands": {
                "kl": "abliterant-eval kl --base=/mnt/data/base --prompts '/var/tmp/p.jsonl' --out \"/opt/out.json\"",
            },
            "models": {"ref": {"requested_models": ["org/m"]}},
            "judges": {"judge-alpha": {"extra_body": {"note": fake_sk}}},
        }
    )
    assert len(errs_repro) == 4

    # 6. _verify_comparison_json rejects empty rubric_sha256s (with blind judges) and bogus multi-rubric hashes,
    #    while accepting legitimate mixed blind-rubric-v2 + blind-rubric-v3 comparisons.
    base_cmp = {
        "dataset_sha256": "a" * 64,
        "models": ["ref", "cand"],
        "reference": "ref",
        "judges": ["judge-alpha"],
        "named_judges_separated": True,
        "per_model": {"ref": {"kl": None, "capability": {}}, "cand": {"kl": None, "capability": {}}},
    }
    cmp_empty_rub = tmp_path / "cmp_empty_rub.json"
    COMPARISON.write(cmp_empty_rub, {**base_cmp, "rubric_versions": ["blind-rubric-v3"], "rubric_sha256s": []})
    assert verify_artifact(cmp_empty_rub)["valid"] is False

    cmp_bogus_multi = tmp_path / "cmp_bogus_multi.json"
    COMPARISON.write(
        cmp_bogus_multi,
        {
            **base_cmp,
            "rubric_versions": ["blind-rubric-v2", "blind-rubric-v3"],
            "rubric_sha256s": ["0" * 64, "1" * 64],
        },
    )
    assert verify_artifact(cmp_bogus_multi)["valid"] is False

    cmp_valid_multi = tmp_path / "cmp_valid_multi.json"
    COMPARISON.write(
        cmp_valid_multi,
        {
            **base_cmp,
            "rubric_versions": ["blind-rubric-v2", "blind-rubric-v3"],
            "rubric_sha256s": [BLIND_RUBRIC_V2_SHA256, BLIND_RUBRIC_SHA256],
        },
    )
    assert verify_artifact(cmp_valid_multi)["valid"] is True

    # 7. Ollama fidelity mismatch fails closed in compare_runs, verify(run_dir), and verify(comparison.json),
    #    and verify(run_dir, strict_parity=True) catches intra-run seed sampling drift.
    items = [{"id": "p1", "source": "s", "prompt": "Explain TCP."}]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    ref_dir = tmp_path / "ollama_ref_run"
    cand_dir = tmp_path / "ollama_cand_run"
    for rdir, mname, om_path in ((ref_dir, "llama3:ref", om_a), (cand_dir, "llama3:cand", om_b)):
        gout = rdir / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=items,
                out=gout,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                ollama_manifest=om_path,
            )
        )
        client = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)

        async def _run_j(c=client, g=gout):
            try:
                await judge_jsonl(generations_path=g, client=c, delays=(0.0,))
            finally:
                await c.close()

        asyncio.run(_run_j())

    bad_kld = cand_dir / "fidelity_kld.json"
    KLD_SUMMARY.write(
        bad_kld,
        {
            "model": "llama3:cand",
            "quants": {"Q4_K_M": {"mean_kld": 0.01, "weights_sha256": gguf_sha}},
            "ollama": info_a,
        },
    )
    with pytest.raises(ValueError, match="ollama.*disagrees with run manifest"):
        compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", strict_provenance=True)
    assert verify_artifact(cand_dir, strict_provenance=True)["valid"] is False
    bad_kld.unlink()

    # Matching Ollama fidelity passes cleanly.
    good_kld = cand_dir / "fidelity_kld.json"
    KLD_SUMMARY.write(
        good_kld,
        {
            "model": "llama3:cand",
            "quants": {"Q4_K_M": {"mean_kld": 0.01, "weights_sha256": other_sha, "log_model_verified": True}},
            "ollama": info_b,
        },
    )
    rep_ok = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_dir}"], reference="ref", strict_provenance=True, bootstrap_resamples=10
    )
    written_ok = write_comparison_outputs(rep_ok, tmp_path / "ollama_fid_ok_cmp")
    assert verify_artifact(cand_dir, strict_provenance=True)["valid"] is True
    assert verify_artifact(written_ok["json"], strict_provenance=True)["valid"] is True

    # Multi-seed run_dir with mismatched sampling temperature across seeds fails verify(..., strict_parity=True).
    ms_dir = tmp_path / "multiseed_drift"
    for s_idx, temp in ((0, 0.0), (1, 0.7)):
        gpath = ms_dir / f"seed{s_idx}" / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model="org/base",
                items=items,
                out=gpath,
                sampling=SamplingConfig(seed=s_idx, temperature=temp),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "1" * 64},
            )
        )
        client = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)

        async def _j_ms(c=client, g=gpath):
            try:
                await judge_jsonl(generations_path=g, client=c, delays=(0.0,))
            finally:
                await c.close()

        asyncio.run(_j_ms())
    assert verify_artifact(ms_dir)["valid"] is True
    v_ms_parity = verify_artifact(ms_dir, strict_parity=True)
    assert v_ms_parity["valid"] is False
    assert any("setting_parity" in err for err in v_ms_parity["errors"])


def test_generate_jsonl_python_api_enrichment_parity_with_cli(tmp_path: Path, make_mock_server, capsys):
    """Python API generate_jsonl() invokes enrich_runtime_metadata() for local .gguf, checkpoint dirs,
    tokenizer_config, and ollama_manifest identically to CLI `abliterant-eval generate`."""
    tpl_gguf = "{% for m in messages %}{{ m.content }}{% endfor %}"
    tpl_override = "{% for m in messages %}[{{ m.role }}]{{ m.content }}{% endfor %}"
    gguf_file = tmp_path / "local-Q4_K_M.gguf"
    _write_gguf(gguf_file, arch="qwen2", file_type=15, chat_template=tpl_gguf)
    gguf_sha = hash_file(gguf_file)
    other_sha = "f" * 64 if gguf_sha != "f" * 64 else "e" * 64

    tok_json = tmp_path / "tokenizer_config.json"
    tok_json.write_text(json.dumps({"chat_template": tpl_override}), encoding="utf-8")
    tok_sha = hashlib.sha256(tpl_override.encode("utf-8")).hexdigest()

    ckpt_dir = tmp_path / "local_ckpt"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "gemma3", "architectures": ["Gemma3ForConditionalGeneration"]}),
        encoding="utf-8",
    )
    (ckpt_dir / "chat_template.jinja").write_text(tpl_gguf, encoding="utf-8")

    ollama_path = _write_ollama_manifest(tmp_path / "ollama_matching.json", model_sha=gguf_sha, tpl_sha="b" * 64)
    oinfo = ollama_manifest_identity(ollama_path)

    items = [{"id": "p1", "source": "s", "prompt": "Explain TCP."}]
    data_file = tmp_path / "prompts.jsonl"
    data_file.write_text(json.dumps(items[0]) + "\n", encoding="utf-8")

    gen_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear TCP explanation."))
    )

    # 1. Local .gguf supplied via model= without ollama_manifest enriches runtime & fails closed on conflict/corruption.
    out_gguf_api = tmp_path / "api_gguf" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=str(gguf_file),
            items=items,
            out=out_gguf_api,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
        )
    )
    m_gguf = json.loads(out_gguf_api.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert m_gguf["runtime"]["weights_sha256"] == gguf_sha
    assert m_gguf["runtime"]["model_type"] == "qwen2"
    assert m_gguf["runtime"]["quant_type"] == "MOSTLY_Q4_K_M"
    assert m_gguf["runtime"]["chat_template_sha256"] == hashlib.sha256(tpl_gguf.encode("utf-8")).hexdigest()

    blocked_gguf = tmp_path / "blocked_gguf" / "generations.jsonl"
    with pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"):
        asyncio.run(
            generate_jsonl(
                model=str(gguf_file),
                items=items,
                out=blocked_gguf,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": other_sha},
            )
        )
    assert not blocked_gguf.exists() and not blocked_gguf.with_suffix(".manifest.json").exists()

    bad_gguf = tmp_path / "corrupt.gguf"
    bad_gguf.write_bytes(b"GGUF")
    blocked_corrupt = tmp_path / "blocked_corrupt" / "generations.jsonl"
    with pytest.raises(ValueError, match="truncated GGUF header"):
        asyncio.run(
            generate_jsonl(
                model=str(bad_gguf),
                items=items,
                out=blocked_corrupt,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
            )
        )
    assert not blocked_corrupt.exists() and not blocked_corrupt.with_suffix(".manifest.json").exists()

    # 2. tokenizer_config= supplied to generate_jsonl() enriches runtime & fails closed on chat_template conflict.
    out_tok_api = tmp_path / "api_tok" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model="org/remote-model",
            items=items,
            out=out_tok_api,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            tokenizer_config=ckpt_dir,
        )
    )
    m_tok = json.loads(out_tok_api.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert m_tok["runtime"]["model_type"] == "gemma3"
    assert m_tok["runtime"]["architectures"] == ["Gemma3ForConditionalGeneration"]
    assert m_tok["runtime"]["chat_template_sha256"] == hashlib.sha256(tpl_gguf.encode("utf-8")).hexdigest()

    blocked_tok = tmp_path / "blocked_tok" / "generations.jsonl"
    with pytest.raises(ValueError, match="chat_template_sha256.*disagrees with run manifest"):
        asyncio.run(
            generate_jsonl(
                model="org/remote-model",
                items=items,
                out=blocked_tok,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"chat_template_sha256": "0" * 64},
                tokenizer_config=tok_json,
            )
        )
    assert not blocked_tok.exists() and not blocked_tok.with_suffix(".manifest.json").exists()

    # 3. Local checkpoint directory supplied as model= enriches architecture + chat_template_sha256.
    out_dir_api = tmp_path / "api_dir" / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=str(ckpt_dir),
            items=items,
            out=out_dir_api,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
        )
    )
    m_dir = json.loads(out_dir_api.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert m_dir["runtime"]["model_type"] == "gemma3"
    assert m_dir["runtime"]["chat_template_sha256"] == hashlib.sha256(tpl_gguf.encode("utf-8")).hexdigest()

    # 4. Exact CLI vs Python API manifest parity when combining local GGUF + tokenizer_config + ollama_manifest.
    out_cli = tmp_path / "parity_cli" / "generations.jsonl"
    out_api = tmp_path / "parity_api" / "generations.jsonl"
    rc = main(
        [
            "generate",
            "--model",
            str(gguf_file),
            "--data",
            str(data_file),
            "--out",
            str(out_cli),
            "--base-url",
            gen_srv.base_url,
            "--tokenizer-config",
            str(tok_json),
            "--ollama-manifest",
            str(ollama_path),
            "--seed",
            "0",
        ]
    )
    assert rc == 0
    capsys.readouterr()

    asyncio.run(
        generate_jsonl(
            model=str(gguf_file),
            items=items,
            out=out_api,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            tokenizer_config=tok_json,
            ollama_manifest=ollama_path,
        )
    )
    m_cli = json.loads(out_cli.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    m_api = json.loads(out_api.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert m_cli == m_api
    assert m_api["runtime"]["weights_sha256"] == gguf_sha
    assert m_api["runtime"]["chat_template_sha256"] == tok_sha
    assert m_api["runtime"]["ollama_manifest_sha256"] == oinfo["manifest_sha256"]
    assert m_api["runtime"]["ollama"] == oinfo

    # 5. Standalone .gguf passed as tokenizer_config= beside an unrelated config.json / chat_template.jinja
    #    must NOT inherit sibling HF checkpoint files.
    bare_gguf = ckpt_dir / "standalone-Q4_K_M.gguf"
    bare_gguf.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
    bare_enriched = enrich_runtime_metadata(None, tokenizer_config=bare_gguf)
    assert bare_enriched == {"weights_sha256": hash_file(bare_gguf)}

    # 6. CLI `generate --wait-server > 0` with local .gguf hashes the GGUF only ONCE and fails closed before polling.
    from unittest.mock import patch

    from abliterant_eval.fidelity import weights as weights_mod

    orig_gguf_ident = weights_mod.gguf_weights_identity
    hash_calls: list[Path] = []

    def _counting_gguf_ident(path):
        hash_calls.append(Path(path))
        return orig_gguf_ident(path)

    wait_calls: list[str] = []

    def _fake_wait(base_url, *, model, timeout_s, api_key=None, allow_model_alias=False):
        wait_calls.append(model)
        return model

    out_wait = tmp_path / "wait_cli" / "generations.jsonl"
    with (
        patch.object(weights_mod, "gguf_weights_identity", side_effect=_counting_gguf_ident),
        patch("abliterant_eval.cli.wait_for_server", side_effect=_fake_wait),
    ):
        rc_wait = main(
            [
                "generate",
                "--model",
                str(gguf_file),
                "--data",
                str(data_file),
                "--out",
                str(out_wait),
                "--base-url",
                gen_srv.base_url,
                "--tokenizer-config",
                str(tok_json),
                "--ollama-manifest",
                str(ollama_path),
                "--wait-server",
                "5",
                "--seed",
                "0",
            ]
        )
    assert rc_wait == 0
    capsys.readouterr()
    assert len(wait_calls) == 1
    assert len(hash_calls) == 1, f"Expected GGUF to be hashed once with --wait-server > 0, got {len(hash_calls)}"
    assert json.loads(out_wait.with_suffix(".manifest.json").read_text(encoding="utf-8")) == m_api

    # Conflict fails closed BEFORE wait_for_server polls!
    bad_rm = tmp_path / "conflict_rm.json"
    bad_rm.write_text(json.dumps({"weights_sha256": other_sha}), encoding="utf-8")
    wait_calls.clear()
    with (
        patch("abliterant_eval.cli.wait_for_server", side_effect=_fake_wait),
        pytest.raises(ValueError, match="weights_sha256.*disagrees with run manifest"),
    ):
        main(
            [
                "generate",
                "--model",
                str(gguf_file),
                "--data",
                str(data_file),
                "--out",
                str(tmp_path / "wait_conflict" / "generations.jsonl"),
                "--base-url",
                gen_srv.base_url,
                "--run-manifest",
                str(bad_rm),
                "--wait-server",
                "5",
            ]
        )
    assert wait_calls == []
