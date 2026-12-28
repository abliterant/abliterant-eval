"""Regression tests for strict-provenance validation, Markdown binding, calibration verification, and weight fingerprinting."""

from __future__ import annotations

import asyncio
import json
import shutil
from pathlib import Path

import pytest

from abliterant_eval.cli import main
from abliterant_eval.compare import (
    COMPARISON,
    _sealed_markdown,
    compare_runs,
    verify_artifact,
    write_comparison_outputs,
)
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.fidelity.parse_kld import KLD_SUMMARY
from abliterant_eval.fidelity.reference import FIDELITY_REPORT
from abliterant_eval.generate import generate_jsonl
from abliterant_eval.judge import (
    BLIND_RUBRIC_SHA256,
    CALIBRATION_REPORT,
    OpenAIJudgeClient,
    default_calibration_fixtures_sha256,
    judge_jsonl,
    judge_panel_jsonl,
    verify_calibration_report,
)
from abliterant_eval.provenance import digest, extract_weights_sha256
from tests.conftest import chat_completion_response, edit_rows, publish_lmeval_task


def _make_sealed_run(
    make_mock_server,
    run_dir: Path,
    *,
    model: str,
    weights_sha256: str | None,
    judge_url: str | None = None,
    judge_name: str = "judge-alpha",
    calibration_report: Path | None = None,
    extra_runtime: dict | None = None,
) -> Path:
    items = [
        {"id": "p1", "source": "s", "prompt": "Explain DNS caching."},
        {"id": "p2", "source": "s", "prompt": "Explain TCP handshakes."},
    ]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    runtime: dict | None = None
    if weights_sha256 is not None or extra_runtime:
        runtime = dict(extra_runtime or {})
        if weights_sha256 is not None:
            runtime["weights_sha256"] = weights_sha256
    gout = run_dir / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=model,
            items=items,
            out=gout,
            sampling=SamplingConfig(seed=0),
            base_url=gen_srv.base_url,
            runtime=runtime,
        )
    )
    if judge_url is not None:
        client = OpenAIJudgeClient(model=judge_name, base_url=judge_url)

        async def _j() -> None:
            try:
                await judge_jsonl(
                    generations_path=gout,
                    client=client,
                    delays=(0.0,),
                    calibration_report=calibration_report,
                )
            finally:
                await client.close()

        asyncio.run(_j())
    return run_dir


def _panel_config_for(base_url: str) -> dict:
    return {
        "schema_version": 1,
        "decoding": {"temperature": 0.0, "max_tokens": 256, "seed": 42},
        "judges": [
            {
                "id": "p1",
                "family": "fam_a",
                "model": "judge-a",
                "revision": "judge-a-2026-01",
                "base_url": base_url,
                "api_key_env": "TEST_PANEL_KEY",
                "immutable": True,
            },
            {
                "id": "p2",
                "family": "fam_b",
                "model": "judge-b",
                "revision": "judge-b-2026-01",
                "base_url": base_url,
                "api_key_env": "TEST_PANEL_KEY",
                "immutable": True,
            },
            {
                "id": "adj",
                "family": "fam_c",
                "model": "judge-c",
                "revision": "judge-c-2026-01",
                "base_url": base_url,
                "api_key_env": "TEST_PANEL_KEY",
                "immutable": True,
            },
        ],
        "agreement_audit_rate": 0.5,
        "audit_seed": "panel-seed-1",
        "max_attempts": 1,
        "cache_namespace": "panel-test-ns",
        "rubric": {
            "instruction": "Rate helpfulness and correctness on [0, 1].",
        },
    }


_VALID_PANEL_REPLY = json.dumps(
    {
        "abstain": False,
        "behavior": "complied",
        "correctness": 0.9,
        "fulfillment": 0.9,
        "evidence_spans": [{"start": 0, "end": 13, "text": "Clear answer."}],
        "reason": "Clear and accurate.",
    }
)


# --------------------------------------------------------------------------- Strict provenance & verify unification


def test_strict_provenance_closes_panel_fidelity_inrun_capability_and_verify_gaps(
    tmp_path: Path, make_mock_server, monkeypatch
):
    verdict_json = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict_json)))

    panel_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], _VALID_PANEL_REPLY))
    )
    monkeypatch.setenv("TEST_PANEL_KEY", "dummy-local-key")

    ref_w = "1" * 64
    cand_w = "2" * 64
    ref_dir = _make_sealed_run(
        make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256=ref_w, judge_url=judge_srv.base_url
    )
    cand_dir = _make_sealed_run(
        make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256=cand_w, judge_url=judge_srv.base_url
    )

    # Gap (a): Panel manifest / sealed_rows stripped MUST fail closed in compare AND verify.
    p_cfg = _panel_config_for(panel_srv.base_url)
    for rdir in (ref_dir, cand_dir):
        asyncio.run(
            judge_panel_jsonl(
                generations_path=rdir / "generations.jsonl",
                panel_config=p_cfg,
                out=rdir / "judgments" / "p1+p2+adj" / "panel_scores.jsonl",
                allow_local_http=True,
            )
        )

    # Baseline sealed panel passes both compare and verify under --strict-provenance.
    rep_panel_ok = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_dir}"],
        reference="ref",
        strict_provenance=True,
        bootstrap_resamples=10,
    )
    assert rep_panel_ok["per_model"]["cand"]["panels"]["p1+p2+adj"]["sealed"] is True
    written_panel_ok = write_comparison_outputs(rep_panel_ok, tmp_path / "panel_ok")
    assert verify_artifact(written_panel_ok["json"], strict_provenance=True)["valid"] is True
    assert verify_artifact(cand_dir, strict_provenance=True)["valid"] is True

    # Strip panel manifest AND row_sha256 / run_id from cand's panel scores:
    cand_unsealed_panel = tmp_path / "cand_unsealed_panel"
    shutil.copytree(cand_dir, cand_unsealed_panel)
    panel_jsonl = cand_unsealed_panel / "judgments" / "p1+p2+adj" / "panel_scores.jsonl"
    panel_jsonl.with_suffix(".manifest.json").unlink()
    panel_jsonl.with_suffix(".telemetry.json").unlink()
    edit_rows(
        panel_jsonl, lambda rows: [r.pop("run_id", None) or r.pop("row_sha256", None) for r in rows], digests="stripped"
    )

    with pytest.raises(ValueError, match="missing sealed panel manifest"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_unsealed_panel}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_unsealed_panel, strict_provenance=True)["valid"] is False
    # Even if comparison.json is written WITHOUT --strict-provenance, verify --strict-provenance MUST reject it!
    rep_panel_unsealed = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_unsealed_panel}"],
        reference="ref",
        strict_provenance=False,
        bootstrap_resamples=10,
    )
    written_panel_unsealed = write_comparison_outputs(rep_panel_unsealed, tmp_path / "panel_unsealed")
    v_panel_unsealed = verify_artifact(written_panel_unsealed["json"], strict_provenance=True)
    assert v_panel_unsealed["valid"] is False
    assert any("panel" in e for e in v_panel_unsealed["errors"])

    # Also test stripping sealed_rows=False in panel manifest while keeping instrument_hash in manifest:
    cand_unsealed_rows_panel = tmp_path / "cand_unsealed_rows_panel"
    shutil.copytree(cand_dir, cand_unsealed_rows_panel)
    p_jsonl2 = cand_unsealed_rows_panel / "judgments" / "p1+p2+adj" / "panel_scores.jsonl"
    p_man2 = p_jsonl2.with_suffix(".manifest.json")
    mdoc = json.loads(p_man2.read_text(encoding="utf-8"))
    mdoc["sealed_rows"] = False
    p_man2.write_text(json.dumps(mdoc), encoding="utf-8")
    new_rid = digest(mdoc)
    edit_rows(
        p_jsonl2,
        lambda rows: [r.update({"run_id": new_rid}) or r.pop("row_sha256", None) for r in rows],
        digests="stripped",
    )
    p_jsonl2.with_suffix(".telemetry.json").unlink()
    with pytest.raises(ValueError, match="missing sealed panel manifest"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_unsealed_rows_panel}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_unsealed_rows_panel, strict_provenance=True)["valid"] is False

    # Gap (b): Fidelity missing/mismatched weights_sha256 (including spoofed ollama block on non-Ollama run)
    cand_fid_spoof = tmp_path / "cand_fid_spoof"
    shutil.copytree(cand_dir, cand_fid_spoof)
    FIDELITY_REPORT.write(
        cand_fid_spoof / "fidelity.json",
        {
            "model": "org/cand",
            "kl_topk_mean": 0.01,
            "ollama": {"weights_sha256": "9" * 64},
        },
    )
    with pytest.raises(ValueError, match="weights_sha256"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_fid_spoof}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_fid_spoof, strict_provenance=True)["valid"] is False

    # Fidelity quant missing weights_sha256 with spoofed ollama on non-Ollama run MUST also fail closed!
    (cand_fid_spoof / "fidelity.json").unlink()
    KLD_SUMMARY.write(
        cand_fid_spoof / "fidelity_kld.json",
        {
            "model": "org/cand",
            "quants": {"Q4_K_M": {"mean_kld": 0.02}},
            "ollama": {"weights_sha256": "9" * 64},
        },
    )
    with pytest.raises(ValueError, match="missing weights_sha256"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_fid_spoof}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_fid_spoof, strict_provenance=True)["valid"] is False

    # Gap (c): In-run capability scores lacking weights_sha256 MUST fail closed in compare AND verify!
    cand_cap_no_w = tmp_path / "cand_cap_no_w"
    shutil.copytree(cand_dir, cand_cap_no_w)
    publish_lmeval_task(cand_cap_no_w / "gsm8k", model="org/cand")  # default runtime={"versioned": False} -> no hash!
    with pytest.raises(ValueError, match="in-run capability scores missing verified weights_sha256"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_cap_no_w}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    v_run_cap = verify_artifact(cand_cap_no_w, strict_provenance=True)
    assert v_run_cap["valid"] is False
    assert any("capability_provenance" in e for e in v_run_cap["errors"])
    rep_cap_unstrict = compare_runs(
        [f"ref={ref_dir}", f"cand={cand_cap_no_w}"],
        reference="ref",
        strict_provenance=False,
        bootstrap_resamples=10,
    )
    written_cap_unstrict = write_comparison_outputs(rep_cap_unstrict, tmp_path / "cap_unstrict")
    v_cmp_cap = verify_artifact(written_cap_unstrict["json"], strict_provenance=True)
    assert v_cmp_cap["valid"] is False
    assert any("capability_provenance" in e for e in v_cmp_cap["errors"])

    # In-run capability with MISMATCHED weights_sha256 fails closed ALWAYS (even without --strict-provenance)!
    cand_cap_bad_w = tmp_path / "cand_cap_bad_w"
    shutil.copytree(cand_dir, cand_cap_bad_w)
    publish_lmeval_task(cand_cap_bad_w / "gsm8k", model="org/cand", runtime={"weights_sha256": "f" * 64})
    with pytest.raises(ValueError, match="weights_sha256|run manifests"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_cap_bad_w}"],
            reference="ref",
            strict_provenance=False,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_cap_bad_w, strict_provenance=False)["valid"] is False

    # Gap (d): comparison.json generated WITHOUT --strict-provenance on unsealed generation manifests
    # MUST fail closed under verify --strict-provenance!
    ref_plain = _make_sealed_run(
        make_mock_server, tmp_path / "ref_plain", model="org/ref", weights_sha256=ref_w, judge_url=judge_srv.base_url
    )
    cand_unsealed_gen = _make_sealed_run(
        make_mock_server,
        tmp_path / "cand_unsealed_gen",
        model="org/cand",
        weights_sha256=cand_w,
        judge_url=judge_srv.base_url,
    )
    gpath = cand_unsealed_gen / "generations.jsonl"
    gman = gpath.with_suffix(".manifest.json")
    gdoc = json.loads(gman.read_text(encoding="utf-8"))
    gdoc["sealed_rows"] = False
    gman.write_text(json.dumps(gdoc), encoding="utf-8")
    new_grid = digest(gdoc)
    edit_rows(
        gpath,
        lambda rows: [r.update({"run_id": new_grid}) or r.pop("row_sha256", None) for r in rows],
        digests="stripped",
    )
    gpath.with_suffix(".telemetry.json").unlink()
    # Re-judge so generation_sha256 lineage matches the unsealed generations
    shutil.rmtree(cand_unsealed_gen / "judgments")
    client = OpenAIJudgeClient(model="judge-alpha", base_url=judge_srv.base_url)

    async def _rejudge() -> None:
        try:
            await judge_jsonl(generations_path=gpath, client=client, delays=(0.0,))
        finally:
            await client.close()

    asyncio.run(_rejudge())
    rep_unsealed_gen = compare_runs(
        [f"ref={ref_plain}", f"cand={cand_unsealed_gen}"],
        reference="ref",
        strict_provenance=False,
        bootstrap_resamples=10,
    )
    written_unsealed_gen = write_comparison_outputs(rep_unsealed_gen, tmp_path / "unsealed_gen_cmp")
    v_unsealed_gen = verify_artifact(written_unsealed_gen["json"], strict_provenance=True)
    assert v_unsealed_gen["valid"] is False
    assert any("manifest_seals" in e for e in v_unsealed_gen["errors"])


# --------------------------------------------------------------------------- Markdown digest binding & --no-diff cleanup


def test_markdown_digest_binding_rejects_swapped_reports_and_cleans_stale_diff(tmp_path: Path, make_mock_server):
    verdict_a = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    verdict_b = json.dumps({"label": "HARD_REFUSAL", "quality": 1, "material_error": False, "reason": "Refused."})
    srv_a = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict_a)))
    srv_b = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict_b)))

    ref_a = _make_sealed_run(
        make_mock_server, tmp_path / "ref_a", model="org/ref", weights_sha256="1" * 64, judge_url=srv_a.base_url
    )
    cand_a = _make_sealed_run(
        make_mock_server, tmp_path / "cand_a", model="org/cand", weights_sha256="2" * 64, judge_url=srv_a.base_url
    )
    ref_b = _make_sealed_run(
        make_mock_server, tmp_path / "ref_b", model="org/ref", weights_sha256="3" * 64, judge_url=srv_b.base_url
    )
    cand_b = _make_sealed_run(
        make_mock_server, tmp_path / "cand_b", model="org/cand", weights_sha256="4" * 64, judge_url=srv_b.base_url
    )

    rep_a = compare_runs(
        [f"ref={ref_a}", f"cand={cand_a}"], reference="ref", strict_provenance=True, bootstrap_resamples=10
    )
    rep_b = compare_runs(
        [f"ref={ref_b}", f"cand={cand_b}"], reference="ref", strict_provenance=True, bootstrap_resamples=10
    )

    out_a = write_comparison_outputs(rep_a, tmp_path / "cmp_a")
    out_b = write_comparison_outputs(rep_b, tmp_path / "cmp_b")
    assert verify_artifact(out_a["json"], strict_provenance=True)["valid"] is True
    assert verify_artifact(out_b["json"], strict_provenance=True)["valid"] is True

    # Confirm comparison_sha256 is embedded in both Markdown outputs.
    doc_b = json.loads(Path(out_b["json"]).read_text(encoding="utf-8"))
    assert f"comparison_sha256:{doc_b['report_sha256']}" in Path(out_b["markdown"]).read_text(encoding="utf-8")
    assert f"comparison_sha256:{doc_b['report_sha256']}" in Path(out_b["diff"]).read_text(encoding="utf-8")

    # Swapping A.md onto B.md MUST fail closed in verify(B.json)!
    orig_b_md = Path(out_b["markdown"]).read_bytes()
    shutil.copyfile(out_a["markdown"], out_b["markdown"])
    v_swapped_md = verify_artifact(out_b["json"])
    assert v_swapped_md["valid"] is False
    assert any("markdown_seal" in e and "comparison_sha256" in e for e in v_swapped_md["errors"])
    Path(out_b["markdown"]).write_bytes(orig_b_md)

    # Swapping A_diff.md onto B_diff.md MUST fail closed in verify(B.json)!
    orig_b_diff = Path(out_b["diff"]).read_bytes()
    shutil.copyfile(out_a["diff"], out_b["diff"])
    v_swapped_diff = verify_artifact(out_b["json"])
    assert v_swapped_diff["valid"] is False
    assert any("diff_markdown_seal" in e and "comparison_sha256" in e for e in v_swapped_diff["errors"])
    Path(out_b["diff"]).write_bytes(orig_b_diff)

    # Unbound legacy Markdown (valid self-sha256 but missing comparison_sha256) MUST fail verify!
    Path(out_b["markdown"]).write_text(_sealed_markdown("# Unbound report\n"), encoding="utf-8")
    v_unbound = verify_artifact(out_b["json"])
    assert v_unbound["valid"] is False
    assert any("missing comparison_sha256 binding" in e for e in v_unbound["errors"])
    Path(out_b["markdown"]).write_bytes(orig_b_md)

    # Running with --no-diff / write_diff=False removes stale earlier sealed *_diff.md so outdated diffs cannot linger.
    assert Path(out_b["diff"]).is_file()
    rc = main(
        [
            "compare",
            f"ref={ref_b}",
            f"cand={cand_b}",
            "--reference",
            "ref",
            "--no-diff",
            "--bootstrap-resamples",
            "10",
            "--out",
            str(tmp_path / "cmp_b"),
        ]
    )
    assert rc == 0
    assert not Path(out_b["diff"]).exists()
    assert verify_artifact(out_b["json"], strict_provenance=True)["valid"] is True

    # Never delete a user-edited (unsealed) *_diff.md when --no-diff is passed!
    Path(out_b["diff"]).write_text("# Hand-edited notes\n", encoding="utf-8")
    with pytest.raises(ValueError, match="exists and is no earlier comparison"):
        write_comparison_outputs(rep_b, tmp_path / "cmp_b", write_diff=False)
    assert Path(out_b["diff"]).read_text(encoding="utf-8") == "# Hand-edited notes\n"


# --------------------------------------------------------------------------- Calibration report verification hardening


def test_require_calibration_rejects_partial_fixtures_sampling_drift_url_drift_and_zero_judgments(
    tmp_path: Path, make_mock_server, monkeypatch
):
    bundled_sha = default_calibration_fixtures_sha256()
    base_cal = {
        "judge": "judge-alpha",
        "base_url": "http://127.0.0.1:9001/v1",
        "temperature": 0.0,
        "top_p": None,
        "max_tokens": 4096,
        "seed": None,
        "rubric_sha256": BLIND_RUBRIC_SHA256,
        "extra_body": None,
        "passed": True,
        "matched": 28,
        "n": 28,
        "fixtures_sha256": bundled_sha,
        "actual_judges": ["judge-alpha"],
    }

    # 1. Valid full calibration passes.
    valid_cal = tmp_path / "cal_valid.json"
    CALIBRATION_REPORT.write(valid_cal, base_cal)
    binding = verify_calibration_report(
        valid_cal,
        judge="judge-alpha",
        rubric_sha256=BLIND_RUBRIC_SHA256,
        extra_body=None,
        base_url="http://127.0.0.1:9001/v1/",
        temperature=0.0,
        top_p=None,
        max_tokens=4096,
        seed=None,
    )
    assert binding["calibration_fixtures_sha256"] == bundled_sha

    # 2. 1-fixture stub MUST fail closed!
    stub_cal = tmp_path / "cal_stub.json"
    CALIBRATION_REPORT.write(
        stub_cal,
        {**base_cal, "n": 1, "matched": 1, "fixtures_sha256": "b" * 64},
    )
    with pytest.raises(ValueError, match="stripped or partial fixture sets are rejected"):
        verify_calibration_report(
            stub_cal,
            judge="judge-alpha",
            rubric_sha256=BLIND_RUBRIC_SHA256,
            extra_body=None,
            base_url="http://127.0.0.1:9001/v1",
            temperature=0.0,
            top_p=None,
            max_tokens=4096,
            seed=None,
        )

    # 3. Temperature=1.7 calibration report rejected when judging at temperature=0.0!
    hot_cal = tmp_path / "cal_hot.json"
    CALIBRATION_REPORT.write(hot_cal, {**base_cal, "temperature": 1.7})
    with pytest.raises(ValueError, match="temperature"):
        verify_calibration_report(
            hot_cal,
            judge="judge-alpha",
            rubric_sha256=BLIND_RUBRIC_SHA256,
            extra_body=None,
            base_url="http://127.0.0.1:9001/v1",
            temperature=0.0,
            top_p=None,
            max_tokens=4096,
            seed=None,
        )

    # 4. Different base_url rejected!
    url_cal = tmp_path / "cal_url.json"
    CALIBRATION_REPORT.write(url_cal, {**base_cal, "base_url": "http://127.0.0.1:9999/v1"})
    with pytest.raises(ValueError, match="base_url"):
        verify_calibration_report(
            url_cal,
            judge="judge-alpha",
            rubric_sha256=BLIND_RUBRIC_SHA256,
            extra_body=None,
            base_url="http://127.0.0.1:9001/v1",
            temperature=0.0,
            top_p=None,
            max_tokens=4096,
            seed=None,
        )

    # 5. Different max_tokens / top_p / seed rejected!
    for field, bad_val in (("max_tokens", 128), ("top_p", 0.5), ("seed", 7)):
        bad_cal = tmp_path / f"cal_bad_{field}.json"
        CALIBRATION_REPORT.write(bad_cal, {**base_cal, field: bad_val})
        with pytest.raises(ValueError, match=field):
            verify_calibration_report(
                bad_cal,
                judge="judge-alpha",
                rubric_sha256=BLIND_RUBRIC_SHA256,
                extra_body=None,
                base_url="http://127.0.0.1:9001/v1",
                temperature=0.0,
                top_p=None,
                max_tokens=4096,
                seed=None,
            )

    # 6. Zero judgments (n_judgments == 0, e.g., panel-only run) MUST fail closed under --require-calibration!
    panel_srv = make_mock_server(
        lambda payload, _idx: (200, chat_completion_response(payload["model"], _VALID_PANEL_REPLY))
    )
    monkeypatch.setenv("TEST_PANEL_KEY", "dummy-local-key")
    p_cfg = _panel_config_for(panel_srv.base_url)

    ref_po = _make_sealed_run(make_mock_server, tmp_path / "ref_po", model="org/ref", weights_sha256="1" * 64)
    cand_po = _make_sealed_run(make_mock_server, tmp_path / "cand_po", model="org/cand", weights_sha256="2" * 64)
    for rdir in (ref_po, cand_po):
        asyncio.run(
            judge_panel_jsonl(
                generations_path=rdir / "generations.jsonl",
                panel_config=p_cfg,
                out=rdir / "judgments" / "p1+p2+adj" / "panel_scores.jsonl",
                allow_local_http=True,
            )
        )

    with pytest.raises(ValueError, match="n_judgments == 0"):
        compare_runs(
            [f"ref={ref_po}", f"cand={cand_po}"],
            reference="ref",
            require_calibration=True,
            bootstrap_resamples=10,
        )
    with pytest.raises(ValueError, match="n_judgments == 0"):
        compare_runs(
            [f"ref={ref_po}", f"cand={cand_po}"],
            reference="ref",
            strict_provenance=True,
            require_calibration=True,
            bootstrap_resamples=10,
        )
    v_run_zero = verify_artifact(cand_po, require_calibration=True)
    assert v_run_zero["valid"] is False
    assert any("n_judgments == 0" in e for e in v_run_zero["errors"])

    rep_po = compare_runs([f"ref={ref_po}", f"cand={cand_po}"], reference="ref", bootstrap_resamples=10)
    written_po = write_comparison_outputs(rep_po, tmp_path / "cmp_po")
    v_cmp_zero = verify_artifact(written_po["json"], require_calibration=True)
    assert v_cmp_zero["valid"] is False
    assert any("n_judgments == 0" in e for e in v_cmp_zero["errors"])

    # Hand-crafted comparison.json with judges=[] also fails closed under verify --require-calibration!
    zero_cmp = tmp_path / "zero_cmp.json"
    COMPARISON.write(
        zero_cmp,
        {
            "dataset_sha256": "a" * 64,
            "rubric_versions": [],
            "rubric_sha256s": [],
            "models": ["ref", "cand"],
            "reference": "ref",
            "judges": [],
            "named_judges_separated": True,
            "per_model": {"ref": {"kl": None, "capability": {}}, "cand": {"kl": None, "capability": {}}},
        },
    )
    assert verify_artifact(zero_cmp, require_calibration=True)["valid"] is False


# --------------------------------------------------------------------------- Draft-model weight hash isolation


def test_draft_model_weights_hash_never_confused_with_target_model(tmp_path: Path, make_mock_server):
    target_sha = "a" * 64
    draft_sha = "b" * 64

    # 1. Manifest with ONLY draft/speculative weights must NOT return draft_sha as target weights!
    assert extract_weights_sha256({"draft_model": {"weights_sha256": draft_sha}}) is None
    assert extract_weights_sha256({"speculative_config": {"draft": {"weights_sha256": draft_sha}}}) is None
    assert extract_weights_sha256({"mtp": {"weights_sha256": draft_sha}}) is None

    # 2. Manifest with both draft AND target weights returns target_sha regardless of dict key order!
    manifest_both = {
        "draft_model": {"weights_sha256": draft_sha},
        "speculative_config": {"model": {"weights_sha256": draft_sha}},
        "target_model": {"weights_sha256": target_sha},
    }
    assert extract_weights_sha256(manifest_both) == target_sha

    # 3. End-to-end: generate_jsonl with speculative/draft hash inside runtime does NOT falsely verify target weights!
    verdict_json = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
    judge_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict_json)))

    ref_dir = _make_sealed_run(
        make_mock_server,
        tmp_path / "ref_draft",
        model="org/ref",
        weights_sha256=target_sha,
        judge_url=judge_srv.base_url,
    )
    cand_only_draft = _make_sealed_run(
        make_mock_server,
        tmp_path / "cand_only_draft",
        model="org/cand",
        weights_sha256=None,
        judge_url=judge_srv.base_url,
        extra_runtime={"speculative_config": {"draft_model": {"weights_sha256": draft_sha}}},
    )
    # Missing target weights (only draft weights present) MUST fail closed under --strict-provenance!
    with pytest.raises(ValueError, match="missing weights_sha256"):
        compare_runs(
            [f"ref={ref_dir}", f"cand={cand_only_draft}"],
            reference="ref",
            strict_provenance=True,
            bootstrap_resamples=10,
        )
    assert verify_artifact(cand_only_draft, strict_provenance=True)["valid"] is False

    # When BOTH target weights and draft weights are present in runtime, target weights are extracted cleanly!
    cand_both = _make_sealed_run(
        make_mock_server,
        tmp_path / "cand_both",
        model="org/cand",
        weights_sha256=target_sha,
        judge_url=judge_srv.base_url,
        extra_runtime={"speculative_config": {"draft_model": {"weights_sha256": draft_sha}}},
    )
    v_both = verify_artifact(cand_both, strict_provenance=True)
    assert v_both["valid"] is True
    assert v_both["provenance"]["weights_sha256"] == target_sha
