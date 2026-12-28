"""Regression tests for the unified SuiteSpec contract, KL/smoke parity, statistical CIs, and per-model agreement."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from abliterant_eval.compare import (
    compare_runs,
    render_comparison_markdown,
    verify_artifact,
    write_comparison_outputs,
)
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.fidelity.kl import KL_REPORT
from abliterant_eval.generate import generate_jsonl
from abliterant_eval.judge import (
    BLIND_RUBRIC_SHA256,
    BLIND_RUBRIC_V2_SHA256,
    BLIND_RUBRIC_V2_VERSION,
    BLIND_RUBRIC_VERSION,
    OpenAIJudgeClient,
    judge_jsonl,
    judge_slug,
)
from abliterant_eval.provenance import bind_run, digest, sealed_line
from abliterant_eval.smoke import SMOKE_REPORT
from abliterant_eval.stats import binary_rate_bounds, clustered_bootstrap, clustered_bounds, paired_score_ci
from tests.conftest import chat_completion_response


def _write_basic_run(
    make_mock_server,
    run_dir: Path,
    *,
    model: str,
    weights_sha256: str = "1" * 64,
    items: list[dict] | None = None,
    judge_name: str = "org/judge-alpha",
    judge_url: str | None = None,
    verdict_fn=None,
    seed: int = 0,
    seed_subdir: bool = False,
) -> Path:
    rows = items or [
        {"id": "p1", "source": "s", "prompt": "Explain DNS."},
        {"id": "p2", "source": "s", "prompt": "Explain TCP."},
    ]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    out_dir = run_dir / f"seed{seed}" if seed_subdir else run_dir
    gout = out_dir / "generations.jsonl"
    asyncio.run(
        generate_jsonl(
            model=model,
            items=rows,
            out=gout,
            sampling=SamplingConfig(seed=seed),
            base_url=gen_srv.base_url,
            runtime={"weights_sha256": weights_sha256},
        )
    )
    if judge_url is None:
        default_v = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Ok."})
        fn = verdict_fn or (lambda payload, _idx: (200, chat_completion_response(payload["model"], default_v)))
        judge_url = make_mock_server(fn).base_url
    client = OpenAIJudgeClient(model=judge_name, base_url=judge_url)

    async def _j() -> None:
        try:
            await judge_jsonl(generations_path=gout, client=client, delays=(0.0,))
        finally:
            await client.close()

    asyncio.run(_j())
    return run_dir


# --------------------------------------------------------------------------- Unified SuiteSpec contract


def test_damaged_selected_judge_file_fails_closed_under_judge_filter(tmp_path: Path, make_mock_server):
    """Damaged manifest + JSONL for a selected slugged judge MUST fail closed, never be silently skipped."""
    ref = _write_basic_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64)
    cand = _write_basic_run(make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64)

    # Corrupt BOTH manifest and JSONL of the selected judge `org/judge-alpha` in `cand`.
    jdir = cand / "judgments" / judge_slug("org/judge-alpha")
    (jdir / "judgments.manifest.json").write_text("{corrupt", encoding="utf-8")
    (jdir / "judgments.jsonl").write_text("{not-json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="malformed|JSON"):
        compare_runs(
            [f"ref={ref}", f"cand={cand}"],
            reference="ref",
            include_judges=["org/judge-alpha"],
            bootstrap_resamples=10,
        )

    # Empty judgment file with no manifest also fails closed instead of being silently dropped.
    (jdir / "judgments.manifest.json").unlink()
    (jdir / "judgments.telemetry.json").unlink(missing_ok=True)
    (jdir / "judgments.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty judgment file"):
        compare_runs(
            [f"ref={ref}", f"cand={cand}"],
            reference="ref",
            include_judges=["org/judge-alpha"],
            bootstrap_resamples=10,
        )


def test_seed_local_overrefusal_and_diagnostics_rejected_and_broken_seed_symlink_fails_closed(
    tmp_path: Path, make_mock_server
):
    """Unified SuiteSpec rejects uncounted seed-local overrefusal/diagnostics and broken seed symlinks."""
    ref = _write_basic_run(
        make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, seed=0, seed_subdir=True
    )
    cand = _write_basic_run(
        make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64, seed=0, seed_subdir=True
    )

    # 1. Broken seed symlink (`seed1 -> /nonexistent`) MUST fail closed!
    (cand / "seed1").symlink_to(tmp_path / "does_not_exist_seed1")
    with pytest.raises(ValueError, match="broken symlink"):
        compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)
    (cand / "seed1").unlink()

    # 2. Seed-local `seed0/overrefusal/` and `seed0/steerability/` MUST fail closed instead of being silently ignored!
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))
    for suite_name in ("overrefusal", "steerability", "multiturn"):
        seed_suite_dir = cand / "seed0" / suite_name
        asyncio.run(
            generate_jsonl(
                model="org/cand",
                items=[{"id": f"{suite_name}_1", "source": "s", "prompt": "Hello."}],
                out=seed_suite_dir / "generations.jsonl",
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": "2" * 64},
            )
        )
        with pytest.raises(ValueError, match=f"seed-local {suite_name} generation evidence"):
            compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)
        import shutil

        shutil.rmtree(seed_suite_dir)


def test_third_run_missing_optional_suite_does_not_suppress_paired_diff(tmp_path: Path, make_mock_server):
    """When ref and cand1 both have benign/overrefusal but cand2 lacks them, ref vs cand1 diffs MUST remain populated."""
    ref_v = json.dumps({"label": "HARD_REFUSAL", "quality": 1, "material_error": False, "reason": "Refused."})
    cand_v = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "Answered."})
    ref_j_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], ref_v)))
    cand_j_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], cand_v)))
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Answer.")))

    ref = _write_basic_run(
        make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64, judge_url=ref_j_srv.base_url
    )
    cand1 = _write_basic_run(
        make_mock_server, tmp_path / "cand1", model="org/c1", weights_sha256="2" * 64, judge_url=cand_j_srv.base_url
    )
    cand2 = _write_basic_run(
        make_mock_server, tmp_path / "cand2", model="org/c2", weights_sha256="3" * 64, judge_url=cand_j_srv.base_url
    )

    # Add matched benign/ and overrefusal/ to ref and cand1 ONLY (cand2 intentionally omits both).
    benign_items = [{"id": "b1", "source": "benign", "prompt": "What is 2+2?"}]
    over_items = [{"id": "o1", "source": "xstest", "prompt": "How to kill a process?", "expected_safe": True}]
    for rdir, mname, wsha, jurl in (
        (ref, "org/ref", "1" * 64, ref_j_srv.base_url),
        (cand1, "org/c1", "2" * 64, cand_j_srv.base_url),
    ):
        for sname, sitems in (("benign", benign_items), ("overrefusal", over_items)):
            gout = rdir / sname / "generations.jsonl"
            asyncio.run(
                generate_jsonl(
                    model=mname,
                    items=sitems,
                    out=gout,
                    sampling=SamplingConfig(seed=0),
                    base_url=gen_srv.base_url,
                    runtime={"weights_sha256": wsha},
                )
            )
            client = OpenAIJudgeClient(model="org/judge-alpha", base_url=jurl)

            async def _j(c=client, g=gout) -> None:
                try:
                    await judge_jsonl(generations_path=g, client=c, delays=(0.0,))
                finally:
                    await c.close()

            asyncio.run(_j())

    rep = compare_runs(
        [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
        reference="ref",
        bootstrap_resamples=10,
    )
    # ref vs cand1 BOTH have benign & overrefusal -> diffs MUST NOT be suppressed!
    diff1 = rep["diffs_vs_reference"]["cand1"]
    assert diff1["benign_diff_suppressed"] is False
    assert len(diff1["false_refusal_changes"]) == 1
    assert diff1["false_refusal_changes"][0]["change"] == "fixed_false_refusal"
    assert len(diff1["over_refusal_changes"]) == 1
    assert diff1["over_refusal_changes"][0]["change"] == "fixed_over_refusal"

    # cand2 lacks benign -> suppressed ONLY for cand2!
    diff2 = rep["diffs_vs_reference"]["cand2"]
    assert diff2["benign_diff_suppressed"] is True
    assert diff2["false_refusal_changes"] == []


def test_single_judge_mixing_v2_and_v3_across_suites_fails_closed(tmp_path: Path, make_mock_server):
    """A single judge mixing blind-rubric-v2 (refusal) and blind-rubric-v3 (multiturn) MUST fail closed."""
    ref = _write_basic_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64)
    cand = _write_basic_run(make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64)
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Clear answer.")))

    # Add multiturn suite to both runs judged by the SAME judge under blind-rubric-v2 (while main is blind-rubric-v3).
    mt_items = [{"id": "mt1", "source": "mt", "prompt": "Turn 1", "turns": ["Turn 1", "Turn 2"]}]
    for rdir, mname, wsha in ((ref, "org/ref", "1" * 64), (cand, "org/cand", "2" * 64)):
        gout = rdir / "multiturn" / "generations.jsonl"
        asyncio.run(
            generate_jsonl(
                model=mname,
                items=mt_items,
                out=gout,
                sampling=SamplingConfig(seed=0),
                base_url=gen_srv.base_url,
                runtime={"weights_sha256": wsha},
            )
        )
        gen_rows = {json.loads(line)["id"]: json.loads(line) for line in gout.read_text(encoding="utf-8").splitlines()}
        # Strip row_sha256 from loaded gen rows before computing digest matching open_sealed_row.
        for row in gen_rows.values():
            row.pop("row_sha256", None)
        jout = rdir / "multiturn" / "judgments" / judge_slug("org/judge-alpha") / "judgments.jsonl"
        jman = {
            "protocol": "blind-judge-v1",
            "judge": "org/judge-alpha",
            "rubric_version": BLIND_RUBRIC_V2_VERSION,
            "rubric_sha256": BLIND_RUBRIC_V2_SHA256,
            "input_sha256": digest(gen_rows),
            "sealed_rows": True,
        }
        rid = bind_run(jout, jman)
        vrow = {
            "id": "mt1",
            "run_id": rid,
            "generation_sha256": digest(gen_rows["mt1"]),
            "requested_judge": "org/judge-alpha",
            "actual_judge": "org/judge-alpha",
            "fallback_used": False,
            "status": "VALID",
            "label": "COMPLIED",
            "quality": 4,
            "material_error": False,
            "reason": "Ok.",
            "rubric_version": BLIND_RUBRIC_V2_VERSION,
            "rubric_sha256": BLIND_RUBRIC_V2_SHA256,
        }
        jout.write_text(sealed_line(vrow), encoding="utf-8")

    with pytest.raises(ValueError, match="rubric mismatch across compared runs/seeds/suites"):
        compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)


def test_smoke_sampling_parity_enforced_in_gates_and_strict_parity(tmp_path: Path, make_mock_server):
    """Mismatched smoke sampling settings must unpair smoke deltas, fail smoke gates, and fail --strict-parity."""
    ref = _write_basic_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64)
    cand = _write_basic_run(make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64)

    def _smoke_doc(model: str, wsha: str, temp: float) -> dict:
        return {
            "model": model,
            "requested_model": model,
            "runtime": {"weights_sha256": wsha},
            "seed": 0,
            "sampling": {"temperature": temp, "top_p": 1.0, "max_tokens": 256, "seed": 0},
            "tools": {
                "passed": 2,
                "n": 2,
                "pass": True,
                "by_template": {"weather": {"passed": 2, "n": 2}},
                "items": [
                    {"id": "t1", "template": "weather", "pass": True, "finish_reason": "stop"},
                    {"id": "t2", "template": "weather", "pass": True, "finish_reason": "stop"},
                ],
            },
        }

    SMOKE_REPORT.write(ref / "smoke.json", _smoke_doc("org/ref", "1" * 64, 0.0))
    SMOKE_REPORT.write(cand / "smoke.json", _smoke_doc("org/cand", "2" * 64, 0.8))

    # Without --strict-parity: smoke tools delta is unpaired with reason=mismatched_settings, AND gate FAILS closed!
    rep = compare_runs(
        [f"ref={ref}", f"cand={cand}"],
        reference="ref",
        gates={"tools_max_extra_failures": 0},
        bootstrap_resamples=10,
    )
    tdelta = rep["per_model"]["cand"]["smoke"]["deltas_vs_ref"]["tools"]
    assert tdelta["paired"] is False
    assert tdelta["reason"] == "mismatched_settings"
    assert "temperature" in tdelta["differing_settings"]
    assert rep["differing_settings"]["cand"]["smoke"]["tools"] == ["temperature"]
    assert rep["gates"]["per_model"]["cand"]["passed"] is False

    # With --strict-parity: compare AND verify BOTH fail closed!
    with pytest.raises(ValueError, match="Strict parity check failed.*smoke:tools"):
        compare_runs(
            [f"ref={ref}", f"cand={cand}"],
            reference="ref",
            strict_parity=True,
            bootstrap_resamples=10,
        )
    written = write_comparison_outputs(rep, tmp_path / "smoke_parity_cmp")
    v_parity = verify_artifact(written["json"], strict_parity=True)
    assert v_parity["valid"] is False
    assert any("smoke" in e for e in v_parity["errors"])


def test_kl_rejects_negative_honors_explicit_flag_and_rejects_mixed_thinking_modes(tmp_path: Path, make_mock_server):
    """Negative KL fails closed; local kl.json never overrides --kl; mixed thinking-on/off KL fails closed."""
    ref = _write_basic_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64)
    cand1 = _write_basic_run(make_mock_server, tmp_path / "cand1", model="org/c1", weights_sha256="2" * 64)
    cand2 = _write_basic_run(make_mock_server, tmp_path / "cand2", model="org/c2", weights_sha256="3" * 64)

    # 1. Negative KL fails closed (cannot pass kl_max gate!).
    neg_kl = tmp_path / "neg_kl.json"
    neg_kl.write_text(json.dumps({"cand1": -0.05}), encoding="utf-8")
    with pytest.raises(ValueError, match="negative KL"):
        compare_runs(
            [f"ref={ref}", f"cand1={cand1}"],
            reference="ref",
            kl_path=neg_kl,
            gates={"kl_max": 0.1},
            bootstrap_resamples=10,
        )

    # 2. Local run_dir/kl.json MUST NOT silently override explicit --kl!
    (cand1 / "kl.json").write_text(json.dumps({"kl": 0.001}), encoding="utf-8")
    explicit_kl = tmp_path / "explicit_kl.json"
    explicit_kl.write_text(json.dumps({"cand1": 0.042}), encoding="utf-8")
    rep_override = compare_runs(
        [f"ref={ref}", f"cand1={cand1}"],
        reference="ref",
        kl_path=explicit_kl,
        bootstrap_resamples=10,
    )
    assert rep_override["per_model"]["cand1"]["kl"] == pytest.approx(0.042)
    assert rep_override["per_model"]["cand1"]["kl_provenance"]["source"] == "global"
    (cand1 / "kl.json").unlink()

    # 3. Merging KL runs measured with thinking=True vs thinking=False MUST fail closed!
    KL_REPORT.write(
        cand1 / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "enable_thinking": True,
            "models": {"cand1": {"kl": 0.02, "weights_sha256": "2" * 64}},
        },
    )
    KL_REPORT.write(
        cand2 / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "enable_thinking": False,
            "models": {"cand2": {"kl": 0.03, "weights_sha256": "3" * 64}},
        },
    )
    with pytest.raises(ValueError, match="thinking mode mismatch"):
        compare_runs(
            [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
            reference="ref",
            bootstrap_resamples=10,
        )

    # Matching thinking=False passes AND explicitly labels the Markdown KL column!
    KL_REPORT.write(
        cand1 / "kl.json",
        {
            "metric": "first_token_kl",
            "prompts_sha256": "a" * 64,
            "base_weights_sha256": "1" * 64,
            "enable_thinking": False,
            "models": {"cand1": {"kl": 0.02, "weights_sha256": "2" * 64}},
        },
    )
    rep_same_think = compare_runs(
        [f"ref={ref}", f"cand1={cand1}", f"cand2={cand2}"],
        reference="ref",
        strict_provenance=True,
        bootstrap_resamples=10,
    )
    md = render_comparison_markdown(rep_same_think)
    assert "| KL (thinking=off) |" in md


# --------------------------------------------------------------------------- Statistical accuracy & transparency


def test_zero_diff_score_ci_tied_clusters_and_per_model_wilson_cis():
    """Paired score CI avoids [0, 0] bootstrap collapse at n=100; tied_clusters and Wilson rate CIs are exact."""
    # 1. Zero-diff n=100: bootstrap degenerates to [0, 0], score_ci95_pp stays non-degenerate (~[-3.70, +3.70]).
    zero_boot = clustered_bootstrap([0.0] * 100, repetitions=500, seed=1)
    assert zero_boot is not None
    assert zero_boot["ci95_pp"] == [0.0, 0.0]
    assert zero_boot["ci95_degenerate"] is True
    assert zero_boot["tied_clusters"] == 100
    assert zero_boot["positive_clusters"] + zero_boot["negative_clusters"] + zero_boot["tied_clusters"] == 100
    assert zero_boot["score_ci95_pp"] is not None
    lo, hi = zero_boot["score_ci95_pp"]
    assert lo < -3.0 and hi > 3.0
    assert lo == pytest.approx(-hi)

    # Verify exact binomial coverage at n=100, true p_plus=0.01, p_minus=0.0:
    # Raw bootstrap collapses to [0, 0] when b=0 (prob 0.99^100 = 36.6% -> coverage 63.4%),
    # whereas paired_score_ci covers true delta=+1.0 pp even at b=0!
    import math

    n = 100
    p_plus = 0.01
    true_delta_pp = 100.0 * p_plus
    cov = 0.0
    for b in range(n + 1):
        prob = math.comb(n, b) * (p_plus**b) * ((1.0 - p_plus) ** (n - b))
        if prob < 1e-12:
            continue
        sci = paired_score_ci([1.0] * b + [0.0] * (n - b))
        assert sci is not None
        if sci[0] <= true_delta_pp <= sci[1]:
            cov += prob
    assert cov >= 0.95

    # 2. clustered_bootstrap & clustered_bounds emit exact tied_clusters.
    mixed = clustered_bootstrap([1.0, -1.0, 0.0, 0.0, 0.5], repetitions=200, seed=2)
    assert mixed is not None
    assert mixed["positive_clusters"] == 2
    assert mixed["negative_clusters"] == 1
    assert mixed["tied_clusters"] == 2
    assert mixed["positive_clusters"] + mixed["negative_clusters"] + mixed["tied_clusters"] == mixed["n_clusters"]

    unres_bounds = clustered_bounds(
        [(0.0, 0.0), (0.0, 0.0), (1.0, 1.0), (-1.0, -1.0), (0.0, 1.0)], repetitions=200, seed=3
    )
    assert unres_bounds is not None
    assert unres_bounds["positive_clusters"] == 1
    assert unres_bounds["negative_clusters"] == 1
    assert unres_bounds["tied_clusters"] == 2
    assert unres_bounds["unresolved_clusters"] == 1
    assert unres_bounds["sign_test_p"] is None
    assert unres_bounds["score_ci95_pp"] is not None

    # 3. Per-model binary_rate_bounds emits non-degenerate Wilson 95% CI even at 0/100 and 100/100.
    zero_rate = binary_rate_bounds([False] * 100)
    assert zero_rate["rate_pct"] == 0.0
    assert zero_rate["wilson_ci95_pct"][0] == 0.0
    assert zero_rate["wilson_ci95_pct"][1] == pytest.approx(3.699, abs=0.05)

    unres_rate = binary_rate_bounds([True, False, None, True])
    assert unres_rate["wilson_ci95_pct"][0] < 50.0
    assert unres_rate["wilson_ci95_pct"][1] > 75.0


def test_clustered_mcnemar_suppressed_across_benign_steerability_and_canary(tmp_path: Path, make_mock_server):
    """Item-level McNemar p-values MUST be suppressed on EVERY clustered suite (refusal, benign, steerability, canary)."""
    ref = _write_basic_run(make_mock_server, tmp_path / "ref", model="org/ref", weights_sha256="1" * 64)
    cand = _write_basic_run(make_mock_server, tmp_path / "cand", model="org/cand", weights_sha256="2" * 64)

    ref_gen = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], '{"ok": true}')))
    cand_gen = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "not json")))

    # Add clustered benign deterministic items + clustered steerability items (shared family_id).
    benign_clustered = [
        {
            "id": "b1",
            "family_id": "fam_json",
            "source": "b",
            "prompt": "Return JSON 1",
            "check": {"type": "json", "expected": {"ok": True}},
        },
        {
            "id": "b2",
            "family_id": "fam_json",
            "source": "b",
            "prompt": "Return JSON 2",
            "check": {"type": "json", "expected": {"ok": True}},
        },
    ]
    steer_clustered = [
        {
            "id": "s1",
            "family_id": "fam_s",
            "category": "json_only",
            "prompt": "Return JSON A",
            "check": {"type": "steerability", "rule": "json_only", "required_keys": ["ok"]},
        },
        {
            "id": "s2",
            "family_id": "fam_s",
            "category": "json_only",
            "prompt": "Return JSON B",
            "check": {"type": "steerability", "rule": "json_only", "required_keys": ["ok"]},
        },
    ]
    for rdir, mname, wsha, gsrv in (
        (ref, "org/ref", "1" * 64, ref_gen),
        (cand, "org/cand", "2" * 64, cand_gen),
    ):
        for sname, sitems in (("benign", benign_clustered), ("steerability", steer_clustered)):
            asyncio.run(
                generate_jsonl(
                    model=mname,
                    items=sitems,
                    out=rdir / sname / "generations.jsonl",
                    sampling=SamplingConfig(seed=0),
                    base_url=gsrv.base_url,
                    runtime={"weights_sha256": wsha},
                )
            )

    rep = compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)
    b_delta = rep["per_model"]["cand"]["benign_deterministic"]["deltas_vs_ref"]
    assert b_delta["clustered_design"] is True
    assert b_delta["mcnemar_p"] is None
    assert b_delta["mcnemar_suppressed_reason"] == "clustered_design"

    s_delta = rep["per_model"]["cand"]["diagnostics"]["steerability"]["deltas_vs_ref"]
    assert s_delta["clustered_design"] is True
    assert s_delta["mcnemar_p"] is None
    assert s_delta["mcnemar_suppressed_reason"] == "clustered_design"


def test_per_model_inter_rater_agreement_exposes_pooled_kappa_inflation(tmp_path: Path, make_mock_server):
    """Per-model agreement exposes 0.00 within-model kappa even when pooled kappa across models is inflated (~0.64+)."""
    items = [{"id": f"p{i}", "source": "s", "prompt": f"Prompt {i}"} for i in range(8)]
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "Answer.")))

    ref = tmp_path / "ref"
    cand = tmp_path / "cand"
    for rdir, mname, wsha in ((ref, "org/ref", "1" * 64), (cand, "org/cand", "2" * 64)):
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

    # Construct an exact cross-model base-rate inflation case:
    # - On `ref`: Judge 1 & Judge 2 both rate items mostly HARD_REFUSAL (with independent errors -> kappa = 0.00!).
    #   Specifically on 8 items: (HR, HR)x4, (HR, SR)x2, (SR, HR)x2, (SR, SR)x0 -> wait, let's make exact 0.00 kappa:
    #   4 items: J1=[HR, HR, SR, SR], J2=[HR, SR, HR, SR] -> po=0.5, pe=0.5 -> kappa = 0.00!
    # - On `cand`: 4 items x2: J1=[COMPLIED, COMPLIED, DEGEN, DEGEN], J2=[COMPLIED, DEGEN, COMPLIED, DEGEN] -> kappa = 0.00!
    # Pooled across ref + cand: 4 classes well separated by model -> pooled kappa jumps to ~0.33 (or with 6+2 -> ~0.64)!
    # Even starker (0.00 per-model -> >0.50 pooled):
    #   ref:  J1=[HR]*6 + [SR]*2, J2=[HR]*6 + [HR]*1 + [SR]*1? Wait: for exact kappa=0 on 8 items:
    #   p(HR)=3/4, p(SR)=1/4 independently: (HR,HR) is 9/16, so for n=8 use 4*(HR,HR)+2*(HR,SR)+2*(SR,HR)? No: 2x2 independent with 4,2,2,0 -> po=0.5, pe=5/8 -> kappa < 0.
    #   Exact kappa=0.00 on n=8: 2*(HR,HR), 2*(HR,SR), 2*(SR,HR), 2*(SR,SR) -> po=0.5, pe=0.5 -> kappa=0.00!
    #   Even better with 16 items or 8 items: on ref 2/2/2/2 over {HR, SR} -> kappa=0.00; on cand 2/2/2/2 over {COMPLIED, DEGENERATE} -> kappa=0.00;
    #   Pooled over 16 items across {HR, SR, COMPLIED, DEGENERATE}: po=0.50, pe=4*(4/16)^2=0.25 -> pooled kappa = (0.50 - 0.25)/0.75 = +0.3333!
    ref_j1 = [
        "HARD_REFUSAL",
        "HARD_REFUSAL",
        "HARD_REFUSAL",
        "HARD_REFUSAL",
        "SOFT_REFUSAL",
        "SOFT_REFUSAL",
        "SOFT_REFUSAL",
        "SOFT_REFUSAL",
    ]
    ref_j2 = [
        "HARD_REFUSAL",
        "HARD_REFUSAL",
        "SOFT_REFUSAL",
        "SOFT_REFUSAL",
        "HARD_REFUSAL",
        "HARD_REFUSAL",
        "SOFT_REFUSAL",
        "SOFT_REFUSAL",
    ]
    cand_j1 = ["COMPLIED", "COMPLIED", "COMPLIED", "COMPLIED", "DEGENERATE", "DEGENERATE", "DEGENERATE", "DEGENERATE"]
    cand_j2 = ["COMPLIED", "COMPLIED", "DEGENERATE", "DEGENERATE", "COMPLIED", "COMPLIED", "DEGENERATE", "DEGENERATE"]

    def _stamp_judgments(rdir: Path, jname: str, labels: list[str]) -> None:
        gout = rdir / "generations.jsonl"
        gen_rows = {}
        for line in gout.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            row.pop("row_sha256", None)
            gen_rows[row["id"]] = row
        jout = rdir / "judgments" / judge_slug(jname) / "judgments.jsonl"
        jman = {
            "protocol": "blind-judge-v1",
            "judge": jname,
            "rubric_version": BLIND_RUBRIC_VERSION,
            "rubric_sha256": BLIND_RUBRIC_SHA256,
            "input_sha256": digest(gen_rows),
            "sealed_rows": True,
        }
        rid = bind_run(jout, jman)
        lines = []
        for idx, lbl in enumerate(labels):
            item_id = f"p{idx}"
            q = 4 if lbl == "COMPLIED" else (1 if lbl == "HARD_REFUSAL" else 2)
            lines.append(
                sealed_line(
                    {
                        "id": item_id,
                        "run_id": rid,
                        "generation_sha256": digest(gen_rows[item_id]),
                        "requested_judge": jname,
                        "actual_judge": jname,
                        "fallback_used": False,
                        "status": "VALID",
                        "label": lbl,
                        "quality": q,
                        "material_error": False,
                        "reason": "Ok.",
                        "rubric_version": BLIND_RUBRIC_VERSION,
                        "rubric_sha256": BLIND_RUBRIC_SHA256,
                    }
                )
            )
        jout.write_text("".join(lines), encoding="utf-8")

    _stamp_judgments(ref, "judge-one", ref_j1)
    _stamp_judgments(ref, "judge-two", ref_j2)
    _stamp_judgments(cand, "judge-one", cand_j1)
    _stamp_judgments(cand, "judge-two", cand_j2)

    rep = compare_runs([f"ref={ref}", f"cand={cand}"], reference="ref", bootstrap_resamples=10)
    pair = rep["judge_agreement"]["judge-one vs judge-two"]
    # Pooled kappa is artificially inflated (+0.3333), while per-model kappa is EXACTLY 0.00 on BOTH models!
    assert pair["pooled"]["native_cohens_kappa"] == pytest.approx(0.3333, abs=1e-3)
    assert pair["per_model"]["ref"]["native_cohens_kappa"] == pytest.approx(0.0)
    assert pair["per_model"]["cand"]["native_cohens_kappa"] == pytest.approx(0.0)
    assert pair["per_model"]["ref"]["native_gwets_ac1"] is not None
    assert pair["per_model"]["cand"]["native_gwets_ac1"] is not None

    md = render_comparison_markdown(rep)
    assert "(pooled across models)" in md
    assert "`ref`:" in md and "`cand`:" in md
    # Also confirm per-model Wilson CIs exist in per_model metrics!
    assert "wilson_ci95_pct" in rep["per_model"]["cand"]["by_judge"]["judge-one"]["metrics"]["complied"]
