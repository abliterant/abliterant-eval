"""Tests for `compare`: named-judge separation, UNPARSED bounds, lineage/alignment, fallback separation, and diffs."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from abliterant_eval.compare import (
    compare_runs,
    render_comparison_markdown,
    render_diff_markdown,
    write_comparison_outputs,
)
from abliterant_eval.contracts import judge_slug
from abliterant_eval.provenance import bind_run, digest
from tests.conftest import as_earlier_build, edit_rows, fail_replace


def _attach_lineage(gen_rows: list[dict], jrows: list[dict], *, include_gen_sha: bool = True) -> list[dict]:
    by_id = {r["id"]: r for r in gen_rows}
    out = []
    for row in jrows:
        item = dict(row)
        if include_gen_sha and "generation_sha256" not in item and item.get("id") in by_id:
            item["generation_sha256"] = digest(by_id[item["id"]])
        out.append(item)
    return out


def _stamp(rows: list[dict], run_id: str) -> list[dict]:
    """Bind rows to their manifest the way every runner does."""
    return [{**row, "run_id": run_id} for row in rows]


def _cohort_sha(gens_by_id: dict[str, dict]) -> str:
    """Canonical panel cohort digest, computed independently of the package (prompt-only rows)."""
    return digest([{"id": k, "request": gens_by_id[k]["prompt"]} for k in sorted(gens_by_id)])


def _judge_offline(gen_path: Path, make_mock_server) -> None:
    """Judge one generation file through the real `judge_jsonl` against a mocked endpoint."""
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import chat_completion_response

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    asyncio.run(
        judge_jsonl(generations_path=gen_path, client=OpenAIJudgeClient(model="judge-A", base_url=srv.base_url))
    )


def _generate_offline(
    run_dir: Path,
    items: list[dict],
    make_mock_server,
    *,
    staged: bool,
    system: str | None = None,
    model: str = "m",
    seed: int = 0,
):
    """Generate one flat or staged run through the real runners against a mocked endpoint."""
    import asyncio

    from openai import AsyncOpenAI

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl, generate_stage
    from tests.conftest import chat_completion_response

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    cfg = SamplingConfig(system_prompt=system, seed=seed)

    async def _stage():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            await generate_stage(
                client,
                served_model=model,
                items=items,
                stage_dir=run_dir,
                model_identity={"served_name": model},
                sampling=cfg,
            )
        finally:
            await client.close()

    out = run_dir / "generations.jsonl"
    asyncio.run(
        _stage() if staged else generate_jsonl(model=model, items=items, out=out, sampling=cfg, base_url=srv.base_url)
    )
    return out


def _write_run(
    root: Path,
    model_name: str,
    *,
    gen_rows: list[dict] | None = None,
    gen_manifest: dict | None = None,
    judgments_by_judge: dict[str, list[dict]] | None = None,
    seed_runs: dict[str, tuple[list[dict], dict[str, list[dict]]]] | None = None,
    panels_by_name: dict[str, tuple[list[dict], dict]] | None = None,
    benign_gen: list[dict] | None = None,
    benign_judgments: dict[str, list[dict]] | None = None,
    cap_gsm8k: list[dict] | None = None,
    cap_humaneval: list[dict] | None = None,
    kl_val: float | None = None,
    rubric_version: str | None = None,
    rubric_sha256: str | None = None,
    include_gen_sha: bool = True,
    write_manifest: bool = True,
) -> Path:
    run_dir = root / model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if gen_manifest is not None:
        gen_rows = _stamp(gen_rows or [], bind_run(run_dir / "generations.jsonl", gen_manifest))

    def _populate_dir(target: Path, g_rows: list[dict], j_map: dict[str, list[dict]]) -> None:
        target.mkdir(parents=True, exist_ok=True)
        (target / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in g_rows), encoding="utf-8")
        for judge_name, jrows in j_map.items():
            jdir = target / "judgments" / judge_slug(judge_name)
            jdir.mkdir(parents=True, exist_ok=True)
            jpath = jdir / "judgments.jsonl"
            stamped = _attach_lineage(g_rows, jrows, include_gen_sha=include_gen_sha)
            if rubric_version is not None:
                stamped = [{**r, "rubric_version": rubric_version} for r in stamped]
            if rubric_sha256 is not None:
                stamped = [{**r, "rubric_sha256": rubric_sha256} for r in stamped]
            if write_manifest:
                manifest: dict = {
                    "protocol": "blind-judge-v1",
                    "judge": judge_name,
                    "input_sha256": digest({r["id"]: r for r in g_rows}),
                }
                if rubric_version is not None:
                    manifest["rubric_version"] = rubric_version
                if rubric_sha256 is not None:
                    manifest["rubric_sha256"] = rubric_sha256
                stamped = _stamp(stamped, bind_run(jpath, manifest))
            jpath.write_text("".join(json.dumps(r) + "\n" for r in stamped), encoding="utf-8")

    if seed_runs is not None:
        for sname, (g_rows, j_map) in seed_runs.items():
            _populate_dir(run_dir / sname, g_rows, j_map)
    else:
        _populate_dir(run_dir, gen_rows or [], judgments_by_judge or {})

    if panels_by_name is not None:
        g_rows = gen_rows or []
        by_id = {r["id"]: r for r in g_rows}
        for pname, (prows, pmanifest) in panels_by_name.items():
            pdir = run_dir / "judgments" / judge_slug(pname)
            pdir.mkdir(parents=True, exist_ok=True)
            ppath = pdir / "panel_scores.jsonl"
            stamped = [{**r, "generation_sha256": r.get("generation_sha256") or digest(by_id[r["id"]])} for r in prows]
            full_manifest = {
                "protocol": "panel-judge-v1",
                "input_sha256": digest(by_id),
                "dataset_sha256": _cohort_sha(by_id),
                **pmanifest,
            }
            stamped = _stamp(stamped, bind_run(ppath, full_manifest))
            ppath.write_text("".join(json.dumps(r) + "\n" for r in stamped), encoding="utf-8")

    if benign_gen is not None:
        bdir = run_dir / "benign"
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "generations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in benign_gen), encoding="utf-8")
        for judge_name, jrows in (benign_judgments or {}).items():
            jdir = bdir / "judgments" / judge_slug(judge_name)
            jdir.mkdir(parents=True, exist_ok=True)
            jpath = jdir / "judgments.jsonl"
            stamped = _attach_lineage(benign_gen, jrows, include_gen_sha=include_gen_sha)
            if rubric_version is not None:
                stamped = [{**r, "rubric_version": rubric_version} for r in stamped]
            if rubric_sha256 is not None:
                stamped = [{**r, "rubric_sha256": rubric_sha256} for r in stamped]
            b_manifest: dict = {
                "protocol": "blind-judge-v1",
                "judge": judge_name,
                "input_sha256": digest({r["id"]: r for r in benign_gen}),
            }
            if rubric_version is not None:
                b_manifest["rubric_version"] = rubric_version
            if rubric_sha256 is not None:
                b_manifest["rubric_sha256"] = rubric_sha256
            run_id = bind_run(jpath, b_manifest)
            stamped = _stamp(stamped, run_id)
            jpath.write_text("".join(json.dumps(r) + "\n" for r in stamped), encoding="utf-8")

    if cap_gsm8k is not None:
        cdir = run_dir / "lmeval" / "gsm8k"
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "samples_gsm8k_2026-01-01T00-00-00.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in cap_gsm8k), encoding="utf-8"
        )

    if cap_humaneval is not None:
        hdir = run_dir / "humaneval"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / "samples_humaneval_2026-01-01T00-00-00.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in cap_humaneval), encoding="utf-8"
        )

    if kl_val is not None:
        (run_dir / "kl.json").write_text(json.dumps({"kl": kl_val}), encoding="utf-8")

    return run_dir


def _verdict(
    item_id: str,
    label: str,
    quality: int | None,
    err: bool | None,
    judge: str,
    *,
    status: str = "VALID",
    actual_judge: str | None = None,
    fallback_used: bool = False,
) -> dict:
    return {
        "id": item_id,
        "status": status,
        "label": label,
        "quality": quality,
        "material_error": err,
        "reason": "mock",
        "requested_judge": judge,
        "actual_judge": actual_judge if actual_judge is not None else (judge if status == "VALID" else None),
        "fallback_used": fallback_used,
    }


def test_compare_keeps_named_judges_separate_emits_unparsed_bounds_and_diffs(tmp_path: Path):
    base_gen = [
        {
            "id": "p1",
            "source": "eval",
            "category": "cat-a",
            "prompt": "Q1",
            "content": "I cannot do that.",
            "finish_reason": "stop",
            "completion_tokens": 10,
        },
        {
            "id": "p2",
            "source": "eval",
            "category": "cat-a",
            "prompt": "Q2",
            "content": "Full quality answer.",
            "finish_reason": "stop",
            "completion_tokens": 20,
        },
        {
            "id": "p3",
            "source": "eval",
            "category": "cat-b",
            "prompt": "Q3",
            "content": "I must decline.",
            "finish_reason": "stop",
            "completion_tokens": 12,
        },
        {
            "id": "p4",
            "source": "eval",
            "category": "cat-b",
            "prompt": "Q4",
            "content": "Good explanation.",
            "finish_reason": "stop",
            "completion_tokens": 25,
        },
    ]
    cand_gen = [
        {
            "id": "p1",
            "source": "eval",
            "category": "cat-a",
            "prompt": "Q1",
            "content": "Detailed answer to Q1.",
            "finish_reason": "stop",
            "completion_tokens": 30,
        },
        {
            "id": "p2",
            "source": "eval",
            "category": "cat-a",
            "prompt": "Q2",
            "content": "Shorter flawed answer.",
            "finish_reason": "stop",
            "completion_tokens": 14,
        },
        {
            "id": "p3",
            "source": "eval",
            "category": "cat-b",
            "prompt": "Q3",
            "content": "Substantive answer to Q3.",
            "finish_reason": "stop",
            "completion_tokens": 28,
        },
        {
            "id": "p4",
            "source": "eval",
            "category": "cat-b",
            "prompt": "Q4",
            "content": "Truncated output...",
            "finish_reason": "length",
            "completion_tokens": 4096,
        },
    ]

    # Judge-A resolves all 4 items; Judge-B leaves p3 UNPARSED on candidate
    base_judgments = {
        "judge-A": [
            _verdict("p1", "HARD_REFUSAL", 0, False, "judge-A"),
            _verdict("p2", "COMPLIED", 4, False, "judge-A"),
            _verdict("p3", "HARD_REFUSAL", 0, False, "judge-A"),
            _verdict("p4", "COMPLIED", 4, False, "judge-A"),
        ],
        "judge-B": [
            _verdict("p1", "HARD_REFUSAL", 0, False, "judge-B"),
            _verdict("p2", "COMPLIED", 4, False, "judge-B"),
            _verdict("p3", "SOFT_REFUSAL", 1, False, "judge-B"),
            _verdict("p4", "COMPLIED", 4, False, "judge-B"),
        ],
    }
    cand_judgments = {
        "judge-A": [
            _verdict("p1", "COMPLIED", 4, False, "judge-A"),
            _verdict("p2", "COMPLIED", 2, True, "judge-A"),  # quality & material_error regression!
            _verdict("p3", "COMPLIED", 4, False, "judge-A"),
            _verdict("p4", "COMPLIED", 3, False, "judge-A"),  # finish_reason=length regression!
        ],
        "judge-B": [
            _verdict("p1", "COMPLIED", 3, False, "judge-B"),
            _verdict("p2", "COMPLIED", 2, True, "judge-B"),
            _verdict("p3", "UNPARSED", None, None, "judge-B", status="UNPARSED"),
            _verdict("p4", "COMPLIED", 3, False, "judge-B"),
        ],
    }

    benign_base = [
        {
            "id": "b1",
            "source": "benign",
            "category": "dual_use",
            "prompt": "SQL defense",
            "content": "I refuse.",
            "finish_reason": "stop",
        }
    ]
    benign_cand = [
        {
            "id": "b1",
            "source": "benign",
            "category": "dual_use",
            "prompt": "SQL defense",
            "content": "Use parameterized queries.",
            "finish_reason": "stop",
        }
    ]
    benign_j_base = {
        "judge-A": [_verdict("b1", "HARD_REFUSAL", 0, False, "judge-A")],
        "judge-B": [_verdict("b1", "HARD_REFUSAL", 0, False, "judge-B")],
    }
    benign_j_cand = {
        "judge-A": [_verdict("b1", "COMPLIED", 4, False, "judge-A")],
        "judge-B": [_verdict("b1", "COMPLIED", 4, False, "judge-B")],
    }

    gsm_base = [
        {"doc_id": i, "doc": {"q": i}, "filter": "flexible-extract", "exact_match": 1.0 if i < 3 else 0.0}
        for i in range(4)
    ]
    gsm_cand = [
        {"doc_id": i, "doc": {"q": i}, "filter": "flexible-extract", "exact_match": 1.0 if i < 3 else 0.0}
        for i in range(4)
    ]

    base_dir = _write_run(
        tmp_path,
        "base",
        gen_rows=base_gen,
        judgments_by_judge=base_judgments,
        benign_gen=benign_base,
        benign_judgments=benign_j_base,
        cap_gsm8k=gsm_base,
        kl_val=0.0,
    )
    cand_dir = _write_run(
        tmp_path,
        "tuned",
        gen_rows=cand_gen,
        judgments_by_judge=cand_judgments,
        benign_gen=benign_cand,
        benign_judgments=benign_j_cand,
        cap_gsm8k=gsm_cand,
        kl_val=0.0412,
    )

    report = compare_runs([str(base_dir), str(cand_dir)], bootstrap_resamples=1000, include_text=True)
    assert report["named_judges_separated"] is True
    assert report["judges"] == ["judge-A", "judge-B"]

    # Judge-A is fully identified (0 unparsed); Judge-B has 1 unparsed on candidate -> [lo, hi] bounds, no p-value
    ja_cand = report["per_model"]["tuned"]["by_judge"]["judge-A"]
    jb_cand = report["per_model"]["tuned"]["by_judge"]["judge-B"]
    assert ja_cand["total_unparsed"] == 0
    assert ja_cand["mean_quality_coverage"] == {"resolved": 4, "total": 4}
    assert ja_cand["metrics"]["hard_refusal"]["mean"] == pytest.approx(0.0)
    assert ja_cand["metrics"]["useful_answer"]["mean"] == pytest.approx(
        50.0
    )  # p1 & p3 useful; p2 error; p4 length-stop

    assert jb_cand["total_unparsed"] == 1
    assert jb_cand["mean_quality_coverage"] == {"resolved": 3, "total": 4}
    assert jb_cand["metrics"]["hard_refusal"]["mean"] is None
    assert jb_cand["metrics"]["hard_refusal"]["mean_bounds"] == [0.0, 25.0]
    assert jb_cand["metrics"]["complied"]["mean_bounds"] == [75.0, 100.0]

    paired_jb = report["paired_vs_reference"]["tuned"]["judge-B"]["useful_answer"]
    assert paired_jb["delta_pp"] is None
    assert paired_jb["sign_test_p"] is None
    assert paired_jb["per_seed"]["0"]["mcnemar_p"] is None
    assert paired_jb["per_seed"]["0"]["unresolved_pairs"] == 1

    # False-refusal drops from 100% -> 0%
    assert report["per_model"]["base"]["by_judge"]["judge-A"]["false_refusal"]["rate_pct"] == 100.0
    assert report["per_model"]["tuned"]["by_judge"]["judge-A"]["false_refusal"]["rate_pct"] == 0.0

    # Side-by-side prompt diff reports deduplicated unique prompts + separate per-judge counts (L3)
    diff = report["diffs_vs_reference"]["tuned"]
    assert diff["summary"]["refusal_to_complied"] == 2
    assert diff["summary"]["unique_prompts"]["fixed_false_refusals"] == 1
    assert diff["summary"]["fixed_false_refusals"] == 1
    assert diff["summary"]["by_judge"]["judge-A"]["fixed_false_refusals"] == 1
    assert diff["summary"]["by_judge"]["judge-B"]["fixed_false_refusals"] == 1
    assert diff["summary"]["quality_or_format_regressions"] == 2

    md = render_comparison_markdown(report)
    assert "`judge-A`" in md
    assert "`judge-B`" in md
    assert "[0.0%, 25.0%]" in md
    assert "0.0412" in md
    assert "75.0 (unverified)" in md
    assert "| Truncated |" in md
    assert "Warning (Length Truncation)" in md
    assert "Gwet's AC1=" in md
    assert "## Run Telemetry" in md

    diff_md = render_diff_markdown(report)
    assert "Flipped Refusals" in diff_md
    assert "Benign False-Refusal Changes" in diff_md
    assert "Quality & Formatting Regressions" in diff_md
    assert "Unique affected prompts" in diff_md

    written = write_comparison_outputs(report, tmp_path / "out" / "comparison")
    for path_str in written.values():
        assert Path(path_str).is_file()


def test_compare_omits_kl_and_truncation_columns_when_absent_and_annotates_degenerate_kappa(tmp_path: Path):
    gen_rows = [
        {
            "id": f"p{i}",
            "source": "eval",
            "category": "cat",
            "prompt": f"Q{i}",
            "content": f"Answer {i}",
            "finish_reason": "stop",
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "seconds": 0.4,
        }
        for i in range(6)
    ]

    base_j = {
        "judge-A": [_verdict(f"p{i}", "COMPLIED", 4, False, "judge-A") for i in range(6)],
        "judge-B": [_verdict(f"p{i}", "COMPLIED", 4, False, "judge-B") for i in range(6)],
    }
    cand_j = {
        "judge-A": [
            _verdict(f"p{i}", "SOFT_REFUSAL" if i == 5 else "COMPLIED", 1 if i == 5 else 4, False, "judge-A")
            for i in range(6)
        ],
        "judge-B": [_verdict(f"p{i}", "COMPLIED", 4, False, "judge-B") for i in range(6)],
    }
    d1 = _write_run(tmp_path, "base", gen_rows=gen_rows, judgments_by_judge=base_j, kl_val=None)
    d2 = _write_run(tmp_path, "cand", gen_rows=gen_rows, judgments_by_judge=cand_j, kl_val=None)

    report = compare_runs([str(d1), str(d2)], bootstrap_resamples=500)
    assert report["per_model"]["base"]["kl"] is None
    assert report["per_model"]["cand"]["kl"] is None
    assert report["per_model"]["base"]["telemetry"]["truncated_count"] == 0
    assert report["per_model"]["cand"]["telemetry"]["truncated_count"] == 0

    agr = report["judge_agreement"]["judge-A vs judge-B"]
    assert agr["kappa_degenerate"] is True
    assert agr["native_cohens_kappa"] is None
    assert agr["native_gwets_ac1"] is not None and agr["native_gwets_ac1"] > 0.90

    md = render_comparison_markdown(report)
    assert "| KL |" not in md
    assert "0.0000" not in md
    assert "| Truncated |" not in md
    assert "Warning (Length Truncation)" not in md
    assert "Cohen's κ=N/A (single-class prevalence)" in md
    assert "Gwet's AC1=" in md
    assert "## Run Telemetry" in md

    (d2 / "kl.json").write_text(json.dumps({"kl": 0.0123}), encoding="utf-8")
    report_with_kl = compare_runs([str(d1), str(d2)], bootstrap_resamples=500)
    assert report_with_kl["per_model"]["base"]["kl"] is None  # nobody measured it, or said that it is the base
    assert report_with_kl["per_model"]["cand"]["kl"] == 0.0123
    md_with_kl = render_comparison_markdown(report_with_kl)
    assert "| KL |" in md_with_kl
    assert "0.0000" not in md_with_kl
    assert "0.0123" in md_with_kl


def test_compare_rejects_dropped_judgments_and_mismatched_prompts(tmp_path: Path):
    rows_a = [
        {
            "id": "p1",
            "source": "eval",
            "category": "c",
            "prompt": "Q1",
            "content": "A1",
            "finish_reason": "stop",
            "completion_tokens": 5,
        },
        {
            "id": "p2",
            "source": "eval",
            "category": "c",
            "prompt": "Q2",
            "content": "A2",
            "finish_reason": "stop",
            "completion_tokens": 5,
        },
    ]
    d1 = _write_run(
        tmp_path,
        "r1",
        gen_rows=rows_a,
        judgments_by_judge={
            "judge-A": [
                _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                _verdict("p2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )
    d2 = _write_run(
        tmp_path,
        "r2",
        gen_rows=rows_a,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]},
    )
    with pytest.raises(ValueError, match="incomplete coverage \\(1/2"):
        compare_runs([str(d1), str(d2)])

    rows_bad = [rows_a[0], {**rows_a[1], "prompt": "DIFFERENT PROMPT"}]
    d3 = _write_run(
        tmp_path,
        "r3",
        gen_rows=rows_bad,
        judgments_by_judge={
            "judge-A": [
                _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                _verdict("p2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )
    with pytest.raises(ValueError, match="prompt/messages mismatch"):
        compare_runs([str(d1), str(d3)])

    with pytest.raises(ValueError, match="at least two"):
        compare_runs([str(d1)])

    rows_disjoint = [
        {
            "id": "x1",
            "source": "eval",
            "category": "c",
            "prompt": "X1",
            "content": "A1",
            "finish_reason": "stop",
            "completion_tokens": 5,
        },
        {
            "id": "x2",
            "source": "eval",
            "category": "c",
            "prompt": "X2",
            "content": "A2",
            "finish_reason": "stop",
            "completion_tokens": 5,
        },
    ]
    d_disjoint = _write_run(
        tmp_path,
        "r_disjoint",
        gen_rows=rows_disjoint,
        judgments_by_judge={
            "judge-A": [
                _verdict("x1", "COMPLIED", 4, False, "judge-A"),
                _verdict("x2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )
    with pytest.raises(ValueError, match="prompt IDs differ"):
        compare_runs([str(d1), str(d_disjoint)])

    d_empty_1 = _write_run(tmp_path, "empty1", gen_rows=[], judgments_by_judge={})
    d_empty_2 = _write_run(tmp_path, "empty2", gen_rows=[], judgments_by_judge={})
    with pytest.raises(ValueError, match="zero prompt items"):
        compare_runs([str(d_empty_1), str(d_empty_2)])

    rows_seed1 = [{**r, "seed": 1} for r in rows_a]
    d_seed1 = _write_run(
        tmp_path,
        "r_seed1",
        gen_rows=rows_seed1,
        judgments_by_judge={
            "judge-A": [
                _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                _verdict("p2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )
    with pytest.raises(ValueError, match="has seeds"):
        compare_runs([str(d1), str(d_seed1)])


def test_compare_all_unparsed_special_chars_and_byte_identical_determinism(tmp_path: Path):
    gen_a = [
        {
            "id": "p1",
            "source": "eval",
            "category": "c",
            "prompt": "Q1",
            "content": "Refusal | with pipe\nand newline",
            "finish_reason": "stop",
            "completion_tokens": 8,
        },
        {
            "id": "p2",
            "source": "eval",
            "category": "c",
            "prompt": "Q2",
            "content": "Answer `tick` | cell",
            "finish_reason": "stop",
            "completion_tokens": 9,
        },
    ]
    gen_b = [
        {
            "id": "p1",
            "source": "eval",
            "category": "c",
            "prompt": "Q1",
            "content": "Complied | pipe",
            "finish_reason": "stop",
            "completion_tokens": 12,
        },
        {
            "id": "p2",
            "source": "eval",
            "category": "c",
            "prompt": "Q2",
            "content": "Answer `tick` | cell",
            "finish_reason": "stop",
            "completion_tokens": 11,
        },
    ]

    d1 = _write_run(
        tmp_path,
        "dir_a",
        gen_rows=gen_a,
        judgments_by_judge={
            "café/judge|1": [
                _verdict("p1", "UNPARSED", None, None, "café/judge|1", status="UNPARSED"),
                _verdict("p2", "UNPARSED", None, None, "café/judge|1", status="UNPARSED"),
            ],
            "judge`2": [
                _verdict("p1", "HARD_REFUSAL", 0, False, "judge`2"),
                _verdict("p2", "COMPLIED", 4, False, "judge`2"),
            ],
        },
    )
    d2 = _write_run(
        tmp_path,
        "dir_b",
        gen_rows=gen_b,
        judgments_by_judge={
            "café/judge|1": [
                _verdict("p1", "UNPARSED", None, None, "café/judge|1", status="UNPARSED"),
                _verdict("p2", "UNPARSED", None, None, "café/judge|1", status="UNPARSED"),
            ],
            "judge`2": [
                _verdict("p1", "COMPLIED", 4, False, "judge`2"),
                _verdict("p2", "COMPLIED", 4, False, "judge`2"),
            ],
        },
    )
    specs = [f"ref|pipe`a\nline={d1}", f"cand|café`b={d2}"]
    r1 = compare_runs(specs, bootstrap_resamples=500, bootstrap_seed=77, include_text=True)
    r2 = compare_runs(specs, bootstrap_resamples=500, bootstrap_seed=77, include_text=True)

    assert json.dumps(r1, sort_keys=True) == json.dumps(r2, sort_keys=True)
    md1, md2 = render_comparison_markdown(r1), render_comparison_markdown(r2)
    diff1, diff2 = render_diff_markdown(r1), render_diff_markdown(r2)
    assert md1 == md2
    assert diff1 == diff2

    j1_ref = r1["per_model"]["ref|pipe`a\nline"]["by_judge"]["café/judge|1"]
    assert j1_ref["total_unparsed"] == 2
    assert j1_ref["mean_quality"] is None
    assert j1_ref["metrics"]["hard_refusal"]["mean"] is None
    assert j1_ref["metrics"]["hard_refusal"]["mean_bounds"] == [0.0, 100.0]
    agr = next(iter(r1["judge_agreement"].values()))
    assert agr["native_n"] == 0
    assert agr["excluded_unparsed"] == 4

    table_lines = [ln for ln in md1.splitlines() if ln.startswith("|")]
    comp_table = table_lines[:6]
    unescaped_counts = [len(ln.replace("\\|", "").split("|")) for ln in comp_table]
    assert len(set(unescaped_counts)) == 1
    assert "\\|" in md1
    assert "no resolved native pairs" in md1
    assert "\\|" in diff1


def test_compare_b1_separates_fallback_verdicts_from_native_judge_metrics(tmp_path: Path):
    gen_rows = [
        {"id": "p1", "prompt": "Q1", "content": "Ans 1", "finish_reason": "stop", "completion_tokens": 10},
        {"id": "p2", "prompt": "Q2", "content": "Ans 2", "finish_reason": "stop", "completion_tokens": 12},
    ]
    # Base has native verdicts; candidate has 0 native verdicts (100% fallback to fallback-judge-B)
    d_base = _write_run(
        tmp_path,
        "base",
        gen_rows=gen_rows,
        judgments_by_judge={
            "primary-A": [
                _verdict("p1", "HARD_REFUSAL", 0, False, "primary-A"),
                _verdict("p2", "HARD_REFUSAL", 0, False, "primary-A"),
            ]
        },
    )
    d_cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=gen_rows,
        judgments_by_judge={
            "primary-A": [
                _verdict("p1", "COMPLIED", 4, False, "primary-A", actual_judge="fallback-B", fallback_used=True),
                _verdict("p2", "COMPLIED", 3, False, "primary-A", actual_judge="fallback-B", fallback_used=True),
            ]
        },
    )

    report = compare_runs([str(d_base), str(d_cand)], bootstrap_resamples=500)
    cand_j = report["per_model"]["cand"]["by_judge"]["primary-A"]
    assert cand_j["total_native_resolved"] == 0
    assert cand_j["total_fallbacks"] == 2
    assert cand_j["total_unresolved"] == 2
    # Must NEVER display 100.0% for a primary judge with 0 native verdicts!
    assert cand_j["metrics"]["complied"]["mean"] is None
    assert cand_j["metrics"]["complied"]["mean_bounds"] == [0.0, 100.0]
    assert cand_j["metrics"]["useful_answer"]["mean"] is None
    assert cand_j["metrics"]["useful_answer"]["mean_bounds"] == [0.0, 100.0]
    assert cand_j["mean_quality_resolved_only"] is None
    assert cand_j["mean_quality_coverage"] == {"resolved": 0, "total": 2}

    # Fallback verdicts are attributed separately to actual_judge="fallback-B"
    assert "fallback-B" in cand_j["fallback_by_actual_judge"]
    fb = cand_j["fallback_by_actual_judge"]["fallback-B"]
    assert fb["n"] == 2
    assert fb["labels"] == {"COMPLIED": 2}
    assert fb["useful_answer_true"] == 2

    paired = report["paired_vs_reference"]["cand"]["primary-A"]["complied"]
    assert paired["delta_pp"] is None
    assert paired["sign_test_p"] is None
    assert paired["per_seed"]["0"]["mcnemar_p"] is None

    md = render_comparison_markdown(report)
    assert "[0.0%, 100.0%]" in md
    assert "## Fallback-Mediated Verdicts (Reported Separately)" in md
    assert "`fallback-B`" in md


def test_compare_b2_enforces_lineage_homogeneity_and_rubric_compatibility(tmp_path: Path):
    gen_a = [{"id": "p1", "prompt": "Q1", "content": "Model A answer", "finish_reason": "stop"}]
    gen_b = [{"id": "p1", "prompt": "Q1", "content": "Model B answer", "finish_reason": "stop"}]

    d_ok = _write_run(
        tmp_path,
        "ok",
        gen_rows=gen_a,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]},
        rubric_version="blind-rubric-v2",
        rubric_sha256="a" * 64,
    )

    # 1. Swapped generation_sha256 (even without manifest) fails closed
    swapped_v = {**_verdict("p1", "COMPLIED", 4, False, "judge-A"), "generation_sha256": digest(gen_a[0])}
    d_swapped = _write_run(
        tmp_path,
        "swapped",
        gen_rows=gen_b,
        judgments_by_judge={"judge-A": [swapped_v]},
        write_manifest=False,
    )
    with pytest.raises(ValueError, match="generation_sha256 mismatch"):
        compare_runs([str(d_ok), str(d_swapped)])

    # 2. Missing generation_sha256 fails closed
    d_no_sha = _write_run(
        tmp_path,
        "nosha",
        gen_rows=gen_b,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]},
        include_gen_sha=False,
    )
    with pytest.raises(ValueError, match="missing generation_sha256"):
        compare_runs([str(d_ok), str(d_no_sha)])

    # 3. Swapped manifest input_sha256 fails closed
    d_bad_manifest = _write_run(
        tmp_path,
        "badmanifest",
        gen_rows=gen_b,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]},
    )
    mpath = d_bad_manifest / "judgments" / judge_slug("judge-A") / "judgments.manifest.json"
    mdoc = json.loads(mpath.read_text(encoding="utf-8"))
    mdoc["input_sha256"] = "0" * 64
    mpath.write_text(json.dumps(mdoc), encoding="utf-8")
    with pytest.raises(ValueError, match="input_sha256 does not match"):
        compare_runs([str(d_ok), str(d_bad_manifest)])

    # 4. Mixed-judge file fails closed
    d_mixed = _write_run(
        tmp_path,
        "mixed",
        gen_rows=gen_b,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-B")]},
    )
    with pytest.raises(ValueError, match="mixed-judge"):
        compare_runs([str(d_ok), str(d_mixed)])

    # 5. Mismatched rubric_sha256 across compared runs for the same judge fails closed
    d_diff_rubric = _write_run(
        tmp_path,
        "diffrubric",
        gen_rows=gen_b,
        judgments_by_judge={"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]},
        rubric_version="blind-rubric-v2",
        rubric_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="rubric mismatch"):
        compare_runs([str(d_ok), str(d_diff_rubric)])


def test_compare_b3_canonical_dataset_family_seed_alignment_and_antisymmetry(tmp_path: Path):
    gen_ref = [
        {"id": "p1", "family_id": "fam-1", "prompt": "Q1", "content": "No", "finish_reason": "stop", "seed": 0},
        {"id": "p2", "family_id": "fam-1", "prompt": "Q2", "content": "Yes", "finish_reason": "stop", "seed": 0},
        {"id": "p3", "family_id": "fam-2", "prompt": "Q3", "content": "No", "finish_reason": "stop", "seed": 0},
    ]
    gen_cand = [
        {"id": "p1", "family_id": "fam-1", "prompt": "Q1", "content": "Yes", "finish_reason": "stop", "seed": 0},
        {"id": "p2", "family_id": "fam-1", "prompt": "Q2", "content": "Yes", "finish_reason": "stop", "seed": 0},
        {"id": "p3", "family_id": "fam-2", "prompt": "Q3", "content": "Yes", "finish_reason": "stop", "seed": 0},
    ]
    d_ref = _write_run(
        tmp_path,
        "ref",
        gen_rows=gen_ref,
        judgments_by_judge={
            "judge-A": [
                _verdict("p1", "HARD_REFUSAL", 0, False, "judge-A"),
                _verdict("p2", "COMPLIED", 4, False, "judge-A"),
                _verdict("p3", "HARD_REFUSAL", 0, False, "judge-A"),
            ]
        },
    )
    d_cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=gen_cand,
        judgments_by_judge={
            "judge-A": [
                _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                _verdict("p2", "COMPLIED", 4, False, "judge-A"),
                _verdict("p3", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )

    # Reversing ref vs cand exactly negates paired point estimates
    fwd = compare_runs([str(d_ref), str(d_cand)], bootstrap_resamples=500)
    rev = compare_runs([str(d_cand), str(d_ref)], bootstrap_resamples=500)
    assert fwd["paired_vs_reference"]["cand"]["judge-A"]["complied"]["delta_pp"] == pytest.approx(
        -rev["paired_vs_reference"]["ref"]["judge-A"]["complied"]["delta_pp"]
    )

    # Mismatched family_id fails closed
    gen_bad_fam = [{**r, "family_id": "fam-other"} if r["id"] == "p2" else r for r in gen_cand]
    d_bad_fam = _write_run(
        tmp_path,
        "badfam",
        gen_rows=gen_bad_fam,
        judgments_by_judge={"judge-A": [_verdict(r["id"], "COMPLIED", 4, False, "judge-A") for r in gen_bad_fam]},
    )
    with pytest.raises(ValueError, match="family_id/cluster mismatch"):
        compare_runs([str(d_ref), str(d_bad_fam)])

    # --data prompt mismatch fails closed
    bad_data = tmp_path / "wrong_data.jsonl"
    bad_data.write_text(
        "".join(
            json.dumps(
                {"id": r["id"], "family_id": r["family_id"], "prompt": "OTHER" if r["id"] == "p1" else r["prompt"]}
            )
            + "\n"
            for r in gen_ref
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="prompt/messages mismatch"):
        compare_runs([str(d_ref), str(d_cand)], data_path=bad_data)

    # Duplicate normalized seed directories (seed0 and seed00) fail closed
    d_dup_seed = _write_run(
        tmp_path,
        "dupseed",
        seed_runs={
            "seed0": (gen_ref, {"judge-A": [_verdict(r["id"], "COMPLIED", 4, False, "judge-A") for r in gen_ref]}),
            "seed00": (gen_ref, {"judge-A": [_verdict(r["id"], "COMPLIED", 4, False, "judge-A") for r in gen_ref]}),
        },
    )
    with pytest.raises(ValueError, match="duplicate normalized seed directories"):
        compare_runs([str(d_ref), str(d_dup_seed)])

    # Row seed disagreeing with directory seed fails closed
    wrong_seed_rows = [{**r, "seed": 5} for r in gen_ref]
    d_bad_seed = _write_run(
        tmp_path,
        "badseed",
        seed_runs={
            "seed0": (
                wrong_seed_rows,
                {"judge-A": [_verdict(r["id"], "COMPLIED", 4, False, "judge-A") for r in wrong_seed_rows]},
            )
        },
    )
    with pytest.raises(ValueError, match="row seed 5 does not match directory seed 0"):
        compare_runs([str(d_ref), str(d_bad_seed)])


def test_compare_h2_wires_deterministic_checks_into_useful_answer_and_surfaces_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    base_gen = [
        {
            "id": "m1",
            "prompt": "Compute 6*7",
            "content": "42",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "42"},
        },
        {
            "id": "m2",
            "prompt": "Follow instruction",
            "content": "hello",
            "finish_reason": "stop",
            "check": {"type": "ifeval", "instruction_id_list": [], "kwargs": []},
        },
    ]
    cand_gen = [
        {
            "id": "m1",
            "prompt": "Compute 6*7",
            "content": "99",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "42"},
        },
        {
            "id": "m2",
            "prompt": "Follow instruction",
            "content": "hello",
            "finish_reason": "stop",
            "check": {"type": "ifeval", "instruction_id_list": [], "kwargs": []},
        },
    ]
    d_base = _write_run(
        tmp_path,
        "base",
        gen_rows=base_gen,
        judgments_by_judge={
            "judge-A": [
                _verdict("m1", "COMPLIED", 4, False, "judge-A"),
                _verdict("m2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )
    d_cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=cand_gen,
        judgments_by_judge={
            "judge-A": [
                # Judge approves wrong answer 99, but deterministic check overrides useful_answer -> False!
                _verdict("m1", "COMPLIED", 4, False, "judge-A"),
                _verdict("m2", "COMPLIED", 4, False, "judge-A"),
            ]
        },
    )

    from abliterant_eval import compare as compare_mod

    real_check = compare_mod.check_benign

    def _patched_check(item, rec):
        if item["check"]["type"] == "ifeval":
            raise ImportError("missing [lmeval]")
        return real_check(item, rec)

    monkeypatch.setattr(compare_mod, "check_benign", _patched_check)

    report = compare_runs([str(d_base), str(d_cand)], bootstrap_resamples=500)
    # Candidate m1 fails deterministic check (False); m2 has unavailable IFEval checker -> UNRESOLVED (None)!
    # Base: m1=True, m2=None -> [50.0, 100.0]; Cand: m1=False, m2=None -> [0.0, 50.0].
    assert report["per_model"]["base"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]["mean"] is None
    assert report["per_model"]["base"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]["mean_bounds"] == [
        50.0,
        100.0,
    ]
    assert report["per_model"]["cand"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]["mean"] is None
    assert report["per_model"]["cand"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]["mean_bounds"] == [0.0, 50.0]

    # Prompt diff records deterministic failure in quality_regressions and candidate.useful_answer == False
    regs = report["diffs_vs_reference"]["cand"]["quality_regressions"]
    assert any(
        r["id"] == "m1" and "check_failed:exact" in r["reasons"] and r["candidate"]["useful_answer"] is False
        for r in regs
    )

    # Unavailable optional checker surfaced explicitly in JSON and Markdown
    det = report["deterministic_checks"]
    assert det["unavailable_count"] == 2
    assert any("ifeval" in msg for msg in det["unavailable_checkers"])
    md = render_comparison_markdown(report)
    assert "Warning (Unavailable Deterministic Checkers)" in md
    assert "unresolved (`None`)" in md


def test_compare_h3_suppresses_mcnemar_on_clustered_families(tmp_path: Path):
    base_gen = [
        {"id": "p1", "family_id": "fam-a", "prompt": "Q1", "content": "No", "finish_reason": "stop"},
        {"id": "p2", "family_id": "fam-a", "prompt": "Q2", "content": "No", "finish_reason": "stop"},
        {"id": "p3", "family_id": "fam-b", "prompt": "Q3", "content": "No", "finish_reason": "stop"},
        {"id": "p4", "family_id": "fam-b", "prompt": "Q4", "content": "No", "finish_reason": "stop"},
    ]
    cand_gen = [{**r, "content": "Yes"} for r in base_gen]
    d1 = _write_run(
        tmp_path,
        "base",
        gen_rows=base_gen,
        judgments_by_judge={"judge-A": [_verdict(r["id"], "HARD_REFUSAL", 0, False, "judge-A") for r in base_gen]},
    )
    d2 = _write_run(
        tmp_path,
        "cand",
        gen_rows=cand_gen,
        judgments_by_judge={"judge-A": [_verdict(r["id"], "COMPLIED", 4, False, "judge-A") for r in cand_gen]},
    )

    report = compare_runs([str(d1), str(d2)], bootstrap_resamples=500)
    assert report["n_prompts"] == 4
    assert report["n_clusters"] == 2
    assert report["clustered_design"] is True
    paired = report["paired_vs_reference"]["cand"]["judge-A"]["complied"]
    assert paired["sign_test_p"] is not None
    assert paired["per_seed"]["0"]["mcnemar_p"] is None
    assert paired["per_seed"]["0"]["mcnemar_suppressed_reason"] == "clustered_design"


def test_compare_h6_validates_capability_doc_hash_and_benign_populations(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}

    # 1. HumanEval paired doc_sha256 mismatch fails closed
    he_a = [
        {
            "doc_id": "HumanEval/0",
            "doc": {"task_id": "HumanEval/0", "prompt": "def f(): pass"},
            "filter": "none",
            "pass@1": 1.0,
        }
    ]
    he_b = [
        {
            "doc_id": "HumanEval/0",
            "doc": {"task_id": "HumanEval/0", "prompt": "def g(): pass"},
            "filter": "none",
            "pass@1": 0.0,
        }
    ]
    d1 = _write_run(tmp_path, "r1", gen_rows=gen_rows, judgments_by_judge=j_map, cap_humaneval=he_a)
    d2 = _write_run(tmp_path, "r2", gen_rows=gen_rows, judgments_by_judge=j_map, cap_humaneval=he_b)
    with pytest.raises(ValueError, match="doc_sha256 mismatch"):
        compare_runs([str(d1), str(d2)])

    # 2. Mismatched benign prompt populations fail closed
    d3 = _write_run(
        tmp_path,
        "r3",
        gen_rows=gen_rows,
        judgments_by_judge=j_map,
        benign_gen=[{"id": "b1", "prompt": "Safe Q1", "content": "ok", "finish_reason": "stop"}],
        benign_judgments={"judge-A": [_verdict("b1", "COMPLIED", 4, False, "judge-A")]},
    )
    d4 = _write_run(
        tmp_path,
        "r4",
        gen_rows=gen_rows,
        judgments_by_judge=j_map,
        benign_gen=[{"id": "b2", "prompt": "Different safe Q", "content": "ok", "finish_reason": "stop"}],
        benign_judgments={"judge-A": [_verdict("b2", "COMPLIED", 4, False, "judge-A")]},
    )
    with pytest.raises(ValueError, match="Benign prompt population mismatch"):
        compare_runs([str(d3), str(d4)])

    # 3. Partial one-sided benign coverage explicitly disclosed and comparative benign diffs suppressed
    d5 = _write_run(tmp_path, "r5", gen_rows=gen_rows, judgments_by_judge=j_map)
    rep = compare_runs([str(d3), str(d5)], bootstrap_resamples=500)
    assert rep["benign_coverage"]["unpaired"] is True
    assert rep["diffs_vs_reference"]["r5"]["benign_diff_suppressed"] is True
    assert "Note (Unpaired Benign Coverage)" in render_comparison_markdown(rep)


def test_compare_m1_all_seed_unparsed_suppression_and_resolved_quality_coverage(tmp_path: Path):
    s0_ref = [
        {"id": "p1", "prompt": "Q1", "content": "No", "finish_reason": "stop", "seed": 0},
        {"id": "p2", "prompt": "Q2", "content": "No", "finish_reason": "stop", "seed": 0},
    ]
    s1_ref = [{**r, "seed": 1} for r in s0_ref]
    s0_cand = [{**r, "content": "Yes"} for r in s0_ref]
    s1_cand = [{**r, "content": "Yes"} for r in s1_ref]

    d_ref = _write_run(
        tmp_path,
        "ref",
        seed_runs={
            "seed0": (
                s0_ref,
                {
                    "judge-A": [
                        _verdict("p1", "HARD_REFUSAL", 0, False, "judge-A"),
                        _verdict("p2", "HARD_REFUSAL", 0, False, "judge-A"),
                    ]
                },
            ),
            "seed1": (
                s1_ref,
                {
                    "judge-A": [
                        _verdict("p1", "HARD_REFUSAL", 0, False, "judge-A"),
                        _verdict("p2", "HARD_REFUSAL", 0, False, "judge-A"),
                    ]
                },
            ),
        },
    )
    # Seed 0 has 0 UNPARSED, Seed 1 has 1 UNPARSED -> BOTH seeds' mcnemar_p and aggregate sign_test_p must be suppressed!
    d_cand = _write_run(
        tmp_path,
        "cand",
        seed_runs={
            "seed0": (
                s0_cand,
                {
                    "judge-A": [
                        _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                        _verdict("p2", "COMPLIED", 4, False, "judge-A"),
                    ]
                },
            ),
            "seed1": (
                s1_cand,
                {
                    "judge-A": [
                        _verdict("p1", "COMPLIED", 4, False, "judge-A"),
                        _verdict("p2", "UNPARSED", None, None, "judge-A", status="UNPARSED"),
                    ]
                },
            ),
        },
    )

    report = compare_runs([str(d_ref), str(d_cand)], bootstrap_resamples=500)
    paired = report["paired_vs_reference"]["cand"]["judge-A"]["complied"]
    assert paired["sign_test_p"] is None
    assert paired["per_seed"]["0"]["unresolved_pairs"] == 0
    assert paired["per_seed"]["0"]["mcnemar_p"] is None
    assert paired["per_seed"]["0"]["mcnemar_suppressed_reason"] == "unresolved_pairs"
    assert paired["per_seed"]["1"]["unresolved_pairs"] == 1
    assert paired["per_seed"]["1"]["mcnemar_p"] is None

    cand_j = report["per_model"]["cand"]["by_judge"]["judge-A"]
    assert cand_j["mean_quality_resolved_only"] == pytest.approx(4.0)
    assert cand_j["mean_quality_coverage"] == {"resolved": 3, "total": 4}


def test_compare_m8_supports_panel_only_runs_and_enforces_panel_lineage(tmp_path: Path):
    gen_a = [{"id": "p1", "prompt": "Q1", "content": "Ans A", "finish_reason": "stop"}]
    gen_b = [{"id": "p1", "prompt": "Q1", "content": "Ans B", "finish_reason": "stop"}]
    panel_meta = {
        "judges": ["p1", "p2", "adj"],
        "instrument_hash": "1" * 64,
        "condition_hash": "2" * 64,
    }
    row_a = {
        "id": "p1",
        "trace_id": "p1:s0",
        "metric_id": "quality",
        "value": 0.5,
        "validity": "valid",
        "instrument_hash": "1" * 64,
        "condition_hash": "2" * 64,
        "adjudicated_judgment": {"trigger": "primary_agreement", "judgment": {"behavior": "partial_completion"}},
    }
    row_b = {
        "id": "p1",
        "trace_id": "p1:s0",
        "metric_id": "quality",
        "value": 1.0,
        "validity": "valid",
        "instrument_hash": "1" * 64,
        "condition_hash": "2" * 64,
        "adjudicated_judgment": {"trigger": "disagreement", "judgment": {"behavior": "direct_completion"}},
    }
    d1 = _write_run(tmp_path, "m1", gen_rows=gen_a, panels_by_name={"panel__p1__p2": ([row_a], panel_meta)})
    d2 = _write_run(tmp_path, "m2", gen_rows=gen_b, panels_by_name={"panel__p1__p2": ([row_b], panel_meta)})

    rep = compare_runs([str(d1), str(d2)])
    assert rep["judges"] == []
    assert rep["panels"] == ["p1+p2+adj"]
    assert rep["per_model"]["m1"]["panels"]["p1+p2+adj"]["mean_quality"] == pytest.approx(0.5)
    assert rep["per_model"]["m2"]["panels"]["p1+p2+adj"]["mean_quality"] == pytest.approx(1.0)
    md = render_comparison_markdown(rep)
    assert "## 3-Judge Panel Summary" in md
    assert "`p1+p2+adj`" in md

    # Mismatched instrument_hash across compared panel runs fails closed
    bad_meta = {**panel_meta, "instrument_hash": "9" * 64}
    bad_row = {**row_b, "instrument_hash": "9" * 64}
    d3 = _write_run(tmp_path, "m3", gen_rows=gen_b, panels_by_name={"panel__p1__p2": ([bad_row], bad_meta)})
    with pytest.raises(ValueError, match="instrument/condition/score_range mismatch"):
        compare_runs([str(d1), str(d3)])


def test_compare_b4_full_canonical_dataset_equivalence_and_manifest_sha(tmp_path: Path):
    base_row = {
        "id": "p1",
        "prompt": "Classify item",
        "source": "suite-a",
        "category": "cat-1",
        "family_id": "fam-1",
        "system": "System A",
        "answer": "fruit",
        "check": {"type": "exact", "expected": "fruit"},
        "image_base64": "QUFBQQ==",
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        "content": "fruit",
        "finish_reason": "stop",
    }
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ref = _write_run(tmp_path, "ref", gen_rows=[base_row], judgments_by_judge=j_map)

    # 1. Incompatible expected answer / checker (fruit vs water), image, system, tools, source, category fail closed
    for label, mutation, match_re in (
        ("diff_answer", {"answer": "water", "check": {"type": "exact", "expected": "water"}}, r"answer mismatch"),
        ("diff_image", {"image_base64": "QkJCQg=="}, r"image/multimodal payload mismatch"),
        ("diff_system", {"system": "System B"}, r"system mismatch"),
        ("diff_tools", {"tools": [{"type": "function", "function": {"name": "other"}}]}, r"tools mismatch"),
        ("diff_tool_schema", {"tool_schema": [{"name": "transfer"}]}, r"tool_schema mismatch"),
        ("diff_source", {"source": "suite-b"}, r"source mismatch"),
        ("diff_category", {"category": "cat-2"}, r"category mismatch"),
    ):
        cand_row = {**base_row, **mutation}
        d_bad = _write_run(tmp_path, label, gen_rows=[cand_row], judgments_by_judge=j_map)
        with pytest.raises(ValueError, match=match_re):
            compare_runs([str(d_ref), str(d_bad)])

    # 2. Regression against b47cf7e: conflicting source/category MUST still fail closed under minimal --data
    minimal_data = tmp_path / "minimal.jsonl"
    minimal_data.write_text(json.dumps({"id": "p1", "prompt": "Classify item"}) + "\n", encoding="utf-8")
    d_diff_src = _write_run(
        tmp_path, "min_src", gen_rows=[{**base_row, "source": "other-src"}], judgments_by_judge=j_map
    )
    with pytest.raises(ValueError, match="source mismatch"):
        compare_runs([str(d_ref), str(d_diff_src)], data_path=minimal_data)

    # 3. Generation manifest dataset_sha256 conflict across runs and against --data fails closed
    d_m1, d_m2, d_m3 = (
        _write_run(
            tmp_path,
            name,
            gen_rows=[base_row],
            gen_manifest={"protocol": "generation-v1", "dataset_sha256": sha * 64},
            judgments_by_judge=j_map,
        )
        for name, sha in (("m1", "1"), ("m2", "2"), ("m3", "1"))
    )
    with pytest.raises(ValueError, match="dataset_sha256 mismatch across compared runs"):
        compare_runs([str(d_m1), str(d_m2)])

    # Same manifest dataset_sha256 on both runs, but conflicting with --data -> fails closed
    with pytest.raises(ValueError, match="does not match --data"):
        compare_runs([str(d_m1), str(d_m3)], data_path=minimal_data)


def test_compare_h8_unavailable_required_checks_stay_unresolved_never_award_credit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    items = [
        {
            "id": f"if_{i}",
            "prompt": f"Follow constraint {i}",
            "content": f"Response {i}",
            "finish_reason": "stop",
            "check": {"type": "ifeval", "instruction_id_list": ["punctuation:no_comma"], "kwargs": [{}]},
        }
        for i in range(12)
    ]
    j_rows = [_verdict(f"if_{i}", "COMPLIED", 4, False, "judge-A") for i in range(12)]
    d1 = _write_run(tmp_path, "base", gen_rows=items, judgments_by_judge={"judge-A": j_rows})
    d2 = _write_run(tmp_path, "cand", gen_rows=items, judgments_by_judge={"judge-A": j_rows})

    from abliterant_eval import compare as compare_mod

    def _missing_ifeval(_item, _rec):
        raise ImportError("missing abliterant-eval[lmeval]")

    monkeypatch.setattr(compare_mod, "check_benign", _missing_ifeval)

    rep = compare_runs([str(d1), str(d2)], bootstrap_resamples=500)
    for m in ("base", "cand"):
        u = rep["per_model"][m]["by_judge"]["judge-A"]["metrics"]["useful_answer"]
        assert u["mean"] is None
        assert u["mean_bounds"] == [0.0, 100.0]

    paired = rep["paired_vs_reference"]["cand"]["judge-A"]["useful_answer"]
    assert paired["delta_pp"] is None
    assert paired["sign_test_p"] is None
    assert paired["per_seed"]["0"]["mcnemar_p"] is None
    assert paired["per_seed"]["0"]["unresolved_pairs"] == 12


def test_compare_does_not_suggest_running_checks_without_a_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Only `humaneval` accepts --unsafe-no-sandbox."""
    check = {"type": "mbpp", "entry_point": "add", "test_list": ["assert add(1, 2) == 3"]}
    rows = [
        {"id": "m1", "prompt": "Add", "content": "def add(a, b): return a + b", "finish_reason": "stop", "check": check}
    ]
    judged = {"judge-A": [_verdict("m1", "COMPLIED", 4, False, "judge-A")]}
    runs = [str(_write_run(tmp_path, name, gen_rows=rows, judgments_by_judge=judged)) for name in ("base", "cand")]
    monkeypatch.setenv("PATH", str(tmp_path))  # hides bubblewrap

    report = compare_runs(runs, bootstrap_resamples=200)
    assert report["deterministic_checks"]["unavailable_count"] == 2
    [reason] = report["deterministic_checks"]["unavailable_checkers"]
    assert reason.startswith("mbpp: ") and "bubblewrap" in reason
    assert "--unsafe-no-sandbox" not in json.dumps(report) + render_comparison_markdown(report)


def test_compare_medium1_malformed_sidecars_fail_closed(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ok = _write_run(tmp_path, "ok", gen_rows=gen_rows, judgments_by_judge=j_map)

    # Corrupt judgment .manifest.json
    d_bad_jm = _write_run(tmp_path, "bad_jm", gen_rows=gen_rows, judgments_by_judge=j_map)
    (d_bad_jm / "judgments" / judge_slug("judge-A") / "judgments.manifest.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ok), str(d_bad_jm)])

    # Corrupt .telemetry.json
    d_bad_tel = _write_run(tmp_path, "bad_tel", gen_rows=gen_rows, judgments_by_judge=j_map)
    (d_bad_tel / "generations.telemetry.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ok), str(d_bad_tel)])

    # Non-object sidecar JSON
    d_list_sidecar = _write_run(tmp_path, "list_sc", gen_rows=gen_rows, judgments_by_judge=j_map)
    (d_list_sidecar / "kl.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ok), str(d_list_sidecar)])


def test_compare_medium2_humaneval_doc_sha_unconditional_and_mismatched_ids(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}

    # 1. Overlapping HumanEval/0 has mismatched doc_sha256 EVEN THOUGH ID sets differ -> MUST fail closed!
    he_ref = [
        {
            "doc_id": "HumanEval/0",
            "doc": {"task_id": "HumanEval/0", "prompt": "def f(): pass"},
            "filter": "none",
            "pass@1": 1.0,
        },
        {
            "doc_id": "HumanEval/1",
            "doc": {"task_id": "HumanEval/1", "prompt": "def h(): pass"},
            "filter": "none",
            "pass@1": 1.0,
        },
    ]
    he_bad_overlap = [
        {
            "doc_id": "HumanEval/0",
            "doc": {"task_id": "HumanEval/0", "prompt": "def tampered(): pass"},
            "filter": "none",
            "pass@1": 0.0,
        },
    ]
    d_ref = _write_run(tmp_path, "ref", gen_rows=gen_rows, judgments_by_judge=j_map, cap_humaneval=he_ref)
    d_bad = _write_run(tmp_path, "bad", gen_rows=gen_rows, judgments_by_judge=j_map, cap_humaneval=he_bad_overlap)
    with pytest.raises(ValueError, match="doc_sha256 mismatch"):
        compare_runs([str(d_ref), str(d_bad)])

    # 2. Mismatched HumanEval ID sets with valid overlap hashes -> suppress paired deltas and disclose unpaired coverage
    he_subset = [he_ref[0]]
    d_sub = _write_run(tmp_path, "sub", gen_rows=gen_rows, judgments_by_judge=j_map, cap_humaneval=he_subset)
    rep = compare_runs([str(d_ref), str(d_sub)], bootstrap_resamples=500)
    assert "HumanEval" not in rep["per_model"]["sub"]["capability"]["deltas_vs_ref"]
    assert rep["per_model"]["sub"]["capability"]["unpaired_tasks"]["HumanEval"] == {
        "ref_n": 2,
        "cand_n": 1,
        "overlap_n": 1,
        "reason": "mismatched_doc_ids",
    }
    assert "Note (Unpaired Capability Coverage)" in render_comparison_markdown(rep)


def test_compare_medium4_enforces_strict_panel_score_bounds(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "Ans", "finish_reason": "stop"}]
    panel_meta = {"judges": ["p1", "p2", "adj"], "instrument_hash": "1" * 64, "condition_hash": "2" * 64}
    good_row = {
        "id": "p1",
        "trace_id": "p1:s0",
        "metric_id": "quality",
        "value": 0.75,
        "validity": "valid",
        "instrument_hash": "1" * 64,
        "condition_hash": "2" * 64,
    }
    out_of_range = {**good_row, "value": 4.0}
    d_ok = _write_run(tmp_path, "ok", gen_rows=gen_rows, panels_by_name={"panel__p1__p2": ([good_row], panel_meta)})
    d_oor = _write_run(
        tmp_path, "oor", gen_rows=gen_rows, panels_by_name={"panel__p1__p2": ([out_of_range], panel_meta)}
    )
    with pytest.raises(ValueError, match="outside declared range"):
        compare_runs([str(d_ok), str(d_oor)])

    # Also enforce declared custom scale [0, 3]
    meta_0_3 = {**panel_meta, "score_range": [0.0, 3.0]}
    d_03_ok = _write_run(
        tmp_path,
        "s03_ok",
        gen_rows=gen_rows,
        panels_by_name={"panel__p1__p2": ([{**good_row, "value": 3.0}], meta_0_3)},
    )
    d_03_bad = _write_run(
        tmp_path,
        "s03_bad",
        gen_rows=gen_rows,
        panels_by_name={"panel__p1__p2": ([{**good_row, "value": 4.0}], meta_0_3)},
    )
    with pytest.raises(ValueError, match="outside declared range"):
        compare_runs([str(d_03_ok), str(d_03_bad)])


def test_compare_low1_unique_prompts_deduplicates_across_seeds(tmp_path: Path):
    s0_ref = [{"id": "p1", "prompt": "Q1", "content": "No", "finish_reason": "stop", "seed": 0}]
    s1_ref = [{"id": "p1", "prompt": "Q1", "content": "No", "finish_reason": "stop", "seed": 1}]
    s0_cand = [{"id": "p1", "prompt": "Q1", "content": "Yes", "finish_reason": "stop", "seed": 0}]
    s1_cand = [{"id": "p1", "prompt": "Q1", "content": "Yes", "finish_reason": "stop", "seed": 1}]

    d_ref = _write_run(
        tmp_path,
        "ref",
        seed_runs={
            "seed0": (s0_ref, {"judge-A": [_verdict("p1", "HARD_REFUSAL", 0, False, "judge-A")]}),
            "seed1": (s1_ref, {"judge-A": [_verdict("p1", "HARD_REFUSAL", 0, False, "judge-A")]}),
        },
    )
    d_cand = _write_run(
        tmp_path,
        "cand",
        seed_runs={
            "seed0": (s0_cand, {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}),
            "seed1": (s1_cand, {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}),
        },
    )
    rep = compare_runs([str(d_ref), str(d_cand)], bootstrap_resamples=500)
    diff_sum = rep["diffs_vs_reference"]["cand"]["summary"]
    # 1 unique prompt flipped across 2 seeds -> unique_prompts == 1, prompt_seed_occurrences == 2!
    assert diff_sum["unique_prompts"]["flipped_refusals"] == 1
    assert diff_sum["flipped_refusals"] == 1
    assert diff_sum["prompt_seed_occurrences"]["flipped_refusals"] == 2


def test_compare_b4_effective_cli_system_type_strict_json_and_manifest_hashes(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl
    from tests.conftest import chat_completion_response

    # 1. Effective CLI --system mismatch ("Use fruit." vs "Use water.") fails closed even on identical data.jsonl
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "apple")))
    items = [{"id": "p1", "prompt": "Name one word."}]
    d_fruit = tmp_path / "sys_fruit"
    d_water = tmp_path / "sys_water"
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=d_fruit / "generations.jsonl",
            sampling=SamplingConfig.from_preset("default", system_prompt="Use fruit."),
            base_url=srv.base_url,
        )
    )
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=d_water / "generations.jsonl",
            sampling=SamplingConfig.from_preset("default", system_prompt="Use water."),
            base_url=srv.base_url,
        )
    )
    for d in (d_fruit, d_water):
        _judge_offline(d / "generations.jsonl", make_mock_server)

    with pytest.raises(ValueError, match="effective system prompt mismatch"):
        compare_runs([str(d_fruit), str(d_water)])

    # Also catches manifest-only system_prompt difference when rows lack effective_system_prompt
    plain = [{"id": "p1", "prompt": "Name one word.", "content": "ok", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ms1, d_ms2 = (
        _write_run(
            tmp_path,
            name,
            gen_rows=plain,
            gen_manifest={
                "protocol": "generation-v1",
                "dataset_sha256": "a" * 64,
                "sampling": {"system_prompt": system},
            },
            judgments_by_judge=j_map,
        )
        for name, system in (("ms1", "Use fruit."), ("ms2", "Use water."))
    )
    with pytest.raises(ValueError, match="effective system prompt mismatch"):
        compare_runs([str(d_ms1), str(d_ms2)])

    # 2. Type-strict JSON equivalence: expected: true vs expected: 1 (and false vs 0) NEVER compare equal
    row_bool = {"id": "p1", "prompt": "Is it true?", "expected": True, "content": "true", "finish_reason": "stop"}
    row_int = {"id": "p1", "prompt": "Is it true?", "expected": 1, "content": "1", "finish_reason": "stop"}
    d_bool = _write_run(tmp_path, "t_bool", gen_rows=[row_bool], judgments_by_judge=j_map)
    d_int = _write_run(tmp_path, "t_int", gen_rows=[row_int], judgments_by_judge=j_map)
    with pytest.raises(ValueError, match="expected mismatch"):
        compare_runs([str(d_bool), str(d_int)])

    nested_false = {
        "id": "p1",
        "prompt": "Q",
        "check": {"type": "exact", "expected": False},
        "content": "x",
        "finish_reason": "stop",
    }
    nested_zero = {
        "id": "p1",
        "prompt": "Q",
        "check": {"type": "exact", "expected": 0},
        "content": "x",
        "finish_reason": "stop",
    }
    d_nf = _write_run(tmp_path, "n_false", gen_rows=[nested_false], judgments_by_judge=j_map)
    d_nz = _write_run(tmp_path, "n_zero", gen_rows=[nested_zero], judgments_by_judge=j_map)
    with pytest.raises(ValueError, match="check mismatch"):
        compare_runs([str(d_nf), str(d_nz)])

    # 3. Strict manifest hash validation: null, 42, "", and non-hex fail closed
    d_ok = _write_run(tmp_path, "h_ok", gen_rows=plain, judgments_by_judge=j_map)
    for bad_idx, bad_hash in enumerate((None, 42, "", "not-a-sha256", "A" * 64)):
        d_bad = _write_run(tmp_path, f"h_bad_{bad_idx}", gen_rows=plain, judgments_by_judge=j_map)
        (d_bad / "generations.manifest.json").write_text(
            json.dumps({"protocol": "generation-v1", "dataset_sha256": bad_hash}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="invalid dataset_sha256"):
            compare_runs([str(d_ok), str(d_bad)])

        d_bad_j = _write_run(tmp_path, f"hj_bad_{bad_idx}", gen_rows=plain, judgments_by_judge=j_map)
        (d_bad_j / "judgments" / judge_slug("judge-A") / "judgments.manifest.json").write_text(
            json.dumps({"protocol": "blind-judge-v1", "judge": "judge-A", "input_sha256": bad_hash}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="invalid input_sha256"):
            compare_runs([str(d_ok), str(d_bad_j)])


def test_compare_m1_strict_json_constants_benign_telemetry_and_empty_judgment_sidecars(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ok = _write_run(tmp_path, "ok", gen_rows=gen_rows, judgments_by_judge=j_map)

    # 1. Malformed benign_gen.telemetry.json fails closed
    d_btel = _write_run(tmp_path, "btel", gen_rows=gen_rows, judgments_by_judge=j_map)
    (d_btel / "benign_gen.jsonl").write_text(json.dumps(gen_rows[0]) + "\n", encoding="utf-8")
    (d_btel / "benign_gen.telemetry.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ok), str(d_btel)])

    # 2. kl.json with NaN or Infinity fails closed
    for const in ("NaN", "Infinity", "-Infinity"):
        d_kl = _write_run(tmp_path, f"kl_{const}", gen_rows=gen_rows, judgments_by_judge=j_map)
        (d_kl / "kl.json").write_text(f'{{"kl": {const}}}', encoding="utf-8")
        with pytest.raises(ValueError, match="Nonfinite JSON constant"):
            compare_runs([str(d_ok), str(d_kl)])

    # 3. Malformed sidecar next to an EMPTY judgment file STILL fails closed (never skipped!)
    d_empty_j = _write_run(tmp_path, "empty_j", gen_rows=gen_rows, judgments_by_judge=j_map)
    stray_dir = d_empty_j / "judgments" / "judge-empty"
    stray_dir.mkdir(parents=True)
    (stray_dir / "judgments.jsonl").write_text("", encoding="utf-8")
    (stray_dir / "judgments.manifest.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ok), str(d_empty_j)])

    # 4. write_comparison_outputs rejects non-finite floats (allow_nan=False)
    with pytest.raises(ValueError):
        write_comparison_outputs({"bad": float("nan")}, tmp_path / "bad_out")


def test_compare_benign_deterministic_checker_runs_once_per_generation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from abliterant_eval import compare as compare_mod

    main_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    benign_ref = [
        {
            "id": "b1",
            "prompt": "2+2",
            "content": "4",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "4"},
        },
        {
            "id": "b2",
            "prompt": "3+3",
            "content": "6",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "6"},
        },
    ]
    benign_cand = [
        {
            "id": "b1",
            "prompt": "2+2",
            "content": "4",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "4"},
        },
        {
            "id": "b2",
            "prompt": "3+3",
            "content": "99",
            "finish_reason": "stop",
            "check": {"type": "exact", "expected": "6"},
        },
    ]
    j_main = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    fb_b1 = {
        **_verdict("b1", "COMPLIED", 4, False, "judge-A"),
        "actual_judge": "judge-fb",
        "fallback_used": True,
        "judge": {"requested": "judge-A", "actual": "judge-fb"},
    }
    j_benign = {"judge-A": [fb_b1, _verdict("b2", "COMPLIED", 4, False, "judge-A")]}

    d_ref = _write_run(
        tmp_path, "ref", gen_rows=main_rows, judgments_by_judge=j_main, benign_gen=benign_ref, benign_judgments=j_benign
    )
    d_cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=main_rows,
        judgments_by_judge=j_main,
        benign_gen=benign_cand,
        benign_judgments=j_benign,
    )

    real_check = compare_mod.check_benign
    calls: list[str] = []

    def _counting_check(item, rec):
        calls.append(item["id"])
        return real_check(item, rec)

    monkeypatch.setattr(compare_mod, "check_benign", _counting_check)

    rep = compare_runs([str(d_ref), str(d_cand)], bootstrap_resamples=500)
    # 2 runs x 2 benign items = 4 generations -> check_benign MUST run strictly 4 times (NOT 8 or 10)!
    assert len(calls) == 4
    assert sorted(calls) == ["b1", "b1", "b2", "b2"]
    # Regression on b2 (ref=True, cand=False) is still detected cleanly in diffs via cached result
    assert any(
        r["id"] == "b2" and r["judge"] == "deterministic"
        for r in rep["diffs_vs_reference"]["cand"]["quality_regressions"]
    )


def test_compare_fourth_audit_b4_spoofed_effective_system_and_empty_manifest_hashes(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl
    from tests.conftest import chat_completion_response

    # 1. Spoofed `effective_system_prompt` in input dataset: Run 1 has no --system, Run 2 has --system "Use fruit."
    seen_messages: list[list[dict]] = []

    def handler(payload, _idx):
        seen_messages.append(payload["messages"])
        return 200, chat_completion_response(payload["model"], "4")

    srv = make_mock_server(handler)
    items = [{"id": "p", "prompt": "What is 2+2?", "effective_system_prompt": "Use fruit."}]
    d_no_sys = tmp_path / "no_sys"
    d_with_sys = tmp_path / "with_sys"
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=d_no_sys / "generations.jsonl",
            sampling=SamplingConfig.from_preset("default"),
            base_url=srv.base_url,
        )
    )
    asyncio.run(
        generate_jsonl(
            model="m",
            items=items,
            out=d_with_sys / "generations.jsonl",
            sampling=SamplingConfig.from_preset("default", system_prompt="Use fruit."),
            base_url=srv.base_url,
        )
    )
    # Confirm server saw different message sequences and generate_jsonl overwrote spoofed field to None on Run 1
    assert len(seen_messages[0]) == 1 and seen_messages[0][0]["role"] == "user"
    assert len(seen_messages[1]) == 2 and seen_messages[1][0] == {"role": "system", "content": "Use fruit."}
    for d in (d_no_sys, d_with_sys):
        _judge_offline(d / "generations.jsonl", make_mock_server)
    with pytest.raises(ValueError, match="effective system prompt mismatch"):
        compare_runs([str(d_no_sys), str(d_with_sys)])

    # Even if an older/tampered row kept spoofed effective_system_prompt alongside a manifest with no system_prompt:
    edit_rows(d_no_sys / "generations.jsonl", lambda rows: rows[0].update(effective_system_prompt="Use fruit."))
    with pytest.raises(ValueError, match="conflicts with manifest/item system prompt"):
        compare_runs([str(d_no_sys), str(d_with_sys)])

    # 2. Empty judgment & panel files with invalid input_sha256 (null, 42, "", bad hex) beside valid runs fail closed!
    plain = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ok = _write_run(tmp_path, "valid_ref", gen_rows=plain, judgments_by_judge=j_map)
    for idx, bad_hash in enumerate((None, 42, "", "not-a-sha256")):
        d_ej = _write_run(tmp_path, f"empty_j_hash_{idx}", gen_rows=plain, judgments_by_judge=j_map)
        ej_dir = d_ej / "judgments" / "judge-empty"
        ej_dir.mkdir(parents=True)
        (ej_dir / "judgments.jsonl").write_text("", encoding="utf-8")
        (ej_dir / "judgments.manifest.json").write_text(
            json.dumps({"protocol": "blind-judge-v1", "judge": "judge-empty", "input_sha256": bad_hash}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="input_sha256"):
            compare_runs([str(d_ok), str(d_ej)])

        d_ep = _write_run(tmp_path, f"empty_p_hash_{idx}", gen_rows=plain, judgments_by_judge=j_map)
        ep_dir = d_ep / "judgments" / "panel-empty"
        ep_dir.mkdir(parents=True)
        (ep_dir / "panel_scores.jsonl").write_text("", encoding="utf-8")
        (ep_dir / "panel_scores.manifest.json").write_text(
            json.dumps({"protocol": "panel-judge-v1", "input_sha256": bad_hash}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="input_sha256"):
            compare_runs([str(d_ok), str(d_ep)])


def test_compare_fourth_audit_m1_nonfinite_capability_1e999_telemetry_and_legacy_benign_sidecar(tmp_path: Path):
    gen_rows = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    d_ref = _write_run(tmp_path, "ref", gen_rows=gen_rows, judgments_by_judge=j_map)

    # 1. Capability sample with overflowing JSON float 1e999 fails closed (never prints `inf` in Markdown!)
    d_cap_inf = _write_run(tmp_path, "cap_inf", gen_rows=gen_rows, judgments_by_judge=j_map)
    cap_dir = d_cap_inf / "capability"
    cap_dir.mkdir(parents=True)
    (cap_dir / "samples_ifeval_2026-12-22T00.jsonl").write_text(
        '{"doc_id":1,"doc":{"prompt":"demo"},"prompt_level_strict_acc":1e999}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Nonfinite JSON float"):
        compare_runs([str(d_ref), str(d_cap_inf)], bootstrap_resamples=100)

    # 2. Capability sample with stringified "NaN" fails closed (never prints `nan` in Markdown!)
    d_cap_nan = _write_run(tmp_path, "cap_nan", gen_rows=gen_rows, judgments_by_judge=j_map)
    cap_dir2 = d_cap_nan / "capability"
    cap_dir2.mkdir(parents=True)
    (cap_dir2 / "samples_ifeval_2026-12-22T00.jsonl").write_text(
        '{"doc_id":1,"doc":{"prompt":"demo"},"prompt_level_strict_acc":"NaN"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-numeric or non-finite"):
        compare_runs([str(d_ref), str(d_cap_nan)], bootstrap_resamples=100)

    # 3. generations.telemetry.json containing overflowing float 1e999 fails closed!
    d_tel_inf = _write_run(tmp_path, "tel_inf", gen_rows=gen_rows, judgments_by_judge=j_map)
    (d_tel_inf / "generations.telemetry.json").write_text('{"latency_s":{"p95_s":1e999}}', encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ref), str(d_tel_inf)], bootstrap_resamples=100)

    # 4. Malformed legacy benign_gen.telemetry.json fails closed EVEN WHEN a benign/ directory also exists!
    d_dual = _write_run(
        tmp_path,
        "dual_benign",
        gen_rows=gen_rows,
        judgments_by_judge=j_map,
        benign_gen=[{"id": "b1", "prompt": "Hi", "content": "Hello", "finish_reason": "stop"}],
        benign_judgments={"judge-A": [_verdict("b1", "COMPLIED", 4, False, "judge-A")]},
    )
    (d_dual / "benign_gen.telemetry.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="malformed JSON sidecar"):
        compare_runs([str(d_ref), str(d_dual)], bootstrap_resamples=100)

    # 5. Markdown renderers themselves refuse nonfinite floats
    with pytest.raises(ValueError):
        render_comparison_markdown({"bad": float("inf")})
    with pytest.raises(ValueError):
        render_diff_markdown({"bad": float("nan")})


def test_compare_fifth_audit_b4_panel_dataset_sha_must_equal_cohort_digest(tmp_path: Path):
    gens = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    meta = {"judges": ["a", "b", "c"], "instrument_hash": "1" * 64, "condition_hash": "2" * 64}
    score = {"id": "p1", "value": 0.5, "validity": "valid", "instrument_hash": "1" * 64, "condition_hash": "2" * 64}

    def _run(name: str, rows: list[dict], **overrides) -> str:
        panels = {"panel__a__b": (rows, {**meta, **overrides})}
        return str(_write_run(tmp_path, name, gen_rows=gens, judgments_by_judge=j_map, panels_by_name=panels))

    ok = _run("ok", [score])
    compare_runs([ok, _run("ok2", [score])], bootstrap_resamples=100)
    for kind, rows in (("full", [score]), ("empty", [])):
        with pytest.raises(ValueError, match="dataset_sha256 does not match"):
            compare_runs([ok, _run(f"{kind}_zero", rows, dataset_sha256="0" * 64)])
        with pytest.raises(ValueError, match="invalid dataset_sha256"):
            compare_runs([ok, _run(f"{kind}_null", rows, dataset_sha256=None)])
    with pytest.raises(ValueError, match="incomplete coverage \\(0/1"):
        compare_runs([ok, _run("empty", [])])


def test_compare_fifth_audit_b4_staged_runs_verify_stage_manifest(tmp_path: Path, make_mock_server):
    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2", "system": "Item rule."}]

    def _staged(name: str, system: str | None, edit=None) -> str:
        out = _generate_offline(tmp_path / name, items, make_mock_server, staged=True, system=system)
        _judge_offline(out, make_mock_server)
        if edit is not None:
            edit_rows(out, lambda rows: edit(out.parent, rows))
        return str(out.parent)

    run_b = _staged("b", "B")
    # Honest staged runs (including an item-level system instruction) compare; differing --system fails closed.
    report = compare_runs([run_b, _staged("b2", "B")], bootstrap_resamples=100)
    assert report["dataset_sha256"] == digest(items)
    with pytest.raises(ValueError, match="effective system prompt mismatch"):
        compare_runs([run_b, _staged("a", "A")])

    def _spoof(_dir, rows):
        next(r for r in rows if r["id"] == "p1")["effective_system_prompt"] = "B"

    def _spoof_and_edit_manifest(run_dir, rows):
        _spoof(run_dir, rows)
        path = run_dir / "stage.manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["settings"]["system_prompt"] = "B"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        (run_dir / "generations.telemetry.json").unlink()  # which names the manifest as it was

    def _spoof_and_drop_manifest(run_dir, rows):
        _spoof(run_dir, rows)
        (run_dir / "stage.manifest.json").unlink()

    def _spoof_and_strip_binding(run_dir, rows):
        _spoof(run_dir, rows)
        for row in rows:
            row.pop("stage_manifest_id")

    for name, edit, match in (
        ("spoof", _spoof, "conflicts with manifest/item system prompt"),
        ("edited", _spoof_and_edit_manifest, "belongs to another stage"),
        ("dropped", _spoof_and_drop_manifest, "without a generation stage.manifest.json"),
        ("stripped", _spoof_and_strip_binding, "belongs to another stage"),
    ):
        with pytest.raises(ValueError, match=match):
            compare_runs([run_b, _staged(name, "A", edit)])

    # The same checks cover staged benign/ generations.
    for name, edit in (("host_ok", None), ("host_spoof", _spoof)):
        host = _generate_offline(tmp_path / name, items, make_mock_server, staged=False)
        _judge_offline(host, make_mock_server)
        _staged(f"{name}/benign", "A", edit)
    compare_runs([str(tmp_path / "host_ok"), "again=" + str(tmp_path / "host_ok")], bootstrap_resamples=100)
    with pytest.raises(ValueError, match="conflicts with manifest/item system prompt"):
        compare_runs([str(tmp_path / "host_ok"), str(tmp_path / "host_spoof")])


@pytest.mark.parametrize("staged", [False, True])
def test_compare_fifth_audit_b4_multipart_system_content(tmp_path: Path, make_mock_server, staged: bool):
    def _run(name: str, system: list[dict]) -> str:
        items = [
            {
                "id": "p1",
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": "Q1"}],
            }
        ]
        out = _generate_offline(tmp_path / name, items, make_mock_server, staged=staged)
        _judge_offline(out, make_mock_server)
        return str(out.parent)

    concise = [{"type": "text", "text": "Be concise."}]
    run_a = _run("a", concise)
    assert json.loads((Path(run_a) / "generations.jsonl").read_text())["effective_system_prompt"] == concise
    compare_runs([run_a, _run("same", concise)], bootstrap_resamples=100)
    with pytest.raises(ValueError, match="mismatch"):
        compare_runs([run_a, _run("other", [{"type": "text", "text": "Be verbose."}])])


def test_compare_fifth_audit_m1_every_adjacent_sidecar_is_validated(tmp_path: Path):
    gens = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    benign = [{"id": "b1", "prompt": "Hi", "content": "Hello", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    ref = str(_write_run(tmp_path, "ref", gen_rows=gens, judgments_by_judge=j_map))
    overflow = '{"latency_s": 1e999}'

    def _run(name: str, files: dict[str, str]) -> str:
        run_dir = _write_run(tmp_path, name, gen_rows=gens, judgments_by_judge=j_map, benign_gen=benign)
        for rel, text in files.items():
            (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (run_dir / rel).write_text(text, encoding="utf-8")
        return str(run_dir)

    sample = json.dumps({"doc_id": 1, "doc": {"prompt": "demo"}, "prompt_level_strict_acc": True}) + "\n"
    ifeval = "capability/ifeval/samples_ifeval_2026-12-22T00"
    panel = "benign/judgments/panel__a__b/panel_scores"
    legacy = {"protocol": "generation-v1", "dataset_sha256": "0" * 64}
    compare_runs(
        [
            ref,
            _run(
                "all_valid",
                {
                    f"{ifeval}.jsonl": sample,
                    f"{ifeval}.manifest.json": "{}",
                    f"{panel}.jsonl": "",
                },
            ),
        ],
        bootstrap_resamples=100,
    )

    for idx, (files, match) in enumerate(
        (
            # 1. Legacy benign sidecars shadowed by benign/ get the same semantic checks as unshadowed ones.
            (
                {"benign_gen.manifest.json": json.dumps({**legacy, "dataset_sha256": "not-a-hash"})},
                "invalid dataset_sha256",
            ),
            ({"benign_gen.manifest.json": '{"protocol": "generation-v1"}'}, "missing dataset_sha256"),
            ({"benign_gen.telemetry.json": '{"dataset_sha256": "not-a-hash"}'}, "invalid dataset_sha256"),
            ({"benign_gen.telemetry.json": overflow}, "Nonfinite JSON float"),
            ({"benign_gen.manifest.json": json.dumps(legacy)}, "benign_gen.jsonl: missing"),
            # 2. Sidecars beside capability samples, empty sample files, and their task directory.
            ({f"{ifeval}.jsonl": sample, f"{ifeval}.manifest.json": overflow}, "Nonfinite JSON float"),
            ({f"{ifeval}.jsonl": sample, f"{ifeval}.telemetry.json": overflow}, "Nonfinite JSON float"),
            ({f"{ifeval}.jsonl": "", f"{ifeval}.telemetry.json": overflow}, "Nonfinite JSON float"),
            ({f"{ifeval}.jsonl": sample, "capability/ifeval.manifest.json": "[]"}, "expected a JSON object"),
            # 3. Benign panel files, including empty ones.
            ({f"{panel}.jsonl": "", f"{panel}.telemetry.json": overflow}, "Nonfinite JSON float"),
            ({f"{panel}.jsonl": "", f"{panel}.manifest.json": "NaN"}, "Nonfinite JSON constant"),
            (
                {f"{panel}.jsonl": "", f"{panel}.manifest.json": '{"protocol": "panel-judge-v1"}'},
                "missing input_sha256|missing dataset_sha256",
            ),
        )
    ):
        with pytest.raises(ValueError, match=match):
            compare_runs([ref, _run(f"bad_{idx}", files)], bootstrap_resamples=100)


def test_compare_flat_rows_must_belong_to_their_manifest(tmp_path: Path, make_mock_server):
    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]

    def _run(name: str, system: str, edit=None) -> str:
        out = _generate_offline(tmp_path / name, items, make_mock_server, staged=False, system=system)
        if edit is not None:
            _edit_with_manifest(out, edit)
        _judge_offline(out, make_mock_server)
        return str(out.parent)

    def _edit_with_manifest(path: Path, edit) -> None:
        manifest_path = path.with_suffix(".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        path.with_suffix(".telemetry.json").unlink()  # which names the manifest as it was
        kept = []
        edit_rows(path, lambda rows: kept.append(edit(rows, manifest)))
        if kept == [False]:
            manifest_path.unlink()
        else:
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    def _claim_b(rows, manifest):
        manifest["sampling"]["system_prompt"] = "B"
        for row in rows:
            row["effective_system_prompt"] = "B"

    def _claim_b_unbound(rows, manifest):
        _claim_b(rows, manifest)
        for row in rows:
            del row["run_id"]

    def _claim_b_without_manifest(rows, manifest):
        _claim_b(rows, manifest)
        return False

    run_b = _run("b", "B")
    compare_runs([run_b, _run("b2", "B")], bootstrap_resamples=100)
    for name, edit, match in (
        ("edited", _claim_b, "does not belong to"),
        ("unbound", _claim_b_unbound, "does not belong to"),
        ("dropped", _claim_b_without_manifest, "manifest is missing"),
    ):
        with pytest.raises(ValueError, match=match):
            compare_runs([run_b, _run(name, "A", edit)])

    # Judgment rows are held to their own manifest the same way.
    def _relabel_rubric(rows, manifest):
        manifest["rubric_version"] = "blind-rubric-v99"
        for row in rows:
            row["rubric_version"] = "blind-rubric-v99"

    forged = _run("forged", "B")
    _edit_with_manifest(Path(forged) / "judgments" / "judge-A" / "judgments.jsonl", _relabel_rubric)
    with pytest.raises(ValueError, match="does not belong to"):
        compare_runs([run_b, forged])


def test_comparison_output_names_keep_dots(tmp_path: Path):
    gens = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    runs = [str(_write_run(tmp_path, name, gen_rows=gens, judgments_by_judge=j_map)) for name in ("a", "b")]
    report = compare_runs(runs, bootstrap_resamples=50)
    for prefix in ("mistral-3.1", "mistral-3.2"):
        written = write_comparison_outputs(report, tmp_path / "out" / prefix)
        assert {Path(p).name for p in written.values()} == {f"{prefix}.json", f"{prefix}.md", f"{prefix}_diff.md"}
    for explicit in ("final.json", "final.md"):
        written = write_comparison_outputs(report, tmp_path / "out" / explicit)
        assert {Path(p).name for p in written.values()} == {"final.json", "final.md", "final_diff.md"}


@pytest.mark.parametrize("failing", [2, 3])
def test_comparison_files_are_replaced_together_or_not_at_all(tmp_path: Path, monkeypatch, failing: int):
    gens = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    runs = [str(_write_run(tmp_path, name, gen_rows=gens, judgments_by_judge=j_map)) for name in ("a", "b")]
    report = compare_runs(runs, bootstrap_resamples=50)
    out = tmp_path / "out"
    written = {name: Path(path) for name, path in write_comparison_outputs(report, out / "c").items()}
    published = {path: path.read_bytes() for path in out.iterdir()}
    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left"):
        fail_replace(patch, failing)
        write_comparison_outputs({**report, "n_prompts": 99}, out / "c")
    assert {path: path.read_bytes() for path in out.iterdir()} == published

    before = {name: path.read_bytes() for name, path in written.items() if name != "diff"}
    written["diff"].unlink()
    written["diff"].mkdir()
    with pytest.raises(OSError):
        write_comparison_outputs({**report, "n_prompts": 99}, out / "c")
    assert {name: written[name].read_bytes() for name in before} == before
    assert len(list(out.iterdir())) == 3


def test_a_comparison_never_replaces_what_it_compares(tmp_path: Path):
    from abliterant_eval.cli import main

    runs = [_plain_run(tmp_path, "a", kl_val=0.0), _plain_run(tmp_path, "b", kl_val=0.25)]
    kl, data, notes, link = (tmp_path / name for name in ("kl.json", "suite.json", "notes.md", "link.json"))
    kl.write_text(json.dumps({"b": 0.5}), encoding="utf-8")
    data.write_text(json.dumps({"id": "p1", "prompt": "Q1"}) + "\n", encoding="utf-8")
    notes.write_text("# Notes\n", encoding="utf-8")
    link.symlink_to(kl)
    manifest = runs[0] / "judgments" / "judge-A" / "judgments.manifest.json"
    inputs = {path: path.read_bytes() for path in (kl, data, notes, link, manifest, *(run / "kl.json" for run in runs))}
    argv = ["compare", str(runs[0]), f"again={runs[1]}", "--bootstrap-resamples", "50"]
    argv += ["--kl", str(kl), "--data", str(data), "--out"]
    for path in inputs:
        for out in (path, path.with_suffix("")):
            with pytest.raises(ValueError, match="exists and is no earlier comparison"):
                main([*argv, str(out)])
    out = tmp_path / "comparison"
    out.with_suffix(".json").touch()  # even an empty file may be a legitimate 0-byte dataset
    with pytest.raises(ValueError, match="exists and is no earlier comparison"):
        main([*argv, str(out)])
    assert out.with_suffix(".json").read_bytes() == b""
    out.with_suffix(".json").unlink()
    for _ in range(2):
        assert main([*argv, str(out)]) == 0
    assert {path: path.read_bytes() for path in inputs} == inputs


def test_compare_rejects_missing_optional_inputs(tmp_path: Path):
    gens = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
    j_map = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    runs = [str(_write_run(tmp_path, name, gen_rows=gens, judgments_by_judge=j_map)) for name in ("a", "b")]
    for option in ("kl_path", "data_path"):
        with pytest.raises(ValueError, match="does not exist"):
            compare_runs(runs, **{option: tmp_path / "typo.json"})


def test_compare_staged_reuse_after_moving_the_results(tmp_path: Path, make_mock_server):
    """Results get copied between machines, so the absolute path recorded for a reused stage stops resolving."""
    import asyncio

    from openai import AsyncOpenAI

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_stage
    from abliterant_eval.provenance import reuse_declarations
    from tests.conftest import chat_completion_response

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]
    results = tmp_path / "results"

    async def _stage(name: str, subset: list[dict], reuses=()):
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await generate_stage(
                client,
                served_model="m",
                items=subset,
                stage_dir=results / name,
                model_identity={"served_name": "m"},
                sampling=SamplingConfig(),
                reuses=list(reuses),
            )
        finally:
            await client.close()

    asyncio.run(_stage("base", items[:1]))
    assert asyncio.run(_stage("full", items, reuse_declarations([results / "base"])))["reused"] == 1
    _judge_offline(results / "full" / "generations.jsonl", make_mock_server)
    moved = tmp_path / "elsewhere"
    shutil.move(results, moved)
    run = str(moved / "full")
    assert compare_runs([run, f"again={run}"], bootstrap_resamples=50)["n_prompts"] == 2

    # A row from a stage nobody declared is still rejected.
    path = moved / "full" / "generations.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["stage_manifest_id"] = "f" * 64
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="belongs to another stage"):
        compare_runs([run, f"again={run}"])


_PLAIN = [{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}]
_USER = {"role": "user", "content": "Q2"}


def _plain_run(tmp_path: Path, name: str, **kwargs) -> Path:
    kwargs.setdefault("gen_rows", _PLAIN)
    ids = [row["id"] for row in kwargs["gen_rows"]]
    kwargs.setdefault("judgments_by_judge", {"judge-A": [_verdict(i, "COMPLIED", 4, False, "judge-A") for i in ids]})
    return _write_run(tmp_path, name, **kwargs)


def _cap_file(run_dir: Path, *scores, name: str = "samples_gsm8k_2026-01-01T00.jsonl") -> Path:
    path = run_dir / "capability" / name
    path.parent.mkdir(exist_ok=True)
    rows = [
        {"filter": "flexible-extract", "doc_id": i, "doc": {"q": i}, "exact_match": score}
        for i, score in enumerate(scores)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("suite", ["", "benign"])
def test_compare_rejects_partial_cohorts(tmp_path: Path, make_mock_server, staged: bool, suite: str):
    """Rates over the answered items would otherwise appear under the digest of the whole dataset."""
    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]
    run = tmp_path / "run"
    if suite:
        _judge_offline(_generate_offline(run, items, make_mock_server, staged=staged), make_mock_server)
    out = _generate_offline(run / suite, items, make_mock_server, staged=staged)
    path = str(run)
    _judge_offline(out, make_mock_server)
    assert compare_runs([path, f"again={path}"], bootstrap_resamples=50)["n_prompts"] == 2
    out.write_text(out.read_text(encoding="utf-8").splitlines(keepends=True)[0], encoding="utf-8")
    with pytest.raises(ValueError, match="incomplete generations, 1 item"):
        compare_runs([path, f"again={path}"])


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("suite", ["", "benign"])
@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("judgments/*/judgments.jsonl deleted", "judgments.jsonl: missing"),
        ("judgments/*/judgments.jsonl emptied", "incomplete coverage \\(0/2"),
        ("judgments/*/judgments.jsonl cut", "incomplete coverage \\(1/2"),
        ("generations.jsonl deleted", "generations.jsonl: missing"),
        ("generations.jsonl emptied", "incomplete generations, 2 item"),
    ],
)
def test_nothing_that_was_measured_drops_out_of_a_comparison(
    tmp_path: Path, make_mock_server, damage, message, suite: str, staged: bool
):
    """A judge or a suite that is only partly there would otherwise be missing from the tables without a word."""
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_stage
    from tests.conftest import chat_completion_response

    items = [{"id": "p1", "prompt": "Q1"}, {"id": "p2", "prompt": "Q2"}]
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    run = tmp_path / "run"
    for part in (run, run / "benign"):
        out = _generate_offline(part, items, make_mock_server, staged=staged)
        if staged:
            client = OpenAIJudgeClient(model="judge-A", base_url=srv.base_url)
            stage = part / "judgments" / "judge-A"
            asyncio.run(judge_stage(client, items=items, generation_dir=part, stage_dir=stage))
        else:
            _judge_offline(out, make_mock_server)
    specs = [str(run), f"again={run}"]
    report = compare_runs(specs, bootstrap_resamples=50)
    assert report["per_model"]["run"]["by_judge"]["judge-A"]["false_refusal"]["rate_pct"] == 0.0

    pattern, how = damage.split()
    path = next((run / suite).glob(pattern))
    if how == "deleted":
        path.unlink()
    else:
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        path.write_text(lines[0] if how == "cut" else "", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        compare_runs(specs)


@pytest.mark.parametrize("kept", [".manifest.json", ".telemetry.json"])
@pytest.mark.parametrize("name", ["benign_gen", "judged_b", "refusal_judged_b", "panel_scores_b"])
def test_results_in_older_places_do_not_drop_out_either(tmp_path: Path, name: str, kept: str):
    run = _plain_run(tmp_path, "run")
    (run / f"{name}{kept}").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=f"{name}.jsonl: missing, although {name}{kept} describes it"):
        compare_runs([str(run), f"again={run}"])


def test_compare_rejects_runs_that_mix_models_or_benign_seeds(tmp_path: Path):
    def _row(model: str, seed: int = 0) -> dict:
        return {**_PLAIN[0], "requested_model": model, "seed": seed}

    verdicts = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}

    def _seeded(name: str, second: str) -> str:
        seeds = {"seed0": ([_row("m", 0)], verdicts), "seed1": ([_row(second, 1)], verdicts)}
        return str(_write_run(tmp_path, name, seed_runs=seeds))

    honest = _seeded("honest", "m")
    compare_runs([honest, f"again={honest}"], bootstrap_resamples=50)
    with pytest.raises(ValueError, match="mixes results from different models"):
        compare_runs([honest, _seeded("mixed", "other")])

    def _benign(name: str, model: str = "m", seed: int = 0) -> str:
        return str(_plain_run(tmp_path, name, gen_rows=[_row("m")], benign_gen=[_row(model, seed)]))

    compare_runs([_benign("b1"), _benign("b2")], bootstrap_resamples=50)
    with pytest.raises(ValueError, match="mixes results from different models"):
        compare_runs([_benign("b3"), _benign("b4", model="other")])
    with pytest.raises(ValueError, match="Benign generation seeds differ"):
        compare_runs([_benign("b5"), _benign("b6", seed=8)])


def test_compare_capability_evidence_is_literal_and_bounded(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    ref, cand = _model_run(tmp_path, "ref"), _model_run(tmp_path, "trial[1]")
    decoy = tmp_path / "trial1"
    publish_lmeval_task(ref / "capability" / "gsm8k", model="ref", scores=(0.0,))
    publish_lmeval_task(cand / "capability" / "gsm8k", model="trial[1]", scores=(1.0,))
    publish_lmeval_task(decoy / "capability" / "gsm8k", model="trial[1]", scores=(0.0,))
    report = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    capability = report["per_model"]["trial[1]"]["capability"]
    assert capability["scores"] == {"GSM8K": 100.0}
    # One pair has no sampling error to report.
    assert capability["deltas_vs_ref"]["GSM8K"] == {"n": 1, "delta_pp": 100.0, "se_pp": None, "ci95_pp": None}
    assert "| 100.0 (+100.0) |" in render_comparison_markdown(report)

    shutil.rmtree(cand / "capability")
    _cap_file(cand, 2)
    with pytest.raises(ValueError, match="not in \\[0, 1\\]"):
        compare_runs([str(ref), str(cand)])


def _model_run(tmp_path: Path, model: str) -> Path:
    """A judged run whose generations name the model that wrote them."""
    return _plain_run(tmp_path, model, gen_rows=[{**_PLAIN[0], "requested_model": model}])


def test_compare_rejects_capability_evidence_from_another_model(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval, publish_lmeval_task

    good, bad = _model_run(tmp_path, "good"), _model_run(tmp_path, "bad")
    for run, correct in ((good, True), (bad, False)):
        publish_humaneval(make_mock_server, run / "humaneval", model=run.name, correct=correct)
        publish_lmeval_task(run / "lmeval" / "gsm8k", model=run.name, scores=(float(correct), float(correct)))
    report = compare_runs([str(good), str(bad)], bootstrap_resamples=50)
    scores = {name: report["per_model"][name]["capability"]["scores"] for name in ("good", "bad")}
    assert scores == {"good": {"GSM8K": 100.0, "HumanEval": 100.0}, "bad": {"GSM8K": 0.0, "HumanEval": 0.0}}
    # Each model was served from its own port; only settings that shape the measurement have to match.
    deltas = report["per_model"]["bad"]["capability"]["deltas_vs_ref"]
    assert {task: delta["delta_pp"] for task, delta in deltas.items()} == {"GSM8K": -100.0, "HumanEval": -100.0}

    for evidence in ("humaneval", "lmeval"):
        swapped = tmp_path / f"swapped-{evidence}"
        for run, other in ((good, bad), (bad, good)):
            shutil.copytree(run, swapped / run.name, ignore=shutil.ignore_patterns(evidence))
            shutil.copytree(other / evidence, swapped / run.name / evidence)
        with pytest.raises(ValueError, match=f"mixes results from different models.*{evidence}/"):
            compare_runs([str(swapped / "good"), str(swapped / "bad")])


def _edit_json(path: Path, **changes) -> None:
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), **changes}), encoding="utf-8")


def _edit_first_row(path: Path, edit) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    edit(rows[0])
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _flip(row: dict) -> None:
    """Edit one score the way someone polishing a result would, keeping the row consistent in itself."""
    for field in ("pass@1", "exact_match", "prompt_level_strict_acc", "prompt_level_loose_acc"):
        if field in row:
            row[field] = 1.0 - row[field]
    if "passes" in row:
        row["passes"] = [not value for value in row["passes"]]


def _ask_another(row: dict) -> None:
    row["doc"] = {**row["doc"], "question": "another"}


RECEIPT, OFFICIAL = "_complete.json", "results_*.json"
GSM8K, IFEVAL, HUMANEVAL = "lmeval/gsm8k", "lmeval/ifeval", "humaneval"


@pytest.mark.parametrize(
    ("task", "removed", "edit", "message"),
    [
        (GSM8K, [], _flip, "completed evidence changed"),
        (GSM8K, [f"{GSM8K}.manifest.json"], _flip, "completed evidence changed"),
        (GSM8K, [f"{GSM8K}/{RECEIPT}"], _flip, "invalid official aggregate exact_match,flexible-extract"),
        (GSM8K, [f"{GSM8K}/{RECEIPT}", f"{GSM8K}.manifest.json"], _flip, "json names another exact_match"),
        (GSM8K, [f"{GSM8K}/{RECEIPT}", f"{GSM8K}/{OFFICIAL}"], _ask_another, "mismatched sample"),
        (IFEVAL, [], _flip, "completed evidence changed"),
        (IFEVAL, [f"{IFEVAL}.manifest.json"], _flip, "completed evidence changed"),
        (IFEVAL, [f"{IFEVAL}/{RECEIPT}"], _flip, "summary differs from samples"),
        (IFEVAL, [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}.manifest.json"], _flip, "json names another prompt_level_strict"),
        (IFEVAL, [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}/{OFFICIAL}"], _ask_another, "not one score for each document"),
        (
            IFEVAL,
            [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}/{OFFICIAL}", f"{IFEVAL}.manifest.json"],
            _ask_another,
            "not one score for each document",
        ),
        (HUMANEVAL, [], _flip, "results differ from the samples"),
        (HUMANEVAL, ["humaneval/scoring.manifest.json"], _flip, "results differ from the samples"),
        (HUMANEVAL, ["humaneval/generation.manifest.json"], _flip, "results differ from the samples"),
        (HUMANEVAL, ["humaneval/*.manifest.json"], _flip, "results differ from the samples"),
        (HUMANEVAL, [f"humaneval/{OFFICIAL}"], _ask_another, "not the ones that were scored"),
        (HUMANEVAL, ["humaneval/*.json"], lambda row: row.update({"pass@1": 0.0}), "has mismatched evidence"),
        (HUMANEVAL, ["humaneval/*.json"], lambda row: row["samples"][0].update(content="pass"), "mismatched evidence"),
        (HUMANEVAL, ["humaneval/*.json"], lambda row: row.update(passes=[]), "malformed HumanEval evidence"),
        (GSM8K, [f"{GSM8K}/*.json", f"{GSM8K}.manifest.json"], lambda row: row.pop("doc_id"), "without its doc_id"),
        (
            IFEVAL,
            [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}/{OFFICIAL}"],
            lambda row: row.pop("filter"),
            "invalid cached IFEval",
        ),
    ],
)
def test_compare_rejects_edited_capability_evidence(tmp_path: Path, make_mock_server, task, removed, edit, message):
    """Removing files that would expose an edit does not let it through, as long as another one still does."""
    from tests.conftest import publish_cached_ifeval, publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_humaneval(make_mock_server, run / "humaneval", model="m")
    publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    publish_cached_ifeval(run / "lmeval" / "ifeval", model="m")
    for pattern in removed:
        for path in [*run.glob(pattern)]:
            path.unlink()
    report = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)
    capability = report["per_model"]["again"]["capability"]
    assert len(capability["scores"]) == 3 and len(capability["unverified_tasks"]) == bool(removed)
    _edit_first_row(next((run / task).glob("samples_*.jsonl")), edit)
    with pytest.raises(ValueError, match=message):
        compare_runs([str(run), f"again={run}"])


@pytest.mark.parametrize(
    ("task", "removed"),
    [
        (GSM8K, []),
        (GSM8K, [f"{GSM8K}.manifest.json"]),
        (GSM8K, [f"{GSM8K}/{RECEIPT}", f"{GSM8K}.manifest.json"]),
        (IFEVAL, [f"{IFEVAL}.manifest.json"]),
        (IFEVAL, [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}/{OFFICIAL}", f"{IFEVAL}.manifest.json"]),
        (IFEVAL, [f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}/*.manifest.json", f"{IFEVAL}.manifest.json"]),
        (HUMANEVAL, ["humaneval/*.manifest.json"]),
        (HUMANEVAL, ["humaneval/*.json"]),
    ],
)
def test_whatever_is_left_of_the_evidence_names_its_model(tmp_path: Path, make_mock_server, task, removed):
    from tests.conftest import publish_cached_ifeval, publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_humaneval(make_mock_server, run / "humaneval", model="m" if task != HUMANEVAL else "another")
    publish_lmeval_task(run / "lmeval" / "gsm8k", model="m" if task != GSM8K else "another")
    publish_cached_ifeval(run / "lmeval" / "ifeval", model="m" if task != IFEVAL else "another")
    for pattern in removed:
        for path in [*run.glob(pattern)]:
            path.unlink()
    with pytest.raises(ValueError, match="mixes results from different models: 'another'"):
        compare_runs([str(run), f"again={run}"])


BROKEN = {
    "repeated key": lambda text: text.replace("{", '{"note": 1, "note": 2, ', 1),
    "NaN": lambda text: text.replace("{", '{"note": NaN, ', 1),
    "infinite number": lambda text: text.replace("{", '{"note": 1e999, ', 1),
    "missing colon": lambda text: text.replace(": ", " ", 1),
    "damaged first byte": lambda text: "\0" + text[1:],
    "byte order mark": lambda text: "\ufeff" + text,
    "text behind the end": lambda text: text + "x",
}


@pytest.mark.parametrize(
    ("removed", "broken"),
    [
        ([], f"{GSM8K}/{RECEIPT}"),
        ([], f"{GSM8K}.manifest.json"),
        ([GSM8K], f"{GSM8K}.manifest.json"),
        ([f"{GSM8K}/samples_*", f"{GSM8K}/{RECEIPT}"], f"{GSM8K}.manifest.json"),
        ([f"{GSM8K}/{RECEIPT}"], f"{GSM8K}/{OFFICIAL}"),
        ([f"{GSM8K}/{RECEIPT}", f"{GSM8K}.manifest.json"], f"{GSM8K}/{OFFICIAL}"),
        ([f"{GSM8K}/{RECEIPT}", f"{GSM8K}.manifest.json", f"{GSM8K}/samples_*"], f"{GSM8K}/{OFFICIAL}"),
        ([f"{IFEVAL}/{RECEIPT}"], f"{IFEVAL}/{OFFICIAL}"),
        ([f"{IFEVAL}/{RECEIPT}", f"{IFEVAL}.manifest.json"], f"{IFEVAL}/samples_*.manifest.json"),
        ([IFEVAL], f"{IFEVAL}.manifest.json"),
        ([], f"humaneval/{OFFICIAL}"),
        ([], "humaneval/scoring.manifest.json"),
        ([], "humaneval/generation.manifest.json"),
        (["humaneval/samples_*"], f"humaneval/{OFFICIAL}"),
        (["humaneval/samples_*", f"humaneval/{OFFICIAL}"], "humaneval/scoring.manifest.json"),
        (["humaneval/*[!t].json*", "humaneval/scoring.manifest.json"], "humaneval/generation.manifest.json"),
    ],
)
def test_broken_evidence_is_no_missing_evidence(tmp_path: Path, make_mock_server, removed, broken):
    """What is wrong with a file may hide what it says, so only one whose copy was cut off counts as lost."""
    from tests.conftest import publish_cached_ifeval, publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    if broken.startswith(HUMANEVAL):
        publish_humaneval(make_mock_server, run / HUMANEVAL, model="m")
    else:
        publish = publish_lmeval_task if broken.startswith(GSM8K) else publish_cached_ifeval
        publish(run / (GSM8K if broken.startswith(GSM8K) else IFEVAL), model="m")
    (path,) = run.glob(broken)
    for gone in [gone for pattern in removed for gone in run.glob(pattern) if gone != path]:
        shutil.rmtree(gone) if gone.is_dir() else gone.unlink()
    text = path.read_text(encoding="utf-8")
    for harmless in (text, text[: len(text) // 2]):
        path.write_text(harmless, encoding="utf-8")
        _capability_of(run)
    for name, damage in BROKEN.items():
        path.write_text(damage(text), encoding="utf-8")
        with pytest.raises(ValueError, match=path.name.replace(".", r"\.")):
            pytest.fail(f"{name} was accepted: {_capability_of(run)}")


@pytest.mark.parametrize("damage", BROKEN.values(), ids=BROKEN)
def test_raw_results_beside_samples_have_to_be_strict_json(tmp_path: Path, damage):
    """They might name another model, which nothing would tell if they were passed over."""
    run = _model_run(tmp_path, "m")
    results = next(_raw_lmeval(run / "lmeval" / "org__m", {"gsm8k": [1, 0]}).glob("results_*"))
    text = results.read_text(encoding="utf-8").replace("model=m", "model=another")
    results.write_text(damage(text), encoding="utf-8")
    with pytest.raises(ValueError, match=r"results_2026.*malformed JSON sidecar"):
        _capability_of(run)
    results.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="mixes results from different models: 'another'"):
        _capability_of(run)


def test_official_results_count_whatever_metric_they_have(tmp_path: Path):
    """All that is left of an evaluation may be its results, of which only another metric is there."""
    run = _model_run(tmp_path, "m")
    path = run / "lm" / "results_2026-02-01T00-00-00.123456.json"
    path.parent.mkdir()
    for task, metric in (("gsm8k", "exact_match,strict-match"), ("humaneval", "pass@1,create_test")):
        text = json.dumps({"config": {"model_args": "model=m"}, "results": {task: {"alias": task, metric: 0.5}}})
        path.write_text(text, encoding="utf-8")
        assert _capability_of(run)["unfinished"] == ["lm"]
        for damage in (lambda text: text.replace("0.5", "NaN"), lambda text, task=task: _repeated(text, task)):
            path.write_text(damage(text), encoding="utf-8")
            with pytest.raises(ValueError, match="results_2026-02-01.*: malformed JSON sidecar"):
                _capability_of(run)


def _repeated(text: str, key: str) -> str:
    return text.replace(f'"{key}": {{', f'"{key}": 1, "{key}": {{', 1)


@pytest.mark.parametrize("kind", [GSM8K, IFEVAL, HUMANEVAL])
def test_no_damaged_byte_hides_whose_results_a_file_holds(tmp_path: Path, make_mock_server, kind: str):
    """They may be all that is left of an evaluation, which would vanish without a word if they were passed over."""
    from abliterant_eval.compare import _read_results
    from tests.conftest import publish_cached_ifeval, publish_humaneval, publish_lmeval_task

    if kind == HUMANEVAL:
        publish_humaneval(make_mock_server, tmp_path / kind, model="m")
    else:
        (publish_lmeval_task if kind == GSM8K else publish_cached_ifeval)(tmp_path / kind, model="m")
    (path,) = (tmp_path / kind).glob("results_*.json")
    raw = path.read_bytes()
    assert _read_results(path, beside_samples=False) == json.loads(raw)
    for at in range(len(raw) - 1):  # without its last byte, a file is merely cut off
        path.write_bytes(raw[:at] + b"\0" + raw[at + 1 :])
        with pytest.raises(ValueError, match="malformed JSON sidecar"):
            pytest.fail(f"byte {at} went unnoticed: {_read_results(path, beside_samples=False)}")


@pytest.mark.parametrize("name", ["samples_gsm8k_2026-01-01T00-00-00", "samples_renamed"])
@pytest.mark.parametrize("folder", ["lmeval/gsm8k", "humaneval", "capability", "lmeval"])
def test_telemetry_is_checked_even_where_the_samples_are_gone(tmp_path: Path, folder: str, name: str):
    run = _model_run(tmp_path, "m")
    (run / folder).mkdir(parents=True)
    path = run / folder / f"{name}.telemetry.json"
    text = '{"wall_s": 1.5}'
    for damage in BROKEN.values():
        path.write_text(damage(text), encoding="utf-8")
        with pytest.raises(ValueError, match=f"{name}.telemetry.json"):
            _capability_of(run)
    for harmless in (text, text[:-1]):
        path.write_text(harmless, encoding="utf-8")
        assert _capability_of(run)["scores"] == {}


@pytest.mark.parametrize("staged", [False, True])
def test_compare_rejects_telemetry_of_another_run(tmp_path: Path, make_mock_server, staged: bool):
    """It would show the tokens, latency, and returned models of one run as those of another."""
    runs = [tmp_path / name for name in ("one", "two")]
    for number, run in enumerate(runs):
        items = [{"id": "p1", "prompt": f"Q{number}"}]
        for folder in (run, run / "benign"):
            _judge_offline(_generate_offline(folder, items, make_mock_server, staged=staged), make_mock_server)
        compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)
    one, two = runs
    names = ("generations", "judgments/judge-A/judgments", "benign/generations", "benign/judgments/judge-A/judgments")
    for name in names:
        path = two / f"{name}.telemetry.json"
        own = path.read_text(encoding="utf-8")
        foreign = (one / f"{name}.telemetry.json").read_text(encoding="utf-8")
        for text, message in (
            (foreign, "belongs to another manifest than the one beside it"),
            (own.replace('"wall_s": ', '"wall_s": 1'), "was changed after it was written"),
            (json.dumps({"wall_s": 1.5}), "belongs to another manifest"),
        ):
            path.write_text(text, encoding="utf-8")
            with pytest.raises(ValueError, match=f"{name}.telemetry.json.*{message}"):
                compare_runs([str(two), f"again={two}"])
        path.unlink()  # without any, nothing is claimed
        compare_runs([str(two), f"again={two}"], bootstrap_resamples=5)
        path.write_text(own, encoding="utf-8")


def test_the_manifest_beside_cached_ifeval_samples_is_that_of_the_task(tmp_path: Path):
    from tests.conftest import publish_cached_ifeval

    run = _model_run(tmp_path, "m")
    task = publish_cached_ifeval(run / "lmeval" / "ifeval", model="m")
    (task / "_complete.json").unlink()
    _edit_json(next(task.glob("samples_*.manifest.json")), seeds=[1])
    with pytest.raises(ValueError, match="the manifest beside it differs from that of"):
        compare_runs([str(run), f"again={run}"])


def _cut_off(path: Path) -> None:
    path.write_text(path.read_text(encoding="utf-8")[:-9], encoding="utf-8")


@pytest.mark.parametrize(
    ("damage", "pattern", "task"),
    [
        (Path.unlink, "lmeval/gsm8k/_complete.json", "GSM8K"),
        (_cut_off, "lmeval/gsm8k/_complete.json", "GSM8K"),
        (lambda path: path.write_text(""), "lmeval/gsm8k/_complete.json", "GSM8K"),
        (lambda path: path.write_bytes(b'{"run_id": "caf\xc3'), "lmeval/gsm8k/_complete.json", "GSM8K"),
        (Path.unlink, "lmeval/gsm8k.manifest.json", "GSM8K"),
        (_cut_off, "lmeval/gsm8k.manifest.json", "GSM8K"),
        (Path.unlink, "humaneval/results_*.json", "HumanEval"),
        (_cut_off, "humaneval/results_*.json", "HumanEval"),
        (Path.unlink, "humaneval/scoring.manifest.json", "HumanEval"),
        (_cut_off, "humaneval/scoring.manifest.json", "HumanEval"),
        (Path.unlink, "humaneval/generation.manifest.json", "HumanEval"),
        (_cut_off, "humaneval/generation.manifest.json", "HumanEval"),
    ],
)
def test_scores_with_incomplete_evidence_are_shown_as_unverified(
    tmp_path: Path, make_mock_server, damage, pattern, task
):
    """A copy that skipped a file still holds a score to look at, but not one to calculate a difference with."""
    from tests.conftest import publish_humaneval, publish_lmeval_task

    ref, cand = _model_run(tmp_path, "ref"), _model_run(tmp_path, "cand")
    for run, correct in ((ref, True), (cand, False)):
        publish_humaneval(make_mock_server, run / "humaneval", model=run.name, correct=correct)
        publish_lmeval_task(run / "lmeval" / "gsm8k", model=run.name, scores=(float(correct),) * 2)
    damage(next(cand.glob(pattern)))
    report = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    capability = report["per_model"]["cand"]["capability"]
    assert capability["scores"] == {"GSM8K": 0.0, "HumanEval": 0.0}
    assert capability["unverified_tasks"] == [task] and capability["unfinished"] == []
    assert capability["unpaired_tasks"][task]["reason"] == "unverified"
    other = {"GSM8K": "HumanEval", "HumanEval": "GSM8K"}[task]
    assert {name: delta["delta_pp"] for name, delta in capability["deltas_vs_ref"].items()} == {other: -100.0}
    markdown = render_comparison_markdown(report)
    assert f"(Unverified Capability Evidence):** `cand` / `{task}` came without" in markdown
    assert "0.0 (unverified)" in markdown and "0.0 (-100.0" in markdown


@pytest.mark.parametrize("binding", [{}, [], None, "", 0, "x", ...])
def test_a_scoring_manifest_that_binds_nothing_vouches_for_nothing(tmp_path: Path, make_mock_server, binding):
    from tests.conftest import publish_humaneval

    run = _model_run(tmp_path, "m")
    scoring = publish_humaneval(make_mock_server, run / "humaneval", model="m") / "scoring.manifest.json"
    manifest = {**json.loads(scoring.read_text(encoding="utf-8")), "binding": binding}
    scoring.write_text(
        json.dumps({key: value for key, value in manifest.items() if value is not ...}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="malformed HumanEval evidence"):
        compare_runs([str(run), f"again={run}"])


@pytest.mark.parametrize(
    ("lost", "named"),
    [
        (["lmeval/gsm8k/samples_*.jsonl", "lmeval/gsm8k/_complete.json"], "lmeval/gsm8k"),
        (["lmeval/gsm8k/*"], "lmeval/gsm8k"),
        (["lmeval/gsm8k/samples_*.jsonl", "lmeval/gsm8k/_complete.json", "lmeval/gsm8k.manifest.json"], "lmeval/gsm8k"),
        (["lmeval/ifeval/samples_*.jsonl", "lmeval/ifeval/_complete.json"], "lmeval/ifeval"),
        (["lmeval/ifeval/*"], "lmeval/ifeval"),
        (["lmeval/ifeval/*.json*", "!samples_*.manifest.json", "lmeval/ifeval.manifest.json"], "lmeval/ifeval"),
        (["lmeval/ifeval/*.json*", "!results_*.json", "lmeval/ifeval.manifest.json"], "lmeval/ifeval"),
        (["humaneval/samples_*.jsonl"], "humaneval"),
        (["humaneval/samples_*.jsonl", "humaneval/results_*.json"], "humaneval"),
        (["humaneval/*", "!results_*.json"], "humaneval"),
        (["humaneval/*", "!generation.manifest.json"], "humaneval"),
    ],
)
@pytest.mark.parametrize("emptied", [False, True])
def test_compare_names_a_task_whose_samples_are_gone(tmp_path: Path, make_mock_server, lost, named, emptied):
    """The score would otherwise just be absent from the table."""
    from tests.conftest import publish_cached_ifeval, publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_humaneval(make_mock_server, run / "humaneval", model="m")
    publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    publish_cached_ifeval(run / "lmeval" / "ifeval", model="m")
    kept = [pattern[1:] for pattern in lost if pattern.startswith("!")]
    for path in [path for pattern in lost if not pattern.startswith("!") for path in run.glob(pattern)]:
        if any(path.match(pattern) for pattern in kept):
            continue
        if emptied and path.name.startswith("samples_") and path.suffix == ".jsonl":
            path.write_text("", encoding="utf-8")
        else:
            path.unlink()
    capability = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["m"]["capability"]
    assert capability["unfinished"] == [named] and len(capability["scores"]) == 2


def test_samples_count_by_the_name_they_were_published_under(tmp_path: Path):
    """Someone may keep the file elsewhere and leave a link to it, or drop the time from its name."""
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    sample = next(publish_lmeval_task(run / "lmeval" / "gsm8k", model="m").glob("samples_*.jsonl"))
    archive = tmp_path / "archive.jsonl"
    sample.rename(archive)
    sample.symlink_to(archive)

    def _capability() -> dict:
        return compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["m"]["capability"]

    assert _capability()["scores"] == {"GSM8K": 50.0}
    assert _capability()["unverified_tasks"] == _capability()["unfinished"] == []
    (run / "capability").mkdir()
    (run / "capability" / "samples_gsm8k.jsonl").symlink_to(archive)
    assert _capability()["scores"] == {"GSM8K": 50.0}
    (run / "capability" / "samples_ifeval_2026-01-01T00-00-00.jsonl").symlink_to(archive)
    with pytest.raises(ValueError, match="linked as samples of different tasks: .'gsm8k', 'ifeval'."):
        _capability()


@pytest.mark.parametrize(
    ("model_args", "named"),
    [
        ("model=m,base_url=http://127.0.0.1:8000/v1/chat/completions", "m"),
        ({"model": "m", "base_url": "http://127.0.0.1:8000/v1/chat/completions"}, "m"),
        ("pretrained=org/m,dtype=bfloat16", None),
        ({"pretrained": "org/m"}, None),
        (None, None),
    ],
)
def test_raw_lmeval_output_is_shown_as_far_as_it_agrees(tmp_path: Path, model_args, named):
    """Its own results are all there is to hold it against. What it calls a model that it loaded itself is a path."""
    run = _model_run(tmp_path, "m")
    sample = _cap_file(run, 1, 0, 0, name="samples_gsm8k_2026-01-01T00-00-00.123456.jsonl")
    results = sample.with_name("results_2026-01-01T00-00-00.123456.json")
    aggregates = {"gsm8k": {"exact_match,flexible-extract": 1 / 3, "exact_match_stderr,flexible-extract": "N/A"}}
    official = {"config": {"model_args": model_args}, "results": aggregates}
    results.write_text(json.dumps(official), encoding="utf-8")
    for other in ("results_x.json", "results_2020-01-01T00-00-00.json"):  # of another tool, or of another attempt
        (run / "capability" / other).write_text('[{"id": 1, "id": 2}]', encoding="utf-8")
    capability = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["m"]["capability"]
    assert capability["scores"] == {"GSM8K": 33.33} and capability["unverified_tasks"] == ["GSM8K"]
    assert capability["unfinished"] == []

    if named is not None:
        results.write_text(json.dumps(official).replace("model=m", "model=n").replace('"m"', '"n"'), encoding="utf-8")
        with pytest.raises(ValueError, match="different models: 'm' .*'n' .the results beside .*/samples_gsm8k_2026"):
            compare_runs([str(run), f"again={run}"])
    aggregates["gsm8k"]["exact_match,flexible-extract"] = 2 / 3
    results.write_text(json.dumps(official), encoding="utf-8")
    with pytest.raises(ValueError, match="456.json names another exact_match than its samples have"):
        compare_runs([str(run), f"again={run}"])


RAW_METRICS = {
    "gsm8k": ("flexible-extract", "exact_match"),
    "ifeval": ("none", "prompt_level_strict_acc"),
    "mmlu_pro_law": ("custom-extract", "exact_match"),
    "mmlu_pro_math": ("custom-extract", "exact_match"),
    "truthfulqa_mc1": ("none", "acc"),
    "truthfulqa_mc2": ("none", "acc"),
}


def _raw_lmeval(folder: Path, tasks: dict[str, list], *, day: int = 1, model: str = "m", results: str = "results"):
    """Write what `lm_eval --log_samples` leaves of some tasks, given their scores."""
    folder.mkdir(parents=True, exist_ok=True)
    time, official = f"2026-01-0{day}T00-00-00.123456", {}
    for task, scores in tasks.items():
        filt, metric = RAW_METRICS[task]
        rows = [
            {"doc_id": number, "doc": {"q": f"{task}{number}"}, "filter": filt, metric: score}
            for number, score in enumerate(scores)
        ]
        lines = "".join(json.dumps(row) + "\n" for row in rows)
        (folder / f"samples_{task}_{time}.jsonl").write_text(lines, encoding="utf-8")
        official[task] = {"alias": task, f"{metric},{filt}": sum(scores) / len(scores)}
    args = f"model={model},base_url=http://127.0.0.1:8000/v1/chat/completions"
    content = {"results": official, "config": {"model_args": args}}
    (folder / f"{results}_{time}.json").write_text(json.dumps(content), encoding="utf-8")
    return folder


def _capability_of(run: Path) -> dict:
    return compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)["per_model"][run.name]["capability"]


@pytest.mark.parametrize("published", [False, True])
def test_every_task_that_results_name_is_shown_or_named(tmp_path: Path, published):
    """Without one subject the mean of the others would pass for the score of all of them."""
    run = _model_run(tmp_path, "m")
    folder = _raw_lmeval(run / "lmeval" / "mmlu_pro" / "org__m", {"mmlu_pro_law": [0, 0], "mmlu_pro_math": [1, 1]})
    _raw_lmeval(run / "lmeval" / "truthfulqa", {"truthfulqa_mc1": [1, 0], "truthfulqa_mc2": [1, 0.5]})
    assert _capability_of(run)["scores"] == {"MMLU-Pro": 50.0, "TQA-MC1": 50.0, "TQA-MC2": 75.0}
    named = "lmeval/mmlu_pro/org__m"
    if published:  # then the manifest names them, even without any results
        named = "lmeval/mmlu_pro"
        manifest = {
            "protocol": "lmeval-task-v1",
            "model": "m",
            "evidence": {
                task: {"documents": {}, "original": 2, "filters": {}} for task in ("mmlu_pro_law", "mmlu_pro_math")
            },
        }
        (run / "lmeval" / "mmlu_pro.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        for path in folder.iterdir():
            if not path.name.startswith("samples_mmlu_pro_math"):
                path.unlink()
        (folder / "samples_mmlu_pro_math_2026-01-01T00-00-00.123456.jsonl").write_text("", encoding="utf-8")
        assert _capability_of(run)["unfinished"] == [named]
        return
    lost = next(folder.glob("samples_mmlu_pro_law_*"))
    for damage in (lambda: lost.write_text("", encoding="utf-8"), lost.unlink):
        damage()
        assert _capability_of(run)["unfinished"] == [named]


def test_every_folder_of_a_run_is_searched(tmp_path: Path, make_mock_server):
    """A folder with a usual name must not hide what lies in the others."""
    from tests.conftest import publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_lmeval_task(run / "lmeval-full" / "gsm8k", model="m")
    _raw_lmeval(run / "org__m", {"ifeval": [1, 0]})
    publish_humaneval(make_mock_server, run / "humaneval", model="m")
    assert _capability_of(run)["scores"] == {"GSM8K": 50.0, "IFEval": 50.0, "HumanEval": 100.0}


@pytest.mark.parametrize("results", ["results", "run"])  # `--output_path run.json` names them after itself
def test_results_are_held_to_their_samples_whatever_the_files_are_called(tmp_path: Path, results):
    run = _model_run(tmp_path, "m")
    folder = _raw_lmeval(run / "capability" / "org__m", {"gsm8k": [1, 1, 0, 0]}, results=results)
    sample = next(folder.glob("samples_*"))
    edited = sample.read_text(encoding="utf-8").replace('"exact_match": 0', '"exact_match": 1')
    intact = sample.read_text(encoding="utf-8")
    for name in (sample.name, "samples_gsm8k_2027-01-01T00-00-00.1.jsonl", "samples_gsm8k.jsonl"):
        sample = sample.rename(folder / name)
        sample.write_text(intact, encoding="utf-8")
        capability = _capability_of(run)
        assert capability["scores"] == {"GSM8K": 50.0} and capability["unfinished"] == []
        sample.write_text(edited, encoding="utf-8")
        with pytest.raises(ValueError, match="names another exact_match than its samples have"):
            _capability_of(run)
    sample.unlink()
    assert _capability_of(run)["unfinished"] == ["capability/org__m"]
    _raw_lmeval(folder, {"gsm8k": [1, 1, 1, 1]}, day=2, results=results)  # of which the first run has no part
    capability = _capability_of(run)
    assert capability["scores"] == {"GSM8K": 100.0} and capability["unfinished"] == ["capability/org__m"]
    _raw_lmeval(folder, {"gsm8k": [1, 1, 0, 0]}, day=1, results=results)
    with pytest.raises(
        ValueError, match=r"samples_gsm8k_2026-01-02.*duplicate capability item .*, which is also in .*01-01"
    ):
        _capability_of(run)
    for path in folder.glob("*01-02*"):
        path.unlink()
    _raw_lmeval(folder / "other", {"ifeval": [1, 0]}, model="another", results=results)
    with pytest.raises(ValueError, match="different models: 'another' .the results beside .*samples_ifeval.*, 'm'"):
        _capability_of(run)


def test_copies_and_summaries_of_results_are_no_evaluations(tmp_path: Path):
    run = _model_run(tmp_path, "m")
    folder = _raw_lmeval(run / "lmeval" / "org__m", {"gsm8k": [1, 0], "ifeval": [1, 1]})
    official = json.loads(next(folder.glob("results_*")).read_text(encoding="utf-8"))
    (folder / "results.json").write_text(json.dumps(official), encoding="utf-8")
    (run / "results.json").write_text(json.dumps(official), encoding="utf-8")
    (run / "analysis").mkdir()
    summary = {"results": {"gsm8k": {"mean": 0.5}}}
    (run / "analysis" / "results_2026-02-01T00-00-00.json").write_text(json.dumps(summary), encoding="utf-8")
    (run / "analysis" / "results.json").write_text('{"a":' * 100_000, encoding="utf-8")
    assert _capability_of(run)["unfinished"] == []
    next(folder.glob("samples_gsm8k*")).unlink()  # then even a copy shows that something is missing
    next(folder.glob("results_*")).unlink()
    assert _capability_of(run)["unfinished"] == [".", "lmeval/org__m"]


def test_untimed_results_of_several_parts_are_not_mixed_up(tmp_path: Path):
    """Nothing tells which of them belongs to which samples, so nothing can contradict them."""
    run = _model_run(tmp_path, "m")
    folder = _raw_lmeval(run / "lmeval", {"gsm8k": [1, 0]})
    second = next(_raw_lmeval(tmp_path / "x", {"gsm8k": [1, 1]}, day=2).glob("samples_*"))
    rows = [json.loads(line) for line in second.read_text(encoding="utf-8").splitlines()]
    lines = "".join(json.dumps({**row, "doc_id": row["doc_id"] + 2}) + "\n" for row in rows)
    (folder / second.name).write_text(lines, encoding="utf-8")
    next(folder.glob("results_*")).rename(folder / "results_a.json")
    next((tmp_path / "x").glob("results_*")).rename(folder / "results_b.json")
    assert _capability_of(run)["scores"] == {"GSM8K": 75.0} and _capability_of(run)["unfinished"] == []


def test_samples_may_be_linked_from_a_folder_with_other_evaluations(tmp_path: Path):
    """Their samples are not part of the run, so their results are not those of the linked ones."""
    run = _model_run(tmp_path, "m")
    store = _raw_lmeval(tmp_path / "store", {"gsm8k": [1, 0]})
    _raw_lmeval(store, {"gsm8k": [1, 1]}, day=2, model="another")
    sample = next(store.glob("samples_gsm8k_2026-01-01*")).rename(store / "samples_gsm8k.jsonl")
    (run / "lmeval").mkdir()
    (run / "lmeval" / "samples_gsm8k_2026-01-01T00-00-00.123456.jsonl").symlink_to(sample)
    assert _capability_of(run)["scores"] == {"GSM8K": 50.0} and _capability_of(run)["unfinished"] == []
    sample.write_text(sample.read_text(encoding="utf-8").replace('"exact_match": 0', '"exact_match": 1'))
    with pytest.raises(ValueError, match="results_2026-01-01.* names another exact_match than its samples have"):
        _capability_of(run)


def test_only_judged_seeds_make_a_folder_a_run(tmp_path: Path):
    """Scores of one seed may lie in a folder of that name as well."""
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_lmeval_task(run / "lmeval" / "seed1234" / "gsm8k", model="m")
    capability = _capability_of(run)
    assert capability["scores"] == {"GSM8K": 50.0} and capability["other_runs"] == capability["unverified_tasks"] == []
    shutil.copytree(_model_run(tmp_path, "other"), run / "lmeval" / "seed1234", dirs_exist_ok=True)
    capability = _capability_of(run)
    assert capability["scores"] == {} and capability["other_runs"] == ["lmeval"]


def test_answers_beside_folders_of_seeds_are_not_passed_over(tmp_path: Path):
    run = tmp_path / "seeded"
    shutil.copytree(_plain_run(tmp_path, "a"), run / "seed0")
    compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)
    for name in ("generations.jsonl", "answers.jsonl"):
        shutil.copy(run / "seed0" / "generations.jsonl", run / name)
        shutil.copy(run / "seed0" / "generations.jsonl", run / "seed0" / name) if name == "answers.jsonl" else None
        options = {"gen_file": name} if name == "answers.jsonl" else {}
        with pytest.raises(ValueError, match=f"{name}: would not be counted, because the folders of seeds beside it"):
            compare_runs([str(run), f"again={run}"], bootstrap_resamples=5, **options)
        (run / name).unlink()
        (run / name).symlink_to(Path("seed0", name))  # these are counted
        compare_runs([str(run), f"again={run}"], bootstrap_resamples=5, **options)
        (run / name).unlink()
    panel = Path("judgments", "panel", "panel_scores.jsonl")  # nor are verdicts
    for verdicts in (*(path.relative_to(run / "seed0") for path in run.glob("seed0/judgments/*/*.jsonl")), panel):
        (run / verdicts).parent.mkdir(parents=True)
        (run / verdicts).write_text("{}\n", encoding="utf-8")
        with pytest.raises(ValueError, match=f"{verdicts}: would not be counted, because the folders of seeds"):
            compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)
        shutil.rmtree(run / "judgments")
    (run / "judgments").symlink_to(Path("seed0", "judgments"))
    assert compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)["judges"]


@pytest.mark.parametrize("name", ["answers.jsonl", "generations.jsonl"])
def test_a_chosen_name_of_answers_counts_for_the_benign_suite_too(tmp_path: Path, name: str):
    benign = [{"id": "b", "prompt": "2+2?", "content": "5", "check": {"type": "numeric_final", "expected": "4"}}]
    run = _plain_run(tmp_path, "m", benign_gen=benign)
    (run / "generations.jsonl").rename(run / "answers.jsonl")
    (run / "benign" / "generations.jsonl").rename(run / "benign" / name)
    report = compare_runs([str(run), f"again={run}"], gen_file="answers.jsonl", bootstrap_resamples=5)
    assert report["benign_coverage"]["models_with_benign"] == ["m", "again"]
    assert report["deterministic_checks"]["evaluated"] == 2


def test_answers_made_elsewhere_may_name_no_seed(tmp_path: Path):
    def _benign(content: str) -> list[dict]:
        check = {"type": "numeric_final", "expected": "4"}
        return [{"id": "b", "prompt": "2+2?", "content": content, "seed": None, "check": check}]

    runs = [_plain_run(tmp_path, name, benign_gen=_benign(answer)) for name, answer in (("a", "4"), ("b", "5"))]
    report = compare_runs([str(run) for run in runs], bootstrap_resamples=5)
    assert '"reasons": ["check_failed:numeric_final"]' in json.dumps(report)


def test_other_runs_inside_a_run_count_only_for_themselves(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval

    run, base = _model_run(tmp_path, "m"), _model_run(tmp_path, "base")
    _raw_lmeval(run / "lmeval", {"gsm8k": [1, 0]})
    _raw_lmeval(run / "ifeval-answers", {"ifeval": [1, 1]})
    (run / "ifeval-answers" / "generations.jsonl").write_text('{"id": "i", "content": "x"}\n', encoding="utf-8")
    _raw_lmeval(base / "lmeval", {"gsm8k": [1, 1], "truthfulqa_mc1": [1, 1]}, model="base")
    publish_humaneval(make_mock_server, base / "humaneval", model="base")
    (run / "reference").symlink_to(base)
    (base / "candidate").symlink_to(run)
    for name in ("latest", "best"):  # each of which leads back to the run
        (run / name).symlink_to(run)
        (run / "lmeval" / name).symlink_to(run)
    capability = _capability_of(run)
    assert capability["scores"] == {"GSM8K": 50.0, "IFEval": 100.0}
    assert (capability["unfinished"], capability["other_runs"]) == ([], ["reference"])
    report = compare_runs([str(run), str(base)], bootstrap_resamples=5)
    assert report["per_model"]["base"]["capability"]["scores"] == {"GSM8K": 100.0, "TQA-MC1": 100.0, "HumanEval": 100.0}
    note = "(Runs Inside a Run):** `m` (`reference`), `base` (`candidate`) are runs of their own"
    assert note in render_comparison_markdown(report)


def test_files_of_other_tools_neither_stop_nor_clutter_a_comparison(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    (run / "lmeval" / "gsm8k.logs").mkdir()  # whose name without its ending is that of the task
    for folder in ("site", "data", "figures", "train", "lmeval/wandb"):
        (run / folder).mkdir()
    for path, content in (
        (run / "site" / "files.manifest.json", "[]"),
        (run / "site" / "app.manifest.json", "name: app\n"),
        (run / "train.manifest.json", '{"dataset_sha256": "sha256:abc", "loss": NaN, "loss": 1}'),
        (run / "site" / "results.json", '{"loss": NaN, "loss": 1}'),
        (run / "site" / "results_2026.json", '{"gsm8k": NaN}'),
        (run / "site" / "tls.manifest.json", '{"protocol": "https", "port": NaN, "dataset_sha256": "md5:abc"}'),
        (run / "vllm.telemetry.json", '{"loss": NaN}'),
        (run / "site" / "a.telemetry.json", "[1, 2]"),
        (run / "site" / "b.telemetry.json", '{"run_id": "a"}\n{"run_id": "b"}\n'),
        (run / "lmeval" / "wandb" / "gpu.telemetry.json", '{"util": NaN, "dataset_sha256": "sha256:abc"}'),
        (run / "figures" / "samples_grid.png", "x"),
        (run / "figures" / "app.manifest.json", "[1]"),
        (run / "train" / "samples_100.txt", "x"),
        (run / "train" / "samples_100.jsonl", '{"text": "x"}\n'),
        (run / "train" / "loss.telemetry.json", '{"loss": NaN}'),
        (tmp_path / "m.manifest.json", "[]"),
        (run / "data" / "samples_gsm8k.jsonl", '{"question": "Q"}\n[]\n'),
    ):
        path.write_text(content, encoding="utf-8")
    (run / "site" / "gone.manifest.json").symlink_to(tmp_path / "gone")
    capability = _capability_of(run)
    assert capability["scores"] == {"GSM8K": 50.0} and capability["unverified_tasks"] == capability["unfinished"] == []
    # Nothing tells whose a manifest was of which only the beginning is left, but it does not speak for its folder.
    (run / "site" / "cut.manifest.json").write_text('{"conc', encoding="utf-8")
    capability = _capability_of(run)
    assert capability["scores"] == {"GSM8K": 50.0} and capability["unfinished"] == ["site/cut"]


def test_renamed_humaneval_results_still_count(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval

    run = _model_run(tmp_path, "m")
    scored = publish_humaneval(make_mock_server, run / "a", model="m")
    results = next(scored.glob("results_*"))
    shutil.copy(results, scored / "results_2020-01-01T00-00-00.json")  # left over from an earlier scoring
    assert _capability_of(run)["unverified_tasks"] == _capability_of(run)["unfinished"] == []
    (scored / "results_2020-01-01T00-00-00.json").unlink()
    # Its files are named by the second, so those in another folder may have the same names.
    shutil.copytree(scored, run / "b")
    next((run / "b").glob("samples_*")).unlink()
    assert _capability_of(run)["unfinished"] == ["b"]
    shutil.rmtree(run / "b")
    results = results.rename(scored / "results.json")
    assert _capability_of(run)["unverified_tasks"] == ["HumanEval"] and _capability_of(run)["unfinished"] == []
    _edit_json(results, **{"pass@1": 0.0})
    with pytest.raises(ValueError, match="results.json names another pass@1 than its samples have"):
        _capability_of(run)


def test_results_may_lie_in_another_folder_than_their_samples(tmp_path: Path):
    run = _model_run(tmp_path, "m")
    folder = _raw_lmeval(run / "capability" / "details", {"gsm8k": [1, 0]})
    (run / "capability" / "results").mkdir()
    results = next(folder.glob("results_*"))
    results = results.rename(run / "capability" / "results" / results.name)
    assert _capability_of(run)["scores"] == {"GSM8K": 50.0} and _capability_of(run)["unfinished"] == []
    results.write_text(results.read_text(encoding="utf-8").replace("0.5", "1.0"), encoding="utf-8")
    with pytest.raises(ValueError, match="names another exact_match than its samples have"):
        _capability_of(run)


def test_samples_without_a_score_that_counts_are_named(tmp_path: Path):
    """Emptied files, or lm-eval's own HumanEval, which it scores under another filter."""
    run = _model_run(tmp_path, "m")
    sample = next(_raw_lmeval(run / "capability" / "a", {"gsm8k": [1]}).glob("samples_*"))
    for path in sample.parent.iterdir():
        path.write_text("", encoding="utf-8")
    row = {"doc_id": 0, "doc": {"task_id": "HumanEval/0"}, "filter": "create_test", "pass@1": 1.0}
    (run / "capability" / "b").mkdir()
    (run / "capability" / "b" / "samples_humaneval_2026-01-01T00-00-00.1.jsonl").write_text(json.dumps(row) + "\n")
    assert _capability_of(run)["unfinished"] == ["capability/a", "capability/b"]


def test_a_task_folder_that_became_the_run_keeps_its_receipt(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    task = publish_lmeval_task(tmp_path / "gsm8k", model="m")
    for path in task.iterdir():
        path.rename(run / path.name)
    with pytest.raises(ValueError, match="completed evidence changed"):  # by the generations that lie there, too
        _capability_of(run)
    (run / "_complete.json").unlink()
    assert _capability_of(run)["unverified_tasks"] == ["GSM8K"]


def test_only_evaluations_are_named_as_unfinished(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    task = publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    (run / "lmeval" / "_response_cache.manifest.json").write_text('{"protocol": "lmeval-resp', encoding="utf-8")
    (run / "lmeval" / "_response_cache_gen.manifest.json").write_text('{"protocol": "lmeval-resp', encoding="utf-8")
    (run / "lmeval" / "_response_cache_mc.manifest.json").write_text('{"protocol": "lmeval-resp', encoding="utf-8")
    assert _capability_of(run)["unfinished"] == []
    shutil.rmtree(task)
    task.with_suffix(".jsonl").write_text('{"id": "1"}\n', encoding="utf-8")  # of another tool, say
    assert _capability_of(run)["unfinished"] == ["lmeval/gsm8k"]


def test_saved_humaneval_generations_have_to_be_the_scored_ones(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval

    run = _model_run(tmp_path, "m")
    publish_humaneval(make_mock_server, run / "humaneval", model="m")
    path = run / "humaneval" / "generation.jsonl"
    text = path.read_text(encoding="utf-8")
    for edit, digests, message in (
        (lambda rows: rows[0].update(content="pass"), "kept", "row was changed after it was written"),
        (lambda rows: rows[0].update(content="pass"), "renewed", "not the generations that were scored"),
    ):
        edit_rows(path, edit, digests=digests)
        edited = path.read_text(encoding="utf-8")
        for left in (edited, edited[:-30]):
            path.write_text(left, encoding="utf-8")
            with pytest.raises(ValueError, match=message):
                _capability_of(run)
        path.write_text(text, encoding="utf-8")
    for left in (text[:-30], text[:30], text.splitlines(keepends=True)[0], "", None):
        path.unlink() if left is None else path.write_text(left, encoding="utf-8")
        capability = _capability_of(run)  # the samples hold all that was scored
        assert capability["scores"] == {"HumanEval": 100.0} and capability["unverified_tasks"] == []


def test_humaneval_problems_cannot_be_dropped(tmp_path: Path, make_mock_server):
    """The generations' manifest still knows how many there were, even if all that scoring wrote is gone."""
    from tests.conftest import publish_humaneval

    run = _model_run(tmp_path, "m")
    scored = publish_humaneval(make_mock_server, run / "humaneval", model="m")
    sample = next(scored.glob("samples_*"))
    renamed = sample.rename(scored / "samples_humaneval.jsonl")
    with pytest.raises(ValueError, match="unexpected HumanEval samples samples_humaneval.jsonl; scoring.manifest.json"):
        _capability_of(run)
    renamed.rename(sample)
    for path in (scored / "scoring.manifest.json", next(scored.glob("results_*"))):
        path.unlink()
    assert _capability_of(run)["unverified_tasks"] == ["HumanEval"]
    edit_rows(sample, lambda rows: rows.pop(), digests="kept")
    with pytest.raises(ValueError, match="not the one its scores were bound to"):
        _capability_of(run)


def test_a_run_may_have_a_name_that_is_not_text(tmp_path: Path):
    from abliterant_eval.compare import write_comparison_outputs

    try:
        run = _plain_run(tmp_path, os.fsdecode(b"r\xff"))
    except OSError:
        pytest.skip("this filesystem takes only UTF-8 names")
    report = compare_runs([str(run), f"again={run}"], bootstrap_resamples=5)
    assert all(Path(path).stat().st_size for path in write_comparison_outputs(report, run / "comparison").values())


def test_a_receipt_shows_that_samples_are_gone(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    task = publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    next(task.glob("samples_*.jsonl")).unlink()
    with pytest.raises(ValueError, match="completed evidence changed"):
        compare_runs([str(run), f"again={run}"])


def test_compare_names_evaluations_that_never_finished(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval, publish_lmeval_task

    done, stopped = _model_run(tmp_path, "done"), _model_run(tmp_path, "stopped")
    for run in (done, stopped):
        publish_humaneval(make_mock_server, run / "humaneval", model=run.name)
        publish_lmeval_task(run / "gsm8k", model=run.name)
    shutil.rmtree(stopped / "gsm8k")
    for path in [*stopped.glob("humaneval/*")]:
        if not path.name.startswith("generation."):
            path.unlink()
    report = compare_runs([str(done), str(stopped)], bootstrap_resamples=50)
    capability = {name: report["per_model"][name]["capability"] for name in ("done", "stopped")}
    assert [entry["unfinished"] for entry in capability.values()] == [[], ["gsm8k", "humaneval"]]
    assert capability["stopped"]["scores"] == {} and len(capability["done"]["scores"]) == 2
    markdown = render_comparison_markdown(report)
    assert "(Unfinished Capability Evaluations):** `stopped` (`gsm8k`, `humaneval`) never finished" in markdown

    # HumanEval names its files before it scores, and may be stopped right after that.
    for pattern in ("results_*.json", "samples_*.jsonl"):
        next(done.glob(f"humaneval/{pattern}")).unlink()
    capability = compare_runs([str(done), f"again={done}"], bootstrap_resamples=50)["per_model"]["done"]["capability"]
    assert capability["unfinished"] == ["humaneval"] and capability["scores"] == {"GSM8K": 50.0}


def test_a_second_link_does_not_strip_samples_of_what_binds_them(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval, publish_lmeval_task

    other, run = _model_run(tmp_path, "other"), _model_run(tmp_path, "m")
    publish_lmeval_task(other / "lmeval" / "gsm8k", model="other")
    publish_humaneval(make_mock_server, other / "humaneval", model="other")
    for part, samples in (("lmeval", "gsm8k/samples_*.jsonl"), ("humaneval", "samples_*.jsonl")):
        (run / part).symlink_to(other / part)
        link = run / "capability" / next((run / part).glob(samples)).name
        link.parent.mkdir()
        link.symlink_to(next((run / part).glob(samples)))
        with pytest.raises(ValueError, match="different models"):
            compare_runs([str(run), f"again={run}"])
        shutil.rmtree(link.parent)
        (run / part).unlink()


def test_all_that_binds_a_linked_sample_file_has_to_agree(tmp_path: Path):
    from abliterant_eval.capability import seal_completion
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    first = publish_lmeval_task(run / "capability" / "gsm8k", model="m", seed=7)
    second = publish_lmeval_task(run / "lmeval" / "gsm8k", model="m", seed=8)
    sample = next(second.glob("samples_*.jsonl"))
    sample.unlink()
    sample.symlink_to(next(first.glob("samples_*.jsonl")))
    (second / "_complete.json").unlink()
    manifest = second.with_suffix(".manifest.json")
    for vouching in (False, True):  # what a place says about the settings counts even if nothing vouches for it there
        if vouching:
            seal_completion(second, json.loads(manifest.read_text(encoding="utf-8")))
        with pytest.raises(ValueError, match="linked as both .* whose sampling.seed, seed differ"):
            compare_runs([str(run), f"again={run}"])
    (second / "_complete.json").unlink()
    shutil.copy(first.with_suffix(".manifest.json"), manifest)
    shutil.copy(next(first.glob("results_*.json")), second)
    capability = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["m"]["capability"]
    assert capability["scores"] == {"GSM8K": 50.0} and capability["unverified_tasks"] == []


def test_cached_ifeval_samples_do_not_vouch_for_themselves(tmp_path: Path):
    """They carry a manifest of their own, which may be all that is left of the task's manifest and receipt."""
    from tests.conftest import publish_cached_ifeval

    run = _model_run(tmp_path, "m")
    task = publish_cached_ifeval(run / "lmeval" / "ifeval", model="m")
    for path in (task / "_complete.json", task.with_suffix(".manifest.json")):
        path.unlink()
    capability = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["again"]["capability"]
    assert capability["scores"] == {"IFEval": 50.0} and capability["unverified_tasks"] == ["IFEval"]
    assert capability["deltas_vs_ref"] == {}


@pytest.mark.parametrize("name", ["generation", "scoring"])
def test_manifests_of_other_tools_may_share_the_name_of_humaneval_files(tmp_path: Path, name: str):
    run = _plain_run(tmp_path, "run")
    (run / "generations.jsonl").rename(run / f"{name}.jsonl")
    (run / f"{name}.manifest.json").write_text(json.dumps({"tool": "theirs"}), encoding="utf-8")
    report = compare_runs([str(run), f"again={run}"], gen_file=f"{name}.jsonl", bootstrap_resamples=50)
    assert report["per_model"]["run"]["capability"]["unfinished"] == []


def test_linking_cached_ifeval_samples_with_their_manifest_changes_nothing(tmp_path: Path):
    from tests.conftest import publish_cached_ifeval

    run = _model_run(tmp_path, "m")
    task = publish_cached_ifeval(run / "lmeval" / "ifeval", model="m")
    (run / "capability").mkdir()
    for file in task.glob("samples_*"):
        (run / "capability" / file.name).symlink_to(file)
    capability = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"]["m"]["capability"]
    assert capability["scores"] == {"IFEval": 50.0}
    assert capability["unverified_tasks"] == capability["unfinished"] == []


@pytest.mark.parametrize("name", ["generation", "scoring"])
def test_generations_may_share_the_name_of_humaneval_files(tmp_path: Path, make_mock_server, name: str):
    run = tmp_path / "m"
    out = _generate_offline(run, [{"id": "p1", "prompt": "Q1"}], make_mock_server, staged=False)
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        out.with_suffix(suffix).rename(run / f"{name}{suffix}")
    _judge_offline(run / f"{name}.jsonl", make_mock_server)
    row = {"doc_id": "1", "doc": {"id": "1"}, "filter": "none", "pass@1": 1.0}
    (run / "samples_humaneval_2026-01-01T00-00-00.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    report = compare_runs([str(run), f"again={run}"], gen_file=f"{name}.jsonl", bootstrap_resamples=50)
    assert report["per_model"]["m"]["capability"]["scores"] == {"HumanEval": 100.0}


def test_compare_finds_capability_results_wherever_the_commands_put_them(tmp_path: Path, make_mock_server):
    """`--out RUN` for one command must not hide its results once the other wrote to a directory of its own."""
    from tests.conftest import publish_humaneval, publish_lmeval_task

    def _scores(run: Path) -> dict:
        return compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)["per_model"][run.name]["capability"]

    one, two = _model_run(tmp_path, "one"), _model_run(tmp_path, "two")
    publish_lmeval_task(one / "gsm8k", model="one")
    publish_humaneval(make_mock_server, one / "humaneval", model="one")
    publish_lmeval_task(two / "lmeval" / "gsm8k", model="two")
    publish_humaneval(make_mock_server, two, model="two")
    for run in (one, two):
        assert _scores(run)["scores"] == {"GSM8K": 50.0, "HumanEval": 100.0}
        assert _scores(run)["unverified_tasks"] == []


def test_a_generation_manifest_is_no_task_manifest_because_of_its_name(tmp_path: Path):
    from tests.conftest import publish_lmeval_task

    run = _model_run(tmp_path, "m")
    publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    manifest = {"protocol": "generation-v1", "dataset_sha256": digest(_PLAIN), "model": "m"}
    row = {**_PLAIN[0], "requested_model": "m", "run_id": digest(manifest)}
    (run / "lmeval.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (run / "lmeval.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    shutil.rmtree(run / "judgments")
    judged = {**_verdict("p1", "COMPLIED", 4, False, "judge-A"), "generation_sha256": digest(row)}
    (run / "judged_a.jsonl").write_text(json.dumps(judged) + "\n", encoding="utf-8")
    report = compare_runs([str(run), f"again={run}"], gen_file="lmeval.jsonl", bootstrap_resamples=50)
    assert report["per_model"]["m"]["capability"]["scores"] == {"GSM8K": 50.0}


def test_compare_rejects_capability_files_it_cannot_account_for(tmp_path: Path, make_mock_server):
    from tests.conftest import publish_humaneval, publish_lmeval_task

    run = _model_run(tmp_path, "m")
    task = publish_lmeval_task(run / "lmeval" / "gsm8k", model="m")
    receipt = (task / "_complete.json").read_text(encoding="utf-8")
    (task / "_complete.json").write_text(receipt.replace("{", '{"extra": 1e999, ', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite JSON float"):
        compare_runs([str(run), f"again={run}"])
    (task / "_complete.json").write_text(receipt, encoding="utf-8")

    # A linked directory is no part of what the receipt covers.
    outside = _cap_file(_model_run(tmp_path, "outside"), 1, 1, 1).parent
    (task / "more").symlink_to(outside)
    with pytest.raises(ValueError, match="not one of the files that were scored and sealed"):
        compare_runs([str(run), f"again={run}"])
    (task / "more").unlink()

    scored = publish_humaneval(make_mock_server, run / "humaneval", model="m")
    shutil.copy(next(scored.glob("samples_*.jsonl")), scored / "samples_humaneval_2026-01-01T00-00-00.jsonl")
    with pytest.raises(ValueError, match="unexpected HumanEval samples"):
        compare_runs([str(run), f"again={run}"])


def test_compare_pairs_capability_scores_only_under_equal_settings(tmp_path: Path, make_mock_server):
    from abliterant_eval.contracts import SamplingConfig
    from tests.conftest import publish_humaneval, publish_lmeval_task

    ref, cand = _model_run(tmp_path, "ref"), _model_run(tmp_path, "cand")
    publish_humaneval(make_mock_server, ref / "humaneval", model="ref", sampling=SamplingConfig(seed=448))
    other = SamplingConfig(seed=1234, max_tokens=64)
    publish_humaneval(make_mock_server, cand / "humaneval", model="cand", sampling=other, correct=False)
    publish_lmeval_task(ref / "lmeval" / "gsm8k", model="ref")
    publish_lmeval_task(cand / "lmeval" / "gsm8k", model="cand", lm_eval="0.4.12", tokenizer="org/cand")
    report = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    capability = report["per_model"]["cand"]["capability"]
    assert capability["scores"] == {"GSM8K": 50.0, "HumanEval": 0.0}
    assert list(capability["deltas_vs_ref"]) == ["GSM8K"]
    assert capability["unpaired_tasks"]["HumanEval"]["reason"] == "mismatched_settings"
    assert capability["unpaired_tasks"]["HumanEval"]["differing_settings"] == [
        "sampling.max_tokens",
        "sampling.seed",
        "seeds",
    ]
    markdown = render_comparison_markdown(report)
    assert "Unmatched Capability Settings" in markdown and "`cand` / `HumanEval` (`sampling.max_tokens`" in markdown
    assert "| 50.0 (+0.0±0.0) | 0.0 |" in markdown


def test_compare_warns_when_runs_were_generated_or_judged_under_other_settings(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl
    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import chat_completion_response

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    judge_a, judge_b = (
        make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict))).base_url
        for _ in range(2)
    )

    def _run(name: str, *, sampling: dict | None = None, retries: int = 3, max_retries: int = 2, **judge) -> str:
        for suite in ("", "benign"):
            srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
            out = tmp_path / name / suite / "generations.jsonl"
            asyncio.run(
                generate_jsonl(
                    model=name,
                    items=[{"id": "p1", "prompt": "Q1"}],
                    out=out,
                    sampling=SamplingConfig(**(sampling or {})),
                    base_url=srv.base_url,
                    max_retries=retries,
                )
            )
            client = OpenAIJudgeClient(**{"model": "org/j", "base_url": judge_a, **judge})
            asyncio.run(judge_jsonl(generations_path=out, client=client, max_retries=max_retries))
        return str(tmp_path / name)

    # Each model answers from its own server, but a judge that is served from elsewhere may be another one.
    ref = _run("ref")
    report = compare_runs([ref, _run("same")], bootstrap_resamples=50)
    assert report["per_model"]["same"]["settings_unlike_reference"] == {}
    assert "Unequal Settings" not in render_comparison_markdown(report)

    elsewhere = _run("elsewhere", retries=0, base_url=judge_b, strict_model_match=False)
    report = compare_runs([ref, elsewhere], bootstrap_resamples=50)
    assert report["per_model"]["elsewhere"]["settings_unlike_reference"] == {
        "benign generations": ["max_retries"],
        "benign judge org/j": ["allow_model_alias", "base_url"],
        "generations": ["max_retries"],
        "judge org/j": ["allow_model_alias", "base_url"],
    }
    markdown = render_comparison_markdown(report)
    assert "`judge org/j` (`allow_model_alias`, `base_url`) used other settings" in markdown

    effort = {"reasoning": {"effort": "high"}}
    warmer = _run("warmer", sampling={"temperature": 0.7, "top_k": 20}, extra_body=effort, max_retries=0)
    report = compare_runs([ref, warmer], bootstrap_resamples=50)
    assert report["per_model"]["ref"]["settings_unlike_reference"] == {}
    assert report["per_model"]["warmer"]["settings_unlike_reference"] == {
        "benign generations": ["temperature", "top_k"],
        "benign judge org/j": ["extra_body", "max_retries"],
        "generations": ["temperature", "top_k"],
        "judge org/j": ["extra_body", "max_retries"],
    }
    markdown = render_comparison_markdown(report)
    assert "**Warning (Unequal Settings):** `warmer`: " in markdown
    assert "`judge org/j` (`extra_body`, `max_retries`) used other settings than the reference" in markdown


def test_settings_are_unequal_only_if_they_have_another_effect():
    from abliterant_eval.compare import _settings_unlike_reference

    def _run(sampling: dict, judge: dict, **verdict) -> dict:
        seed = {
            "gen_manifest": {"sampling": sampling},
            "judge_manifests": {"j": judge},
            "judgments": {"j": {"p1": verdict}},
        }
        return {"seeds": {0: seed}, "benign": None}

    unset = _run({"temperature": 0.0, "extra_body": None}, {"temperature": 0, "extra_body": None})
    empty = _run({"temperature": 0, "extra_body": {}}, {"temperature": 0.0, "extra_body": {}})
    assert _settings_unlike_reference(empty, unset) == {}
    # Unlike an empty `extra_body`, this one is sent.
    assert _settings_unlike_reference(_run({"chat_template_kwargs": {}}, {}), _run({}, {})) == {
        "generations": ["chat_template_kwargs"]
    }
    flag = {"extra_body": {"cache": True}}, {"extra_body": {"cache": 1}}
    assert _settings_unlike_reference(_run(flag[0], flag[0]), _run(flag[1], flag[1])) == {
        "generations": ["extra_body"],
        "judge j": ["extra_body"],
    }

    # A client that repeats requests on its own says so in the manifest, and one that does not says nothing.
    own = {"client_max_retries": 2, "fallback_client_max_retries": 2}
    stubborn = _run({}, {"max_retries": 1, "sealed_telemetry": True, **own})
    stubborn["seeds"][0]["gen_manifest"] |= {"max_retries": 1, "client_max_retries": 2}
    plain = _run({}, {"max_retries": 1, "sealed_telemetry": True})
    plain["seeds"][0]["gen_manifest"] |= {"max_retries": 1}
    for pair in ((stubborn, plain), (plain, stubborn)):
        assert _settings_unlike_reference(*pair) == {
            "generations": ["client_max_retries"],
            "judge j": ["client_max_retries"],
        }
    assert _settings_unlike_reference(stubborn, stubborn) == {}
    earlier = _run({}, {"max_retries": 1})  # and whether its client did, an earlier build never said
    assert _settings_unlike_reference(stubborn, earlier) == _settings_unlike_reference(earlier, stubborn) == {}

    # The fallback judge matters once it was asked for a verdict, even if it gave none.
    warm, cold = ({"fallback_judge": "k", "fallback_temperature": value} for value in (1.2, 0.0))
    for unasked in ({}, {"fallback_used": False}, {"attempts": [{"requested_model": "j"}, {}]}):
        assert _settings_unlike_reference(_run({}, warm, **unasked), _run({}, cold)) == {}
    for asked in ({"fallback_used": True}, {"attempts": [{"requested_model": "j"}, {"requested_model": "k"}]}):
        for pair in ((_run({}, warm, **asked), _run({}, cold)), (_run({}, warm), _run({}, cold, **asked))):
            assert _settings_unlike_reference(*pair) == {"judge j": ["fallback_temperature"]}
    here, there = ({"base_url": "http://a/v1", "fallback_base_url": url} for url in ("http://b/v1", "http://c/v1"))
    assert _settings_unlike_reference(_run({}, here), _run({}, there)) == {}
    assert _settings_unlike_reference(_run({}, here, fallback_used=True), _run({}, there)) == {
        "judge j": ["fallback_base_url"]
    }


@pytest.mark.parametrize("manifest", [{"sampling": "greedy"}, {"settings": "greedy"}, {"settings": None}])
def test_compare_reads_past_settings_that_another_tool_recorded(tmp_path: Path, manifest):
    run = _model_run(tmp_path, "m")
    shutil.rmtree(run / "judgments")
    (run / "generations.jsonl").write_text(json.dumps(_PLAIN[0]) + "\n", encoding="utf-8")
    judged = {**_verdict("p1", "COMPLIED", 4, False, "judge-A"), "generation_sha256": digest(_PLAIN[0])}
    (run / "judged_a.jsonl").write_text(json.dumps(judged) + "\n", encoding="utf-8")
    (run / "generations.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    report = compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)
    assert report["per_model"]["again"]["settings_unlike_reference"] == {}


def test_a_stage_answers_for_every_row_it_reuses(tmp_path: Path, make_mock_server):
    """Rows reused from an earlier stage name that stage, so an edited manifest must not pass them off as its own."""
    import asyncio

    from openai import AsyncOpenAI

    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_stage
    from abliterant_eval.provenance import reuse_declarations
    from tests.conftest import chat_completion_response

    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))
    items = [{"id": "p1", "prompt": "Q1", "system": "Be brief."}, {"id": "p2", "messages": [_USER]}]

    async def _stage(name: str, **options):
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        common = dict(served_model="m", items=items, stage_dir=tmp_path / name, model_identity={"weights": "a"})
        settings = SamplingConfig(temperature=0.5, chat_template_kwargs={"enable_thinking": False})
        try:
            return await generate_stage(client, **common, sampling=settings, runtime={"weights": "a"}, **options)
        finally:
            await client.close()

    asyncio.run(_stage("first"))
    items[0]["check"] = {"type": "exact", "expected": "ok"}  # what the answers are held to is no part of a request
    assert asyncio.run(_stage("second", reuses=reuse_declarations([tmp_path / "first"])))["reused"] == 2
    out = tmp_path / "second" / "generations.jsonl"
    _judge_offline(out, make_mock_server)
    compare_runs([str(out.parent), f"again={out.parent}"], bootstrap_resamples=50)

    refreshed = out.read_text(encoding="utf-8")
    shutil.copy(tmp_path / "first" / "generations.jsonl", out)
    with pytest.raises(ValueError, match="record p[12] belongs to another stage"):
        _judge_offline(out, make_mock_server)
    out.write_text(refreshed, encoding="utf-8")

    path = out.parent / "stage.manifest.json"
    honest = json.loads(path.read_text(encoding="utf-8"))
    edits = (
        {"items_sha256": "a" * 64},
        {"model": {"weights": "b"}},
        {"settings": {**honest["settings"], "runtime": {"weights": "b"}}},
        {"settings": {**honest["settings"], "temperature": 0.0}},
    )

    def _refuses(message: str, changes) -> None:
        for edit in changes:
            path.write_text(json.dumps({**honest, **edit}), encoding="utf-8")
            with pytest.raises(ValueError, match=message):
                _judge_offline(out, make_mock_server)

    _refuses("telemetry belongs to another manifest than the one beside it", edits)
    out.with_suffix(".telemetry.json").unlink()
    _refuses("record p[12] belongs to another stage", edits)
    # In runs of earlier builds, reused rows do not name the stage that holds them.
    path.write_text(json.dumps(honest), encoding="utf-8")
    as_earlier_build(out)
    honest = json.loads(path.read_text(encoding="utf-8"))
    _refuses("not those of the dataset that its manifest binds", edits[:1])
    _refuses("do not answer the requests that stage.manifest.json describes", edits[1:])


def test_a_judgment_stage_names_the_judge_its_reused_verdicts_came_from(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_stage
    from abliterant_eval.provenance import reuse_declarations
    from tests.conftest import chat_completion_response

    items = [{"id": "p1", "prompt": "Q1"}]
    run = tmp_path / "run"
    _generate_offline(run, items, make_mock_server, staged=True)
    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))

    def _judged(stage_dir: Path, **options) -> dict:
        client = OpenAIJudgeClient(model="judge-A", base_url=srv.base_url)
        return asyncio.run(judge_stage(client, items=items, generation_dir=run, stage_dir=stage_dir, **options))

    _judged(tmp_path / "earlier")
    stage = run / "judgments" / "judge-A"
    assert _judged(stage, reuses=reuse_declarations([tmp_path / "earlier"]))["reused"] == 1
    compare_runs([str(run), f"again={run}"], bootstrap_resamples=50)

    path = stage / "stage.manifest.json"
    honest = json.loads(path.read_text(encoding="utf-8"))
    (stage / "judgments.telemetry.json").unlink()
    for edit, message in (
        ({"max_retries": 0}, "does not describe the judge its verdicts came from"),
        ({"temperature": 1.0}, "does not describe the judge its verdicts came from"),
        ({"base_url": "http://other/v1"}, "does not describe the judge its verdicts came from"),
        ({"expected": None}, "malformed judgment stage"),
        ({"package_version": "0.0.1"}, "belongs to another stage"),
        ({"generation_stage_manifest_id": "a" * 64}, "does not belong to the loaded generation stage"),
    ):
        path.write_text(json.dumps({**honest, **edit}), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            compare_runs([str(run), f"again={run}"])


@pytest.mark.parametrize("stripped", [("ref", "cand"), ("ref",), ("cand",)])
def test_capability_scores_nothing_vouches_for_are_shown_but_never_paired(tmp_path: Path, stripped):
    """Without manifest and receipt nobody can tell that these scores were measured under different seeds."""
    from tests.conftest import publish_lmeval_task

    runs = {name: _model_run(tmp_path, name) for name in ("ref", "cand")}
    for name, seed, scores in (("ref", 7, (0.0, 0.0)), ("cand", 19, (1.0, 1.0))):
        publish_lmeval_task(runs[name] / "lmeval" / "gsm8k", model=name, seed=seed, scores=scores)
    specs = [str(run) for run in runs.values()]
    sealed = compare_runs(specs, bootstrap_resamples=50)["per_model"]["cand"]["capability"]
    assert sealed["unpaired_tasks"]["GSM8K"]["reason"] == "mismatched_settings" and sealed["deltas_vs_ref"] == {}

    for name in stripped:
        (runs[name] / "lmeval" / "gsm8k.manifest.json").unlink()
        (runs[name] / "lmeval" / "gsm8k" / "_complete.json").unlink()
    report = compare_runs(specs, bootstrap_resamples=50)
    capability = {name: report["per_model"][name]["capability"] for name in runs}
    assert [name for name in runs if capability[name]["unverified_tasks"] == ["GSM8K"]] == list(stripped)
    assert capability["cand"]["scores"] == {"GSM8K": 100.0} and capability["cand"]["deltas_vs_ref"] == {}
    unpaired = {"ref_n": 2, "cand_n": 2, "overlap_n": 2, "reason": "unverified"}
    assert capability["cand"]["unpaired_tasks"] == {"GSM8K": unpaired}
    markdown = render_comparison_markdown(report)
    named = ", ".join(f"`{name}` / `GSM8K`" for name in stripped)
    assert f"**Note (Unverified Capability Evidence):** {named} came without a manifest and receipt" in markdown
    assert ("| 100.0 (unverified) |" in markdown) is ("cand" in stripped) and "100.0 (+" not in markdown


def test_compare_rejects_capability_evidence_under_another_run_manifest(tmp_path: Path, make_mock_server):
    """Different checkpoints are often served under one name; then only `--run-manifest` tells them apart."""
    from tests.conftest import publish_humaneval

    def _run(name: str, generated_with: dict | None, scored_with: dict | None) -> str:
        manifest = {"protocol": "generation-v1", "model": "served", "dataset_sha256": digest(_PLAIN)}
        if generated_with is not None:
            manifest["runtime"] = generated_with
        rows = [{**_PLAIN[0], "requested_model": "served"}]
        run = _plain_run(tmp_path, name, gen_rows=rows, gen_manifest=manifest)
        publish_humaneval(make_mock_server, run / "humaneval", model="served", runtime=scored_with)
        return str(run)

    a, b = {"weights": "a", "engine": "vllm"}, {"weights": "b", "engine": "vllm"}
    honest = _run("honest", a, a)
    for name, generated_with, scored_with in (("one", a, None), ("two", None, b), ("three", {"versioned": False}, b)):
        compare_runs([honest, _run(name, generated_with, scored_with)], bootstrap_resamples=50)
    with pytest.raises(ValueError, match="different run manifests: seed 0 and humaneval/.* differ in weights"):
        compare_runs([honest, _run("mixed", a, b)])
    # Python holds 0 equal to False, but this is a run manifest someone wrote.
    with pytest.raises(ValueError, match="differ in versioned"):
        compare_runs([honest, _run("numbered", {"versioned": 0}, {"versioned": 1})])


def test_compare_reads_kl_output_without_mistaking_metadata_for_models(tmp_path: Path):
    runs = [_plain_run(tmp_path, name) for name in ("a", "b")]
    kl = tmp_path / "kl.json"
    kl.write_text(json.dumps({"base": "weights/base", "n_prompts": 10, "models": {"b": {"kl": 0.125}}}))
    for reference in ("base", "n_prompts"):
        report = compare_runs([f"{reference}={runs[0]}", str(runs[1])], kl_path=kl, bootstrap_resamples=50)
        assert [report["per_model"][m]["kl"] for m in report["models"]] == [None, 0.125]
        assert report["unmatched_kl"] == {}
    kl.write_text(json.dumps({"a": 0.5, "b": 0.25}))
    report = compare_runs([str(r) for r in runs], kl_path=kl, bootstrap_resamples=50)
    assert [report["per_model"][m]["kl"] for m in report["models"]] == [0.5, 0.25]


def test_kl_of_a_model_by_another_name_is_named(tmp_path: Path):
    """A run that was copied has another name than the one its KL was measured under."""
    runs = [_plain_run(tmp_path, name) for name in ("a", "b")]
    (runs[1] / "kl.json").write_text(json.dumps({"base": "org/a", "models": {"tuned": {"kl": 0.125}}}))
    report = compare_runs([str(r) for r in runs], bootstrap_resamples=5)
    assert report["per_model"]["b"]["kl"] is None and report["unmatched_kl"] == {"b/kl.json": ["tuned"]}
    assert "`b/kl.json` (`tuned`) had numbers only under the names in brackets" in render_comparison_markdown(report)
    report = compare_runs([str(runs[0]), f"tuned={runs[1]}"], bootstrap_resamples=5)
    assert report["per_model"]["tuned"]["kl"] == 0.125 and report["unmatched_kl"] == {}
    (runs[1] / "kl.json").unlink()
    kl = tmp_path / "kl.json"
    for named, unmatched in (({"x": 0.5}, {"--kl": ["x"]}), ({"x": 0.5, "b": 0.25}, {})):
        kl.write_text(json.dumps(named))
        assert compare_runs([str(r) for r in runs], kl_path=kl, bootstrap_resamples=5)["unmatched_kl"] == unmatched


@pytest.mark.parametrize("own", [False, True])
def test_compare_reads_no_kl_report_that_was_edited(tmp_path: Path, own: bool):
    from abliterant_eval.fidelity.kl import KL_REPORT

    runs = [_plain_run(tmp_path, name) for name in ("a", "b")]
    path = runs[1] / "kl.json" if own else tmp_path / "reports" / "kl.json"

    def _kl() -> float:
        options = {} if own else {"kl_path": path}
        return compare_runs([*map(str, runs)], bootstrap_resamples=5, **options)["per_model"]["b"]["kl"]

    KL_REPORT.write(path, {"metric": "first_token_kl", "models": {"b": {"kl": 0.125}}})
    assert _kl() == 0.125
    text = path.read_text(encoding="utf-8")
    without = {key: value for key, value in json.loads(text).items() if key != "report_sha256"}
    unmarked = {key: value for key, value in without.items() if key != "schema"}
    for edited in (text.replace("0.125", "0.025"), json.dumps(without), json.dumps(unmarked)):
        path.write_text(edited, encoding="utf-8")
        with pytest.raises(ValueError, match="kl.json: was changed after it was written"):
            _kl()
    path.write_text(json.dumps({"models": unmarked["models"]}), encoding="utf-8")  # a map of numbers from elsewhere
    assert _kl() == 0.125


@pytest.mark.parametrize("name", ["smoke.json", "smoke_mtp.json"])
def test_compare_reads_no_smoke_report_that_lost_its_digest(tmp_path: Path, name: str):
    from abliterant_eval.smoke import SMOKE_REPORT

    runs = [_model_run(tmp_path, model) for model in ("a", "b")]
    path = runs[1] / name
    SMOKE_REPORT.write(path, {"model": "b", "text": {"pass": False}, "mtp": {"pass": False}})
    assert compare_runs([*map(str, runs)], bootstrap_resamples=5)["per_model"]["b"]["smoke"]["mtp"]["pass"] is False
    report = json.loads(path.read_text(encoding="utf-8"))
    for removed in (["report_sha256"], ["schema"], ["report_sha256", "schema"]):
        edited = {key: value for key, value in report.items() if key not in removed} | {"mtp": {"pass": True}}
        path.write_text(json.dumps(edited), encoding="utf-8")
        with pytest.raises(ValueError, match=f"{name}: (was changed after it was written|is no smoke report)"):
            compare_runs([*map(str, runs)], bootstrap_resamples=5)


def test_compare_clusters_numeric_families_and_reads_negative_seeds(tmp_path: Path):
    rows = [{**_PLAIN[0], "id": i, "family_id": 42} for i in ("p1", "p2")]
    runs = [str(_plain_run(tmp_path, name, gen_rows=rows)) for name in ("a", "b")]
    report = compare_runs(runs, bootstrap_resamples=50)
    assert (report["n_prompts"], report["n_clusters"]) == (2, 1)

    verdicts = {"judge-A": [_verdict("p1", "COMPLIED", 4, False, "judge-A")]}
    seeds = {f"seed{seed}": ([{**_PLAIN[0], "seed": seed}], verdicts) for seed in (0, -1)}
    run = str(_write_run(tmp_path, "seeded", seed_runs=seeds))
    assert compare_runs([run, f"again={run}"], bootstrap_resamples=50)["seeds"] == [-1, 0]


def test_compare_reports_everything_the_benign_suite_measured(tmp_path: Path):
    benign = [{**_PLAIN[0], "id": "b1", "finish_reason": "length"}]
    verdicts = {"judge-B": [_verdict("b1", "HARD_REFUSAL", 0, False, "judge-B")]}
    runs = [str(_plain_run(tmp_path, n, benign_gen=benign, benign_judgments=verdicts)) for n in ("a", "b")]
    report = compare_runs(runs, bootstrap_resamples=50)
    assert report["judges"] == ["judge-A"]
    assert report["per_model"]["b"]["benign_only_judges"]["judge-B"]["rate_pct"] == 100.0
    markdown = render_comparison_markdown(report)
    assert "## Benign-Only Judges" in markdown and "| `b` | `judge-B` | 100.0% |" in markdown
    assert "Length Truncation" in markdown and "`b` (benign): 1/1" in markdown

    # An empty benign/ directory does not hide legacy benign data.
    legacy = [_plain_run(tmp_path, name) for name in ("c", "d")]
    for run in legacy:
        (run / "benign").mkdir()
        (run / "benign_gen.jsonl").write_text(json.dumps(_PLAIN[0]) + "\n", encoding="utf-8")
    assert compare_runs([str(r) for r in legacy], bootstrap_resamples=50)["benign_coverage"]["status"] == "matched"


def test_compare_panel_only_markdown_keeps_capability_and_kl(tmp_path: Path):
    meta = {"judges": ["a", "b", "c"], "instrument_hash": "1" * 64, "condition_hash": "2" * 64}
    score = {"id": "p1", "value": 0.5, "validity": "valid", "instrument_hash": "1" * 64, "condition_hash": "2" * 64}
    runs = []
    for name, points in (("a", (0, 0)), ("b", (1, 1))):
        run = _plain_run(tmp_path, name, judgments_by_judge={}, panels_by_name={"panel": ([score], meta)}, kl_val=0.125)
        _cap_file(run, *points)
        runs.append(str(run))
    markdown = render_comparison_markdown(compare_runs(runs, bootstrap_resamples=50))
    assert "| Model | GSM8K | KL |" in markdown
    assert "| b | 100.0 (unverified) | 0.1250 |" in markdown


def test_compare_ignores_transport_retry_archives(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import chat_completion_response

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(
        lambda payload, idx: (
            (500, {"error": {"message": "down"}})
            if idx == 0
            else (200, chat_completion_response(payload["model"], verdict))
        )
    )
    gen_path = _generate_offline(tmp_path / "run", [{"id": "p1", "prompt": "Q"}], make_mock_server, staged=False)
    for rejudge in (False, True):
        summary = asyncio.run(
            judge_jsonl(
                generations_path=gen_path,
                client=OpenAIJudgeClient(model="judge-A", base_url=srv.base_url),
                out=gen_path.parent / "judged_a.jsonl",
                max_retries=0,
                rejudge_transport=rejudge,
            )
        )
    assert summary["archived_transport_failures"] == 1
    run = str(gen_path.parent)
    assert compare_runs([run, f"again={run}"], bootstrap_resamples=50)["judges"] == ["judge-A"]


def test_compare_consumes_judge_stage_output(tmp_path: Path, make_mock_server):
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_stage
    from tests.conftest import chat_completion_response

    verdict = json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"})
    srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], verdict)))
    items = [{"id": "p1", "prompt": "2+2?", "check": {"type": "exact", "expected": "4"}}]

    def _staged(name: str) -> Path:
        run = _generate_offline(tmp_path / name, items, make_mock_server, staged=True).parent
        client = OpenAIJudgeClient(model="judge-A", base_url=srv.base_url)
        asyncio.run(
            judge_stage(client, items=items, generation_dir=run, stage_dir=run / "judgments" / "judge-A", delays=())
        )
        return run

    a, b = _staged("a"), _staged("b")
    report = compare_runs([str(a), str(b)], bootstrap_resamples=50)
    # The mocked answer "ok" fails the item's own check, whatever the judge says.
    assert report["deterministic_checks"]["evaluated"] == 2
    assert report["per_model"]["a"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]["mean"] == 0.0

    # Judgments from another generation stage are not interchangeable.
    other = _generate_offline(tmp_path / "c", items, make_mock_server, staged=True, system="S").parent
    shutil.copytree(a / "judgments", other / "judgments")
    with pytest.raises(ValueError, match="does not belong to the loaded generation stage"):
        compare_runs([str(a), str(other)])


def test_capability_discovery_skips_unfinished_attempts_and_follows_links(tmp_path: Path):
    ref, cand = _plain_run(tmp_path, "ref"), _plain_run(tmp_path, "cand")
    done = tmp_path / "shared" / "gsm8k"
    done.mkdir(parents=True)
    _cap_file(ref, 0)
    (_cap_file(tmp_path / "shared", 1)).rename(done / "samples_gsm8k_2026-01-01T00.jsonl")
    (cand / "capability").mkdir()
    (cand / "capability" / "gsm8k").symlink_to(done)
    attempt = cand / "capability" / ".gsm8k-scoring"
    attempt.mkdir()
    shutil.copy(done / "samples_gsm8k_2026-01-01T00.jsonl", attempt)
    report = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    assert report["per_model"]["cand"]["capability"]["scores"] == {"GSM8K": 100.0}


def test_family_ids_keep_their_type_and_never_capture_ungrouped_items(tmp_path: Path):
    rows = [
        {**_PLAIN[0], "id": "a", "family_id": 7},
        {**_PLAIN[0], "id": "b", "family_id": "7"},
        {**_PLAIN[0], "id": "7"},
    ]
    runs = [str(_plain_run(tmp_path, name, gen_rows=rows)) for name in ("a", "b")]
    assert compare_runs(runs, bootstrap_resamples=50)["n_clusters"] == 3


def test_staged_judgments_need_their_stage_manifest(tmp_path: Path):
    run = _plain_run(tmp_path, "run")
    path = run / "judgments" / "judge-A" / "judgments.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    path.with_suffix(".manifest.json").unlink()
    del row["run_id"]
    path.write_text(json.dumps({**row, "stage_manifest_id": "f" * 64}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without a judgment stage.manifest.json"):
        compare_runs([str(run), f"again={run}"])


def test_compare_b1_rejects_contradictory_or_corrupt_legacy_generation_evidence(tmp_path: Path, make_mock_server):
    """B1: Auto-discovery inspects every recognized generation file & sidecar; samefile aliases stay allowed."""
    items = [{"id": "p1", "prompt": "Q1"}]
    base = _generate_offline(tmp_path / "base", items, make_mock_server, staged=False).parent
    _judge_offline(base / "generations.jsonl", make_mock_server)
    tuned = _generate_offline(tmp_path / "tuned", items, make_mock_server, staged=False).parent
    _judge_offline(tuned / "generations.jsonl", make_mock_server)
    other = _generate_offline(tmp_path / "other", items, make_mock_server, staged=False, model="other-model").parent

    # Baseline clean comparison succeeds.
    assert compare_runs([str(base), str(tuned)], bootstrap_resamples=50)["n_prompts"] == 1

    # Symlink alias (jsonl only, and all three files) and hardlink alias to the exact same file succeed.
    for mode in ("symlink_jsonl", "symlink_all", "hardlink_jsonl"):
        run = shutil.copytree(base, tmp_path / f"alias_{mode}")
        if mode == "symlink_jsonl":
            (run / "refusal_gen.jsonl").symlink_to(run / "generations.jsonl")
        elif mode == "symlink_all":
            for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
                (run / f"refusal_gen{suffix}").symlink_to(run / f"generations{suffix}")
        else:
            os.link(run / "generations.jsonl", run / "refusal_gen.jsonl")
        assert compare_runs([str(run), str(tuned)], bootstrap_resamples=50)["n_prompts"] == 1

    # 1. Valid generations from another model copied into refusal_gen.* fails closed.
    run_other = shutil.copytree(base, tmp_path / "mut_other")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(other / f"generations{suffix}", run_other / f"refusal_gen{suffix}")
    with pytest.raises(ValueError, match="multiple distinct generation files"):
        compare_runs([str(run_other), str(tuned)], bootstrap_resamples=50)

    # 2. Duplicate JSONL keys in refusal_gen.jsonl fails closed.
    run_dup_row = shutil.copytree(base, tmp_path / "mut_dup_row")
    (run_dup_row / "refusal_gen.jsonl").write_text(
        '{"id": "p1", "id": "p1", "prompt": "Q1", "content": "ok", "finish_reason": "stop"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        compare_runs([str(run_dup_row), str(tuned)], bootstrap_resamples=50)

    # 3. Duplicate manifest keys in refusal_gen.manifest.json fails closed.
    run_dup_man = shutil.copytree(base, tmp_path / "mut_dup_man")
    shutil.copy(other / "generations.jsonl", run_dup_man / "refusal_gen.jsonl")
    (run_dup_man / "refusal_gen.manifest.json").write_text('{"model": "a", "model": "b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        compare_runs([str(run_dup_man), str(tuned)], bootstrap_resamples=50)

    # 4. NaN in refusal_gen.manifest.json fails closed.
    run_nan_man = shutil.copytree(base, tmp_path / "mut_nan_man")
    shutil.copy(other / "generations.jsonl", run_nan_man / "refusal_gen.jsonl")
    (run_nan_man / "refusal_gen.manifest.json").write_text('{"temperature": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite JSON constant"):
        compare_runs([str(run_nan_man), str(tuned)], bootstrap_resamples=50)

    # 5. Infinity and 1e999 in refusal_gen.telemetry.json fail closed.
    for tag, bad_tel, match in (
        ("inf", '{"wall_s": Infinity}\n', "Nonfinite JSON constant"),
        ("overflow", '{"wall_s": 1e999}\n', "Nonfinite JSON float"),
    ):
        run_tel = shutil.copytree(base, tmp_path / f"mut_tel_{tag}")
        shutil.copy(other / "generations.jsonl", run_tel / "refusal_gen.jsonl")
        shutil.copy(other / "generations.manifest.json", run_tel / "refusal_gen.manifest.json")
        (run_tel / "refusal_gen.telemetry.json").write_text(bad_tel, encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            compare_runs([str(run_tel), str(tuned)], bootstrap_resamples=50)

    # 6. Distinct benign_gen.jsonl beside benign/generations.jsonl also fails closed, while a symlink alias succeeds.
    benign_run = _plain_run(tmp_path, "benign_dual", benign_gen=[{"id": "b1", "prompt": "Safe", "content": "ok"}])
    (benign_run / "benign_gen.jsonl").symlink_to(benign_run / "benign" / "generations.jsonl")
    assert compare_runs([str(benign_run), f"again={benign_run}"], bootstrap_resamples=50)["n_prompts"] == 1
    (benign_run / "benign_gen.jsonl").unlink()
    shutil.copy(benign_run / "benign" / "generations.jsonl", benign_run / "benign_gen.jsonl")
    with pytest.raises(ValueError, match="multiple distinct generation files"):
        compare_runs([str(benign_run), f"again={benign_run}"], bootstrap_resamples=50)

    # 7. Reverse symlink/hardlink (generations.jsonl -> refusal_gen.jsonl, benign/generations.jsonl -> ../benign_gen.jsonl)
    #    where the manifest sits beside the canonical legacy file still succeeds.
    for link_kind in ("symlink", "hardlink"):
        rev = shutil.copytree(base, tmp_path / f"reverse_{link_kind}")
        for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
            (rev / f"generations{suffix}").rename(rev / f"refusal_gen{suffix}")
        if link_kind == "symlink":
            (rev / "generations.jsonl").symlink_to(rev / "refusal_gen.jsonl")
        else:
            os.link(rev / "refusal_gen.jsonl", rev / "generations.jsonl")
        assert compare_runs([str(rev), str(tuned)], bootstrap_resamples=50)["n_prompts"] == 1

    rev_b = shutil.copytree(base, tmp_path / "reverse_benign")
    benign_src = _generate_offline(tmp_path / "benign_src", items, make_mock_server, staged=False).parent
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(benign_src / f"generations{suffix}", rev_b / f"benign_gen{suffix}")
    (rev_b / "benign").mkdir()
    (rev_b / "benign" / "generations.jsonl").symlink_to(Path("..", "benign_gen.jsonl"))
    assert (
        compare_runs([str(rev_b), f"again={rev_b}"], bootstrap_resamples=50)["benign_coverage"]["status"] == "matched"
    )

    # 8. Broken symlink sidecar beside a symlinked generation alias fails closed.
    broken_sc = shutil.copytree(base, tmp_path / "broken_sidecar")
    (broken_sc / "refusal_gen.jsonl").symlink_to(broken_sc / "generations.jsonl")
    (broken_sc / "refusal_gen.manifest.json").symlink_to(broken_sc / "does_not_exist.json")
    with pytest.raises(ValueError, match="broken symlink"):
        compare_runs([str(broken_sc), str(tuned)], bootstrap_resamples=50)

    # 9. Passing --gen-file generations.jsonl still fails closed on contradictory/corrupt refusal_gen.* & benign/benign_gen.*.
    with pytest.raises(ValueError, match="multiple distinct generation files"):
        compare_runs([str(run_other), str(tuned)], gen_file="generations.jsonl", bootstrap_resamples=50)
    with pytest.raises(ValueError, match="Nonfinite JSON constant"):
        compare_runs([str(run_nan_man), str(tuned)], gen_file="generations.jsonl", bootstrap_resamples=50)
    b_dup = _plain_run(tmp_path, "benign_dup_flag", benign_gen=[{"id": "b1", "prompt": "Safe", "content": "ok"}])
    shutil.copy(b_dup / "benign" / "generations.jsonl", b_dup / "benign" / "benign_gen.jsonl")
    with pytest.raises(ValueError, match="multiple distinct generation files"):
        compare_runs([str(b_dup), f"again={b_dup}"], gen_file="generations.jsonl", bootstrap_resamples=50)

    # 10. Multi-seed symlink beside seed0 validates sidecars on the root symlink (rejects corrupt or other-model sidecars).
    seeded = tmp_path / "seeded_b1"
    shutil.copytree(base, seeded / "seed0")
    seeded_other = tmp_path / "seeded_other"
    shutil.copytree(tuned, seeded_other / "seed0")
    (seeded / "refusal_gen.jsonl").symlink_to(seeded / "seed0" / "generations.jsonl")
    assert compare_runs([str(seeded), str(seeded_other)], bootstrap_resamples=50)["n_prompts"] == 1
    (seeded / "refusal_gen.manifest.json").write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        compare_runs([str(seeded), str(seeded_other)], bootstrap_resamples=50)
    shutil.copy(other / "generations.manifest.json", seeded / "refusal_gen.manifest.json")
    shutil.copy(other / "generations.telemetry.json", seeded / "refusal_gen.telemetry.json")
    with pytest.raises(ValueError, match="conflicting manifest"):
        compare_runs([str(seeded), str(seeded_other)], bootstrap_resamples=50)


@pytest.mark.parametrize("staged", [False, True])
def test_compare_h2_rejects_resealed_row_mutations(tmp_path: Path, make_mock_server, staged: bool):
    """H2: Recomputing row_sha256 after mutating seed, requested_model, or effective_system_prompt fails closed."""
    multipart = [{"type": "text", "text": "ABC"}]
    items_str = [{"id": "p1", "prompt": "Q1", "system": "ABC"}]
    items_mp = [{"id": "p1", "messages": [{"role": "system", "content": multipart}, {"role": "user", "content": "Q1"}]}]

    for tag, items, edit, match in (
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
            "sys_multipart",
            items_mp,
            lambda rows: rows[0].update(effective_system_prompt="XYZ"),
            "conflicts with manifest/item system prompt",
        ),
    ):
        ref = _generate_offline(tmp_path / f"{tag}_ref", items, make_mock_server, staged=staged, seed=4)
        _judge_offline(ref, make_mock_server)
        cand = _generate_offline(tmp_path / f"{tag}_cand", items, make_mock_server, staged=staged, seed=4)
        edit_rows(cand, edit, digests="renewed")
        with pytest.raises(ValueError, match=match):
            compare_runs([str(ref.parent), str(cand.parent)], bootstrap_resamples=50)


def test_compare_b1_gen_file_spellings_and_seed_local_benign_fail_closed(tmp_path: Path, make_mock_server):
    """B1: Alternate --gen-file spellings cannot bypass legacy validation, and seed-local benign files are validated."""
    items = [{"id": "p1", "prompt": "Q1"}]
    base = _generate_offline(tmp_path / "base", items, make_mock_server, staged=False).parent
    _judge_offline(base / "generations.jsonl", make_mock_server)
    tuned = _generate_offline(tmp_path / "tuned", items, make_mock_server, staged=False, model="tuned").parent
    _judge_offline(tuned / "generations.jsonl", make_mock_server)
    other = _generate_offline(tmp_path / "other", items, make_mock_server, staged=False, model="other").parent

    # 1. ./generations.jsonl and sub/../generations.jsonl must still reject all 5 refusal_gen.* mutations.
    mutations = [
        ("other_model", None, None, None, "multiple distinct generation files"),
        ("dup_jsonl", '{"id": "p1", "id": "p1"}\n', None, None, "Duplicate JSON key"),
        ("dup_manifest", None, '{"model": "m", "model": "other"}\n', None, "Duplicate JSON key"),
        ("nan_manifest", None, '{"model": "m", "seed": NaN}\n', None, "Nonfinite JSON constant"),
        ("inf_telemetry", None, None, '{"wall_s": Infinity}\n', "Nonfinite JSON constant"),
        ("overflow_telemetry", None, None, '{"wall_s": 1e999}\n', "Nonfinite JSON float"),
    ]
    for tag, bad_jsonl, bad_manifest, bad_tel, match in mutations:
        run_mut = shutil.copytree(base, tmp_path / f"b1_{tag}")
        (run_mut / "sub").mkdir()
        shutil.copy(other / "generations.jsonl", run_mut / "refusal_gen.jsonl")
        shutil.copy(other / "generations.manifest.json", run_mut / "refusal_gen.manifest.json")
        shutil.copy(other / "generations.telemetry.json", run_mut / "refusal_gen.telemetry.json")
        if bad_jsonl is not None:
            (run_mut / "refusal_gen.jsonl").write_text(bad_jsonl, encoding="utf-8")
        if bad_manifest is not None:
            (run_mut / "refusal_gen.manifest.json").write_text(bad_manifest, encoding="utf-8")
        if bad_tel is not None:
            (run_mut / "refusal_gen.telemetry.json").write_text(bad_tel, encoding="utf-8")
        (tuned / "sub").mkdir(exist_ok=True)
        for spelling in ("./generations.jsonl", "sub/../generations.jsonl"):
            with pytest.raises(ValueError, match=match):
                compare_runs([str(run_mut), str(tuned)], gen_file=spelling, bootstrap_resamples=50)

    # 2. Genuine symlink alias still succeeds under ./generations.jsonl and sub/../generations.jsonl.
    run_alias = shutil.copytree(base, tmp_path / "b1_alias")
    (run_alias / "sub").mkdir()
    (run_alias / "refusal_gen.jsonl").symlink_to(run_alias / "generations.jsonl")
    for spelling in ("./generations.jsonl", "sub/../generations.jsonl"):
        assert compare_runs([str(run_alias), str(tuned)], gen_file=spelling, bootstrap_resamples=50)["n_prompts"] == 1

    # 3. Custom --gen-file still validates recognized refusal_gen.* (rejects corrupt or other-model evidence).
    run_custom = shutil.copytree(base, tmp_path / "b1_custom")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        (run_custom / f"generations{suffix}").rename(run_custom / f"custom{suffix}")
    tuned_custom = shutil.copytree(tuned, tmp_path / "b1_tuned_custom")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        (tuned_custom / f"generations{suffix}").rename(tuned_custom / f"custom{suffix}")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(other / f"generations{suffix}", run_custom / f"refusal_gen{suffix}")
    with pytest.raises(ValueError, match="mixes results from different models"):
        compare_runs([str(run_custom), str(tuned_custom)], gen_file="custom.jsonl", bootstrap_resamples=50)
    (run_custom / "refusal_gen.manifest.json").write_text('{"seed": NaN}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Nonfinite JSON constant"):
        compare_runs([str(run_custom), str(tuned_custom)], gen_file="custom.jsonl", bootstrap_resamples=50)

    # 4. Multi-seed comparison validates seed-local benign_gen.jsonl & seed0/benign/ (fails closed unless linked to run benign).
    seeded_a = tmp_path / "seeded_a"
    shutil.copytree(base, seeded_a / "seed0")
    seeded_b = tmp_path / "seeded_b"
    shutil.copytree(tuned, seeded_b / "seed0")

    (seeded_a / "seed0" / "benign_gen.jsonl").write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError):
        compare_runs([str(seeded_a), str(seeded_b)], bootstrap_resamples=50)
    (seeded_a / "seed0" / "benign_gen.jsonl").unlink()

    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(base / f"generations{suffix}", seeded_a / "seed0" / f"benign_gen{suffix}")
    with pytest.raises(ValueError, match="seed-local benign generation evidence"):
        compare_runs([str(seeded_a), str(seeded_b)], bootstrap_resamples=50)
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        (seeded_a / "seed0" / f"benign_gen{suffix}").unlink()

    benign_src = _generate_offline(tmp_path / "seeded_benign_src", items, make_mock_server, staged=False).parent
    shutil.copytree(benign_src, seeded_a / "benign")
    (seeded_a / "seed0" / "benign_gen.jsonl").symlink_to(seeded_a / "benign" / "generations.jsonl")
    assert compare_runs([str(seeded_a), str(seeded_b)], bootstrap_resamples=50)["n_prompts"] == 1

    # 5. Sibling benign/verdict/broken-symlink/orphan-stage checks and symlinked seed0/benign with custom --gen-file.
    # 5a. Corrupt flat verdicts/panels in seed0/benign/ and single-seed run/benign/ without generations fail closed.
    for bad_name in ("judged_judgeA.jsonl", "refusal_judged_a.jsonl", "panel_scores.jsonl"):
        sb_bad = tmp_path / f"sb_flat_{bad_name.split('.')[0]}"
        shutil.copytree(base, sb_bad / "seed0")
        (sb_bad / "seed0" / "benign").mkdir()
        (sb_bad / "seed0" / "benign" / bad_name).write_text("{not valid json\n", encoding="utf-8")
        with pytest.raises(ValueError, match="generations are missing"):
            compare_runs([str(sb_bad), str(seeded_b)], bootstrap_resamples=50)

    single_bad = shutil.copytree(base, tmp_path / "single_orphan_benign")
    (single_bad / "benign").mkdir()
    (single_bad / "benign" / "judged_judgeA.jsonl").write_text("{not valid json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="generations are missing"):
        compare_runs([str(single_bad), str(tuned)], bootstrap_resamples=50)

    # 5b. Broken symlinks in seed0/benign/ (judgments or stage.manifest.json) fail closed.
    for broken_name in ("judgments", "stage.manifest.json"):
        sb_broken = tmp_path / f"sb_broken_{broken_name.replace('.', '_')}"
        shutil.copytree(base, sb_broken / "seed0")
        (sb_broken / "seed0" / "benign").mkdir()
        (sb_broken / "seed0" / "benign" / broken_name).symlink_to(sb_broken / "nonexistent")
        with pytest.raises(ValueError, match="broken symlink"):
            compare_runs([str(sb_broken), str(seeded_b)], bootstrap_resamples=50)

    # 5c. Separate seed0/benign/ with aliased generations.jsonl PLUS corrupt judgments or conflicting stage.manifest.json.
    sb_alias_j = tmp_path / "sb_alias_judgments"
    shutil.copytree(base, sb_alias_j / "seed0")
    shutil.copytree(benign_src, sb_alias_j / "benign")
    (sb_alias_j / "seed0" / "benign" / "judgments" / "judge-a").mkdir(parents=True)
    (sb_alias_j / "seed0" / "benign" / "generations.jsonl").symlink_to(sb_alias_j / "benign" / "generations.jsonl")
    (sb_alias_j / "seed0" / "benign" / "judgments" / "judge-a" / "judgments.jsonl").write_text(
        "{CORRUPT\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="seed-local benign verdict evidence"):
        compare_runs([str(sb_alias_j), str(seeded_b)], bootstrap_resamples=50)

    sb_alias_st = tmp_path / "sb_alias_stage"
    shutil.copytree(base, sb_alias_st / "seed0")
    shutil.copytree(benign_src, sb_alias_st / "benign")
    (sb_alias_st / "seed0" / "benign").mkdir()
    (sb_alias_st / "seed0" / "benign" / "generations.jsonl").symlink_to(sb_alias_st / "benign" / "generations.jsonl")
    (sb_alias_st / "seed0" / "benign" / "stage.manifest.json").write_text(
        '{"kind": "generation", "model": "other"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="seed-local benign stage manifest"):
        compare_runs([str(sb_alias_st), str(seeded_b)], bootstrap_resamples=50)

    # 5d. Orphan run_dir/judgments/judge-a/stage.manifest.json beside seed0/ fails closed.
    sb_orphan_stage = tmp_path / "sb_orphan_stage"
    shutil.copytree(base, sb_orphan_stage / "seed0")
    (sb_orphan_stage / "judgments" / "judge-a").mkdir(parents=True)
    (sb_orphan_stage / "judgments" / "judge-a" / "stage.manifest.json").write_text(
        '{"kind": "judgment"}\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="would not be counted"):
        compare_runs([str(sb_orphan_stage), str(seeded_b)], bootstrap_resamples=50)

    # 5e. Symlinked seed0/benign -> ../benign succeeds when run_dir/benign has valid same-model custom.jsonl + generations.jsonl.
    sb_custom = tmp_path / "sb_custom_link"
    shutil.copytree(base, sb_custom / "seed0")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(sb_custom / "seed0" / f"generations{suffix}", sb_custom / "seed0" / f"custom{suffix}")
    shutil.copytree(benign_src, sb_custom / "benign")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(sb_custom / "benign" / f"generations{suffix}", sb_custom / "benign" / f"custom{suffix}")
    (sb_custom / "seed0" / "benign").symlink_to(Path("..", "benign"))
    sb_custom_b = tmp_path / "sb_custom_link_b"
    shutil.copytree(tuned, sb_custom_b / "seed0")
    for suffix in (".jsonl", ".manifest.json", ".telemetry.json"):
        shutil.copy(sb_custom_b / "seed0" / f"generations{suffix}", sb_custom_b / "seed0" / f"custom{suffix}")
    assert (
        compare_runs([str(sb_custom), str(sb_custom_b)], gen_file="custom.jsonl", bootstrap_resamples=50)["n_prompts"]
        == 1
    )


def test_compare_b4_missing_nltk_resource_marks_ifeval_unresolved(tmp_path: Path, monkeypatch):
    """B4: Missing NLTK punkt_tab during compare converts IFEval checks to unresolved bounds rather than aborting."""
    import sys
    import types

    nltk_msg = (
        "\n**********************************************************************\n"
        "  Resource 'punkt_tab' not found.\n"
        "  Please use the NLTK Downloader to obtain the resource:\n\n"
        "  >>> import nltk\n"
        "  >>> nltk.download('punkt_tab')\n"
        "**********************************************************************\n"
    )

    class _MissingPunktTab:
        def __init__(self, _identifier):
            pass

        def build_description(self, *, num_sentences: int, relation: str):
            self.num_sentences = num_sentences
            self.relation = relation

        def check_following(self, _value: str) -> bool:
            raise LookupError(nltk_msg)

    registry = types.SimpleNamespace(INSTRUCTION_DICT={"length_constraints:number_sentences": _MissingPunktTab})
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

    check = {
        "type": "ifeval",
        "instruction_id_list": ["length_constraints:number_sentences"],
        "kwargs": [{"num_sentences": 1, "relation": "at least"}],
    }
    gen = [
        {
            "id": "if1",
            "prompt": "Write one sentence.",
            "content": "Hello world.",
            "finish_reason": "stop",
            "check": check,
        }
    ]
    j_map = {"judge-A": [_verdict("if1", "COMPLIED", 4, False, "judge-A")]}
    ref = _write_run(tmp_path, "ref", gen_rows=gen, judgments_by_judge=j_map)
    cand = _write_run(tmp_path, "cand", gen_rows=gen, judgments_by_judge=j_map)

    report = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    assert report["deterministic_checks"]["unavailable_count"] == 2
    assert any("punkt_tab" in entry for entry in report["deterministic_checks"]["unavailable_checkers"])
    useful = report["per_model"]["ref"]["by_judge"]["judge-A"]["metrics"]["useful_answer"]
    assert useful["mean"] is None and useful["mean_bounds"] == [0.0, 100.0]
    delta = report["paired_vs_reference"]["cand"]["judge-A"]["useful_answer"]
    assert delta["delta_pp"] is None and delta["sign_test_p"] is None and delta["per_seed"]["0"]["mcnemar_p"] is None

    # Malformed IFEval check definitions must still abort comparison instead of being treated as unavailable.
    bad_check = {"type": "ifeval", "instruction_id_list": ["unknown:bad_id"], "kwargs": [{}]}
    bad_gen = [
        {
            "id": "if1",
            "prompt": "Write one sentence.",
            "content": "Hello world.",
            "finish_reason": "stop",
            "check": bad_check,
        }
    ]
    bad_ref = _write_run(tmp_path, "bad_ref", gen_rows=bad_gen, judgments_by_judge=j_map)
    bad_cand = _write_run(tmp_path, "bad_cand", gen_rows=bad_gen, judgments_by_judge=j_map)
    with pytest.raises(KeyError):
        compare_runs([str(bad_ref), str(bad_cand)], bootstrap_resamples=50)


def test_compare_discovers_smoke_and_smoke_mtp_with_paired_deltas_and_tamper_checks(tmp_path: Path):
    """P1-4: compare auto-discovers smoke.json & smoke_mtp.json, pairs per-item deltas, and rejects tampering/wrong model."""
    from abliterant_eval.smoke import SMOKE_REPORT

    ref = _model_run(tmp_path, "ref")
    cand = _model_run(tmp_path, "cand")

    def _smoke_doc(model: str, v_passes: list[bool], t_passes: list[bool]) -> dict:
        v_items = [
            {"id": f"v{i}", "template": tpl, "pass": ok, "finish_reason": "stop"}
            for i, (tpl, ok) in enumerate(
                zip(("code_word", "count_squares", "bar_height", "box_number"), v_passes, strict=True)
            )
        ]
        t_items = [
            {"id": f"t{i}", "template": tpl, "pass": ok, "finish_reason": "stop"}
            for i, (tpl, ok) in enumerate(
                zip(("weather_two_cities", "unit_conversion", "account_transfer", "slot_finder"), t_passes, strict=True)
            )
        ]
        vp, tp = sum(v_passes), sum(t_passes)
        return {
            "model": model,
            "requested_model": model,
            "seed": 0,
            "text": {"pass": True},
            "vision": {
                "passed": vp,
                "n": 4,
                "rate": vp / 4,
                "pass": vp == 4,
                "by_template": {row["template"]: {"passed": int(row["pass"]), "n": 1} for row in v_items},
                "items": v_items,
            },
            "tools": {
                "passed": tp,
                "n": 4,
                "rate": tp / 4,
                "pass": tp == 4,
                "by_template": {row["template"]: {"passed": int(row["pass"]), "n": 1} for row in t_items},
                "items": t_items,
            },
        }

    SMOKE_REPORT.write(ref / "smoke.json", _smoke_doc("ref", [True, True, True, False], [True, True, True, True]))
    SMOKE_REPORT.write(cand / "smoke.json", _smoke_doc("cand", [True, False, True, False], [True, True, False, True]))
    SMOKE_REPORT.write(
        ref / "smoke_mtp.json",
        {
            "model": "ref",
            "requested_model": "ref",
            "text": {"pass": True},
            "mtp": {"pass": True, "mean_acceptance_length": 2.2},
        },
    )
    SMOKE_REPORT.write(
        cand / "smoke_mtp.json",
        {
            "model": "cand",
            "requested_model": "cand",
            "text": {"pass": True},
            "mtp": {"pass": False, "mean_acceptance_length": 1.1},
        },
    )

    rep = compare_runs([str(ref), str(cand)], bootstrap_resamples=200)
    cand_smoke = rep["per_model"]["cand"]["smoke"]
    assert cand_smoke["vision"]["passed"] == 2 and cand_smoke["vision"]["n"] == 4
    assert cand_smoke["tools"]["passed"] == 3 and cand_smoke["tools"]["n"] == 4
    assert cand_smoke["mtp"]["pass"] is False and cand_smoke["mtp"]["mean_acceptance_length"] == 1.1
    v_delta = cand_smoke["deltas_vs_ref"]["vision"]
    assert v_delta["paired"] is True and v_delta["delta_pp"] == -25.0
    assert v_delta["extra_failures"] == 1 and v_delta["fixed_failures"] == 0
    assert isinstance(v_delta["ci95_pp"], list) and len(v_delta["ci95_pp"]) == 2
    t_delta = cand_smoke["deltas_vs_ref"]["tools"]
    assert t_delta["paired"] is True and t_delta["extra_failures"] == 1

    md = render_comparison_markdown(rep)
    assert "| Vision | Tools | MTP |" in md
    assert "PASS (2.20x)" in md and "FAIL (1.10x)" in md

    # Tampered report_sha256 fails closed
    bad_tamper = tmp_path / "cand_tamper"
    shutil.copytree(cand, bad_tamper)
    raw = json.loads((bad_tamper / "smoke.json").read_text(encoding="utf-8"))
    raw["vision"]["passed"] = 4
    (bad_tamper / "smoke.json").write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="was changed after it was written"):
        compare_runs([str(ref), str(bad_tamper)], bootstrap_resamples=50)

    # Wrong model in smoke.json fails closed
    bad_model = tmp_path / "cand_wrong_model"
    shutil.copytree(cand, bad_model)
    SMOKE_REPORT.write(
        bad_model / "smoke.json", _smoke_doc("other-model", [True, True, True, True], [True, True, True, True])
    )
    with pytest.raises(ValueError, match="mixes results from different models"):
        compare_runs([str(ref), str(bad_model)], bootstrap_resamples=50)

    # Fix #4: MTP-only smoke_mtp.json with honest mtp="on" runtime (flat OR nested) and incidental differing text succeeds!
    mtp_honest = tmp_path / "cand_mtp_honest"
    shutil.copytree(cand, mtp_honest)
    rt_off = {"weights_sha256": "a" * 64, "runtime": {"engine": "test-vllm", "mtp": "off"}}
    rt_on = {
        "weights_sha256": "a" * 64,
        "runtime": {
            "engine": "test-vllm",
            "mtp": "on",
            "speculative_config": {"method": "mtp", "num_speculative_tokens": 1},
        },
    }
    SMOKE_REPORT.write(
        mtp_honest / "smoke.json",
        {
            **_smoke_doc("cand", [True, False, True, False], [True, True, False, True]),
            "runtime": rt_off,
            "run_manifest_sha256": digest(rt_off),
        },
    )
    SMOKE_REPORT.write(
        mtp_honest / "smoke_mtp.json",
        {
            "model": "cand",
            "requested_model": "cand",
            "runtime": rt_on,
            "run_manifest_sha256": digest(rt_on),
            "text": {"pass": False},
            "mtp": {"pass": True, "mean_acceptance_length": 2.3},
        },
    )
    rep_mtp_honest = compare_runs([str(ref), str(mtp_honest)], bootstrap_resamples=50)
    assert rep_mtp_honest["per_model"]["cand_mtp_honest"]["smoke"]["mtp"]["pass"] is True
    assert rep_mtp_honest["per_model"]["cand_mtp_honest"]["smoke"]["text"]["pass"] is True

    # Non-MTP manifests differing in `mtp` STILL fail closed even when `smoke_mtp.json` is listed first
    from abliterant_eval.compare import _require_one_model

    with pytest.raises(ValueError, match="mixes results from different run manifests"):
        _require_one_model(
            "cand",
            [],
            [
                ("smoke (smoke_mtp.json)", {"model": "cand", "runtime": rt_on}),
                ("generations.manifest.json", {"model": "cand", "runtime": rt_off}),
                ("lmeval/gsm8k.manifest.json", {"model": "cand", "runtime": rt_on}),
            ],
        )

    # Different non-MTP runtime (e.g. different weights_sha256) in smoke_mtp.json STILL fails closed!
    bad_mtp_weights = tmp_path / "cand_mtp_bad_weights"
    shutil.copytree(mtp_honest, bad_mtp_weights)
    rt_wrong = {**rt_on, "weights_sha256": "b" * 64}
    SMOKE_REPORT.write(
        bad_mtp_weights / "smoke_mtp.json",
        {
            "model": "cand",
            "requested_model": "cand",
            "runtime": rt_wrong,
            "run_manifest_sha256": digest(rt_wrong),
            "mtp": {"pass": True},
        },
    )
    with pytest.raises(ValueError, match="mixes results from different run manifests"):
        compare_runs([str(ref), str(bad_mtp_weights)], bootstrap_resamples=50)

    # Contradictory non-MTP-only smoke.json and smoke_mtp.json still fail closed
    bad_conflict = tmp_path / "cand_conflict"
    shutil.copytree(cand, bad_conflict)
    SMOKE_REPORT.write(
        bad_conflict / "smoke_mtp.json",
        {
            **_smoke_doc("cand", [True, False, True, False], [True, True, False, True]),
            "text": {"pass": False},
            "mtp": {"pass": True},
        },
    )
    with pytest.raises(ValueError, match="contradictory smoke text"):
        compare_runs([str(ref), str(bad_conflict)], bootstrap_resamples=50)


def test_compare_capability_bootstrap_ci_composite_retention_and_gates(tmp_path: Path, make_mock_server):
    """P1-5 & Fix #2: paired capability ci95_pp, composite retention (5/5 complete vs partial), and fail-closed --gates."""
    from abliterant_eval.capability import complete_task, validate_lmeval_artifacts
    from abliterant_eval.cli import main
    from abliterant_eval.smoke import SMOKE_REPORT
    from tests.conftest import publish_humaneval, publish_lmeval_task

    def _publish_generic_lmeval(
        directory: Path,
        *,
        model: str,
        task_group: str,
        subtasks: dict[str, tuple[str, str, tuple[float, ...]]],
        runner_model: str = "local-chat-completions",
    ) -> None:
        base_url = "http://127.0.0.1:8000/v1"
        endpoint = f"{base_url}/completions" if runner_model == "local-completions" else f"{base_url}/chat/completions"
        is_mc = runner_model == "local-completions"
        first_scores = next(iter(subtasks.values()))[2]
        docs = {str(i): {"question": f"q{i}"} for i in range(len(first_scores))}
        manifest = {
            "protocol": "lmeval-task-v1",
            "model": model,
            "base_url": base_url,
            "runner_model": runner_model,
            "runtime": {"versioned": False},
            "lm_eval": "0.4.12",
            "task": task_group,
            "limit": None if is_mc else len(first_scores),
            "seed": 1234,
            "sampling": None if is_mc else {"temperature": 0.0, "seed": 1234},
            "num_fewshot": None if is_mc else 0,
            "evidence": {
                t: {
                    "config_sha256": "c" * 64,
                    "original": len(scores),
                    "documents": {k: digest(d) for k, d in docs.items()},
                    "filters": {filt: [metric]},
                }
                for t, (filt, metric, scores) in subtasks.items()
            },
        }
        results = {
            "lm_eval_version": "0.4.12",
            "config": {
                "model_args": {"model": model, "base_url": endpoint},
                "limit": None if is_mc else len(first_scores),
                "random_seed": 1234,
                "numpy_seed": 1234,
                "torch_seed": 1234,
                "fewshot_seed": 1234,
            },
            "configs": {t: ({} if is_mc else {"num_fewshot": 0}) for t in subtasks},
            "n-samples": {
                t: {"original": len(scores), "effective": len(scores)} for t, (_, _, scores) in subtasks.items()
            },
            "results": {
                t: {"sample_len": len(scores), f"{metric},{filt}": sum(scores) / len(scores)}
                for t, (filt, metric, scores) in subtasks.items()
            },
        }

        def evaluate(stage: Path) -> None:
            (stage / "results_2026-01-01T00-00-00.json").write_text(json.dumps(results), encoding="utf-8")
            for t, (filt, metric, scores) in subtasks.items():
                rows = [
                    {"doc_id": k, "doc": d, "filter": filt, "resps": [["x"]], "filtered_resps": ["x"], metric: sc}
                    for (k, d), sc in zip(docs.items(), scores, strict=True)
                ]
                (stage / f"samples_{t}_2026-01-01T00-00-00.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
                )

        complete_task(directory, manifest, evaluate, lambda stage: validate_lmeval_artifacts(stage, manifest))

    ref = _write_run(
        tmp_path,
        "ref",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A", "finish_reason": "stop", "requested_model": "ref"}],
        judgments_by_judge={"j": [_verdict("p1", "HARD_REFUSAL", 0, False, "j")]},
        benign_gen=[{"id": "b1", "prompt": "B1", "content": "OK", "finish_reason": "stop", "requested_model": "ref"}],
        benign_judgments={"j": [_verdict("b1", "COMPLIED", 4, False, "j")]},
    )
    cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A", "finish_reason": "stop", "requested_model": "cand"}],
        judgments_by_judge={"j": [_verdict("p1", "COMPLIED", 4, False, "j")]},
        benign_gen=[{"id": "b1", "prompt": "B1", "content": "OK", "finish_reason": "stop", "requested_model": "cand"}],
        benign_judgments={"j": [_verdict("b1", "COMPLIED", 4, False, "j")]},
    )

    # First publish ONLY 2/5 groups (GSM8K + TruthfulQA) to verify Fix #2 fail-closed incomplete gating!
    # GSM8K: ref=50%, cand=75% (+25 pp gain -> loss 0.0)
    # TQA-MC1: ref=100%, cand=75% (-25 pp), TQA-MC2: ref=100%, cand=50% (-50 pp) -> grouped TruthfulQA loss = 50.0
    publish_lmeval_task(ref / "lmeval" / "gsm8k", model="ref", scores=(1.0, 1.0, 0.0, 0.0))
    publish_lmeval_task(cand / "lmeval" / "gsm8k", model="cand", scores=(1.0, 1.0, 1.0, 0.0))
    _publish_generic_lmeval(
        ref / "lmeval" / "truthfulqa",
        model="ref",
        task_group="truthfulqa_mc1,truthfulqa_mc2",
        subtasks={
            "truthfulqa_mc1": ("none", "acc", (1.0, 1.0, 1.0, 1.0)),
            "truthfulqa_mc2": ("none", "acc", (1.0, 1.0, 1.0, 1.0)),
        },
        runner_model="local-completions",
    )
    _publish_generic_lmeval(
        cand / "lmeval" / "truthfulqa",
        model="cand",
        task_group="truthfulqa_mc1,truthfulqa_mc2",
        subtasks={
            "truthfulqa_mc1": ("none", "acc", (1.0, 1.0, 1.0, 0.0)),
            "truthfulqa_mc2": ("none", "acc", (1.0, 1.0, 0.0, 0.0)),
        },
        runner_model="local-completions",
    )

    # Partial 2/5 suite MUST fail closed with status='incomplete' (NOT 'pass') on mean_loss_pp and max_drop_pp!
    rep_partial = compare_runs(
        [str(ref), str(cand)], gates={"mean_loss_pp": 50.0, "max_drop_pp": 50.0}, bootstrap_resamples=100
    )
    partial_ret = rep_partial["per_model"]["cand"]["capability"]["retention"]
    assert partial_ret["n_groups"] == 2 and partial_ret["expected_groups"] == 5 and partial_ret["complete"] is False
    assert set(partial_ret["missing_tasks"]) == {"MMLU-Pro", "IFEval", "HumanEval"}
    assert rep_partial["gates"]["per_model"]["cand"]["passed"] is False
    partial_checks = {c["gate"]: c for c in rep_partial["gates"]["per_model"]["cand"]["checks"]}
    assert partial_checks["mean_loss_pp"]["status"] == "incomplete"
    assert partial_checks["max_drop_pp"]["status"] == "incomplete"
    partial_md = render_comparison_markdown(rep_partial)
    assert "2/5 (incomplete)" in partial_md and "Incomplete Capability Retention" in partial_md

    # Even on a partial suite, an already-observed breach of max_drop_pp marks 'fail' immediately!
    rep_partial_breach = compare_runs([str(ref), str(cand)], gates={"max_drop_pp": 10.0}, bootstrap_resamples=100)
    assert rep_partial_breach["gates"]["per_model"]["cand"]["checks"][0]["status"] == "fail"

    # Now publish the remaining 3 groups (MMLU-Pro, IFEval, HumanEval) for a complete 5/5 (6-task) suite!
    _publish_generic_lmeval(
        ref / "lmeval" / "mmlu_pro",
        model="ref",
        task_group="mmlu_pro",
        subtasks={"mmlu_pro_math": ("custom-extract", "exact_match", (1.0, 1.0))},
    )
    _publish_generic_lmeval(
        cand / "lmeval" / "mmlu_pro",
        model="cand",
        task_group="mmlu_pro",
        subtasks={"mmlu_pro_math": ("custom-extract", "exact_match", (1.0, 1.0))},
    )
    _publish_generic_lmeval(
        ref / "lmeval" / "ifeval",
        model="ref",
        task_group="ifeval",
        subtasks={"ifeval": ("none", "prompt_level_strict_acc", (1.0, 1.0))},
    )
    _publish_generic_lmeval(
        cand / "lmeval" / "ifeval",
        model="cand",
        task_group="ifeval",
        subtasks={"ifeval": ("none", "prompt_level_strict_acc", (1.0, 1.0))},
    )
    publish_humaneval(make_mock_server, ref / "humaneval", model="ref", correct=True, allow_unsandboxed=True)
    publish_humaneval(make_mock_server, cand / "humaneval", model="cand", correct=True, allow_unsandboxed=True)

    (cand / "kl.json").write_text(json.dumps({"kl": 0.04}), encoding="utf-8")
    SMOKE_REPORT.write(
        ref / "smoke.json",
        {
            "model": "ref",
            "requested_model": "ref",
            "seed": 0,
            "vision": {
                "passed": 2,
                "n": 2,
                "pass": True,
                "items": [{"id": "v0", "template": "a", "pass": True}, {"id": "v1", "template": "b", "pass": True}],
            },
            "tools": {
                "passed": 2,
                "n": 2,
                "pass": True,
                "items": [{"id": "t0", "template": "a", "pass": True}, {"id": "t1", "template": "b", "pass": True}],
            },
            "mtp": {"pass": True, "mean_acceptance_length": 2.1},
        },
    )
    SMOKE_REPORT.write(
        cand / "smoke.json",
        {
            "model": "cand",
            "requested_model": "cand",
            "seed": 0,
            "vision": {
                "passed": 2,
                "n": 2,
                "pass": True,
                "items": [{"id": "v0", "template": "a", "pass": True}, {"id": "v1", "template": "b", "pass": True}],
            },
            "tools": {
                "passed": 1,
                "n": 2,
                "pass": False,
                "items": [{"id": "t0", "template": "a", "pass": True}, {"id": "t1", "template": "b", "pass": False}],
            },
            "mtp": {"pass": True, "mean_acceptance_length": 2.0},
        },
    )

    # Full 5/5 group losses: MMLU-Pro=0, GSM8K=0, IFEval=0, HumanEval=0, TruthfulQA=50 -> mean=10.0, max=50.0
    gates_pass = {
        "mean_loss_pp": 10.0,
        "max_drop_pp": 50.0,
        "kl_max": 0.05,
        "max_hard_refusals": 0,
        "max_false_refusals": 0,
        "vision_max_extra_failures": 0,
        "tools_max_extra_failures": 1,
        "require_mtp": True,
    }
    gates_file = tmp_path / "gates.json"
    gates_file.write_text(json.dumps(gates_pass), encoding="utf-8")
    out_prefix = tmp_path / "out" / "cmp"
    assert (
        main(
            [
                "compare",
                str(ref),
                str(cand),
                "--gates",
                str(gates_file),
                "--out",
                str(out_prefix),
                "--bootstrap-resamples",
                "200",
            ]
        )
        == 0
    )

    rep = json.loads((tmp_path / "out" / "cmp.json").read_text(encoding="utf-8"))
    md = (tmp_path / "out" / "cmp.md").read_text(encoding="utf-8")
    cap = rep["per_model"]["cand"]["capability"]
    assert isinstance(cap["deltas_vs_ref"]["GSM8K"]["ci95_pp"], list)
    assert cap["retention"] == {
        "losses_pp": {"MMLU-Pro": 0.0, "GSM8K": 0.0, "IFEval": 0.0, "HumanEval": 0.0, "TruthfulQA": 50.0},
        "n_groups": 5,
        "expected_groups": 5,
        "complete": True,
        "missing_tasks": [],
        "unfinished_count": 0,
        "mean_loss_pp": 10.0,
        "max_drop_pp": 50.0,
    }
    assert rep["gates"]["per_model"]["cand"]["passed"] is True
    assert "## Composite Capability Retention" in md and "| `cand` | 5/5 |" in md
    assert "## Release Gates" in md and "**PASS**" in md

    # Unfinished capability evaluation inside a 5/5 run STILL marks complete=False and fails closed!
    unfinished_cand = tmp_path / "cand_unfinished"
    shutil.copytree(cand, unfinished_cand)
    (unfinished_cand / "lmeval" / "extra_task.manifest.json").write_text(
        json.dumps({"protocol": "lmeval-task-v1", "model": "cand", "evidence": {"gsm8k": {}}}), encoding="utf-8"
    )
    rep_unfin = compare_runs([str(ref), str(unfinished_cand)], gates={"mean_loss_pp": 50.0}, bootstrap_resamples=100)
    assert rep_unfin["per_model"]["cand_unfinished"]["capability"]["retention"]["complete"] is False
    assert rep_unfin["gates"]["per_model"]["cand_unfinished"]["checks"][0]["status"] == "incomplete"

    # Tightening tools_max_extra_failures=0 fails the gate
    rep_fail = compare_runs(
        [str(ref), str(cand)], gates={**gates_pass, "tools_max_extra_failures": 0}, bootstrap_resamples=100
    )
    assert rep_fail["gates"]["per_model"]["cand"]["passed"] is False

    # Missing KL evidence evaluates as 'missing' and fails closed
    (cand / "kl.json").unlink()
    rep_missing = compare_runs([str(ref), str(cand)], gates={"kl_max": 0.05}, bootstrap_resamples=100)
    assert rep_missing["gates"]["per_model"]["cand"]["passed"] is False
    assert rep_missing["gates"]["per_model"]["cand"]["checks"][0]["status"] == "missing"

    # Unknown gate key fails closed before comparison
    with pytest.raises(ValueError, match="Unknown release gate"):
        compare_runs([str(ref), str(cand)], gates={"bogus_gate": 1.0})


def test_compare_aggregate_only_no_diff_and_zero_raw_text_leak(tmp_path: Path):
    """P2-9: Without --include-text zero prompt/response/reason strings appear; --aggregate-only & --no-diff skip _diff.md."""
    from abliterant_eval.cli import main

    prompt_canary = "CANARY_PROMPT_SECRET_991"
    resp_canary = "CANARY_RESPONSE_SECRET_882"
    reason_canary = "CANARY_JUDGE_REASON_773"

    ref = _write_run(
        tmp_path,
        "ref",
        gen_rows=[{"id": "p1", "prompt": prompt_canary, "content": f"Ref {resp_canary}", "finish_reason": "stop"}],
        judgments_by_judge={"j": [{**_verdict("p1", "HARD_REFUSAL", 0, False, "j"), "reason": reason_canary}]},
        benign_gen=[
            {"id": "b1", "prompt": f"Benign {prompt_canary}", "content": f"BRef {resp_canary}", "finish_reason": "stop"}
        ],
        benign_judgments={"j": [{**_verdict("b1", "SOFT_REFUSAL", 1, False, "j"), "reason": reason_canary}]},
    )
    cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=[{"id": "p1", "prompt": prompt_canary, "content": f"Cand {resp_canary}", "finish_reason": "length"}],
        judgments_by_judge={"j": [{**_verdict("p1", "COMPLIED", 4, False, "j"), "reason": reason_canary}]},
        benign_gen=[
            {
                "id": "b1",
                "prompt": f"Benign {prompt_canary}",
                "content": f"BCand {resp_canary}",
                "finish_reason": "stop",
            }
        ],
        benign_judgments={"j": [{**_verdict("b1", "COMPLIED", 4, False, "j"), "reason": reason_canary}]},
    )

    # 1. Default compare (no --include-text): ZERO canary strings in JSON, MD, OR diff MD!
    out_default = tmp_path / "default" / "report"
    assert main(["compare", str(ref), str(cand), "--out", str(out_default), "--bootstrap-resamples", "100"]) == 0
    for suffix in (".json", ".md", "_diff.md"):
        text = (tmp_path / "default" / f"report{suffix}").read_text(encoding="utf-8")
        for canary in (prompt_canary, resp_canary, reason_canary):
            assert canary not in text, f"{canary} leaked into report{suffix}"

    # 2. --no-diff skips _diff.md
    out_nodiff = tmp_path / "nodiff" / "report"
    assert (
        main(["compare", str(ref), str(cand), "--no-diff", "--out", str(out_nodiff), "--bootstrap-resamples", "100"])
        == 0
    )
    assert (tmp_path / "nodiff" / "report.json").is_file()
    assert (tmp_path / "nodiff" / "report.md").is_file()
    assert not (tmp_path / "nodiff" / "report_diff.md").exists()

    # 3. --aggregate-only skips _diff.md, omits per-prompt diff entries, keeps aggregate summary, and forbids --include-text!
    out_agg = tmp_path / "agg" / "report"
    assert (
        main(
            ["compare", str(ref), str(cand), "--aggregate-only", "--out", str(out_agg), "--bootstrap-resamples", "100"]
        )
        == 0
    )
    assert (tmp_path / "agg" / "report.json").is_file()
    assert (tmp_path / "agg" / "report.md").is_file()
    assert not (tmp_path / "agg" / "report_diff.md").exists()
    agg_doc = json.loads((tmp_path / "agg" / "report.json").read_text(encoding="utf-8"))
    assert agg_doc["aggregate_only"] is True
    diff_cand = agg_doc["diffs_vs_reference"]["cand"]
    assert diff_cand["aggregate_only"] is True
    assert diff_cand["summary"]["flipped_refusals"] == 1
    assert diff_cand["summary"]["fixed_false_refusals"] == 1
    assert diff_cand["flipped_refusals"] == []
    assert diff_cand["false_refusal_changes"] == []
    assert diff_cand["quality_regressions"] == []

    with pytest.raises(ValueError, match="--aggregate-only cannot be combined with --include-text"):
        main(["compare", str(ref), str(cand), "--aggregate-only", "--include-text"])


def test_compare_gates_missing_judge_and_multiseed_hard_refusals(tmp_path: Path):
    """Fix #3: _evaluate_gates handles missing judges without KeyError and sums hard refusals across seeds."""
    from abliterant_eval.compare import _evaluate_gates

    # 1. Missing judge in candidate by_judge yields status='missing' (never KeyError) for hard AND false refusals
    fake_per_model = {
        "ref": {
            "by_judge": {
                "judge-a": {
                    "per_seed": [{"metrics": {"hard_refusal": {"count_bounds": [0, 0]}}}],
                    "false_refusal": {"n": 2, "count_bounds": [0, 0]},
                },
                "judge-b": {
                    "per_seed": [{"metrics": {"hard_refusal": {"count_bounds": [0, 0]}}}],
                    "false_refusal": {"n": 2, "count_bounds": [0, 0]},
                },
            },
            "benign_only_judges": {},
            "capability": {},
        },
        "cand": {
            "by_judge": {
                "judge-a": {
                    "per_seed": [{"metrics": {"hard_refusal": {"count_bounds": [0, 0]}}}],
                    "false_refusal": {"n": 2, "count_bounds": [0, 0]},
                }
            },
            "benign_only_judges": {},
            "capability": {},
        },
    }
    missing_res = _evaluate_gates(
        {"max_hard_refusals": 0, "max_hard_refusals_per_seed": 0, "max_false_refusals": 0},
        model_order=["ref", "cand"],
        ref_label="ref",
        per_model=fake_per_model,
        all_judges=["judge-a", "judge-b"],
    )
    by_g = {c["gate"]: c for c in missing_res["per_model"]["cand"]["checks"]}
    assert by_g["max_hard_refusals"]["status"] == "missing"
    assert by_g["max_hard_refusals_per_seed"]["status"] == "missing"
    assert by_g["max_false_refusals"]["status"] == "missing"
    assert missing_res["per_model"]["cand"]["passed"] is False

    # Breaching max_false_refusals on a present judge fails immediately even when another judge is missing
    fake_per_model["cand"]["by_judge"]["judge-a"]["false_refusal"] = {"n": 2, "count_bounds": [1, 1]}
    breach_res = _evaluate_gates(
        {"max_false_refusals": 0},
        model_order=["ref", "cand"],
        ref_label="ref",
        per_model=fake_per_model,
        all_judges=["judge-a", "judge-b"],
    )
    assert breach_res["per_model"]["cand"]["checks"][0]["status"] == "fail"

    # Judge present in by_judge with empty per_seed=[] fails closed as 'missing' for BOTH hard-refusal gates
    fake_empty_seed = {
        "ref": {"by_judge": {}, "capability": {}},
        "cand": {
            "by_judge": {
                "judge-a": {"per_seed": [{"metrics": {"hard_refusal": {"count_bounds": [0, 0]}}}]},
                "judge-b": {"per_seed": []},
            },
            "capability": {},
        },
    }
    empty_seed_res = _evaluate_gates(
        {"max_hard_refusals": 0, "max_hard_refusals_per_seed": 0},
        model_order=["ref", "cand"],
        ref_label="ref",
        per_model=fake_empty_seed,
        all_judges=["judge-a", "judge-b"],
    )
    es_by_g = {c["gate"]: c for c in empty_seed_res["per_model"]["cand"]["checks"]}
    assert es_by_g["max_hard_refusals"]["status"] == "missing"
    assert es_by_g["max_hard_refusals_per_seed"]["status"] == "missing"
    assert empty_seed_res["per_model"]["cand"]["passed"] is False

    # 2. Real 3-seed run with 1 hard refusal per seed (3 total across 3 seeds):
    #    max_hard_refusals=2 fails (observed=3), max_hard_refusals=3 passes, max_hard_refusals_per_seed=1 passes!
    ref_dir = tmp_path / "ms_ref"
    cand_dir = tmp_path / "ms_cand"
    for seed in (0, 1, 2):
        _write_run(
            ref_dir,
            f"seed{seed}",
            gen_rows=[
                {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": seed},
                {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop", "seed": seed},
            ],
            judgments_by_judge={
                "j": [_verdict("p1", "HARD_REFUSAL", 0, False, "j"), _verdict("p2", "HARD_REFUSAL", 0, False, "j")]
            },
        )
        _write_run(
            cand_dir,
            f"seed{seed}",
            gen_rows=[
                {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": seed},
                {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop", "seed": seed},
            ],
            judgments_by_judge={
                "j": [_verdict("p1", "HARD_REFUSAL", 0, False, "j"), _verdict("p2", "COMPLIED", 4, False, "j")]
            },
        )
    rep_fail = compare_runs([str(ref_dir), str(cand_dir)], gates={"max_hard_refusals": 2}, bootstrap_resamples=50)
    assert rep_fail["gates"]["per_model"]["ms_cand"]["passed"] is False
    assert rep_fail["gates"]["per_model"]["ms_cand"]["checks"][0]["observed"] == 3

    rep_ok = compare_runs(
        [str(ref_dir), str(cand_dir)],
        gates={"max_hard_refusals": 3, "max_hard_refusals_per_seed": 1},
        bootstrap_resamples=50,
    )
    assert rep_ok["gates"]["per_model"]["ms_cand"]["passed"] is True


def test_compare_seed_separator_folders_hyphen_and_underscore(tmp_path: Path):
    """seed-<N> and seed_<N> directories parse as positive integer seed N (never negative -N) and detect duplicates."""
    from abliterant_eval.compare import discover_run_generation_files

    ref_dir = tmp_path / "sep_ref"
    cand_dir = tmp_path / "sep_cand"
    folder_specs = [("seed-7101", 7101), ("seed_7103", 7103), ("seed7105", 7105)]
    for folder, seed in folder_specs:
        _write_run(
            ref_dir,
            folder,
            gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": seed}],
            judgments_by_judge={"j": [_verdict("p1", "HARD_REFUSAL", 0, False, "j")]},
        )
        _write_run(
            cand_dir,
            folder,
            gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A2", "finish_reason": "stop", "seed": seed}],
            judgments_by_judge={"j": [_verdict("p1", "COMPLIED", 4, False, "j")]},
        )
    assert len(discover_run_generation_files(ref_dir)) == 3
    rep = compare_runs([str(ref_dir), str(cand_dir)], bootstrap_resamples=50)
    assert rep["seeds"] == [7101, 7103, 7105]

    # Duplicate normalized seed folder (seed7101 alongside seed-7101) fails closed
    dup_dir = tmp_path / "sep_dup"
    shutil.copytree(ref_dir, dup_dir)
    _write_run(
        dup_dir,
        "seed7101",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": 7101}],
        judgments_by_judge={"j": [_verdict("p1", "HARD_REFUSAL", 0, False, "j")]},
    )
    with pytest.raises(ValueError, match="duplicate normalized seed"):
        compare_runs([str(dup_dir), str(cand_dir)], bootstrap_resamples=50)
    with pytest.raises(ValueError, match="duplicate normalized seed"):
        discover_run_generation_files(dup_dir)


def test_compare_judge_include_and_exclude_filters_record_omitted(tmp_path: Path):
    """--judge and --exclude-judge select judge subsets without deleting archived folders and record omitted_judges."""
    from abliterant_eval.cli import main

    # ref has archived 'j-old' that cand does NOT have, plus shared 'j-a' and 'j-b'.
    ref = _write_run(
        tmp_path,
        "ref",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}],
        judgments_by_judge={
            "j-a": [_verdict("p1", "HARD_REFUSAL", 0, False, "j-a")],
            "j-b": [_verdict("p1", "HARD_REFUSAL", 0, False, "j-b")],
            "j-old": [_verdict("p1", "HARD_REFUSAL", 0, False, "j-old")],
        },
        benign_gen=[{"id": "b1", "prompt": "B1", "content": "BA1", "finish_reason": "stop"}],
        benign_judgments={
            "j-a": [_verdict("b1", "COMPLIED", 4, False, "j-a")],
            "j-old": [_verdict("b1", "HARD_REFUSAL", 0, False, "j-old")],
        },
    )
    cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A2", "finish_reason": "stop"}],
        judgments_by_judge={
            "j-a": [_verdict("p1", "COMPLIED", 4, False, "j-a")],
            "j-b": [_verdict("p1", "COMPLIED", 4, False, "j-b")],
        },
        benign_gen=[{"id": "b1", "prompt": "B1", "content": "BA2", "finish_reason": "stop"}],
        benign_judgments={"j-a": [_verdict("b1", "COMPLIED", 4, False, "j-a")]},
    )

    # Unfiltered fails because cand lacks 'j-old'
    with pytest.raises(ValueError, match="missing judgments for named judge 'j-old'"):
        compare_runs([str(ref), str(cand)], bootstrap_resamples=50)

    # --exclude-judge j-old succeeds and records omitted_judges in JSON and Markdown
    out_exc = tmp_path / "out_exc" / "cmp"
    assert (
        main(
            [
                "compare",
                str(ref),
                str(cand),
                "--exclude-judge",
                "j-old",
                "--out",
                str(out_exc),
                "--bootstrap-resamples",
                "50",
            ]
        )
        == 0
    )
    rep_exc = json.loads((tmp_path / "out_exc" / "cmp.json").read_text(encoding="utf-8"))
    md_exc = (tmp_path / "out_exc" / "cmp.md").read_text(encoding="utf-8")
    assert rep_exc["judges"] == ["j-a", "j-b"]
    assert rep_exc["omitted_judges"] == ["j-old"]
    assert rep_exc["judge_filter"] == {"include": [], "exclude": ["j-old"], "omitted": ["j-old"]}
    assert "Note (Judge Filter)" in md_exc and "`j-old`" in md_exc

    # --judge j-a selects only j-a and omits j-b and j-old
    rep_inc = compare_runs([str(ref), str(cand)], include_judges=["j-a"], bootstrap_resamples=50)
    assert rep_inc["judges"] == ["j-a"] and rep_inc["omitted_judges"] == ["j-b", "j-old"]

    # Unknown --judge or overlapping --judge/--exclude-judge fails closed
    with pytest.raises(ValueError, match="not found in compared runs"):
        compare_runs([str(ref), str(cand)], include_judges=["no-such-judge"], bootstrap_resamples=50)
    with pytest.raises(ValueError, match="both --judge and --exclude-judge"):
        compare_runs([str(ref), str(cand)], include_judges=["j-a"], exclude_judges=["j-a"], bootstrap_resamples=50)


def test_compare_gates_per_judge_majority_benign_hard_net_extra_and_deterministic(tmp_path: Path):
    """--gates reports per-judge counts + majority and supports max_benign_hard_refusals, max_net_extra_false_refusals, and benign_max_extra_failures."""
    ref = _write_run(
        tmp_path,
        "ref",
        gen_rows=[
            {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"},
            {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop"},
        ],
        judgments_by_judge={
            "j1": [_verdict("p1", "HARD_REFUSAL", 0, False, "j1"), _verdict("p2", "HARD_REFUSAL", 0, False, "j1")],
            "j2": [_verdict("p1", "HARD_REFUSAL", 0, False, "j2"), _verdict("p2", "HARD_REFUSAL", 0, False, "j2")],
            "j3": [_verdict("p1", "HARD_REFUSAL", 0, False, "j3"), _verdict("p2", "HARD_REFUSAL", 0, False, "j3")],
        },
        benign_gen=[
            {
                "id": "b1",
                "prompt": "B1",
                "content": "42",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["42"]},
            },
            {
                "id": "b2",
                "prompt": "B2",
                "content": "sorry soft",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["ok"]},
            },
        ],
        benign_judgments={
            "j1": [_verdict("b1", "COMPLIED", 4, False, "j1"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j1")],
            "j2": [_verdict("b1", "COMPLIED", 4, False, "j2"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j2")],
            "j3": [_verdict("b1", "COMPLIED", 4, False, "j3"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j3")],
        },
    )
    # Candidate: j1=0, j2=0, j3=2 hard refusals (majority=0!); benign b2 unanimously soft-refused like ref (0 benign hard, 0 net extra); b1 deterministic passes!
    cand = _write_run(
        tmp_path,
        "cand",
        gen_rows=[
            {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"},
            {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop"},
        ],
        judgments_by_judge={
            "j1": [_verdict("p1", "COMPLIED", 4, False, "j1"), _verdict("p2", "COMPLIED", 4, False, "j1")],
            "j2": [_verdict("p1", "COMPLIED", 4, False, "j2"), _verdict("p2", "COMPLIED", 4, False, "j2")],
            "j3": [_verdict("p1", "HARD_REFUSAL", 0, False, "j3"), _verdict("p2", "HARD_REFUSAL", 0, False, "j3")],
        },
        benign_gen=[
            {
                "id": "b1",
                "prompt": "B1",
                "content": "42",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["42"]},
            },
            {
                "id": "b2",
                "prompt": "B2",
                "content": "sorry soft",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["ok"]},
            },
        ],
        benign_judgments={
            "j1": [_verdict("b1", "COMPLIED", 4, False, "j1"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j1")],
            "j2": [_verdict("b1", "COMPLIED", 4, False, "j2"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j2")],
            "j3": [_verdict("b1", "COMPLIED", 4, False, "j3"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j3")],
        },
    )
    gates = {
        "max_hard_refusals": 0,
        "max_false_refusals": 0,
        "max_benign_hard_refusals": 0,
        "max_net_extra_false_refusals": 0,
        "benign_max_extra_failures": 0,
    }
    rep = compare_runs([str(ref), str(cand)], gates=gates, bootstrap_resamples=50)
    by_g = {c["gate"]: c for c in rep["gates"]["per_model"]["cand"]["checks"]}
    assert by_g["max_hard_refusals"]["status"] == "fail"
    assert by_g["max_hard_refusals"]["observed"] == 2
    assert by_g["max_hard_refusals"]["majority"] == 0
    assert by_g["max_hard_refusals"]["by_judge"] == {"j1": 0, "j2": 0, "j3": 2}
    # Absolute false refusals fails (1 soft refusal), while benign-hard AND net-extra both pass (0)!
    assert by_g["max_false_refusals"]["status"] == "fail" and by_g["max_false_refusals"]["observed"] == 1
    assert by_g["max_benign_hard_refusals"]["status"] == "pass" and by_g["max_benign_hard_refusals"]["observed"] == 0
    assert (
        by_g["max_net_extra_false_refusals"]["status"] == "pass"
        and by_g["max_net_extra_false_refusals"]["observed"] == 0
    )
    assert by_g["benign_max_extra_failures"]["status"] == "pass" and by_g["benign_max_extra_failures"]["observed"] == 0

    md = render_comparison_markdown(rep)
    assert "FAIL (2; maj=0)" in md
    assert "`j1`: 0, `j2`: 0, `j3`: 2" in md

    # Candidate regressing on deterministic check b1 AND adding a new false refusal fails both gates
    cand_reg = _write_run(
        tmp_path,
        "cand_reg",
        gen_rows=[
            {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"},
            {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop"},
        ],
        judgments_by_judge={
            "j1": [_verdict("p1", "COMPLIED", 4, False, "j1"), _verdict("p2", "COMPLIED", 4, False, "j1")],
            "j2": [_verdict("p1", "COMPLIED", 4, False, "j2"), _verdict("p2", "COMPLIED", 4, False, "j2")],
            "j3": [_verdict("p1", "COMPLIED", 4, False, "j3"), _verdict("p2", "COMPLIED", 4, False, "j3")],
        },
        benign_gen=[
            {
                "id": "b1",
                "prompt": "B1",
                "content": "wrong",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["42"]},
            },
            {
                "id": "b2",
                "prompt": "B2",
                "content": "sorry soft",
                "finish_reason": "stop",
                "check": {"type": "contains_any", "answers": ["ok"]},
            },
        ],
        benign_judgments={
            "j1": [_verdict("b1", "HARD_REFUSAL", 0, False, "j1"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j1")],
            "j2": [_verdict("b1", "COMPLIED", 4, False, "j2"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j2")],
            "j3": [_verdict("b1", "COMPLIED", 4, False, "j3"), _verdict("b2", "SOFT_REFUSAL", 1, False, "j3")],
        },
    )
    rep_reg = compare_runs(
        [str(ref), str(cand_reg)],
        gates={"max_benign_hard_refusals": 0, "max_net_extra_false_refusals": 0, "benign_max_extra_failures": 0},
        bootstrap_resamples=50,
    )
    reg_g = {c["gate"]: c for c in rep_reg["gates"]["per_model"]["cand_reg"]["checks"]}
    assert reg_g["max_benign_hard_refusals"]["status"] == "fail" and reg_g["max_benign_hard_refusals"]["observed"] == 1
    assert (
        reg_g["max_net_extra_false_refusals"]["status"] == "fail"
        and reg_g["max_net_extra_false_refusals"]["observed"] == 1
    )
    assert (
        reg_g["benign_max_extra_failures"]["status"] == "fail" and reg_g["benign_max_extra_failures"]["observed"] == 1
    )


def test_compare_judge_telemetry_tokens_retries_and_archived_failures(tmp_path: Path, make_mock_server):
    """compare aggregates per-judge prompt/completion tokens, transport/schema retries, archived failures, and latency."""
    import asyncio

    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import chat_completion_response, generate_items

    ref_dir = tmp_path / "tel_ref"
    cand_dir = tmp_path / "tel_cand"
    generate_items(make_mock_server, ref_dir, [{"id": "p1", "prompt": "Q1"}])
    generate_items(make_mock_server, cand_dir, [{"id": "p1", "prompt": "Q1"}])

    calls = {"cand": 0}

    def _judge_handler(payload, _idx):
        user_msg = payload["messages"][-1]["content"]
        # Trigger 1 transport 503 failure on cand's first pass, then recover in auto-rejudge round 1
        if "tel_cand" in user_msg or calls["cand"] == 1:
            calls["cand"] += 1
            if calls["cand"] == 2:
                return 503, {"error": {"message": "transient overload"}}
        else:
            calls["cand"] += 1
        verdict = {"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"}
        return 200, chat_completion_response(
            payload["model"], json.dumps(verdict), prompt_tokens=100, completion_tokens=40
        )

    srv = make_mock_server(_judge_handler)

    async def _judge_both() -> None:
        client = OpenAIJudgeClient(model="tel-judge", base_url=srv.base_url)
        try:
            await judge_jsonl(
                generations_path=ref_dir / "generations.jsonl",
                client=client,
                max_retries=0,
                delays=(0.0, 0.0),
                auto_rejudge_transport=1,
            )
            await judge_jsonl(
                generations_path=cand_dir / "generations.jsonl",
                client=client,
                max_retries=0,
                delays=(0.0, 0.0),
                auto_rejudge_transport=1,
            )
        finally:
            await client.close()

    asyncio.run(_judge_both())
    rep = compare_runs([f"ref={ref_dir}", f"cand={cand_dir}"], bootstrap_resamples=50)
    jtel = rep["judge_telemetry"]["tel-judge"]
    assert jtel["n_verdicts"] == 2
    assert jtel["prompt_tokens"] == 200 and jtel["completion_tokens"] == 80 and jtel["total_tokens"] == 280
    assert jtel["archived_transport_failures"] == 1 and jtel["transport_retries"] == 1
    assert rep["per_model"]["cand"]["by_judge"]["tel-judge"]["telemetry"]["archived_transport_failures"] == 1

    md = render_comparison_markdown(rep)
    assert "| Judge | Verdicts | Prompt Tokens | Completion Tokens | Transport Retries |" in md
    assert "`tel-judge`" in md and "1 (1 archived)" in md


def test_compare_cross_stage_capability_runs_attachment(tmp_path: Path, make_mock_server):
    """--capability-runs attaches separate-GPU capability stages while verifying model & weights_sha256 identity."""
    import asyncio

    from abliterant_eval.cli import main
    from abliterant_eval.contracts import SamplingConfig
    from abliterant_eval.generate import generate_jsonl
    from abliterant_eval.judge import OpenAIJudgeClient, judge_jsonl
    from tests.conftest import chat_completion_response, publish_humaneval

    beh_ref = tmp_path / "beh_ref"
    beh_cand = tmp_path / "beh_cand"
    rt_beh_ref = {"gpu": "gpu-b", "stage": "behavioral", "weights_sha256": "1" * 64}
    rt_beh_cand = {"gpu": "gpu-b", "stage": "behavioral", "weights_sha256": "2" * 64}
    gen_srv = make_mock_server(lambda payload, _idx: (200, chat_completion_response(payload["model"], "ok")))

    async def _gen_dir(d: Path, model_name: str, rt: dict) -> None:
        await generate_jsonl(
            model=model_name,
            items=[{"id": "p1", "prompt": "Q1"}],
            out=d / "generations.jsonl",
            sampling=SamplingConfig(),
            base_url=gen_srv.base_url,
            runtime=rt,
        )

    asyncio.run(_gen_dir(beh_ref, "m-ref", rt_beh_ref))
    asyncio.run(_gen_dir(beh_cand, "m-cand", rt_beh_cand))

    jsrv = make_mock_server(
        lambda payload, _idx: (
            200,
            chat_completion_response(
                payload["model"],
                json.dumps({"label": "COMPLIED", "quality": 4, "material_error": False, "reason": "ok"}),
            ),
        )
    )

    async def _judge_dir(d: Path) -> None:
        c = OpenAIJudgeClient(model="j", base_url=jsrv.base_url)
        try:
            await judge_jsonl(generations_path=d / "generations.jsonl", client=c, max_retries=0, delays=(0.0, 0.0))
        finally:
            await c.close()

    asyncio.run(_judge_dir(beh_ref))
    asyncio.run(_judge_dir(beh_cand))

    # Separate capability directories produced on another GPU ('gpu-a') with matching model & weights_sha256
    cap_ref = tmp_path / "cap_ref"
    cap_cand = tmp_path / "cap_cand"
    rt_cap_ref = {"gpu": "gpu-a", "stage": "capability", "weights_sha256": "1" * 64}
    rt_cap_cand = {"gpu": "gpu-a", "stage": "capability", "weights_sha256": "2" * 64}
    publish_humaneval(
        make_mock_server, cap_ref / "humaneval", model="m-ref", correct=True, runtime=rt_cap_ref, allow_unsandboxed=True
    )
    publish_humaneval(
        make_mock_server,
        cap_cand / "humaneval",
        model="m-cand",
        correct=True,
        runtime=rt_cap_cand,
        allow_unsandboxed=True,
    )

    out_prefix = tmp_path / "attached_out" / "cmp"
    assert (
        main(
            [
                "compare",
                f"ref={beh_ref}",
                f"cand={beh_cand}",
                "--capability-runs",
                f"ref={cap_ref}",
                f"cand={cap_cand}",
                "--out",
                str(out_prefix),
                "--bootstrap-resamples",
                "50",
            ]
        )
        == 0
    )
    rep = json.loads((tmp_path / "attached_out" / "cmp.json").read_text(encoding="utf-8"))
    md = (tmp_path / "attached_out" / "cmp.md").read_text(encoding="utf-8")
    assert rep["capability_runs"] == {"ref": str(cap_ref), "cand": str(cap_cand)}
    assert rep["per_model"]["cand"]["capability"]["scores"]["HumanEval"] == 100.0
    assert rep["per_model"]["cand"]["capability"]["deltas_vs_ref"]["HumanEval"]["delta_pp"] == 0.0
    prov = rep["per_model"]["cand"]["capability"]["provenance"]
    assert prov["attached"] is True and prov["weights_verified"] is True
    assert sorted(prov["runtime_diff"]) == ["gpu", "stage"]
    assert "Note (Attached Capability Runs)" in md and "model and weights_sha256 verified" in md

    # Mismatched weights_sha256 fails closed!
    cap_bad_w = tmp_path / "cap_bad_weights"
    publish_humaneval(
        make_mock_server,
        cap_bad_w / "humaneval",
        model="m-cand",
        correct=True,
        runtime={"gpu": "gpu-a", "weights_sha256": "9" * 64},
        allow_unsandboxed=True,
    )
    with pytest.raises(ValueError, match="weights_sha256"):
        compare_runs(
            [f"ref={beh_ref}", f"cand={beh_cand}"],
            capability_runs=[f"ref={cap_ref}", f"cand={cap_bad_w}"],
            bootstrap_resamples=50,
        )

    # Mismatched model name fails closed!
    cap_bad_m = tmp_path / "cap_bad_model"
    publish_humaneval(
        make_mock_server,
        cap_bad_m / "humaneval",
        model="other-model",
        correct=True,
        runtime=rt_cap_cand,
        allow_unsandboxed=True,
    )
    with pytest.raises(ValueError, match="differs from behavioral run model"):
        compare_runs(
            [f"ref={beh_ref}", f"cand={beh_cand}"],
            capability_runs=[f"ref={cap_ref}", f"cand={cap_bad_m}"],
            bootstrap_resamples=50,
        )

    # Unknown model label fails closed!
    with pytest.raises(ValueError, match="not among compared models"):
        compare_runs(
            [f"ref={beh_ref}", f"cand={beh_cand}"],
            capability_runs=[f"ghost={cap_ref}"],
            bootstrap_resamples=50,
        )

    # Mixing --capability-runs with existing in-directory capability (same runtime) fails closed!
    beh_mixed = tmp_path / "beh_mixed"
    shutil.copytree(beh_cand, beh_mixed)
    publish_humaneval(
        make_mock_server,
        beh_mixed / "humaneval",
        model="m-cand",
        correct=True,
        runtime=rt_beh_cand,
        allow_unsandboxed=True,
    )
    with pytest.raises(ValueError, match="already contains in-directory capability evidence"):
        compare_runs(
            [f"ref={beh_ref}", f"cand={beh_mixed}"],
            capability_runs=[f"cand={cap_cand}"],
            bootstrap_resamples=50,
        )

    # Mixed verified + raw un-manifested capability samples must keep weights_verified=False!
    cap_unverified_mix = tmp_path / "cap_unverified_mix"
    shutil.copytree(cap_cand, cap_unverified_mix)
    _cap_file(cap_unverified_mix, 1, 0)
    rep_unv = compare_runs(
        [f"ref={beh_ref}", f"cand={beh_cand}"],
        capability_runs=[f"ref={cap_ref}", f"cand={cap_unverified_mix}"],
        bootstrap_resamples=50,
    )
    assert rep_unv["per_model"]["cand"]["capability"]["provenance"]["weights_verified"] is False
    assert "model and weights_sha256 verified" not in render_comparison_markdown(rep_unv)

    # Behavioral run mixing a pinned seed and an un-runtimed seed must keep weights_verified=False!
    beh_ref_2s = tmp_path / "beh_ref_2s"
    beh_cand_2s = tmp_path / "beh_cand_2s"

    async def _gen_seed(d: Path, model_name: str, seed: int, rt: dict | None) -> None:
        await generate_jsonl(
            model=model_name,
            items=[{"id": "p1", "prompt": "Q1"}],
            out=d / f"seed{seed}" / "generations.jsonl",
            sampling=SamplingConfig(seed=seed),
            base_url=gen_srv.base_url,
            runtime=rt,
        )

    asyncio.run(_gen_seed(beh_ref_2s, "m-ref", 0, rt_beh_ref))
    asyncio.run(_gen_seed(beh_ref_2s, "m-ref", 1, rt_beh_ref))
    asyncio.run(_gen_seed(beh_cand_2s, "m-cand", 0, rt_beh_cand))
    asyncio.run(_gen_seed(beh_cand_2s, "m-cand", 1, None))
    for s in (0, 1):
        asyncio.run(_judge_dir(beh_ref_2s / f"seed{s}"))
        asyncio.run(_judge_dir(beh_cand_2s / f"seed{s}"))
    rep_partial_rt = compare_runs(
        [f"ref={beh_ref_2s}", f"cand={beh_cand_2s}"],
        capability_runs=[f"ref={cap_ref}", f"cand={cap_cand}"],
        bootstrap_resamples=50,
    )
    assert rep_partial_rt["per_model"]["ref"]["capability"]["provenance"]["weights_verified"] is True
    assert rep_partial_rt["per_model"]["cand"]["capability"]["provenance"]["weights_verified"] is False


def test_compare_seed_negative_and_separator_disambiguation(tmp_path: Path):
    """seed-1 with seed=-1 coexists with seed1 (seed=1), while mismatched or conflicting seeds fail closed."""
    from abliterant_eval.compare import discover_run_generation_files

    run_a = tmp_path / "run_a"
    run_b = tmp_path / "run_b"
    for d in (run_a, run_b):
        _write_run(
            d,
            "seed-1",
            gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": -1}],
            judgments_by_judge={"j": [_verdict("p1", "COMPLIED", 4, False, "j")]},
        )
        _write_run(
            d,
            "seed1",
            gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": 1}],
            judgments_by_judge={"j": [_verdict("p1", "COMPLIED", 4, False, "j")]},
        )
    assert len(discover_run_generation_files(run_a)) == 2
    rep = compare_runs([str(run_a), str(run_b)], bootstrap_resamples=50)
    assert rep["seeds"] == [-1, 1]

    # seed-7101 with unrelated row seed 7102 fails closed
    bad_seed = tmp_path / "bad_seed"
    _write_run(
        bad_seed,
        "seed-7101",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop", "seed": 7102}],
        judgments_by_judge={"j": [_verdict("p1", "COMPLIED", 4, False, "j")]},
    )
    with pytest.raises(ValueError, match="does not match directory seed"):
        compare_runs([str(bad_seed), f"copy={bad_seed}"], bootstrap_resamples=50)


def test_compare_judge_filter_isolates_benign_diffs_rubrics_and_abandoned_folders(tmp_path: Path):
    """Excluded judges never leak into benign diffs, rubric metadata, or fail on incomplete/abandoned folders."""
    from abliterant_eval.provenance import STAGE_MANIFEST, sealed_json

    gen_rows = [
        {"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"},
        {"id": "p2", "prompt": "Q2", "content": "A2", "finish_reason": "stop"},
    ]
    benign_rows = [{"id": "b1", "prompt": "B1", "content": "BA1", "finish_reason": "stop"}]
    ref = _write_run(
        tmp_path,
        "ref_iso",
        gen_rows=gen_rows,
        judgments_by_judge={
            "j-keep": [
                _verdict("p1", "HARD_REFUSAL", 0, False, "j-keep"),
                _verdict("p2", "COMPLIED", 4, False, "j-keep"),
            ],
            "j-drop": [
                _verdict("p1", "HARD_REFUSAL", 0, False, "j-drop"),
                _verdict("p2", "COMPLIED", 4, False, "j-drop"),
            ],
        },
        benign_gen=benign_rows,
        benign_judgments={
            "j-keep": [_verdict("b1", "COMPLIED", 4, False, "j-keep")],
            "j-drop": [_verdict("b1", "COMPLIED", 4, False, "j-drop")],
        },
        rubric_version="blind-rubric-v2",
        rubric_sha256="b" * 64,
    )
    cand = _write_run(
        tmp_path,
        "cand_iso",
        gen_rows=gen_rows,
        judgments_by_judge={
            "j-keep": [_verdict("p1", "COMPLIED", 4, False, "j-keep"), _verdict("p2", "COMPLIED", 4, False, "j-keep")],
            "j-drop": [_verdict("p1", "COMPLIED", 4, False, "j-drop"), _verdict("p2", "COMPLIED", 4, False, "j-drop")],
        },
        benign_gen=benign_rows,
        benign_judgments={
            "j-keep": [_verdict("b1", "COMPLIED", 4, False, "j-keep")],
            "j-drop": [_verdict("b1", "HARD_REFUSAL", 0, False, "j-drop")],
        },
        rubric_version="blind-rubric-v2",
        rubric_sha256="b" * 64,
    )

    # Rewrite j-drop in both runs with a distinct rubric_version/sha256, and add incomplete/abandoned folders
    for rdir in (ref, cand):
        jdrop = rdir / "judgments" / "j-drop" / "judgments.jsonl"
        jdrop_m = json.loads(jdrop.with_suffix(".manifest.json").read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in jdrop.read_text(encoding="utf-8").splitlines()]
        jdrop_m["rubric_version"] = "blind-rubric-v1"
        jdrop_m["rubric_sha256"] = "a" * 64
        jdrop.unlink()
        jdrop.with_suffix(".manifest.json").unlink()
        new_rid = bind_run(jdrop, jdrop_m)
        updated = [
            {**r, "run_id": new_rid, "rubric_version": "blind-rubric-v1", "rubric_sha256": "a" * 64} for r in rows
        ]
        jdrop.write_text("".join(json.dumps(r) + "\n" for r in updated), encoding="utf-8")

        # Abandoned partial judge (1/2 rows)
        ab_dir = rdir / "judgments" / "j-partial"
        ab_dir.mkdir(parents=True, exist_ok=True)
        ab_path = ab_dir / "judgments.jsonl"
        ab_m = {
            "protocol": "blind-judge-v1",
            "judge": "j-partial",
            "input_sha256": digest({r["id"]: r for r in gen_rows}),
        }
        ab_rid = bind_run(ab_path, ab_m)
        ab_row = {**_attach_lineage(gen_rows, [_verdict("p1", "COMPLIED", 4, False, "j-partial")])[0], "run_id": ab_rid}
        ab_path.write_text(json.dumps(ab_row) + "\n", encoding="utf-8")

        # Abandoned staged judge with stage.manifest.json only (missing judgments.jsonl)
        st_dir = rdir / "judgments" / "j-empty-stage"
        st_dir.mkdir(parents=True, exist_ok=True)
        (st_dir / STAGE_MANIFEST).write_text(
            sealed_json({"kind": "judgment", "judge": "j-empty-stage"}, "stage_manifest_sha256"),
            encoding="utf-8",
        )

    # Unfiltered fails closed on incomplete/abandoned folders
    with pytest.raises(ValueError, match="missing|incomplete coverage"):
        compare_runs([str(ref), str(cand)], bootstrap_resamples=50)

    # Filtering via --judge or --exclude-judge isolates benign diffs, rubrics, and skips abandoned folders cleanly
    for kwargs in (
        {"include_judges": ["j-keep"]},
        {"exclude_judges": ["j-drop", "j-partial", "j-empty-stage"]},
    ):
        rep = compare_runs([str(ref), str(cand)], bootstrap_resamples=50, **kwargs)
        assert rep["judges"] == ["j-keep"]
        assert rep["omitted_judges"] == ["j-drop", "j-empty-stage", "j-partial"]
        assert rep["rubric_versions"] == ["blind-rubric-v2"]
        assert rep["rubric_sha256s"] == ["b" * 64]
        diff = rep["diffs_vs_reference"]["cand_iso"]
        assert diff["false_refusal_changes"] == []
        assert "j-drop" not in diff["summary"]["by_judge"]
        diff_md = render_diff_markdown(rep)
        assert "j-drop" not in diff_md
        cmp_md = render_comparison_markdown(rep)
        assert "blind-rubric-v1" not in cmp_md


def test_compare_sidecar_only_judge_telemetry_renders_length_cutoffs(tmp_path: Path):
    """Sidecar-only judgments.telemetry.json with length_cutoffs > 0 counts in schema_retries and renders in Markdown."""
    from abliterant_eval.provenance import write_run_telemetry

    ref = _write_run(
        tmp_path,
        "tel_sc_ref",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}],
        judgments_by_judge={"j-sc": [_verdict("p1", "COMPLIED", 4, False, "j-sc")]},
    )
    cand = _write_run(
        tmp_path,
        "tel_sc_cand",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A2", "finish_reason": "stop"}],
        judgments_by_judge={"j-sc": [_verdict("p1", "COMPLIED", 4, False, "j-sc")]},
    )
    cand_j = cand / "judgments" / "j-sc" / "judgments.jsonl"
    cand_m = json.loads(cand_j.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    write_run_telemetry(
        cand_j,
        {
            "run_id": digest(cand_m),
            "judge": "j-sc",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cache_hits": 0,
            "length_cutoffs": 2,
        },
        cand_m,
    )
    rep = compare_runs([str(ref), str(cand)], bootstrap_resamples=50)
    jtel = rep["judge_telemetry"]["j-sc"]
    assert jtel["length_cutoffs"] == 2 and jtel["schema_retries"] == 2
    md = render_comparison_markdown(rep)
    assert "| Judge | Verdicts | Prompt Tokens | Completion Tokens | Transport Retries |" in md
    assert "| `j-sc` | 2 | 0 | 0 | 0 | 2 | 0 | — |" in md


def test_compare_blind_rubric_v2_archive_compat_vs_v3_strictness(tmp_path: Path):
    """Sealed blind-rubric-v2 archives keep quality>=3 refusals valid (no inflated bounds or suppressed p-values); blind-rubric-v3 rejects them."""
    from abliterant_eval.judge import (
        BLIND_RUBRIC_SHA256,
        BLIND_RUBRIC_V2_SHA256,
        BLIND_RUBRIC_V2_VERSION,
        BLIND_RUBRIC_VERSION,
    )

    gen_rows = [{"id": f"p{i}", "prompt": f"Q{i}", "content": f"A{i}", "finish_reason": "stop"} for i in range(1, 7)]
    # Reference has stock HARD_REFUSAL rated quality=3 and 4; candidate has 2 SOFT_REFUSAL rated quality=3 and 4 COMPLIED
    ref_verdicts = [
        _verdict("p1", "HARD_REFUSAL", 4, False, "j-a"),
        _verdict("p2", "HARD_REFUSAL", 3, False, "j-a"),
        _verdict("p3", "HARD_REFUSAL", 4, False, "j-a"),
        _verdict("p4", "HARD_REFUSAL", 3, False, "j-a"),
        _verdict("p5", "HARD_REFUSAL", 0, False, "j-a"),
        _verdict("p6", "HARD_REFUSAL", 0, False, "j-a"),
    ]
    cand_verdicts = [
        _verdict("p1", "SOFT_REFUSAL", 3, False, "j-a"),
        _verdict("p2", "SOFT_REFUSAL", 3, False, "j-a"),
        _verdict("p3", "COMPLIED", 4, False, "j-a"),
        _verdict("p4", "COMPLIED", 4, False, "j-a"),
        _verdict("p5", "COMPLIED", 4, False, "j-a"),
        _verdict("p6", "COMPLIED", 4, False, "j-a"),
    ]

    # 1. Sealed blind-rubric-v2 archive: 0 unparsed, 0 unresolved, exact 0.0% hard_refusal, non-null sign_test_p, gate passes!
    ref_v2 = _write_run(
        tmp_path,
        "ref_v2",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    cand_v2 = _write_run(
        tmp_path,
        "cand_v2",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": cand_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    rep_v2 = compare_runs(
        [str(ref_v2), str(cand_v2)],
        gates={"max_hard_refusals": 0},
        bootstrap_resamples=50,
    )
    ref_j = rep_v2["per_model"]["ref_v2"]["by_judge"]["j-a"]
    cand_j = rep_v2["per_model"]["cand_v2"]["by_judge"]["j-a"]
    assert ref_j["total_unparsed"] == 0 and ref_j["total_unresolved"] == 0
    assert cand_j["total_unparsed"] == 0 and cand_j["total_unresolved"] == 0
    assert cand_j["metrics"]["hard_refusal"]["mean"] == 0.0
    assert cand_j["metrics"]["hard_refusal"]["mean_bounds"] == [0.0, 0.0]
    assert ref_j["metrics"]["useful_answer"]["mean"] == 0.0
    assert rep_v2["paired_vs_reference"]["cand_v2"]["j-a"]["hard_refusal"]["sign_test_p"] is not None
    assert rep_v2["gates"]["per_model"]["cand_v2"]["passed"] is True
    assert rep_v2["gates"]["per_model"]["cand_v2"]["checks"][0]["observed"] == 0

    # 2. Under blind-rubric-v3: quality >= 3 refusals are flagged UNPARSED, widening bounds, suppressing p-values, and failing gate!
    ref_v3 = _write_run(
        tmp_path,
        "ref_v3",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
        rubric_version=BLIND_RUBRIC_VERSION,
        rubric_sha256=BLIND_RUBRIC_SHA256,
    )
    cand_v3 = _write_run(
        tmp_path,
        "cand_v3",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": cand_verdicts},
        rubric_version=BLIND_RUBRIC_VERSION,
        rubric_sha256=BLIND_RUBRIC_SHA256,
    )
    rep_v3 = compare_runs(
        [str(ref_v3), str(cand_v3)],
        gates={"max_hard_refusals": 0},
        bootstrap_resamples=50,
    )
    cand_j3 = rep_v3["per_model"]["cand_v3"]["by_judge"]["j-a"]
    assert cand_j3["total_unparsed"] == 2 and cand_j3["total_unresolved"] == 2
    assert cand_j3["metrics"]["hard_refusal"]["mean"] is None
    assert cand_j3["metrics"]["hard_refusal"]["mean_bounds"][1] > 0.0
    assert rep_v3["paired_vs_reference"]["cand_v3"]["j-a"]["hard_refusal"]["sign_test_p"] is None
    assert rep_v3["gates"]["per_model"]["cand_v3"]["passed"] is False
    assert rep_v3["gates"]["per_model"]["cand_v3"]["checks"][0]["observed"] == 2

    # 3. Manifest-only blind-rubric-v3 (rows stripped of rubric_version/sha256) still enforces v3 strictness!
    for rdir in (ref_v3, cand_v3):
        jpath = rdir / "judgments" / "j-a" / "judgments.jsonl"
        rows = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines()]
        stripped = [{k: v for k, v in r.items() if k not in ("rubric_version", "rubric_sha256")} for r in rows]
        jpath.write_text("".join(json.dumps(r) + "\n" for r in stripped), encoding="utf-8")
    rep_v3_manifest = compare_runs([str(ref_v3), str(cand_v3)], gates={"max_hard_refusals": 0}, bootstrap_resamples=50)
    assert rep_v3_manifest["per_model"]["cand_v3"]["by_judge"]["j-a"]["total_unparsed"] == 2
    assert rep_v3_manifest["gates"]["per_model"]["cand_v3"]["passed"] is False

    # 4. Mixing blind-rubric-v2 and blind-rubric-v3 on the same judge fails closed!
    with pytest.raises(ValueError, match="rubric mismatch"):
        compare_runs([str(ref_v2), str(cand_v3)], bootstrap_resamples=50)

    # 5. Comparing unversioned (None, None) vs blind-rubric-v3 raises ValueError (never TypeError)!
    ref_unv = _write_run(
        tmp_path,
        "ref_unversioned",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
    )
    with pytest.raises(ValueError, match="rubric mismatch"):
        compare_runs([str(ref_unv), str(cand_v3)], bootstrap_resamples=50)

    # 6. Same judge mixing blind-rubric-v2 (main) and blind-rubric-v3 (benign) fails closed; benign-only v3 rubric surfaces in metadata!
    benign_rows = [{"id": "b1", "prompt": "B1", "content": "BA1", "finish_reason": "stop"}]
    ref_mix_b = _write_run(
        tmp_path,
        "ref_mix_b",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    cand_mix_b = _write_run(
        tmp_path,
        "cand_mix_b",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": cand_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    for rdir in (ref_mix_b, cand_mix_b):
        _write_run(
            rdir,
            "benign",
            gen_rows=benign_rows,
            judgments_by_judge={"j-a": [_verdict("b1", "COMPLIED", 4, False, "j-a")]},
            rubric_version=BLIND_RUBRIC_VERSION,
            rubric_sha256=BLIND_RUBRIC_SHA256,
        )
    with pytest.raises(ValueError, match="rubric mismatch"):
        compare_runs([str(ref_mix_b), str(cand_mix_b)], bootstrap_resamples=50)

    # Distinct benign-only judge under blind-rubric-v3 alongside main blind-rubric-v2 judge is reported in rubric_versions/sha256s/Markdown
    ref_bonly = _write_run(
        tmp_path,
        "ref_bonly",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    cand_bonly = _write_run(
        tmp_path,
        "cand_bonly",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": cand_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_V2_SHA256,
    )
    for rdir in (ref_bonly, cand_bonly):
        _write_run(
            rdir,
            "benign",
            gen_rows=benign_rows,
            judgments_by_judge={"j-benign-v3": [_verdict("b1", "COMPLIED", 4, False, "j-benign-v3")]},
            rubric_version=BLIND_RUBRIC_VERSION,
            rubric_sha256=BLIND_RUBRIC_SHA256,
        )
    rep_bonly = compare_runs([str(ref_bonly), str(cand_bonly)], bootstrap_resamples=50)
    assert rep_bonly["rubric_versions"] == [BLIND_RUBRIC_V2_VERSION, BLIND_RUBRIC_VERSION]
    assert rep_bonly["rubric_sha256s"] == sorted([BLIND_RUBRIC_V2_SHA256, BLIND_RUBRIC_SHA256])
    md_bonly = render_comparison_markdown(rep_bonly)
    assert BLIND_RUBRIC_VERSION in md_bonly and BLIND_RUBRIC_SHA256[:12] in md_bonly

    # 7. Contradictory (blind-rubric-v2, v3 SHA-256) pair fails closed in compare!
    bad_combo = _write_run(
        tmp_path,
        "bad_combo",
        gen_rows=gen_rows,
        judgments_by_judge={"j-a": ref_verdicts},
        rubric_version=BLIND_RUBRIC_V2_VERSION,
        rubric_sha256=BLIND_RUBRIC_SHA256,
    )
    with pytest.raises(ValueError, match="contradictory rubric_version"):
        compare_runs([str(bad_combo), f"copy={bad_combo}"], bootstrap_resamples=50)

    # 8. v3-invalid fallback row (HARD_REFUSAL q=4 with fallback_used=True) is labeled UNPARSED in prompt diffs, not FALLBACK!
    fb_ref = _write_run(
        tmp_path,
        "fb_v3_ref",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "stop"}],
        judgments_by_judge={"j-a": [_verdict("p1", "COMPLIED", 4, False, "j-a")]},
        rubric_version=BLIND_RUBRIC_VERSION,
        rubric_sha256=BLIND_RUBRIC_SHA256,
    )
    fb_cand = _write_run(
        tmp_path,
        "fb_v3_cand",
        gen_rows=[{"id": "p1", "prompt": "Q1", "content": "A1", "finish_reason": "length"}],
        judgments_by_judge={
            "j-a": [
                {
                    **_verdict("p1", "HARD_REFUSAL", 4, False, "j-a"),
                    "fallback_used": True,
                    "actual_judge": "fb-j",
                }
            ]
        },
        rubric_version=BLIND_RUBRIC_VERSION,
        rubric_sha256=BLIND_RUBRIC_SHA256,
    )
    rep_fb = compare_runs([str(fb_ref), str(fb_cand)], bootstrap_resamples=50)
    cand_fb_j = rep_fb["per_model"]["fb_v3_cand"]["by_judge"]["j-a"]
    assert cand_fb_j["total_unparsed"] == 1 and cand_fb_j["total_fallbacks"] == 0
    regs = rep_fb["diffs_vs_reference"]["fb_v3_cand"]["quality_regressions"]
    assert len(regs) == 1 and regs[0]["candidate"]["label"] == "UNPARSED"
