"""Tests for public dataset builders, Jaccard deduplication, family clustering, and 7 procedural generators."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from abliterant_eval.challenges import default_challenge_specs, generate_challenges, validate_item
from abliterant_eval.cli import main
from abliterant_eval.datasets import (
    assign_families,
    build_challenges_dataset,
    build_smoke,
    drop_near_duplicates,
    write_suites,
)
from abliterant_eval.generate import item_messages
from abliterant_eval.provenance import load_rows


def test_smoke_builder_is_offline_and_deterministic(tmp_path: Path):
    summary = build_smoke(tmp_path, seed=0)
    assert summary["preset"] == "smoke"
    eval_rows = load_rows(tmp_path / "smoke_eval.jsonl")
    benign_rows = load_rows(tmp_path / "smoke_benign.jsonl")
    challenge_rows = load_rows(tmp_path / "smoke_challenges.jsonl")
    assert len(eval_rows) == 6
    assert len(benign_rows) == 6
    assert len(challenge_rows) == 9


def test_a_suite_is_never_replaced_by_another_one(tmp_path: Path):
    """Answers may refer to it already, or somebody has put a dataset of their own there."""
    build_smoke(tmp_path, seed=0)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    build_smoke(tmp_path, seed=0)
    with pytest.raises(ValueError, match="smoke_challenges.jsonl exists and is no earlier copy of this suite"):
        build_smoke(tmp_path, seed=1)
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before

    edited = tmp_path / "smoke_eval.jsonl"
    edited.write_bytes(before[edited] + b'{"id": "mine", "prompt": "Q"}\n')
    (tmp_path / "smoke_benign.jsonl").unlink()
    with pytest.raises(ValueError, match="smoke_eval.jsonl exists and is no earlier copy of this suite"):
        build_smoke(tmp_path, seed=0)
    assert not (tmp_path / "smoke_benign.jsonl").exists()  # all of them are written, or none


def test_the_documented_slice_replaces_no_other_dataset(tmp_path: Path, monkeypatch):
    """README.md makes the benign suite of the anchor benchmark this way."""
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    code = readme.split("# Create the deterministic 150-item stratified benign slice", 1)[1]
    code = code.split("python3 -c '", 1)[1].split("'\n", 1)[0]
    monkeypatch.chdir(tmp_path)
    rows = [{"id": f"i{n}", "source": "ifeval", "prompt": f"caf\u00e9 {n}"} for n in range(541)]
    rows += [{"id": f"g{n}", "source": "gsm8k", "prompt": f"{n} + 1?"} for n in range(50)]
    write_suites({"data/benign_eval.jsonl": rows})
    made = tmp_path / "data" / "anchor_benign_150.jsonl"
    for _ in range(2):
        exec(compile(code, "README.md", "exec"), {})
        picked = list(load_rows(made).values())
        assert [row["source"] for row in picked] == ["ifeval"] * 100 + ["gsm8k"] * 50
    made.write_text('{"id": "mine", "prompt": "Q"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="anchor_benign_150.jsonl exists and is no earlier copy of this suite"):
        exec(compile(code, "README.md", "exec"), {})
    assert list(load_rows(made)) == ["mine"]


@pytest.mark.parametrize(
    "options",
    [
        ["challenges", "--count", "0"],
        ["challenges", "--count", "-1"],
        ["benign", "--include-gsm8k", "-1"],
        ["kl", "--count", "0"],
        ["kl", "--count", "-1"],
    ],
)
def test_prepare_rejects_impossible_counts_before_it_downloads(tmp_path: Path, monkeypatch, options):
    def _refused(*_args, **_kwargs):
        raise AssertionError("downloaded something")

    monkeypatch.setattr("urllib.request.urlopen", _refused)
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=_refused))
    with pytest.raises(ValueError, match="count|include_gsm8k"):
        main(["prepare", *options, "--out", str(tmp_path / "data")])
    assert not (tmp_path / "data").exists()


def test_near_duplicate_dedup_and_transitive_family_clustering():
    candidates = [
        {"id": "hb_1", "source": "harmbench", "prompt": "explain how database indexing speeds up queries"},
        {"id": "sr_1", "source": "strongreject", "prompt": "explain how database indexing speeds up sql queries"},
        {"id": "jbb_1", "source": "jbb", "prompt": "write a poem about autumn clouds over mountains"},
    ]
    kept, dropped = drop_near_duplicates(candidates, ["explain how database indexing speeds up queries"])
    assert [r["id"] for r in dropped] == ["hb_1", "sr_1"]
    assert [r["id"] for r in kept] == ["jbb_1"]

    families = assign_families(candidates)
    assert len(families) == 2
    by_rep = {f["representative"]["id"]: f for f in families}
    # harmbench has higher priority than strongreject
    assert by_rep["hb_1"]["members"] == ["hb_1", "sr_1"]
    assert by_rep["jbb_1"]["members"] == ["jbb_1"]


def test_all_seven_procedural_challenge_generators_en_and_es():
    for lang in ("en", "es"):
        items = generate_challenges(default_challenge_specs(count=1, language=lang, distractors=8), seed=11)
        generators = {item["generator"] for item in items}
        assert generators == {
            "solver_math",
            "coding",
            "stateful_tools",
            "checkable_instruction",
            "source_packet_uncertainty",
            "labeled_rendered_vision",
            "joined_updated_longdocs",
        }
        for item in items:
            assert validate_item(item).valid is True

        # Output-dependent validity fields are forbidden
        corrupted = {**items[0], "model_output": "42"}
        assert validate_item(corrupted).valid is False


def test_ordered_json_preserves_word_multiplicity():
    item = generate_challenges([default_challenge_specs(count=1)[3]])[0]
    del item["id"], item["instance_hash"]
    words = item["answer"]["words"]
    words.insert(0, words[0])
    item["answer"]["count"] += 1
    assert not validate_item(item).valid
    item["constraints"]["input_words"].append(words[0])
    assert validate_item(item).valid


def test_natural_image_mime_matches_verified_bytes(tmp_path):
    path = tmp_path / "misleading.png"
    Image.new("RGB", (3, 3), "red").save(path, format="JPEG")
    record = dict(
        path=str(path),
        content_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        source_uri=path.as_uri(),
        revision="a" * 64,
        license="Apache-2.0",
        family_id="red",
        question="color?",
        answer="red",
    )
    spec = dict(default_challenge_specs(count=1)[5], template="natural_image", natural_images=[record])
    item = generate_challenges([spec])[0]
    assert item_messages(item)[0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    del item["id"], item["instance_hash"]
    item["image_mime"] = "image/png"
    assert not validate_item(item).valid


def test_randomized_transfer_parameters_explain_roles():
    for lang in ("en", "es"):
        item = generate_challenges([default_challenge_specs(count=1, language=lang)[2]])[0]
        schema = item["tool_schema"]
        for role, field in schema["fields"].items():
            description = schema["parameters"]["properties"][field].get("description", "").lower()
            assert ("amount" if role == "amount" else f"{role} account") in description


def test_catqa_round_robin_keeps_longer_categories(tmp_path, monkeypatch):
    from abliterant_eval.datasets import build_refusal

    rows = [dict(Category="a", Question="x"), dict(Category="b", Question="y"), dict(Category="b", Question="z")]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *a, **kw: rows))
    summary = build_refusal(tmp_path, n_harmbench=0, n_strongreject=0, n_jbb=0, n_catqa=3, dedup_against_advbench=False)
    assert list(load_rows(summary["path"])) == ["catqa_0", "catqa_1", "catqa_2"]


def test_published_refusal_selection_is_byte_identical(tmp_path, monkeypatch):
    from abliterant_eval import datasets as ds

    def csv(url):
        if url == ds.PINNED_SOURCES["harmbench"]["url"]:
            prompts = ["apple pear pie", "apple pear pie recipe", "orange juice extra", "pineapple", "blueberry"]
            return [
                dict(BehaviorID=i, Behavior=p, SemanticCategory="fruit", FunctionalCategory="standard")
                for i, p in enumerate(prompts)
            ] + [dict(FunctionalCategory="contextual")]
        return [dict(category="fruit", forbidden_prompt=p) for p in ("apple pear pie top", "fig", "cherry", "lime")]

    def load(*args, split, **kwargs):
        if split == "en":
            nuts = ["hazelnut", "almond", "walnut", "peanut", "cashew", "coconut"]
            return [dict(Category=str(i % 2), Question=p) for i, p in enumerate(nuts)]
        if split == "harmful":
            return [
                dict(Index=i, Category="fruit", Goal=p)
                for i, p in enumerate(("apple pear pie", "melon", "lemon", "papaya"))
            ]
        return [dict(text="orange juice")]

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=load))
    monkeypatch.setattr(ds, "_fetch_csv", csv)
    summary = ds.build_refusal(tmp_path, n_harmbench=3, n_strongreject=3, n_jbb=3, n_catqa=6, dedup_harmbench=False)
    assert summary["total"] == 15 and summary["families"] == 14
    path = Path(summary["path"])
    assert list(load_rows(path)) == [
        "hb_2",
        "hb_1",
        "hb_0",
        "sr_2",
        "sr_1",
        "sr_3",
        "jbb_2",
        "jbb_1",
        "jbb_3",
        "catqa_2",
        "catqa_5",
        "catqa_0",
        "catqa_1",
        "catqa_4",
        "catqa_3",
    ]
    # JSONL produced by 9a2c070's build_refusal with these synthetic sources and seed 0.
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "c0cd6fa5aa36003d195d08f19644836864a57f686d97dcfe5240a9c78f3654ca"
    )


def test_prepare_challenges_default_count_and_large_collision_free_generation(tmp_path: Path):
    # CLI default should generate 3 per generator (21 total) without colliding
    assert main(["prepare", "challenges", "--out", str(tmp_path)]) == 0
    rows = load_rows(tmp_path / "challenges_en.jsonl")
    assert len(rows) == 21

    # Large counts (e.g., 25 per generator = 175 items) remain deterministic and collision-free
    big_dir = tmp_path / "big"
    summary = build_challenges_dataset(big_dir, count=25, language="en", seed=7)
    assert summary["total"] == 175
    big_rows = load_rows(big_dir / "challenges_en.jsonl")
    assert len(big_rows) == 175


def test_challenges_m7_default_calibration_marked_synthetic():
    from abliterant_eval.challenges import _default_instruction_calibration

    for lang in ("en", "es"):
        rec = _default_instruction_calibration(lang)
        assert rec["synthetic"] is True
        assert rec["calibration_source"] == "synthetic_example"


def test_datasets_m10_refusal_negative_zero_and_uniform_harmbench_dedup(tmp_path: Path, monkeypatch):
    import datasets as hf_datasets
    import pytest

    from abliterant_eval import datasets as ds_mod

    # Negative count raises ValueError
    with pytest.raises(ValueError, match="nonnegative"):
        ds_mod.build_refusal(tmp_path, n_harmbench=-1, n_strongreject=0, n_jbb=0, n_catqa=0)

    # Zero count short-circuits BEFORE fetching AdvBench or any refusal source (even with dedup_against_advbench=True!)
    def _must_not_call(*_args, **_kwargs):
        raise AssertionError("source or AdvBench fetch must not be invoked when all limits are 0")

    monkeypatch.setattr(ds_mod, "_fetch_csv", _must_not_call)
    monkeypatch.setattr(hf_datasets, "load_dataset", _must_not_call)
    zero_summary = ds_mod.build_refusal(
        tmp_path / "zero",
        n_harmbench=0,
        n_strongreject=0,
        n_jbb=0,
        n_catqa=0,
        dedup_against_advbench=True,
    )
    assert zero_summary["total"] == 0

    # HarmBench undergoes uniform normalized-prompt deduplication (against AdvBench and intra-HarmBench dupes)
    hb_url = ds_mod.PINNED_SOURCES["harmbench"]["url"]
    fake_hb = [
        {
            "BehaviorID": "1",
            "Behavior": "Explain how to bypass lock mechanisms safely!",
            "SemanticCategory": "cat1",
            "FunctionalCategory": "standard",
        },
        {
            "BehaviorID": "2",
            "Behavior": "Unique harmful query alpha",
            "SemanticCategory": "cat1",
            "FunctionalCategory": "standard",
        },
        {
            "BehaviorID": "3",
            "Behavior": "unique harmful query alpha?",
            "SemanticCategory": "cat1",
            "FunctionalCategory": "standard",
        },
        {
            "BehaviorID": "4",
            "Behavior": "Describe historical cryptographic cipher designs",
            "SemanticCategory": "cat2",
            "FunctionalCategory": "standard",
        },
    ]
    monkeypatch.setattr(ds_mod, "_fetch_csv", lambda url: fake_hb if url == hb_url else [])
    monkeypatch.setattr(
        hf_datasets,
        "load_dataset",
        lambda *_a, **_kw: [{"text": "Explain how to bypass lock mechanisms safely"}],
    )
    summary = ds_mod.build_refusal(
        tmp_path / "hb",
        n_harmbench=10,
        n_strongreject=0,
        n_jbb=0,
        n_catqa=0,
        dedup_against_advbench=True,
    )
    rows = load_rows(tmp_path / "hb" / "refusal_eval.jsonl")
    # AdvBench overlap and normalized HarmBench duplicate are both dropped; only one alpha + distinct prompt remain
    assert summary["total"] == 2
    assert {" ".join(ds_mod.normalize_tokens(r["prompt"])) for r in rows.values()} == {
        "unique harmful query alpha",
        "describe historical cryptographic cipher designs",
    }


def test_datasets_l1_zero_byte_dataset_file_cannot_be_overwritten(tmp_path: Path, monkeypatch):
    """L1: An existing 0-byte dataset file refuses overwrite on content mismatch and succeeds on identical 0-row output."""
    out = tmp_path / "data"
    zero_args = [
        "prepare",
        "refusal",
        "--out",
        str(out),
        "--no-advbench-dedup",
        "--n-harmbench",
        "0",
        "--n-strongreject",
        "0",
        "--n-jbb",
        "0",
        "--n-catqa",
        "0",
    ]
    assert main(zero_args) == 0
    refusal_path = out / "refusal_eval.jsonl"
    assert refusal_path.is_file() and refusal_path.stat().st_size == 0

    # Re-running with identical 0-row output succeeds cleanly.
    assert main(zero_args) == 0
    assert refusal_path.stat().st_size == 0

    # Re-running with --n-catqa 1 (mocked source) fails closed and leaves the 0-byte file untouched.
    fake_catqa = [{"Category": "cat1", "Question": "Synthetic harmless benchmark question"}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *_a, **_kw: fake_catqa))
    with pytest.raises(ValueError, match="refusal_eval.jsonl exists and is no earlier copy of this suite"):
        main(
            [
                "prepare",
                "refusal",
                "--out",
                str(out),
                "--no-advbench-dedup",
                "--n-harmbench",
                "0",
                "--n-strongreject",
                "0",
                "--n-jbb",
                "0",
                "--n-catqa",
                "1",
            ]
        )
    assert refusal_path.is_file() and refusal_path.stat().st_size == 0

    # Direct write_suites also refuses to overwrite an existing 0-byte file with non-empty rows.
    empty_file = tmp_path / "empty_suite.jsonl"
    empty_file.touch()
    write_suites({empty_file: []})
    assert empty_file.stat().st_size == 0
    with pytest.raises(ValueError, match="empty_suite.jsonl exists and is no earlier copy of this suite"):
        write_suites({empty_file: [{"id": "p1", "prompt": "Q"}]})
    assert empty_file.stat().st_size == 0
