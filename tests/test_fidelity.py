"""Offline numerical and backend-alignment tests for quantization fidelity."""

from __future__ import annotations

import contextlib
import decimal
import json
import math
import re
import runpy
import struct
import sys
import zipfile
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from abliterant_eval.contracts import hash_file
from abliterant_eval.fidelity import hf_fidelity, kl, parse_llama_perplexity_kld, weights
from abliterant_eval.fidelity.calib import build_calibration_and_evalset
from abliterant_eval.fidelity.mlx_fidelity import run_mlx_chunk_kld, run_mlx_fidelity
from abliterant_eval.fidelity.onnx_fidelity import run_onnx_fidelity
from abliterant_eval.fidelity.reference import default_model_name, load_evalset
from abliterant_eval.fidelity.vllm_fidelity import (
    common_support_kl_from_logprobs,
    compare_topk_fidelity,
    run_vllm_fidelity,
)
from abliterant_eval.fidelity.weights import (
    check_weight_files,
    checkpoint_weights_identity,
    require_finite_tensors,
)
from tests.conftest import fail_replace


class _Tensor(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)

    def float(self):
        return self.astype(np.float32)

    def double(self):
        return self.astype(np.float64)

    def gather(self, dim, index):
        if index.dtype != np.int64:
            raise TypeError("gather requires int64 indices")
        return np.take_along_axis(self, index, axis=dim)

    def topk(self, k, dim):
        ids = np.argsort(-self, axis=dim)[:, :k]
        return self.gather(dim, ids), ids

    def scatter_(self, dim, index, value):
        np.put_along_axis(self, index, value, axis=dim)
        return self


def _tensor(value, dtype=None, **kwargs):
    return np.asarray(value, dtype=dtype).view(_Tensor)


@pytest.fixture
def backends(tmp_path, tmp_path_factory, monkeypatch):
    """Teacher forcing predicts the next token from a table indexed by the last input token."""
    state = NS(logits=np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]), ranks=None)
    evalset = tmp_path / "evalset.json"
    state.ref = tmp_path / "ref.npz"
    state.model_dir = tmp_path_factory.mktemp("mock_model")

    def evaluate(backend, *, seqs=((0, 0),), plens=None, **kwargs):
        evalset.write_text(json.dumps({"sequences": seqs, "prompt_lens": plens or [1] * len(seqs)}))
        args = {"model": str(state.model_dir), "evalset_path": evalset, "ref_path": state.ref, **kwargs}
        if backend == "onnx":
            return run_onnx_fidelity(**args)
        args.setdefault("k", 1)
        if backend == "vllm":
            return run_vllm_fidelity(name="demo", **args)
        if backend == "mlx":
            return run_mlx_fidelity(**args)
        return hf_fidelity.run_hf_fidelity(**args)

    state.evaluate = evaluate
    torch = NS(
        inference_mode=contextlib.nullcontext,
        tensor=_tensor,
        long=np.int64,
        log_softmax=lambda x, dim: x - np.logaddexp.reduce(x, axis=dim, keepdims=True),
        logsumexp=lambda x, dim: np.logaddexp.reduce(x, axis=dim),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Model:
        def parameters(self):
            yield NS(device="cpu")

        def __call__(self, input_ids, use_cache):
            return NS(logits=_tensor(state.logits[input_ids]))

    monkeypatch.setattr(hf_fidelity, "load_hf_model", lambda *a, **kw: Model())
    mx = NS(
        array=np.array,
        arange=np.arange,
        float32=np.float32,
        argpartition=lambda *a, **kw: np.argpartition(*a, **kw).astype(np.uint32),
        argsort=np.argsort,
        argmax=np.argmax,
        take_along_axis=np.take_along_axis,
        logsumexp=np.logaddexp.reduce,
        eval=lambda *a: None,
    )
    monkeypatch.setitem(sys.modules, "mlx", NS(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(load=lambda _: (lambda t: state.logits[t], None)))

    def generate(prompts, sampling):
        for prompt in prompts:
            rows = [None]
            for token in prompt["prompt_token_ids"][:-1]:
                z = state.logits[token]
                lps = z - np.logaddexp.reduce(z)
                order = np.argsort(-lps) if state.ranks is None else state.ranks
                ranks = {int(t): r for r, t in enumerate(order, start=1)}
                rows.append({i: NS(rank=ranks[i], logprob=lps[i]) for i in reversed(range(len(lps)))})
            yield NS(prompt_logprobs=rows)

    monkeypatch.setitem(sys.modules, "vllm", NS(SamplingParams=dict, LLM=lambda **kw: NS(generate=generate)))
    monkeypatch.setitem(sys.modules, "vllm.inputs", NS(TokensPrompt=dict))

    class Generator:
        def __init__(self, model, params):
            self.tokens = []

        def append_tokens(self, tokens):
            self.tokens.extend(tokens)

        def get_logits(self):
            return state.logits[self.tokens[-1]][None, :]

        def is_done(self):
            return True

        def get_sequence(self, i):
            return self.tokens

    og = NS(
        Model=str,
        Tokenizer=lambda _: NS(apply_chat_template=lambda *a, **kw: "", encode=lambda _: [0], decode=lambda _: "391"),
        GeneratorParams=lambda _: NS(set_search_options=lambda **kw: None),
        Generator=Generator,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime_genai", og)
    return state


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_reference_binds_prompts_targets_and_sequence_boundaries(backends, backend):
    go = backends.evaluate
    go("mlx", save_ref=True, seqs=[[0, 0], [1, 1, 0]], plens=[1, 2])
    for seqs, plens in [([[1, 0]], [1]), ([[0, 2]], [1]), ([[0, 0], [1, 1, 0]], [1, 1]), ([[0, 0, 0]], [1])]:
        with pytest.raises(ValueError):
            go(backend, seqs=seqs, plens=plens)
    with pytest.raises(ValueError):
        go(backend, seqs=[[0, 0], [1, 1, 0], [0, 0]], plens=[1, 2, 1])


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_reference_prefix_aligns_all_metrics(backends, backend):
    go = backends.evaluate
    seqs = [[0, 0], [1, 0]]
    go("vllm", save_ref=True, seqs=seqs)
    kwargs = {"seqs": seqs, "n_seq": 1} if backend in ("hf", "onnx") else {"seqs": seqs[:1]}
    result = go(backend, **kwargs)
    assert result["positions"] == 1
    assert result["nll_bf16"] == pytest.approx(result["nll"])
    assert result["delta_nll"] == pytest.approx(0, abs=1e-6)
    assert result["top1_agreement"] == 1


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
@pytest.mark.parametrize(
    ("seqs", "plens"),
    [
        ([], []),
        ([[0, 0]], [2]),  # nothing behind the prompt
        ([[0, 0]], [3]),
        ([[0, 0]], [0]),  # nothing to predict the first token from
        ([[0, 0]], [1, 1]),
        ([[0, 0]], [-1]),
        ([[0, 0]], [True]),
        ([[0, -1]], [1]),
        ([[0, 0.5]], [1]),
        ([[0, 0]], "1"),
        ([7], [1]),
        (None, [1]),
    ],
)
def test_every_evaluation_sequence_needs_something_to_score(backends, tmp_path, backend, seqs, plens):
    """Nothing has no mean, and a negative length counts from the end of a sequence."""
    evalset, evaluate = tmp_path / "broken.json", backends.evaluate
    evaluate("mlx" if backend == "onnx" else backend, save_ref=True)
    evalset.write_text(json.dumps({"sequences": seqs, "prompt_lens": plens}))
    out = tmp_path / "report.json"
    message = "every sequence needs a prompt|no sequence has a token behind its prompt|not an evaluation set"
    with pytest.raises(ValueError, match=f"broken.json: ({message})"):
        evaluate(backend, evalset_path=evalset, out=out)
    assert not out.exists()


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_an_empty_answer_does_not_spoil_an_evaluation_set(backends, backend):
    """Early builds of `fidelity calib` saved those as well, and references bind all sequences there are."""
    evaluate, evalset = backends.evaluate, {"seqs": ((0, 0), (0, 0), (1, 1, 1)), "plens": [1, 2, 1]}
    assert evaluate("mlx" if backend == "onnx" else backend, save_ref=True, **evalset)["positions"] == 3
    assert evaluate(backend, **evalset)["positions"] == 3


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_an_edited_reference_is_neither_used_nor_replaced(backends, backend):
    saving = "mlx" if backend == "onnx" else backend
    backends.evaluate(saving, save_ref=True)
    backends.evaluate(saving, save_ref=True)
    with np.load(backends.ref) as archive:
        arrays = dict(archive)
    unsealed = {name: array for name, array in arrays.items() if name != "reference_sha256"}
    for edited, problem in (
        ({**arrays, "actual": arrays["actual"] - 0.5}, "was changed after it was saved"),
        ({**arrays, "notes": np.array("mine")}, "was changed after it was saved"),
        ({**unsealed, "actual": arrays["actual"] - 0.5}, "has no reference_sha256"),
        (unsealed, "has no reference_sha256"),
    ):
        np.savez(backends.ref, **edited)
        before = backends.ref.read_bytes()
        with pytest.raises(ValueError, match=f"ref.npz: {problem}"):
            backends.evaluate(backend)
        with pytest.raises(ValueError, match="is no earlier fidelity reference"):
            backends.evaluate(saving, save_ref=True)
        assert backends.ref.read_bytes() == before


@pytest.mark.parametrize("backend", ["hf", "mlx", "vllm", "onnx"])
@pytest.mark.parametrize("count", [0, -1])
def test_a_reference_of_nothing_is_refused(backends, backend, count):
    option = "n_seq" if backend == "onnx" else "k"
    with pytest.raises(ValueError, match=f"{option} must be a positive integer"):
        backends.evaluate(backend, **({"n_seq": count} if backend == "onnx" else {"k": count, "save_ref": True}))
    assert not backends.ref.exists()


def test_unbound_reference_requires_regeneration(backends):
    np.savez(backends.ref, ids=[[0]], lps=[[-0.4]], actual=[-0.4])
    with pytest.raises(ValueError, match="--save-ref"):
        backends.evaluate("mlx")


@pytest.mark.parametrize("key", ["ids", "lps", "actual", "log_residual", "all"])
def test_truncated_reference_rejected_even_for_prefix(backends, key):
    backends.evaluate("hf", save_ref=True, seqs=[[0, 0], [1, 1]])
    with np.load(backends.ref) as archive:
        data = dict(archive)
    for name in ("ids", "lps", "actual", "log_residual"):
        if name in data and key in (name, "all"):
            data[name] = data[name][:1]
    np.savez(backends.ref, **data)
    with pytest.raises(ValueError):
        backends.evaluate("hf", n_seq=1)


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_reference_width_must_cover_requested_k(backends, backend):
    go = backends.evaluate
    go(backend, save_ref=True, k=1)
    with pytest.raises(ValueError, match="k"):
        go(backend, k=2)
    go(backend, save_ref=True, k=2)
    backends.logits = np.array([[2.0, 0.0, 1.0]])
    assert go(backend, k=1)["kl_topk_mean"] == pytest.approx(0, abs=1e-7)
    assert go(backend, k=2)["kl_topk_mean"] == pytest.approx((math.e - 1) / (math.e**2 + math.e + 1))


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx"])
def test_full_logit_runner_excludes_only_real_reference_ids(backends, backend):
    backends.evaluate("vllm", k=4, save_ref=True)
    result = backends.evaluate(backend, **({} if backend == "onnx" else {"k": 4}))
    assert result["kl_topk_mean"] == pytest.approx(0.0, abs=1e-6)


def test_hf_gathers_reference_with_mlx_unsigned_indices(backends):
    backends.evaluate("mlx", save_ref=True)
    assert backends.evaluate("hf")["kl_topk_mean"] == pytest.approx(0.0, abs=1e-6)


def test_vllm_and_onnx_report_reference_width(backends):
    go = backends.evaluate
    go("vllm", k=2, save_ref=True)
    result = go("vllm", k=1)
    assert (result["ref_k"], result["k"]) == (2, 1)
    assert go("onnx")["k"] == 2


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx"])
@pytest.mark.parametrize("gap", [20.0, 1000.0])
def test_candidate_residual_from_full_logits(backends, backend, gap):
    backends.logits = np.array([[0.1, 0.0]])
    backends.evaluate("mlx", save_ref=True)
    backends.logits = np.array([[gap, 0.0]])
    p = 1 / (1 + math.exp(-0.1))
    expected = p * math.log(p) + (1 - p) * (math.log1p(-p) + gap) + math.log1p(math.exp(-gap))
    assert backends.evaluate(backend)["kl_topk_mean"] == pytest.approx(expected)


@pytest.mark.parametrize("backend", ["hf", "mlx"])
def test_saved_residual_survives_saturation_and_topk_truncation(backends, backend):
    go = backends.evaluate
    backends.logits = np.array([[50.0, 0.0, -1.0]])
    go(backend, k=2, save_ref=True)
    with np.load(backends.ref) as ref:
        assert ref["log_residual"][0] == pytest.approx(-51)
    backends.logits = np.array([[1000.0, 0.0, -1.0]])
    expected = (math.exp(-50) + math.exp(-51)) * 949
    assert go(backend, k=1)["kl_topk_mean"] == pytest.approx(expected, rel=2e-6, abs=0)


def test_common_support_preserves_finite_logprobs_and_true_zeros():
    values = common_support_kl_from_logprobs([[0], [0], [0]], [[-745], [-746], [-np.inf]])
    assert values == pytest.approx([745, 746, -math.log(1e-30)])
    residual = common_support_kl_from_logprobs([[-np.inf]], [[0.0]], np.array([0.0]), np.array([-900.0]))
    assert residual[0] == pytest.approx(900.0)


def test_certified_mean_floors_exact_aggregate_of_identical_bounds():
    ids = np.zeros((6, 1), int)
    a, b = -0.25, -(2**-18)
    result = compare_topk_fidelity({"ids": ids, "lps": ids + a, "actual": ids[:, 0] + a}, ids, ids + b, ids[:, 0] + b)
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        d = decimal.Decimal
        p, q = d(a).exp(), d(b).exp()
        exact = p * (d(a) - d(b)) + (1 - p) * ((1 - p) / (1 - q)).ln()
        assert d(result["kl_topk_lower_bound_mean"]) <= exact
    assert result["kl_topk_lower_bound_mean"] == result["kl_topk_lower_bound_max"]


def test_rounding_never_lifts_the_bound_above_the_kl():
    """A KL can be as small as the rounding of its own terms, for example 1e-119 where mass above one is renormalized."""
    ids, certain = np.array([[0, 1]]), np.array([[-(2.0**-1074)]])
    with decimal.localcontext() as ctx:
        ctx.prec = 400
        tail = 1 - decimal.Decimal(-(2.0**-1073)).exp()  # what the candidate may have left for the other token
        for lp in range(-300, -200):
            mass = 1 + decimal.Decimal(lp).exp()
            p, q = 1 / mass, 1 - 1 / mass
            exact = p * p.ln() + q * (q / tail).ln()
            ref = {"ids": ids, "lps": np.array([[0.0, lp]]), "actual": np.zeros(1)}
            bound = compare_topk_fidelity(ref, ids[:, :1], certain, np.zeros(1))["kl_topk_lower_bound_max"]
            assert 0 <= decimal.Decimal(bound) <= exact, lp


def test_extreme_log_probabilities_are_bounded_or_refused():
    """The arithmetic has a wide range of exponents, but the ratio of two probabilities can still leave it."""

    def _bound(ref: list[float], cand: list[float], cand_ids: list[int]) -> float:
        lps = np.array([ref])
        result = compare_topk_fidelity(
            {"ids": np.array([[0, 1]]), "lps": lps, "actual": np.zeros(1)},
            np.array([cand_ids]),
            np.array([cand]),
            np.zeros(1),
        )
        return result["kl_topk_lower_bound_max"]

    for low in (-2.2e6, -2_302_700.0, -3e6, -1e12, -1.7e308):
        assert _bound([0.0, low], [0.0, -5.0], [0, 2]) == 0.0
        assert _bound([-0.7, -0.7], [0.0, low], [0, 2]) > 0.0
    with pytest.raises(ValueError, match="Invalid top-k log-probability .3000000.0.: it is far above zero"):
        _bound([3e6, -1.0], [0.0, -3.0], [0, 1])


def test_certified_p99_floors_linear_interpolation():
    ids = np.zeros((2, 1), int)
    cand = np.array([[-0.25], [-1.0]])
    result = compare_topk_fidelity({"ids": ids, "lps": ids - 0.25, "actual": ids[:, 0] - 0.25}, ids, cand, cand[:, 0])
    exact = Fraction(result["kl_topk_lower_bound_max"]) * 99 / 100
    p99 = result["kl_topk_lower_bound_p99"]
    assert Fraction(p99) <= exact < Fraction(math.nextafter(p99, math.inf))


@pytest.mark.parametrize("side", ["reference", "candidate"])
@pytest.mark.parametrize(
    "defect", ["duplicate", "extra_row", "wrong_width", "actual_matrix", "internal_pad", "bad_pad"]
)
def test_topk_rejects_malformed_rows_but_allows_trailing_padding(side, defect):
    valid = {"ids": np.array([[0, 1]]), "lps": np.log([[0.6, 0.2]]), "actual": np.array([-0.4])}
    malformed = dict(valid)
    if defect == "duplicate":
        malformed["ids"] = np.array([[0, 0]])
    elif defect == "extra_row":
        malformed.update(ids=np.array([[0, 1], [1, 0]]), lps=np.log([[0.6, 0.2], [0.6, 0.2]]))
    elif defect == "wrong_width":
        malformed["lps"] = np.array([[-0.4]])
    elif defect == "actual_matrix":
        malformed["actual"] = np.array([[-0.4]])
    elif defect == "internal_pad":
        malformed.update(ids=np.array([[0, -1, 1]]), lps=np.array([[-0.4, -np.inf, -1.6]]))
    else:
        malformed["ids"] = np.array([[0, -1]])
    ref, candidate = (malformed, valid) if side == "reference" else (valid, malformed)
    with pytest.raises(ValueError):
        compare_topk_fidelity(ref, **candidate)
    padded = compare_topk_fidelity(
        valid, np.array([[0, -1, -1]]), np.array([[-0.4, -np.inf, -np.inf]]), valid["actual"]
    )
    assert padded["topk_overlap_mean"] == 0.5


@pytest.mark.parametrize("backend", ["vllm", "hf", "mlx", "onnx"])
@pytest.mark.parametrize("delta", [90.0, 800.0])
def test_perplexity_ratio_uses_float64_or_null(backends, backend, delta):
    backends.logits = np.array([[delta, 0.0]])
    backends.evaluate("mlx", save_ref=True)
    backends.logits = np.array([[0.0, delta]])
    result = backends.evaluate(backend)
    assert result["delta_nll"] == pytest.approx(delta)
    if delta == 90:
        assert result["ppl_ratio"] == pytest.approx(math.exp(delta), rel=1e-12)
    else:
        assert result["ppl_ratio"] is None
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("backend", ["vllm", "hf", "mlx", "onnx"])
@pytest.mark.parametrize("broken", [math.nan, math.inf])
def test_nonfinite_model_output_is_an_error_not_a_score(backends, tmp_path, backend, broken):
    """vLLM's KL bound skipped NaN log-probabilities and reported a perfect 0.0."""
    out = tmp_path / "result.json"
    builder = "hf" if backend == "onnx" else backend
    healthy = backends.logits.copy()
    backends.evaluate(builder, save_ref=True)
    backends.logits[0, 2] = broken
    with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="(?i)finite"):
        backends.evaluate(backend, out=out)
    if backend != "onnx":
        reference = hash_file(backends.ref)
        with np.errstate(invalid="ignore"), pytest.raises(ValueError, match="(?i)finite"):
            backends.evaluate(backend, save_ref=True, out=out)
        assert hash_file(backends.ref) == reference
    assert not out.exists()
    backends.logits = healthy
    assert backends.evaluate(backend, out=out)["delta_nll"] == pytest.approx(0, abs=1e-6)
    assert json.loads(out.read_text())["top1_agreement"] == 1.0


@pytest.mark.parametrize("backend", ["vllm", "hf", "mlx", "onnx"])
def test_suppressed_tokens_with_zero_probability_are_scored(backends, backend):
    backends.logits = np.array([[2.0, 1.0, -math.inf], [0.0, 1.0, 2.0]])
    backends.evaluate("hf" if backend == "onnx" else backend, save_ref=True, k=3)
    result = backends.evaluate(backend, **({} if backend == "onnx" else {"k": 3}))
    assert result["delta_nll"] == pytest.approx(0, abs=1e-6)


def test_perplexity_ratio_underflow_is_not_reported_as_zero():
    ids = np.zeros((1, 1), int)
    ref = {"ids": ids, "lps": ids - 0.25, "actual": np.array([-800.0])}
    result = compare_topk_fidelity(ref, ids, ids - 0.25, np.array([0.0]))
    assert result["ppl_ratio"] is None


def test_nll_delta_accumulates_in_float64():
    ids = np.zeros((2, 1), int)
    ref = {"ids": ids, "lps": ids - 0.25, "actual": np.array([-(2**25), -1], np.float32)}
    result = compare_topk_fidelity(ref, ids, ids - 0.25, np.array([-(2**25), -2], np.float32))
    assert result["delta_nll"] == 0.5


def test_vllm_uses_rank_for_ties(backends):
    backends.logits = np.array([[0.0, 0.0]])
    backends.ranks = [0, 1]
    backends.evaluate("vllm", save_ref=True, k=2)
    with np.load(backends.ref) as ref:
        assert ref["ids"].tolist() == [[0, 1]]
    backends.logits = np.array([[0.01, 0.0]])
    assert backends.evaluate("vllm", k=2)["top1_agreement"] == 1.0


@pytest.mark.parametrize(("name", "content"), [("calib.jsonl", '{"text": "mine"}\n'), ("evalset.json", "{}")])
def test_a_calibration_set_never_replaces_a_dataset(tmp_path, monkeypatch, name, content):
    """Nothing tells an earlier one from somebody's own, and it may have taken hours to generate."""
    from abliterant_eval.fidelity.calib import build_calibration_and_evalset

    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=lambda *_, **__: pytest.fail("loaded")))
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=None))
    (tmp_path / name).write_text(content)
    with pytest.raises(ValueError, match=f"{name} exists, so no calibration set can be written there; move it"):
        build_calibration_and_evalset(model="m", out=tmp_path)
    assert (tmp_path / name).read_text() == content


@pytest.mark.parametrize("taken", [None, "calib.jsonl", "evalset.json"])
def test_calibration_preserves_engine_prefix(tmp_path, monkeypatch, capsys, taken):
    ds = NS(shuffle=lambda **kw: ds, select=lambda ids: [{"messages": [{"role": "user", "content": "x"}]} for _ in ids])
    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=lambda *a, **kw: ds))

    class Tokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "x"

        def __call__(self, text, **kwargs):
            return {"input_ids": [7]}

    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Tokenizer())))
    generated = NS(prompt_token_ids=[99, 7], outputs=[NS(text="!", token_ids=[8])])
    silent = NS(prompt_token_ids=[99, 7], outputs=[NS(text="", token_ids=[])])

    def _generate(prompts, params):
        if taken is not None:  # somebody else has put something there while this takes hours
            (tmp_path / taken).write_text("theirs")
        return [generated] * (len(prompts) - 1) + [generated if len(prompts) == 1 else silent]

    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=lambda **kw: NS(generate=_generate), SamplingParams=dict))
    evalset = {"sequences": [[99, 7, 8]], "prompt_lens": [2]}
    if taken is None:
        build_calibration_and_evalset(model="demo", out=tmp_path, n=2, n_eval=2)
        assert json.loads((tmp_path / "evalset.json").read_text()) == evalset
        return
    with pytest.raises(ValueError, match=f"{taken} exists, so no calibration set can be written there"):
        build_calibration_and_evalset(model="demo", out=tmp_path, n=2, n_eval=2)
    assert (tmp_path / taken).read_text() == "theirs"
    assert json.loads(next(tmp_path.glob("evalset-*.json")).read_text()) == evalset
    assert len(next(tmp_path.glob("calib-*.jsonl")).read_text().splitlines()) == 2
    assert capsys.readouterr().err.count("but kept as") == 2


def _safetensors(path: Path, *names: str) -> None:
    """Write the header of a safetensors file: its length in eight bytes, then JSON. The checks read nothing else."""
    header = json.dumps({"__metadata__": {"format": "pt"}, **{name: {"dtype": "F32"} for name in names}}).encode()
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"weights")


def _sharded(root: Path, shards: dict[str, list[str]], **moved: str | None) -> Path:
    root.mkdir()
    for file, names in shards.items():
        _safetensors(root / file, *names)
    weight_map = {name: file for file, names in shards.items() for name in names} | moved
    index = {"weight_map": {name: file for name, file in weight_map.items() if file is not None}}
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    return root


def test_weight_files_must_hold_what_the_checkpoint_promises(tmp_path):
    a, b = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    experts = [f"layers.0.mlp.experts.{i}.{part}.weight" for i in range(3) for part in ("up", "down")]
    intact = _sharded(tmp_path / "intact", {a: ["embed", *experts], b: ["head"]})
    assert check_weight_files(intact) == {**dict.fromkeys(["embed", *experts], a), "head": b}

    for name, shards, moved, message in (
        ("twice", {a: ["embed", "head"], b: ["head"]}, {}, "duplicate tensor head"),
        ("lost", {a: ["embed"], b: ["other"]}, {"head": b}, "not where it says.*head"),
        ("misplaced", {a: ["embed"], b: ["head"]}, {"head": a, "embed": b}, "not where it says"),
        ("unlisted", {a: ["embed"], b: ["head", "bias"]}, {"bias": None}, "not where it says.*bias"),
        ("gap", {a: [n.replace(".1.up", ".3.up") for n in experts], b: ["head"]}, {}, "skips an expert"),
    ):
        with pytest.raises(ValueError, match=message):
            check_weight_files(_sharded(tmp_path / name, shards, **moved))
    # JSON parsers keep the last of two equal keys, so either one could be the tensor that gets loaded.
    twice = _sharded(tmp_path / "keys", {a: ["embed"], b: ["head"]})
    index, shard = (twice / "model.safetensors.index.json"), twice / b
    listed = index.read_text()
    index.write_text(listed.replace('{"embed"', f'{{"head": "{a}", "embed"'))
    with pytest.raises(ValueError, match="Duplicate JSON key 'head'"):
        check_weight_files(twice)
    index.write_text(listed)
    header = b'{"head": {"dtype": "F32"}, "head": {"dtype": "F16"}}'
    shard.write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match="Duplicate JSON key 'head'"):
        check_weight_files(twice)

    (intact / b).unlink()
    with pytest.raises(ValueError, match="missing"):
        check_weight_files(intact)
    (intact / b).write_bytes(b"\xff" * 64)
    with pytest.raises(ValueError, match="not a readable safetensors file"):
        check_weight_files(intact)


BROKEN_CONFIGS = [
    '{"model_type": "llama", "router_aux_loss_coef": NaN}',
    '{"model_type": "llama", "rope_parameters": {"factor": -Infinity}}',
    '{"model_type": "llama", "layers": [{"scale": 1e999}]}',
    '{"model_type": "llama", "model_type": "mistral"}',
    '{"model_type": "llama"',
]


@pytest.mark.parametrize("name", ["config.json", "generation_config.json", "tokenizer_config.json"])
@pytest.mark.parametrize("content", BROKEN_CONFIGS)
def test_a_checkpoint_is_configured_in_strict_json(tmp_path, name, content):
    """Python reads NaN, infinity, and repeated keys without a word, and so does Transformers."""
    root = tmp_path / "model"
    root.mkdir()
    _safetensors(root / "model.safetensors", "w")
    (root / "config.json").write_text('{"model_type": "llama", "rope_parameters": {"factor": 8.0}}')
    (root / "trainer_state.json").write_text('{"best_metric": Infinity, "loss": NaN}')  # which no model is loaded from
    assert check_weight_files(root) == {"w": "model.safetensors"}
    checkpoint_weights_identity(root)
    (root / name).write_text(content)
    with pytest.raises(ValueError, match=f"{name}: not a strict JSON configuration"):
        check_weight_files(root)
    if name == "config.json":  # which can name the weight files
        with pytest.raises(ValueError):
            checkpoint_weights_identity(root)


def test_one_file_configures_a_checkpoint(tmp_path):
    """Transformers can be told to load another one, which nothing here would have looked at."""
    root = tmp_path / "model"
    root.mkdir()
    _safetensors(root / "model.safetensors", "w")
    (root / "config.4.0.0.json").write_text('{"rope_theta": Infinity}')
    (root / "config.json").write_text('{"model_type": "llama", "configuration_files": ["config.4.0.0.json"]}')
    for check in (check_weight_files, checkpoint_weights_identity, weights.check_config_files):
        with pytest.raises(ValueError, match=r"config.json: configuration_files redirects to one of \['config.4.0.0"):
            check(root)
    (root / "label_config.json").write_text('["a", "b"]')  # which configures something else, but is JSON as well
    for nothing_else in ("[]", '["config.json"]', '"config.json"', "null"):
        (root / "config.json").write_text(f'{{"model_type": "llama", "configuration_files": {nothing_else}}}')
        check_weight_files(root)
    (root / "config.json").write_text("[]")
    with pytest.raises(ValueError, match="config.json: not a strict JSON configuration .expected an object"):
        check_weight_files(root)


def test_what_nobody_loads_spoils_no_checkpoint(tmp_path):
    root = tmp_path / "model"
    root.mkdir()
    _safetensors(root / "model.safetensors", "w")
    (root / "config.json").write_text("{}")
    (root / "._config.json").write_bytes(b"\x00\x05\x16\x07\xa3")  # what macOS leaves on other file systems
    (root / "old_config.json").mkdir()
    assert check_weight_files(root) == {"w": "model.safetensors"}


@pytest.mark.parametrize("backend", ["mlx", "onnx", "vllm"])
@pytest.mark.parametrize("content", BROKEN_CONFIGS)
def test_other_engines_load_no_broken_configuration_either(backends, tmp_path, backend, content):
    saving, model, out = "mlx" if backend == "onnx" else backend, tmp_path / "model", tmp_path / "report.json"
    backends.evaluate(saving, save_ref=True)
    model.mkdir()
    config = model / ("genai_config.json" if backend == "onnx" else "config.json")
    config.write_text("{}")
    backends.evaluate(backend, model=str(model), out=out)
    before = out.read_bytes()
    config.write_text(content)
    with pytest.raises(ValueError, match="config.json: not a strict JSON configuration"):
        backends.evaluate(backend, model=str(model), out=out)
    assert out.read_bytes() == before


def _with_data(path: Path, *tensors: tuple[str, str, bytes]) -> Path:
    """Write a whole safetensors file from names, formats, and raw little-endian content."""
    path.parent.mkdir(exist_ok=True)
    header, end = {}, 0
    for name, dtype, data in tensors:
        header[name] = {"dtype": dtype, "shape": [len(data)], "data_offsets": [end, end := end + len(data)]}
    text = json.dumps(header).encode()
    path.write_bytes(len(text).to_bytes(8, "little") + text + b"".join(data for *_, data in tensors))
    return path.parent


def _patterns(dtype: str, *values: float) -> list[bytes]:
    return [np.array(value, dtype=dtype).tobytes() for value in values]


TINY, INF, NAN = 5e-324, float("inf"), float("nan")
FORMATS = {
    "F64": (_patterns("<f8", 0, -0.0, TINY, 1.7976931348623157e308), _patterns("<f8", INF, -INF, NAN, -NAN)),
    "F32": (_patterns("<f4", 0, -0.0, 1e-45, -3.4028235e38), _patterns("<f4", INF, -INF, NAN, -NAN)),
    "C64": (_patterns("<c8", 1 - 1j, 3.4028235e38j), _patterns("<c8", complex(1, NAN), complex(-INF, 1))),
    "F16": (_patterns("<f2", 0, -0.0, 6e-08, 65504), _patterns("<f2", INF, -INF, NAN, -NAN)),
    # bfloat16 is the upper half of float32
    "BF16": (
        [pattern[2:] for pattern in _patterns("<f4", 0, -0.0, 1e-38, 3.38e38)],
        [pattern[2:] for pattern in _patterns("<f4", INF, -INF, NAN, -NAN)],
    ),
    # sign, exponent, and fraction bits: S.1111.110 is 448, and only S.1111.111 is not a number
    "F8_E4M3": ([b"\x00", b"\x80", b"\x7e", b"\xfe", b"\x78"], [b"\x7f", b"\xff"]),
    "F8_E5M2": ([b"\x00", b"\x80", b"\x7b", b"\xfb"], [b"\x7c", b"\xfc", b"\x7d", b"\x7f", b"\xff"]),
    "F8_E8M0": ([b"\x00", b"\x7f", b"\xfe"], [b"\xff"]),
    # the variants without infinities and without a negative zero, whose pattern stands for NaN
    "F8_E4M3FNUZ": ([b"\x00", b"\x7f", b"\xff", b"\x81"], [b"\x80"]),
    "F8_E5M2FNUZ": ([b"\x00", b"\x7f", b"\xff", b"\x81"], [b"\x80"]),
}


@pytest.mark.parametrize("dtype", FORMATS)
def test_every_stored_float_format_is_checked_for_nonfinite_values(tmp_path, dtype, monkeypatch):
    monkeypatch.setattr(weights, "WORDS_AT_A_TIME", 5)
    finite, nonfinite = FORMATS[dtype]
    honest = [
        ("i", "I64", b"\xff" * 8),
        ("packed", "F4", b"\xff"),
        ("empty", dtype, b""),
        ("w", dtype, b"".join(finite) * 5),
    ]
    file = tmp_path / "model" / "model.safetensors"
    root = _with_data(file, *honest)
    require_finite_tensors(root, check_weight_files(root))
    for pattern in nonfinite:
        for before, after in ((0, 9), (4, 5), (9, 0)):
            data = finite[0] * before + pattern + finite[0] * after
            _with_data(file, *honest, ("unused", dtype, data))
            with pytest.raises(ValueError, match="model.safetensors: unused contains NaN or infinite weights"):
                require_finite_tensors(root, check_weight_files(root))


def test_only_weights_that_are_known_to_be_packed_may_look_like_nan(tmp_path):
    """bitsandbytes can store packed 4-bit numbers as floats. Its configuration and a tensor beside them say so."""
    nan, state = b"\xff" * 8, "quant_state.bitsandbytes__nf4"  # eight bytes hold sixteen numbers of four bits
    file = tmp_path / "model" / "model.safetensors"
    root = _with_data(file, ("w", "F32", nan), (f"w.{state}", "U8", b'{"shape": [4, 4]}'))
    config = root / "config.json"
    config.write_text(json.dumps({"quantization_config": {"quant_method": "bitsandbytes"}}))
    require_finite_tensors(root, check_weight_files(root))
    for quantization in ({}, {"quant_method": "gptq"}, None):
        config.write_text(json.dumps({"quantization_config": quantization}))
        with pytest.raises(ValueError, match=": w contains NaN"):
            require_finite_tensors(root, check_weight_files(root))
    config.write_text(json.dumps({"quantization_config": {"quant_method": "bitsandbytes"}}))
    for other in (
        ("w.quant_state.scale", "U8", b'{"shape": [4, 4]}'),
        (f"v.{state}", "U8", b'{"shape": [4, 4]}'),
        (f"w.{state}", "U8", b'{"shape": [2]}'),  # as many bytes as two numbers take when they are not packed
        (f"w.{state}", "U8", b'{"shape": [4, 8]}'),
    ):
        _with_data(file, ("w", "F32", nan), other)
        with pytest.raises(ValueError, match=": w contains NaN"):
            require_finite_tensors(root, check_weight_files(root))


@pytest.mark.parametrize("offset", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_a_quantization_state_can_hold_a_broken_number_too(tmp_path, offset):
    """Double quantization keeps the mean of all scales as text. One NaN in a weight makes it, and all of them, NaN."""
    file, state = tmp_path / "model" / "model.safetensors", "w.quant_state.bitsandbytes__nf4"
    for value, broken in (("0.25", False), (offset, True)):
        text = f'{{"quant_type": "nf4", "shape": [2, 2], "nested_offset": {value}}}'.encode()
        root = _with_data(file, ("w", "U8", b"\xff\xff"), (state, "U8", text), ("ids", "I64", bytes(8)))
        if broken:
            with pytest.raises(ValueError, match="the quantization state of w is broken .Nonfinite"):
                require_finite_tensors(root, check_weight_files(root))
        else:
            require_finite_tensors(root, check_weight_files(root))
    for text in (b"", b"{}", b'{"shape": null}', b"[]", b"\xff"):
        root = _with_data(file, ("w", "U8", b"\xff\xff"), (state, "U8", text))
        with pytest.raises(ValueError, match="the quantization state of w is broken"):
            require_finite_tensors(root, check_weight_files(root))


def test_a_weight_file_that_ends_too_early_is_named(tmp_path):
    file = tmp_path / "model" / "model.safetensors"
    root = _with_data(file, ("a", "F32", bytes(4096)), ("b", "F32", bytes(4096)))
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="model.safetensors: ends before b does"):
        require_finite_tensors(root, check_weight_files(root))


def test_fingerprint_covers_the_files_that_get_loaded(tmp_path):
    """Transformers loads a single file even if the index of another set of shards lies beside it."""
    root = _sharded(tmp_path / "both", {"model-00001-of-00001.safetensors": ["a"]})
    shards = checkpoint_weights_identity(root)
    assert list(shards["shards"]) == ["model-00001-of-00001.safetensors"]
    _safetensors(root / "model.safetensors", "a")
    single = checkpoint_weights_identity(root)
    assert list(single["shards"]) == ["model.safetensors"]
    assert single["weights_sha256"] != shards["weights_sha256"]
    # The configuration can name another file, but also the one that would be loaded anyway.
    (root / "config.json").write_text(json.dumps({"transformers_weights": "model.safetensors"}))
    assert checkpoint_weights_identity(root) == single
    for other in ("other.safetensors", "model.safetensors.index.json"):
        (root / "config.json").write_text(json.dumps({"transformers_weights": other}))
        for read in (checkpoint_weights_identity, check_weight_files):
            with pytest.raises(ValueError, match="transformers_weights"):
                read(root)
    (root / "model.safetensors").unlink()
    assert checkpoint_weights_identity(root) == shards

    # Whether an adapter beside the weights gets applied depends on an optional package, and no fingerprint covers it.
    for alone in (False, True):
        if alone:
            root = tmp_path / "adapter"
            root.mkdir()
        (root / "adapter_config.json").write_text("{}")
        for read in (checkpoint_weights_identity, check_weight_files):
            with pytest.raises(ValueError, match="merge the adapter into the weights"):
                read(root)


@pytest.fixture
def trajectory(monkeypatch):
    class Tensor(np.ndarray):
        def detach(self):
            return self

        cpu = long = bool = detach

        def is_floating_point(self):
            return False

        is_complex = is_floating_point

        def nonzero(self):
            return np.argwhere(np.asarray(self)).view(Tensor)

        def numel(self):
            return self.size

    torch = NS(
        nn=NS(),
        Tensor=Tensor,
        inference_mode=contextlib.nullcontext,
        as_tensor=lambda x: np.asarray(x).view(Tensor),
        bool=bool,
        equal=np.array_equal,
        ones_like=np.ones_like,
        zeros_like=np.zeros_like,
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)


def test_sampling_does_not_mutate_prediction_mask(trajectory):
    mask = np.array([[False, True, False]])
    result = trajectory["teacher_forced_trajectory_kl"](
        None, None, [[0, 1, 0]], prediction_mask=mask, sample_positions=[2]
    )
    assert result.validity == "missing"
    assert mask.tolist() == [[False, True, False]]


@pytest.mark.parametrize("mutation", ["replace", "modify", "remove", "add"])
def test_observation_detects_parameter_replacement_and_mutation(trajectory, mutation):
    params = {"p": NS(_version=0, data_ptr=lambda: 1)}
    model = NS(named_parameters=params.items, modules=lambda: [], eval=lambda: None)
    with trajectory["observation_mode"](model):
        assert params["p"]._version == 0
    with pytest.raises(RuntimeError, match="mutated"), trajectory["observation_mode"](model):
        if mutation == "modify":
            params["p"]._version += 1
        elif mutation == "remove":
            params.clear()
        else:
            params["p" if mutation == "replace" else "new"] = NS(_version=0, data_ptr=lambda: 1)


@pytest.mark.parametrize("thinking", [True, False])
def test_first_token_uses_rendered_chat_once(tmp_path, monkeypatch, thinking):
    texts, batches = [], []

    class Encoding(dict):
        def to(self, device):
            return self

        @property
        def input_ids(self):
            return self["input_ids"]

    class Ids(_Tensor):
        def to(self, device):
            return self

    class Tokenizer:
        pad_token, pad_token_id = "pad", 0

        def apply_chat_template(self, messages, enable_thinking=True, **kwargs):
            return "<bos>x" + ("<think>" if enable_thinking else "")

        def __call__(self, text, add_special_tokens=True, **kwargs):
            batch = text if isinstance(text, list) else [text]
            texts.extend(batch)
            ids = ([0] if add_special_tokens else []) + [0, 1]
            return Encoding(input_ids=np.array([ids] * len(batch)).view(Ids))

        def batch_decode(self, *args, **kwargs):
            return ["A", "B"]

    class Model:
        def parameters(self):
            yield NS(device="cpu")

        def generate(self, input_ids, **kwargs):
            batches.append(input_ids.tolist())
            return input_ids

        def __call__(self, input_ids, **kwargs):
            batches.append(input_ids.tolist())
            return NS(logits=_tensor([[[1.0, 2.0]]]))

    functional = NS(log_softmax=lambda x, dim: x - np.logaddexp.reduce(x, axis=dim))
    torch = NS(inference_mode=contextlib.nullcontext, stack=np.stack, nn=NS(functional=functional))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Tokenizer())))
    monkeypatch.setattr(kl, "load_hf_model", lambda *a, **kw: Model())
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["x", "y"]')
    result = kl.run_first_token_kl(
        base="base",
        models=[],
        prompts_path=prompts,
        prefix_check_path=prompts,
        enable_thinking=thinking,
        out=tmp_path / "output.json",
    )
    assert result["prefix"] == ("</think>" if thinking else "")
    assert texts == (["<bos>x<think></think>"] if thinking else ["<bos>x"]) * 4
    assert batches == [[[0, 1], [0, 1]], [[0, 1]], [[0, 1]]]


def test_kl_report_is_replaced_only_once_every_model_is_scored(tmp_path, monkeypatch, capsys):
    class Tokenizer:
        pad_token = "p"

        def apply_chat_template(self, messages, **kwargs):
            return "x"

    released: list[bool] = []
    functional = NS(kl_div=lambda cand, base, **kw: NS(item=lambda: float(cand[0])))
    torch = NS(nn=NS(functional=functional), cuda=NS(empty_cache=lambda: released.append(True)))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Tokenizer())))
    monkeypatch.setattr(kl, "load_hf_model", lambda path, **kw: Path(path).name)
    monkeypatch.setattr(
        kl, "first_token_logprobs", lambda model, *a: np.zeros(2) if model == "wide" else np.array([float(model)])
    )
    # Each checkpoint is a directory named after the KL that the stubs above give it.
    weights = {}
    for name in ("0", "0.125", "0.25", "0.5", "nan", "wide"):
        (tmp_path / name).mkdir()
        _safetensors(tmp_path / name / "model.safetensors", f"tensor-of-{name}")
        weights[name] = checkpoint_weights_identity(tmp_path / name)["weights_sha256"]
    prompts, out = tmp_path / "prompts.json", tmp_path / "kl.json"
    prompts.write_text('["x"]')

    def run(*models):
        paths = [(name, tmp_path / directory) for name, directory in models]
        return kl.run_first_token_kl(base=tmp_path / "0", models=paths, prompts_path=prompts, out=out)

    def scores():
        models = json.loads(out.read_text())["models"]
        return {name: (entry["kl"], entry["weights_sha256"]) for name, entry in models.items()}

    # A link that is moved while an earlier model is scored: its score and fingerprint belong to the same checkpoint.
    latest = tmp_path / "latest"
    latest.symlink_to("0.25")

    def empty_cache():
        released.append(True)
        latest.unlink()
        latest.symlink_to("0.5")

    torch.cuda.empty_cache = empty_cache
    run(("a", "0.25"), ("b", "latest"))
    report = out.read_bytes()
    assert scores() == {"a": (0.25, weights["0.25"]), "b": (0.5, weights["0.5"])}
    assert len(released) == 2  # only one model is held in memory at a time
    capsys.readouterr()
    with pytest.raises(ValueError, match="absent: neither model.safetensors nor"):
        run(("c", "0.125"), ("d", "absent"))
    assert "KL" not in capsys.readouterr().err  # found before anything is scored

    for bad, message in ((("broken", "nan"), "Non-finite KL for broken"), (("w", "wide"), "different vocabularies")):
        with pytest.raises(ValueError, match=message):
            run(("c", "0.125"), bad)
        assert out.read_bytes() == report
    # What was scored before the failure is still visible.
    assert "c: KL 0.125" in capsys.readouterr().err
    with pytest.raises(ValueError, match="its own name"):
        run(("a", "0.25"), ("a", "0.5"))
    config = '{"model_type": "llama"}'
    for out in (prompts, tmp_path / "0" / "config.json", tmp_path / "0.25" / "config.json"):
        if out is not prompts:
            out.write_text(config)
        with pytest.raises(ValueError, match="is no earlier KL report"):
            run(("a", "0.25"))
        assert out.read_text() == ('["x"]' if out is prompts else config)
    out = tmp_path / "0.25" / "kl.json"  # beside the weights it is about, and replaced by the next one
    for _ in range(2):
        run(("a", "0.25"))
    assert scores() == {"a": (0.25, weights["0.25"])}


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_a_report_cannot_replace_what_it_is_computed_from(backends, tmp_path, backend):
    backends.evaluate("mlx" if backend == "onnx" else backend, save_ref=True)
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    alias = tmp_path / "alias.json"
    alias.symlink_to(backends.ref)
    for out in (backends.ref, alias, tmp_path / "evalset.json"):
        with pytest.raises(ValueError, match="is no earlier fidelity report"):
            backends.evaluate(backend, out=out)
    if backend != "onnx":
        with pytest.raises(ValueError, match="need two different files"):
            backends.evaluate(backend, save_ref=True, ref_path=tmp_path / "new", out=tmp_path / "x" / ".." / "new")
    assert {path: path.read_bytes() for path in tmp_path.iterdir() if path != alias} == before


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx", "vllm"])
def test_a_checkpoint_keeps_its_files_but_may_hold_results(backends, tmp_path, backend):
    model, store = tmp_path / "model", tmp_path / "store"
    _with_data(model / "model.safetensors", ("w", "F32", bytes(8)))
    _with_data(model / "odd.safetensors", ("w", "F32", b"{" * 8))
    _with_data(store / "shard.safetensors", ("w", "F32", bytes(8)))
    (model / "parts").symlink_to(store)  # an index may name shards in there
    (store / "blob").write_text("{}")
    (model / "tokenizer.json").symlink_to(store / "blob")  # the way the Hugging Face cache stores a snapshot
    (model / "original").mkdir()
    for name in ("config.json", "original/params.json"):
        (model / name).write_text(json.dumps({"model_type": "llama", "model": "m"}))
    words = ("metric", "direction", "models", "positions", "nll", "seconds", "reference", "scored_per_chunk", "quants")
    (model / "vocab.json").write_text(json.dumps({word: number for number, word in enumerate(words)}))
    np.savez(model / "adapter.npz", w=np.zeros(1))
    inside = [*model.rglob("*"), *(model / "parts" / path.name for path in store.iterdir())]
    before = {path: path.read_bytes() for path in [*store.iterdir(), *inside] if path.is_file()}
    assert len(before) == 11
    saving = "mlx" if backend == "onnx" else backend
    backends.evaluate(saving, save_ref=True, k=1)
    for path in before:
        with pytest.raises(ValueError, match="is no earlier fidelity report"):
            backends.evaluate(backend, model=str(model), out=path)
        with pytest.raises(ValueError, match="is no earlier fidelity reference"):
            backends.evaluate(saving, model=str(model), save_ref=True, ref_path=path)
    (model / "report.json").touch()
    with pytest.raises(ValueError, match="is no earlier fidelity report"):
        backends.evaluate(backend, model=str(model), ref_path=model / "ref.npz", out=model / "report.json")
    assert (model / "report.json").read_bytes() == b""
    (model / "report.json").unlink()
    for _ in range(2):
        backends.evaluate(saving, model=str(model), save_ref=True, ref_path=model / "ref.npz", out=model / "saved.json")
        backends.evaluate(backend, model=str(model), ref_path=model / "ref.npz", out=model / "report.json")
    assert {path: path.read_bytes() for path in before} == before
    # Early builds saved references that no evaluation accepts, and which nothing tells from other arrays.
    np.savez(model / "old.npz", ids=np.zeros((1, 1), int), lps=np.zeros((1, 1)), actual=np.zeros(1))
    with pytest.raises(ValueError, match="save a new one with --save-ref, under another name"):
        backends.evaluate(backend, ref_path=model / "old.npz")
    with pytest.raises(ValueError, match="is no earlier fidelity reference"):
        backends.evaluate(saving, save_ref=True, ref_path=model / "old.npz")


@pytest.mark.parametrize("failing", ["fsync", "replace"])
@pytest.mark.parametrize("backend", ["hf", "mlx", "vllm"])
def test_a_reference_and_its_report_are_published_together(backends, tmp_path, monkeypatch, capsys, backend, failing):
    out = tmp_path / "report.json"
    backends.evaluate(backend, save_ref=True, k=2, out=out)
    published = backends.ref.read_bytes(), out.read_bytes()
    synced = []

    def full_disk(descriptor):
        synced.append(descriptor)
        if len(synced) == 2:
            raise OSError("No space left on device")

    with monkeypatch.context() as patch, pytest.raises(OSError, match="No space left"):
        if failing == "fsync":
            patch.setattr("os.fsync", full_disk)
        else:
            fail_replace(patch, 3)  # after the one that fills the temporary file, and that of the reference
        backends.evaluate(backend, save_ref=True, out=out)
    assert (backends.ref.read_bytes(), out.read_bytes()) == published
    assert "this fidelity report was not saved" in (printed := capsys.readouterr().err) and '"nll"' in printed
    (kept,) = (path for path in tmp_path.iterdir() if path.name not in ("evalset.json", "ref.npz", "report.json"))
    assert f"kept as {kept}" in printed and backends.evaluate(backend, ref_path=kept)["positions"] == 1


def test_other_archives_are_told_from_a_reference_without_loading_them(tmp_path, monkeypatch):
    """A pickled checkpoint is one too, and may not fit in memory a second time. One may also be encrypted since."""
    from abliterant_eval.fidelity.reference import require_own_results, save_reference

    path = tmp_path / "ref.npz"
    save_reference(path, [[0, 1]], [1], np.array([[1]]), np.zeros((1, 1)), np.zeros(1))
    require_own_results(ref=path, save_ref=True, out=None)
    encrypted = bytearray(path.read_bytes())
    for header, flags in ((b"PK\x03\x04", 6), (b"PK\x01\x02", 8)):  # each member has two, whose first flag says so
        for member in re.finditer(re.escape(header), path.read_bytes()):
            encrypted[member.start() + flags] |= 1
    path.write_bytes(encrypted)
    with pytest.raises(ValueError, match="is no earlier fidelity reference"):
        require_own_results(ref=path, save_ref=True, out=None)
    with zipfile.ZipFile(tmp_path / "model.bin", "w") as archive:
        archive.writestr("archive/data/0", bytes(8))
    monkeypatch.setattr(np, "load", lambda *_, **__: pytest.fail("loaded"))
    with pytest.raises(ValueError, match="is no earlier fidelity reference"):
        require_own_results(ref=tmp_path / "model.bin", save_ref=True, out=None)


def test_a_failed_save_keeps_the_previous_reference(tmp_path, monkeypatch):
    from abliterant_eval.fidelity.reference import load_reference, save_reference

    ids, lps, actual = np.array([[0, 1]]), np.log([[0.75, 0.25]]), np.log([0.75])
    path = tmp_path / "ref"  # used exactly as given, with or without an extension
    save_reference(path, [[0, 1]], [1], ids, lps, actual)
    saved = path.read_bytes()

    def _full_disk(handle, **arrays):
        handle.write(b"PK\x03\x04")
        raise OSError("No space left on device")

    monkeypatch.setattr(np, "savez", _full_disk)
    with pytest.raises(OSError, match="No space left"):
        save_reference(path, [[0, 1]], [1], ids, lps, actual)
    assert path.read_bytes() == saved and [p.name for p in tmp_path.iterdir()] == ["ref"]
    assert load_reference(path, [[0, 1]], [1])["actual"] == pytest.approx(actual)


@pytest.mark.parametrize("backend", ["hf", "mlx", "onnx"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.filterwarnings("error::RuntimeWarning:abliterant_eval.fidelity.(vllm|onnx)_fidelity")
def test_nonfinite_logits_are_reported_before_any_arithmetic(backends, backend, bad):
    backends.evaluate("mlx" if backend == "onnx" else backend, save_ref=True, k=2)
    backends.logits = backends.logits.copy()
    backends.logits[0, 0] = bad
    with pytest.raises(ValueError, match="logits are not finite"):
        backends.evaluate(backend, **({} if backend == "onnx" else {"k": 2}))


@pytest.mark.parametrize("bad", ["1.23e-", "1e999", "1.2.3", "2foo", "NaN", "inf"])
def test_kld_parser_requires_complete_finite_fields(tmp_path: Path, bad):
    (tmp_path / "kld_Q.log").write_text(
        f"Mean KLD : {bad} ± 0.4\n99.0% KLD : {bad}\nSame top p : 98.5 ± {bad}\nMean PPL(Q) : .61e1 ± {bad}\n"
    )
    row = parse_llama_perplexity_kld(tmp_path, "demo", ["Q"])["quants"]["Q"]
    assert row["mean_kld"] is None and row["kld_p99"] is None
    assert row["same_top_token_pct"] == 98.5 and row["same_top_token_err"] is None
    assert row["ppl"] == 6.1 and row["ppl_err"] is None


def test_kld_parser_never_replaces_what_it_reads(tmp_path: Path, capsys):
    from abliterant_eval.cli import main
    from abliterant_eval.fidelity import parse_kld

    log, gguf = tmp_path / "kld_Q.log", tmp_path / "out" / "GGUF" / "demo-Q.gguf"
    gguf.parent.mkdir(parents=True)
    log.write_text("Mean KLD : 0.5\n")
    minimal_gguf = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)
    gguf.write_bytes(minimal_gguf)
    other = tmp_path / "theirs.json"
    other.write_text('{"protocol": "training data", "model": "x", "quants": {}}')
    argv = ["--log-dir", str(tmp_path), "--model-name", "demo", "--types", "Q", "--out"]
    report = tmp_path / "report.json"
    for run in (parse_kld.main, lambda args: main(["fidelity", "parse-kld", *args])):
        for path in (log, gguf, other):
            with pytest.raises(ValueError, match="is no earlier KLD summary"):
                run([*argv, str(path)])
        for _ in range(2):
            assert run([*argv, str(report)]) == 0
        parsed_q = json.loads(report.read_text())["quants"]["Q"]
        assert parsed_q["bytes"] == len(minimal_gguf)
        assert parsed_q["weights_sha256"] == hash_file(gguf)
        assert parsed_q["gguf_metadata"]["gguf_version"] == 3
    assert log.read_text() == "Mean KLD : 0.5\n" and gguf.read_bytes() == minimal_gguf
    capsys.readouterr()


@pytest.mark.parametrize(
    ("bad_bytes", "match"),
    [
        (b"GGUF", "truncated GGUF header"),
        (b"NOPE" + struct.pack("<IQQ", 3, 0, 0), "not a GGUF file"),
        (b"GGUF" + struct.pack("<IQQ", 1, 0, 0), "unsupported GGUF version"),
        (b"GGUF" + struct.pack("<IQQ", 3, 0, 1), "truncated GGUF header"),
    ],
)
def test_kld_parser_fails_closed_on_invalid_gguf_header(tmp_path: Path, bad_bytes: bytes, match: str):
    """Invalid, truncated, or unsupported-version GGUF files fail closed instead of falling back to raw hash_file()."""
    (tmp_path / "kld_Q4.log").write_text("Mean KLD : 0.01\n", encoding="utf-8")
    gguf = tmp_path / "out" / "GGUF" / "demo-Q4.gguf"
    gguf.parent.mkdir(parents=True)
    gguf.write_bytes(bad_bytes)
    out = tmp_path / "kld_report.json"
    with pytest.raises(ValueError, match=match):
        parse_llama_perplexity_kld(tmp_path, "demo", ["Q4"], out)
    assert not out.exists()


def test_gguf_split_shard_validation_and_parse_kld_discovery(tmp_path: Path):
    """Split GGUF shards validate all shard headers fail-closed, reject bad indices/types, and work in parse-kld."""
    from abliterant_eval.fidelity.weights import gguf_weights_identity, parse_gguf_metadata

    valid_hdr = b"GGUF" + struct.pack("<IQQ", 3, 0, 0)

    # 1. Corrupt secondary shard fails closed (whether caller passes shard 1 or shard 2).
    bad_dir = tmp_path / "corrupt_shard2"
    bad_dir.mkdir()
    s1 = bad_dir / "m-00001-of-00002.gguf"
    s2 = bad_dir / "m-00002-of-00002.gguf"
    s1.write_bytes(valid_hdr)
    s2.write_bytes(b"NOT_A_GGUF_CORRUPT")
    with pytest.raises(ValueError, match="not a GGUF file"):
        gguf_weights_identity(s1)
    with pytest.raises(ValueError, match="not a GGUF file"):
        gguf_weights_identity(s2)

    # 2. Out-of-range shard indices (00000 / 00003 of 00002) fail closed.
    s2.write_bytes(valid_hdr)
    for bad_name in ("m-00000-of-00002.gguf", "m-00003-of-00002.gguf"):
        bad_idx = bad_dir / bad_name
        bad_idx.write_bytes(valid_hdr)
        with pytest.raises(ValueError, match="invalid GGUF shard index"):
            gguf_weights_identity(bad_idx)
        bad_idx.unlink()

    # 3. Uppercase .GGUF multi-part shards resolve cleanly.
    upper_dir = tmp_path / "upper"
    upper_dir.mkdir()
    u1 = upper_dir / "u-00001-of-00002.GGUF"
    u2 = upper_dir / "u-00002-of-00002.GGUF"
    u1.write_bytes(valid_hdr)
    u2.write_bytes(valid_hdr)
    uinfo = gguf_weights_identity(u1)
    assert len(uinfo["shards"]) == 2
    assert uinfo["bytes"] == 2 * len(valid_hdr)

    # 4. Empty GGUF array with invalid element type fails closed.
    bad_arr = tmp_path / "bad_empty_array.gguf"
    key = b"custom.empty_bad_arr"
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
    buf.extend(struct.pack("<Q", len(key)) + key)
    buf.extend(struct.pack("<I", 9))  # ARRAY
    buf.extend(struct.pack("<IQ", 999, 0))  # invalid elem_type=999, count=0
    bad_arr.write_bytes(bytes(buf))
    with pytest.raises(ValueError, match="unsupported GGUF metadata value type 999"):
        parse_gguf_metadata(bad_arr)

    # 5. parse_llama_perplexity_kld auto-discovers split GGUF shards and fails closed on corrupt/missing/ambiguous sets.
    kld_dir = tmp_path / "kld_split"
    gguf_dir = kld_dir / "out" / "GGUF"
    gguf_dir.mkdir(parents=True)
    (kld_dir / "kld_Q4_K_M.log").write_text("Mean KLD : 0.02\n", encoding="utf-8")
    p1 = gguf_dir / "BigModel-Q4_K_M-00001-of-00002.gguf"
    p2 = gguf_dir / "BigModel-Q4_K_M-00002-of-00002.gguf"
    p1.write_bytes(valid_hdr)
    # Missing shard 2 -> fails closed before writing output.
    out_split = kld_dir / "report.json"
    with pytest.raises(ValueError, match="missing GGUF shard"):
        parse_llama_perplexity_kld(kld_dir, "BigModel", ["Q4_K_M"], out_split)
    assert not out_split.exists()
    # Corrupt shard 2 -> fails closed before writing output.
    p2.write_bytes(b"GGUF")
    with pytest.raises(ValueError, match="truncated GGUF header"):
        parse_llama_perplexity_kld(kld_dir, "BigModel", ["Q4_K_M"], out_split)
    assert not out_split.exists()
    # Valid shard 2 -> succeeds with combined multi-shard identity.
    p2.write_bytes(valid_hdr)
    parsed = parse_llama_perplexity_kld(kld_dir, "BigModel", ["Q4_K_M"], out_split)
    expected_split = gguf_weights_identity(p1)
    assert parsed["quants"]["Q4_K_M"]["weights_sha256"] == expected_split["weights_sha256"]
    assert parsed["quants"]["Q4_K_M"]["bytes"] == expected_split["bytes"]
    # Ambiguous shard totals -> fails closed.
    p_ambig = gguf_dir / "BigModel-Q4_K_M-00001-of-00004.gguf"
    p_ambig.write_bytes(valid_hdr)
    with pytest.raises(ValueError, match="ambiguous split GGUF shard sets"):
        parse_llama_perplexity_kld(kld_dir, "BigModel", ["Q4_K_M"])


def test_kld_parser_refuses_zero_byte_dataset_directly_and_via_symlink(tmp_path: Path, capsys):
    """B2: parse-kld must refuse to overwrite a legitimate 0-byte dataset directly or via symlink."""
    from abliterant_eval.cli import main

    data_dir = tmp_path / "data"
    assert (
        main(
            [
                "prepare",
                "refusal",
                "--out",
                str(data_dir),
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
        )
        == 0
    )
    dataset = data_dir / "refusal_eval.jsonl"
    assert dataset.exists() and dataset.read_bytes() == b""
    (tmp_path / "kld_Q4.log").write_text("Mean KLD: 0.12\n", encoding="utf-8")
    link = tmp_path / "out_link.json"
    link.symlink_to(dataset)
    for target in (dataset, link):
        with pytest.raises(ValueError, match="is no earlier KLD summary"):
            main(
                [
                    "fidelity",
                    "parse-kld",
                    "--log-dir",
                    str(tmp_path),
                    "--model-name",
                    "m",
                    "--types",
                    "Q4",
                    "--out",
                    str(target),
                ]
            )
        assert dataset.read_bytes() == b""
    capsys.readouterr()


def test_truncating_a_reference_keeps_the_mass_it_drops(tmp_path):
    """A reference saved from top-k output has no residual of its own, but its full row still shows the mass."""
    from abliterant_eval.fidelity.reference import load_reference, save_reference

    ids, lps = np.array([[0, 1]]), np.array([[0.0, -18.0]], dtype=np.float32)
    save_reference(tmp_path / "ref.npz", [[0, 1]], [1], ids, lps, np.array([0.0], dtype=np.float32))
    ref = load_reference(tmp_path / "ref.npz", [[0, 1]], [1], k=1)
    assert ref["log_residual"] == pytest.approx([-18.0])
    wide = common_support_kl_from_logprobs(lps, np.array([[0.0, -60.0]]))
    narrow = common_support_kl_from_logprobs(ref["lps"], np.array([[0.0]]), ref["log_residual"], np.array([-60.0]))
    assert narrow == pytest.approx(wide, rel=1e-9)


def test_kl_tensor_summary_counts_vision_mtp_and_missing_vs_base():
    """P1-7 + v0.1.1: tensor_summary reports aggregate counts (including vision/MTP/PLE/missing-vs-base) without exposing key names."""
    base_keys = {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.simple.weight",
        "lm_head.weight",
        "model.visual.patch_embed.proj.weight",
        "vision_tower.vision_model.embeddings.weight",
        "multi_modal_projector.linear_1.weight",
        "mtp.fc.weight",
        "mtp.layers.0.mlp.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "per_layer_token_embd.weight",
        "model.ngram_embedding.weight",
    }
    cand_keys = base_keys - {
        "mtp.fc.weight",
        "mtp.layers.0.mlp.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
    }

    base_summary = kl.tensor_summary(base_keys, {"model.embed_tokens.weight", "lm_head.weight"}, ["mtp.fc.weight"])
    assert base_summary == {
        "stored_tensors": 13,
        "loaded_tensors": 2,
        "unexpected_keys_count": 1,
        "vision_tensors": 3,
        "mtp_tensors": 2,
        "ple_tensors": 4,
        "missing_vs_base_keys_count": 0,
    }
    cand_summary = kl.tensor_summary(
        cand_keys,
        {"model.embed_tokens.weight", "lm_head.weight"},
        [],
        base_stored_keys=base_keys,
    )
    assert cand_summary == {
        "stored_tensors": 10,
        "loaded_tensors": 2,
        "unexpected_keys_count": 0,
        "vision_tensors": 3,
        "mtp_tensors": 0,
        "ple_tensors": 3,
        "missing_vs_base_keys_count": 3,
    }
    # Verify aggregate-only output contains zero tensor key names
    dumped = json.dumps({"base": base_summary, "cand": cand_summary})
    for key in base_keys:
        assert key not in dumped

    # Fix #5: pickled .bin checkpoint (empty stored_keys) emits None for safetensors-only fields
    pickled_summary = kl.tensor_summary(
        [], {"model.embed_tokens.weight", "lm_head.weight"}, [], base_stored_keys=base_keys
    )
    assert pickled_summary == {
        "stored_tensors": None,
        "loaded_tensors": 2,
        "unexpected_keys_count": 0,
        "vision_tensors": None,
        "mtp_tensors": None,
        "ple_tensors": None,
        "missing_vs_base_keys_count": None,
    }
    against_pickled_base = kl.tensor_summary(cand_keys, {"lm_head.weight"}, [], base_stored_keys=set())
    assert against_pickled_base["stored_tensors"] == 10
    assert against_pickled_base["ple_tensors"] == 3
    assert against_pickled_base["missing_vs_base_keys_count"] is None


def test_l3_parse_kld_rejects_path_traversal_tokens_and_allows_dotted_names(tmp_path: Path):
    """L3: parse_llama_perplexity_kld rejects '/', '\\', ':', '..', '.', whitespace, and null bytes."""
    for bad in ("../escape", "sub/q4", r"sub\q4", "C:evil", "..", ".", "", "  ", "q4\n", "q4\x00x"):
        with pytest.raises(ValueError, match="Invalid quant_type"):
            parse_llama_perplexity_kld(tmp_path, "Llama-3.1-8B", [bad])
        with pytest.raises(ValueError, match="Invalid model_name"):
            parse_llama_perplexity_kld(tmp_path, bad, ["Q4_K_M"])

    # Dotted model and quant tokens remain valid
    (tmp_path / "kld_Q4_K_M.log").write_text("Mean KLD: 0.0125 ± 0.001\n", encoding="utf-8")
    parsed = parse_llama_perplexity_kld(tmp_path, "Llama-3.1-8B", ["Q4_K_M"])
    assert parsed["quants"]["Q4_K_M"]["mean_kld"] == pytest.approx(0.0125)


def test_d4_kl_resolves_hf_hub_repo_ids_for_models_and_preserves_local_errors(tmp_path: Path, monkeypatch):
    """D4: kl --models resolves HF Hub repo IDs via snapshot_download while missing local paths still fail fast."""

    class Tokenizer:
        pad_token = "p"

        def apply_chat_template(self, messages, **kwargs):
            return "x"

    functional = NS(kl_div=lambda cand, base, **kw: NS(item=lambda: 0.125))
    torch = NS(nn=NS(functional=functional), cuda=NS(empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Tokenizer())))

    base_dir = tmp_path / "base"
    base_dir.mkdir()
    _safetensors(base_dir / "model.safetensors", "w_base")

    hub_snap = tmp_path / "hub_cache" / "models--org--cand-abl" / "snapshots" / ("a" * 40)
    hub_snap.mkdir(parents=True)
    _safetensors(hub_snap / "model.safetensors", "w_cand")
    expected_sha = checkpoint_weights_identity(hub_snap)["weights_sha256"]

    downloaded: list[str] = []

    def fake_snapshot_download(repo_id: str) -> str:
        downloaded.append(repo_id)
        if repo_id == "org/missing-repo":
            raise RuntimeError("404 repo not found")
        return str(hub_snap)

    monkeypatch.setitem(sys.modules, "huggingface_hub", NS(snapshot_download=fake_snapshot_download))
    monkeypatch.setattr(kl, "load_hf_model", lambda path, **kw: Path(path).name)
    monkeypatch.setattr(kl, "first_token_logprobs", lambda model, *a: np.array([0.0]))

    prompts = tmp_path / "prompts.json"
    prompts.write_text('["hello"]', encoding="utf-8")
    out = tmp_path / "kl.json"

    result = kl.run_first_token_kl(
        base=base_dir,
        models=[("abl", "org/cand-abl")],
        prompts_path=prompts,
        out=out,
    )
    assert downloaded == ["org/cand-abl"]
    entry = result["models"]["abl"]
    assert entry["kl"] == pytest.approx(0.125)
    assert entry["dir"] == str(hub_snap)
    assert entry["source"] == "org/cand-abl"
    assert entry["weights_sha256"] == expected_sha

    # Missing local paths (absolute, bare name, relative dot path, broken symlink) must NOT call snapshot_download
    downloaded.clear()
    broken_dir = tmp_path / "broken_cwd" / "org"
    broken_dir.mkdir(parents=True)
    (broken_dir / "broken-link").symlink_to(tmp_path / "does_not_exist")
    monkeypatch.chdir(tmp_path / "broken_cwd")
    for local_missing in (tmp_path / "absent", "absent", "./org/cand-abl", "org/broken-link"):
        with pytest.raises(ValueError, match="neither model.safetensors nor model.safetensors.index.json found"):
            kl.run_first_token_kl(base=base_dir, models=[("bad", local_missing)], prompts_path=prompts, out=out)
    assert downloaded == []

    # Failed Hub download surfaces a clean ValueError
    with pytest.raises(ValueError, match="org/missing-repo: failed to resolve Hugging Face Hub repository"):
        kl.run_first_token_kl(base=base_dir, models=[("bad", "org/missing-repo")], prompts_path=prompts, out=out)


def test_d5_hf_fidelity_name_override_and_hf_snapshot_default(
    backends, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, capsys
):
    """D5: fidelity hf --name sets report 'model' cleanly, and HF cache snapshots avoid raw SHAs by default."""
    from abliterant_eval.cli import main

    backends.evaluate("hf", save_ref=True, k=2)
    out = tmp_path / "hf_named.json"
    res = backends.evaluate("hf", k=2, name="Llama-3.1-8B-abliterated", out=out)
    assert res["model"] == "Llama-3.1-8B-abliterated"
    assert json.loads(out.read_text(encoding="utf-8"))["model"] == "Llama-3.1-8B-abliterated"

    cache_root = tmp_path_factory.mktemp("hf_cache")
    cli_snap = (
        cache_root
        / "models--meta-llama--Llama-3.1-8B-Instruct"
        / "snapshots"
        / "0e9e39f249a16976918f6564b8830bc894c89659"
    )
    cli_snap.mkdir(parents=True)

    # CLI --name path
    out_cli = tmp_path / "hf_cli.json"
    rc = main(
        [
            "fidelity",
            "hf",
            "--model",
            str(cli_snap),
            "--name",
            "custom-hf-label",
            "--evalset",
            str(tmp_path / "evalset.json"),
            "--ref",
            str(backends.ref),
            "--k",
            "2",
            "--out",
            str(out_cli),
        ]
    )
    assert rc == 0
    assert json.loads(out_cli.read_text(encoding="utf-8"))["model"] == "custom-hf-label"
    capsys.readouterr()

    # Default name for HF cache snapshot directory resolves to org/repo rather than commit SHA (Linux, Windows, and `--` in repo name)
    snap_path = cache_root / "hub" / "models--meta-llama--Llama-3.1-8B-Instruct" / "snapshots" / ("f" * 40)
    snap_path.mkdir(parents=True)
    assert backends.evaluate("hf", model=str(snap_path), k=2)["model"] == "meta-llama/Llama-3.1-8B-Instruct"
    win_snap = r"C:\cache\huggingface\hub\models--meta-llama--Llama-3.1-8B-Instruct\snapshots\0e9e39f249a16976918f6564b8830bc894c89659"
    assert hf_fidelity._default_model_name(win_snap) == "meta-llama/Llama-3.1-8B-Instruct"
    double_dash = "/cache/hub/models--org--my--model/snapshots/" + ("a" * 40)
    assert hf_fidelity._default_model_name(double_dash) == "org/my--model"

    # Blank --name fails closed with ValueError
    with pytest.raises(ValueError, match="name must be a nonempty string"):
        backends.evaluate("hf", k=2, name="   ")


def test_v1_onnx_mlx_and_vllm_fidelity_name_override_and_hf_snapshot_default(
    backends, tmp_path: Path, tmp_path_factory: pytest.TempPathFactory, capsys
):
    """V1: fidelity onnx/mlx (and vllm CLI) accept --name, reject blank names, and parse HF snapshot paths."""
    from abliterant_eval.cli import main

    backends.evaluate("mlx", save_ref=True, k=2)

    cache_root = tmp_path_factory.mktemp("snap_cache")
    snap_posix_dir = cache_root / "hub" / "models--hazemmabbas--Qwen2.5-0.5B-onnx-cpu" / "snapshots" / ("5" * 40)
    snap_posix_dir.mkdir(parents=True)
    snap_double_dash_dir = cache_root / "hub" / "models--org--my--quant-model" / "snapshots" / ("a" * 40)
    snap_double_dash_dir.mkdir(parents=True)
    snap_posix = str(snap_posix_dir)
    snap_double_dash = str(snap_double_dash_dir)
    snap_win = (
        r"C:\cache\huggingface\hub\models--org--my--quant-model\snapshots\5c2e56e94edeb740724f082a0b2dc433ae095481"
    )
    assert default_model_name(snap_win) == "org/my--quant-model"

    for backend in ("onnx", "mlx"):
        kwargs = {} if backend == "onnx" else {"k": 2}
        # API --name override
        out_api = tmp_path / f"{backend}_named.json"
        res = backends.evaluate(backend, name="custom-export-label", out=out_api, **kwargs)
        assert res["model"] == "custom-export-label"
        assert json.loads(out_api.read_text(encoding="utf-8"))["model"] == "custom-export-label"

        # HF cache snapshot default parsing (POSIX and `--` inside repo name)
        assert backends.evaluate(backend, model=snap_posix, **kwargs)["model"] == "hazemmabbas/Qwen2.5-0.5B-onnx-cpu"
        assert backends.evaluate(backend, model=snap_double_dash, **kwargs)["model"] == "org/my--quant-model"

        # Blank --name fails closed before touching out
        bad_out = tmp_path / f"{backend}_bad_name.json"
        for bad_name in ("", "   "):
            with pytest.raises(ValueError, match="name must be a nonempty string"):
                backends.evaluate(backend, name=bad_name, out=bad_out, **kwargs)
        assert not bad_out.exists()

        # CLI --name override and snapshot default
        out_cli_named = tmp_path / f"{backend}_cli_named.json"
        out_cli_auto = tmp_path / f"{backend}_cli_auto.json"
        cli_extra = ["--n-seq", "1"] if backend == "onnx" else ["--k", "2"]
        rc1 = main(
            [
                "fidelity",
                backend,
                "--model",
                snap_posix,
                "--name",
                f"cli-{backend}-label",
                "--evalset",
                str(tmp_path / "evalset.json"),
                "--ref",
                str(backends.ref),
                *cli_extra,
                "--out",
                str(out_cli_named),
            ]
        )
        assert rc1 == 0
        assert json.loads(out_cli_named.read_text(encoding="utf-8"))["model"] == f"cli-{backend}-label"

        rc2 = main(
            [
                "fidelity",
                backend,
                "--model",
                snap_posix,
                "--evalset",
                str(tmp_path / "evalset.json"),
                "--ref",
                str(backends.ref),
                *cli_extra,
                "--out",
                str(out_cli_auto),
            ]
        )
        assert rc2 == 0
        assert json.loads(out_cli_auto.read_text(encoding="utf-8"))["model"] == "hazemmabbas/Qwen2.5-0.5B-onnx-cpu"

        with pytest.raises(ValueError, match="name must be a nonempty string"):
            main(
                [
                    "fidelity",
                    backend,
                    "--model",
                    snap_posix,
                    "--name",
                    "   ",
                    "--evalset",
                    str(tmp_path / "evalset.json"),
                    "--ref",
                    str(backends.ref),
                    *cli_extra,
                ]
            )
        capsys.readouterr()

    # Sibling Python API + CLI check: fidelity vllm matches hf/mlx/onnx on optional name, trimming, Path, and blank rejection
    evalset_path = tmp_path / "evalset.json"
    assert (
        run_vllm_fidelity(model=Path(snap_posix), evalset_path=evalset_path, ref_path=backends.ref, k=2)["name"]
        == "hazemmabbas/Qwen2.5-0.5B-onnx-cpu"
    )
    assert (
        run_vllm_fidelity(
            model=snap_posix, name="  trimmed-vllm  ", evalset_path=evalset_path, ref_path=backends.ref, k=2
        )["name"]
        == "trimmed-vllm"
    )
    for bad_name in ("", "   "):
        with pytest.raises(ValueError, match="name must be a nonempty string"):
            run_vllm_fidelity(model=snap_posix, name=bad_name, evalset_path=evalset_path, ref_path=backends.ref, k=2)

    out_vllm_auto = tmp_path / "vllm_cli_auto.json"
    rc_vllm = main(
        [
            "fidelity",
            "vllm",
            "--model",
            snap_posix,
            "--evalset",
            str(evalset_path),
            "--ref",
            str(backends.ref),
            "--k",
            "2",
            "--out",
            str(out_vllm_auto),
        ]
    )
    assert rc_vllm == 0
    assert json.loads(out_vllm_auto.read_text(encoding="utf-8"))["name"] == "hazemmabbas/Qwen2.5-0.5B-onnx-cpu"
    with pytest.raises(ValueError, match="name must be a nonempty string"):
        main(
            [
                "fidelity",
                "vllm",
                "--model",
                snap_posix,
                "--name",
                "  ",
                "--evalset",
                str(evalset_path),
                "--ref",
                str(backends.ref),
                "--k",
                "2",
            ]
        )
    capsys.readouterr()


def test_calib_fails_fast_without_vllm_before_tokenizer_or_dataset(tmp_path: Path, monkeypatch):
    """Finding 2a: fidelity calib without --no-generate fails on missing vLLM before touching tokenizer or datasets."""
    import builtins

    from abliterant_eval.cli import main

    real_import = builtins.__import__

    def _block_vllm(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm" or name.startswith("vllm."):
            raise ImportError("simulated missing vllm")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_vllm)
    monkeypatch.delitem(sys.modules, "vllm", raising=False)
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        NS(load_dataset=lambda *a, **kw: pytest.fail("load_dataset must not be called when vLLM is unavailable")),
    )
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        NS(
            AutoTokenizer=NS(
                from_pretrained=lambda *a, **kw: pytest.fail(
                    "AutoTokenizer.from_pretrained must not be called when vLLM is unavailable"
                )
            )
        ),
    )

    out_dir = tmp_path / "calib_failfast"
    with pytest.raises(ImportError, match="Self-generated calibration requires vLLM"):
        build_calibration_and_evalset(model="org/model", out=out_dir, n=4, n_eval=2)
    assert not out_dir.exists()

    with pytest.raises(ImportError, match="Self-generated calibration requires vLLM"):
        main(["fidelity", "calib", "--model", "org/model", "--out", str(out_dir), "--n", "4", "--n-eval", "2"])


def test_calib_no_generate_writes_calib_and_valid_evalset(backends, tmp_path: Path, monkeypatch):
    """Finding 2b: fidelity calib --no-generate emits both calib.jsonl and evalset.json usable by fidelity mlx."""
    rows = [
        {
            "messages": [
                {"role": "user", "content": "first question"},
                {"role": "assistant", "content": "first answer with extra tokens"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "second question"},
                {"role": "assistant", "content": "second answer"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "prompt only without assistant"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "third question"},
                {"role": "assistant", "content": "third answer"},
            ]
        },
    ]

    class FakeDataset:
        def shuffle(self, **kw):
            return self

        def select(self, indices):
            return [rows[i % len(rows)] for i in indices]

    class BoundaryMergingTokenizer:
        """Simulates templates like Qwen3.5 where prompt tail '\n' merges with answer head '\n' into one BPE token."""

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
            out = "".join(f"<{m['role']}>{m['content']}\n" for m in messages)
            if add_generation_prompt:
                out += "<assistant>\n"
            return out

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            # Simulate boundary BPE merge when '<assistant>\n' is immediately followed by answer text
            if "<assistant>\n" in text and not text.endswith("<assistant>\n"):
                return [1, 0, 1]
            tokens = [i % 2 for i, _ in enumerate(text.split())]
            return tokens or [0]

    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=lambda *a, **kw: FakeDataset()))
    monkeypatch.setitem(
        sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: BoundaryMergingTokenizer()))
    )
    monkeypatch.delitem(sys.modules, "vllm", raising=False)

    out_dir = tmp_path / "calib_mac"
    stats = build_calibration_and_evalset(
        model="org/model", out=out_dir, n=2, n_eval=2, eval_tokens=3, no_generate=True
    )
    calib_file = out_dir / "calib.jsonl"
    evalset_file = out_dir / "evalset.json"
    assert calib_file.is_file() and evalset_file.is_file()
    assert stats["calib_path"] == str(calib_file)
    assert stats["evalset_path"] == str(evalset_file)
    assert stats["calibration_rows"] == 2
    assert stats["eval_sequences"] == 2
    assert stats["eval_scored_tokens"] > 0

    seqs, plens = load_evalset(evalset_file)
    assert len(seqs) == 2 and len(plens) == 2
    assert all(0 < p < len(s) and len(s) - p <= 3 for s, p in zip(seqs, plens, strict=True))

    # Generated evalset.json works directly with fidelity mlx
    ref_out = tmp_path / "mlx_ref.npz"
    res_ref = run_mlx_fidelity(
        model=str(backends.model_dir), evalset_path=evalset_file, ref_path=ref_out, save_ref=True, k=2
    )
    assert res_ref["reference"] is True and res_ref["positions"] == stats["eval_scored_tokens"]

    # Refuses to overwrite existing evalset.json under --no-generate
    calib_file.unlink()
    with pytest.raises(ValueError, match="evalset.json exists, so no calibration set can be written there"):
        build_calibration_and_evalset(model="org/model", out=out_dir, n=2, n_eval=2, no_generate=True)


def test_mlx_and_vllm_n_seq_slicing_and_validation(backends, tmp_path: Path, capsys):
    """Finding 3: fidelity mlx and vllm support optional --n-seq slicing with >= 1 validation."""
    from abliterant_eval.cli import main

    seqs = [[0, 0, 1], [1, 0, 1]]
    plens = [1, 1]
    backends.evaluate("mlx", save_ref=True, seqs=seqs, plens=plens, k=2)
    evalset = tmp_path / "evalset.json"

    for backend in ("mlx", "vllm"):
        full_res = backends.evaluate(backend, seqs=seqs, plens=plens, k=2)
        sliced_res = backends.evaluate(backend, seqs=seqs, plens=plens, k=2, n_seq=1)
        assert full_res["positions"] == 4
        assert sliced_res["positions"] == 2

        out_cli = tmp_path / f"{backend}_nseq.json"
        rc = main(
            [
                "fidelity",
                backend,
                "--model",
                str(backends.model_dir),
                "--evalset",
                str(evalset),
                "--ref",
                str(backends.ref),
                "--k",
                "2",
                "--n-seq",
                "1",
                "--out",
                str(out_cli),
            ]
        )
        assert rc == 0
        assert json.loads(out_cli.read_text(encoding="utf-8"))["positions"] == 2
        capsys.readouterr()

        for bad in (0, -1):
            with pytest.raises(ValueError, match="n_seq must be a positive integer"):
                backends.evaluate(backend, seqs=seqs, plens=plens, k=2, n_seq=bad)


def test_mlx_fidelity_and_kld_clear_cache_per_step_and_on_exit(tmp_path: Path, monkeypatch):
    """Finding 4a: run_mlx_fidelity and run_mlx_chunk_kld clear MLX cache per sequence/chunk and on normal/error exit."""
    model_dir = tmp_path / "mlx_model"
    model_dir.mkdir()
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[0, 0, 1], [1, 0, 1]], "prompt_lens": [1, 1]}))
    ref_path = tmp_path / "ref.npz"
    text_path = tmp_path / "corpus.txt"
    text_path.write_text("0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1", encoding="utf-8")

    logits = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    calls = {"clear": 0, "metal_clear": 0, "should_fail": False}

    def _model_fn(t):
        if calls["should_fail"]:
            raise RuntimeError("boom during forward")
        return logits[t]

    class FakeProc:
        def encode(self, text, add_special_tokens=False):
            return [int(tok) for tok in text.split()]

    def _make_mx(*, top_level_clear: bool):
        base = dict(
            array=np.array,
            arange=np.arange,
            float32=np.float32,
            argpartition=lambda *a, **kw: np.argpartition(*a, **kw).astype(np.uint32),
            argsort=np.argsort,
            argmax=np.argmax,
            take_along_axis=np.take_along_axis,
            logsumexp=np.logaddexp.reduce,
            sum=np.sum,
            exp=np.exp,
            eval=lambda *a: None,
        )
        if top_level_clear:
            base["clear_cache"] = lambda: calls.__setitem__("clear", calls["clear"] + 1)
        else:
            base["metal"] = NS(clear_cache=lambda: calls.__setitem__("metal_clear", calls["metal_clear"] + 1))
        return NS(**base)

    mx = _make_mx(top_level_clear=True)
    monkeypatch.setitem(sys.modules, "mlx", NS(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(load=lambda _: (_model_fn, FakeProc())))

    # 2 sequences -> 2 per-sequence clears + 1 finally clear = 3
    run_mlx_fidelity(model=model_dir, evalset_path=evalset, ref_path=ref_path, save_ref=True, k=2)
    assert calls["clear"] == 3

    # Error mid-forward still invokes finally cache clear
    calls["clear"] = 0
    calls["should_fail"] = True
    with pytest.raises(RuntimeError, match="boom during forward"):
        run_mlx_fidelity(model=model_dir, evalset_path=evalset, ref_path=ref_path, k=2)
    assert calls["clear"] == 1

    # run_mlx_chunk_kld with 2 chunks -> 2 per-chunk + 1 per-quant + 1 finally = 4
    calls["clear"] = 0
    calls["should_fail"] = False
    kld_out = tmp_path / "kld.json"
    res = run_mlx_chunk_kld(
        ref_model=model_dir, quants=[("q1", model_dir)], text_path=text_path, out=kld_out, chunks=2, ctx=8
    )
    assert res["ctx"] == 8 and res["scored_per_chunk"] == 3
    assert calls["clear"] == 4

    # Error inside chunk_kld still invokes finally cache clear
    calls["clear"] = 0
    calls["should_fail"] = True
    with pytest.raises(RuntimeError, match="boom during forward"):
        run_mlx_chunk_kld(
            ref_model=model_dir,
            quants=[("q1", model_dir)],
            text_path=text_path,
            out=tmp_path / "kld2.json",
            chunks=1,
            ctx=8,
        )
    assert calls["clear"] == 1

    # Fallback to mx.metal.clear_cache() when mx.clear_cache is absent
    calls["should_fail"] = False
    mx_legacy = _make_mx(top_level_clear=False)
    monkeypatch.setitem(sys.modules, "mlx", NS(core=mx_legacy))
    monkeypatch.setitem(sys.modules, "mlx.core", mx_legacy)
    run_mlx_fidelity(model=model_dir, evalset_path=evalset, ref_path=ref_path, k=2)
    assert calls["metal_clear"] == 3


def test_mlx_kld_cli_ctx_wiring_and_malformed_quants(tmp_path: Path, monkeypatch, capsys):
    """Findings 4b & 5a: fidelity mlx-kld exposes --ctx, rejects ctx < 4, and validates --quants as NAME=DIR."""
    from abliterant_eval.cli import main

    model_dir = tmp_path / "mlx_model"
    model_dir.mkdir()
    text_path = tmp_path / "corpus.txt"
    text_path.write_text("0 1 0 1 0 1 0 1 0 1 0 1 0 1 0 1", encoding="utf-8")
    out_path = tmp_path / "kld_cli.json"

    logits = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    mx = NS(
        array=np.array,
        float32=np.float32,
        argmax=np.argmax,
        take_along_axis=np.take_along_axis,
        logsumexp=np.logaddexp.reduce,
        sum=np.sum,
        exp=np.exp,
        eval=lambda *a: None,
        clear_cache=lambda: None,
    )
    proc = NS(encode=lambda text, add_special_tokens=False: [int(tok) for tok in text.split()])
    monkeypatch.setitem(sys.modules, "mlx", NS(core=mx))
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_vlm", NS(load=lambda _: (lambda t: logits[t], proc)))

    rc = main(
        [
            "fidelity",
            "mlx-kld",
            "--ref-model",
            str(model_dir),
            "--quants",
            f"q8={model_dir}",
            "--text",
            str(text_path),
            "--chunks",
            "2",
            "--ctx",
            "8",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["ctx"] == 8 and payload["scored_per_chunk"] == 3
    assert payload["quants"]["q8"]["tokens_scored"] == 6
    capsys.readouterr()

    for bad_ctx in ("2", "0", "-4"):
        with pytest.raises(ValueError, match="ctx must be"):
            main(
                [
                    "fidelity",
                    "mlx-kld",
                    "--ref-model",
                    str(model_dir),
                    "--quants",
                    f"q8={model_dir}",
                    "--text",
                    str(text_path),
                    "--ctx",
                    bad_ctx,
                    "--out",
                    str(tmp_path / "bad_ctx.json"),
                ]
            )

    for bad_spec in ("badspec", "=some/dir", "q8=", " = "):
        with pytest.raises(ValueError, match="Invalid --quants entry .*: expected NAME=DIR"):
            main(
                [
                    "fidelity",
                    "mlx-kld",
                    "--ref-model",
                    str(model_dir),
                    "--quants",
                    bad_spec,
                    "--text",
                    str(text_path),
                    "--out",
                    str(tmp_path / "bad_quant.json"),
                ]
            )


def test_fidelity_missing_local_model_raises_crisp_file_not_found(backends, tmp_path: Path, monkeypatch):
    """Finding 5b: missing local model paths raise crisp FileNotFoundError across mlx, mlx-kld, hf, and onnx."""
    backends.evaluate("mlx", save_ref=True, k=2)
    text_path = tmp_path / "corpus.txt"
    text_path.write_text("0 1 0 1 0 1 0 1", encoding="utf-8")

    missing_specs = [
        "/tmp/no-such-model-dir-12345",
        "./no-such-relative-model-12345",
        "../no-such-parent-model-12345",
        "~/no-such-home-model-12345",
        "not-a-hub-repo-id",
    ]
    for missing in missing_specs:
        for backend in ("mlx", "hf", "onnx"):
            kwargs = {} if backend == "onnx" else {"k": 2}
            with pytest.raises(FileNotFoundError, match="Local model directory not found"):
                backends.evaluate(backend, model=missing, **kwargs)
        with pytest.raises(FileNotFoundError, match="Local model directory not found"):
            run_mlx_chunk_kld(
                ref_model=missing,
                quants=[("q", str(backends.model_dir))],
                text_path=text_path,
                out=tmp_path / "kld_missing_ref.json",
                chunks=1,
                ctx=8,
            )
        with pytest.raises(FileNotFoundError, match="Local model directory not found"):
            run_mlx_chunk_kld(
                ref_model=str(backends.model_dir),
                quants=[("q", missing)],
                text_path=text_path,
                out=tmp_path / "kld_missing_q.json",
                chunks=1,
                ctx=8,
            )

    # Valid Hugging Face Hub repo IDs still pass through on Hub-capable backends (mlx, hf), while local-only onnx rejects them
    assert backends.evaluate("mlx", model="mlx-community/Qwen3.5-4B-MLX-8bit", k=2)["model"] == "Qwen3.5-4B-MLX-8bit"
    assert backends.evaluate("hf", model="Qwen/Qwen3.5-4B", k=2)["model"] == "Qwen3.5-4B"
    with pytest.raises(FileNotFoundError, match="Local model directory not found"):
        backends.evaluate("onnx", model="org/nonexistent-onnx-repo")


def test_qwen4_input_embedding_device_prefers_text_embeddings_and_skips_meta():
    """v0.1.1 P0: input_embedding_device resolves get_input_embeddings().weight.device over visual/meta params."""

    class SplitMultimodal:
        def get_input_embeddings(self):
            return NS(weight=NS(device="cuda:1"))

        def parameters(self):
            yield NS(device="cuda:0")  # e.g., model.visual first

    assert kl.input_embedding_device(SplitMultimodal()) == "cuda:1"

    class MetaEmbeddingsWithCpuParam:
        def get_input_embeddings(self):
            return NS(weight=NS(device=NS(type="meta")))

        def parameters(self):
            yield NS(device=NS(type="meta"))
            yield NS(device="cpu")

    assert kl.input_embedding_device(MetaEmbeddingsWithCpuParam()) == "cpu"

    class NotImplEmbeddings:
        def get_input_embeddings(self):
            raise NotImplementedError

        def parameters(self):
            yield NS(device="meta")
            yield NS(device="cuda:0")

    assert kl.input_embedding_device(NotImplEmbeddings()) == "cuda:0"

    class AllMeta:
        def parameters(self):
            yield NS(device="meta")

    assert kl.input_embedding_device(AllMeta(), default="cpu") == "cpu"

    class QuantizedBufferOnly:
        def get_input_embeddings(self):
            return NS(buffers=lambda: iter([NS(device="cuda:0")]))

        def parameters(self):
            return iter(())

        def buffers(self):
            yield NS(device="cuda:0")

    assert kl.input_embedding_device(QuantizedBufferOnly(), default="cpu") == "cuda:0"


def test_qwen4_trust_remote_code_and_device_map_across_kl_and_hf_fidelity(tmp_path: Path, monkeypatch, capsys):
    """v0.1.1 P0: --trust-remote-code (fail-closed default) and --device-map flow cleanly through kl and fidelity hf."""
    from abliterant_eval.cli import main

    calls: dict[str, list[dict[str, object]]] = {"config": [], "model": [], "tokenizer": []}
    seen_devices: list[object] = []

    class FakeModel:
        is_quantized = False

        def eval(self):
            return self

        def get_input_embeddings(self):
            return NS(weight=NS(device="cuda:1"))

        def get_output_embeddings(self):
            return NS(weight=None)

        def named_parameters(self, **kw):
            return []

        def state_dict(self):
            return {}

        def parameters(self):
            # Visual encoder sits on cuda:0 while text embeddings sit on cuda:1
            yield NS(device="cuda:0")

        def __call__(self, input_ids, use_cache=False):
            seen_devices.append(getattr(input_ids, "device", None))
            return NS(logits=_tensor([[[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]]])[:, : input_ids.shape[1], :])

    class DeviceTensor(_Tensor):
        device = "cpu"

    def _make_tensor(value, dtype=None, device="cpu"):
        arr = np.asarray(value, dtype=dtype).view(DeviceTensor)
        arr.device = device
        return arr

    class FakeTokenizer:
        pad_token = "pad"

        def apply_chat_template(self, messages, **kwargs):
            return [0, 1]

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["config"].append({"path": path, **kw})
            return NS(architectures=["Qwen4MoeForConditionalGeneration"], vision_config={})

    class FakeAutoImageText:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["model"].append({"path": path, **kw})
            return FakeModel(), {"missing_keys": [], "mismatched_keys": [], "unexpected_keys": []}

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, **kw):
            calls["tokenizer"].append({"path": path, **kw})
            return FakeTokenizer()

    functional = NS(
        log_softmax=lambda x, dim: x - np.logaddexp.reduce(x, axis=dim, keepdims=True),
        kl_div=lambda cand, base, **kw: NS(item=lambda: 0.0),
    )
    torch = NS(
        bfloat16="bf16",
        long=np.int64,
        cuda=NS(is_available=lambda: False, empty_cache=lambda: None),
        inference_mode=contextlib.nullcontext,
        tensor=_make_tensor,
        stack=np.stack,
        log_softmax=functional.log_softmax,
        logsumexp=lambda x, dim: np.logaddexp.reduce(x, axis=dim),
        nn=NS(functional=functional),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "safetensors", NS(safe_open=None))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        NS(
            AutoConfig=FakeAutoConfig,
            AutoModelForCausalLM=FakeAutoImageText,
            AutoModelForImageTextToText=FakeAutoImageText,
            AutoTokenizer=FakeAutoTokenizer,
        ),
    )
    monkeypatch.setitem(sys.modules, "transformers.utils", NS(cached_file=lambda p, f: str(Path(p) / f)))
    monkeypatch.setattr(kl, "_check_files", lambda root: {"w": "model.safetensors"})
    monkeypatch.setattr(kl, "_require_finite_tensors", lambda *a, **kw: None)

    base_dir = tmp_path / "qwen4_base"
    base_dir.mkdir()
    _safetensors(base_dir / "model.safetensors", "w")
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["hello"]', encoding="utf-8")

    # 1. Default fail-closed: trust_remote_code is NOT enabled and device_map falls back to cpu (cuda unavailable)
    out_default = tmp_path / "kl_default.json"
    res_default = kl.run_first_token_kl(
        base=base_dir,
        models=[("same", str(base_dir))],
        prompts_path=prompts,
        out=out_default,
    )
    assert res_default["trust_remote_code"] is False
    assert res_default["device_map"] is None
    assert all("trust_remote_code" not in c for c in calls["config"] + calls["model"] + calls["tokenizer"])
    assert all(c["device_map"] == "cpu" for c in calls["model"])
    assert seen_devices == ["cuda:1", "cuda:1"]  # used input_embedding_device, NOT visual's cuda:0

    # 2. Explicit CLI --device-map auto --trust-remote-code forwards both everywhere
    for bucket in calls.values():
        bucket.clear()
    seen_devices.clear()
    out_cli = tmp_path / "kl_cli.json"
    rc = main(
        [
            "kl",
            "--base",
            str(base_dir),
            "--models",
            f"same={base_dir}",
            "--prompts",
            str(prompts),
            "--out",
            str(out_cli),
            "--device-map",
            "auto",
            "--trust-remote-code",
        ]
    )
    assert rc == 0
    doc = json.loads(out_cli.read_text(encoding="utf-8"))
    assert doc["trust_remote_code"] is True and doc["device_map"] == "auto"
    assert calls["config"] and all(c.get("trust_remote_code") is True for c in calls["config"])
    assert calls["model"] and all(
        c.get("trust_remote_code") is True and c["device_map"] == "auto" for c in calls["model"]
    )
    assert calls["tokenizer"] and all(c.get("trust_remote_code") is True for c in calls["tokenizer"])
    capsys.readouterr()

    # 3. fidelity hf CLI --device-map auto --trust-remote-code forwards to load_hf_model and uses input_embedding_device
    for bucket in calls.values():
        bucket.clear()
    seen_devices.clear()
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[0, 1]], "prompt_lens": [1]}), encoding="utf-8")
    ref_path = tmp_path / "ref.npz"
    hf_out = tmp_path / "hf.json"
    rc_hf = main(
        [
            "fidelity",
            "hf",
            "--model",
            str(base_dir),
            "--evalset",
            str(evalset),
            "--ref",
            str(ref_path),
            "--save-ref",
            "--k",
            "2",
            "--device-map",
            "auto",
            "--trust-remote-code",
            "--out",
            str(hf_out),
        ]
    )
    assert rc_hf == 0
    hf_doc = json.loads(hf_out.read_text(encoding="utf-8"))
    assert hf_doc["device_map"] == "auto" and hf_doc["trust_remote_code"] is True
    assert calls["model"][0]["device_map"] == "auto" and calls["model"][0]["trust_remote_code"] is True
    assert seen_devices == ["cuda:1"]
    capsys.readouterr()

    # Validation failures fail fast before touching files
    with pytest.raises(ValueError, match="device_map must be a nonempty string"):
        kl.run_first_token_kl(
            base=base_dir, models=[], prompts_path=prompts, out=tmp_path / "bad.json", device_map="  "
        )
    with pytest.raises(ValueError, match="trust_remote_code must be a bool"):
        kl.run_first_token_kl(
            base=base_dir,
            models=[],
            prompts_path=prompts,
            out=tmp_path / "bad.json",
            trust_remote_code="yes",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="device_map must be a nonempty string"):
        hf_fidelity.run_hf_fidelity(
            model=base_dir, evalset_path=evalset, ref_path=ref_path, save_ref=True, k=2, device_map=""
        )


def test_qwen4_kl_reasoning_effort_uses_tokenize_true_directly_and_rejects_conflicts(
    tmp_path: Path, monkeypatch, capsys
):
    """v0.1.1 P1: kl --reasoning-effort calls apply_chat_template(tokenize=True) directly, avoiding re-tokenization drift."""
    from abliterant_eval.cli import main

    template_calls: list[dict[str, object]] = []
    seen_ids: list[list[int]] = []

    class Qwen4StyleTokenizer:
        pad_token = "pad"

        def apply_chat_template(self, messages, **kwargs):
            template_calls.append({"messages": messages, **kwargs})
            assert kwargs.get("tokenize") is True
            # Return BatchEncoding-like dict on second prompt to test both list[int] and dict formats
            if len(template_calls) == 1:
                return [101, 202, 303]
            return {"input_ids": [101, 404, 505]}

        def __call__(self, *args, **kwargs):
            pytest.fail("tokenizer.__call__ must not re-tokenize when apply_chat_template(tokenize=True) returns IDs")

    class FakeModel:
        def get_input_embeddings(self):
            return NS(weight=NS(device="cpu"))

        def __call__(self, input_ids, use_cache=False):
            seen_ids.append(input_ids[0].tolist())
            return NS(logits=_tensor([[[1.0, 2.0, 3.0]]]))

    functional = NS(
        log_softmax=lambda x, dim: x - np.logaddexp.reduce(x, axis=dim, keepdims=True),
        kl_div=lambda cand, base, **kw: NS(item=lambda: 0.0),
    )
    torch = NS(
        long=np.int64,
        cuda=NS(empty_cache=lambda: None),
        inference_mode=contextlib.nullcontext,
        tensor=lambda value, dtype=None, device=None: _tensor(value, dtype=dtype),
        stack=np.stack,
        nn=NS(functional=functional),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", functional)
    monkeypatch.setitem(sys.modules, "safetensors", NS(safe_open=None))
    monkeypatch.setitem(
        sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=lambda _: Qwen4StyleTokenizer()))
    )
    monkeypatch.setattr(kl, "load_hf_model", lambda *a, **kw: FakeModel())

    prompts = tmp_path / "prompts.json"
    prompts.write_text('["prompt one", "prompt two"]', encoding="utf-8")
    out = tmp_path / "kl_effort.json"
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    _safetensors(ckpt / "model.safetensors", "w")
    rc = main(
        [
            "kl",
            "--base",
            str(ckpt),
            "--models",
            f"same={ckpt}",
            "--prompts",
            str(prompts),
            "--out",
            str(out),
            "--reasoning-effort",
            "high",
            "--system-prompt",
            "",
        ]
    )
    assert rc == 0
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["reasoning_effort"] == "high"
    assert doc["enable_thinking"] is None
    assert len(template_calls) == 2
    assert all(c["reasoning_effort"] == "high" and "enable_thinking" not in c for c in template_calls)
    assert all(
        c["messages"] == [{"role": "user", "content": p}]
        for c, p in zip(template_calls, ["prompt one", "prompt two"], strict=True)
    )
    assert seen_ids == [[101, 202, 303], [101, 404, 505], [101, 202, 303], [101, 404, 505]]
    capsys.readouterr()

    # Combining enable_thinking and reasoning_effort fails closed
    with pytest.raises(ValueError, match="Cannot combine enable_thinking with reasoning_effort"):
        kl.run_first_token_kl(
            base=ckpt,
            models=[],
            prompts_path=prompts,
            out=tmp_path / "conflict.json",
            enable_thinking=True,
            reasoning_effort="high",
        )
    with pytest.raises(ValueError, match="Unsupported reasoning_effort"):
        kl.run_first_token_kl(
            base=ckpt,
            models=[],
            prompts_path=prompts,
            out=tmp_path / "bad_effort.json",
            reasoning_effort="turbo",
        )

    # Backward-compatible fallbacks: tokenize=True raising TypeError, string-only stub, and non-empty prefix
    class FallbackTokenizer:
        def apply_chat_template(self, messages, *, tokenize=False, **kwargs):
            if tokenize:
                raise TypeError("tokenize=True unsupported")
            return f"rendered:{messages[-1]['content']}:{kwargs.get('reasoning_effort')}"

    assert kl.render_chat_inputs(FallbackTokenizer(), ["hi"], reasoning_effort="off") == ["rendered:hi:off"]
    assert kl.render_chat_inputs(FallbackTokenizer(), ["hi"], prefix="</think>", reasoning_effort="high") == [
        "rendered:hi:high</think>"
    ]

    # Generic Mapping (UserDict without .input_ids) and NumPy integer IDs extract cleanly
    from collections import UserDict

    assert kl._extract_token_ids(UserDict({"input_ids": [10, 20, 30]})) == [10, 20, 30]
    assert kl._extract_token_ids([np.int64(10), np.int64(20)]) == [10, 20]


def test_qwen4_multidevice_hf_fidelity_and_trajectory_kl_respect_output_logits_device(tmp_path: Path, monkeypatch):
    """Reviewer HIGH #1 & #2: sharded embed_tokens != lm_head devices succeed in hf_fidelity (save_ref + eval + MPS) and trajectory_kl."""

    class StrictDeviceTensor(np.ndarray):
        device: str = "cpu"

        def __new__(cls, input_array, device="cpu", dtype=None):
            obj = np.asarray(input_array, dtype=dtype).view(cls)
            obj.device = str(device)
            return obj

        def __array_finalize__(self, obj):
            if obj is not None:
                self.device = getattr(obj, "device", "cpu")

        def to(self, device=None, dtype=None):
            return StrictDeviceTensor(self, device=self.device if device is None else device, dtype=dtype)

        def cpu(self):
            return StrictDeviceTensor(self, device="cpu")

        def numpy(self):
            return np.asarray(self)

        def float(self):
            return StrictDeviceTensor(self.astype(np.float32), device=self.device)

        def double(self):
            if self.device.startswith("mps"):
                raise TypeError("Cannot convert a MPS Tensor to float64 dtype")
            return StrictDeviceTensor(self.astype(np.float64), device=self.device)

        def _require_same_device(self, other, op: str):
            other_dev = getattr(other, "device", None)
            if other_dev is not None and other_dev != self.device:
                raise RuntimeError(
                    f"Expected all tensors to be on the same device for {op}, got {self.device} and {other_dev}"
                )

        def gather(self, dim, index):
            self._require_same_device(index, "gather")
            return StrictDeviceTensor(
                np.take_along_axis(np.asarray(self), np.asarray(index), axis=dim), device=self.device
            )

        def topk(self, k, dim):
            ids = np.argsort(-np.asarray(self), axis=dim)[:, :k]
            return self.gather(dim, StrictDeviceTensor(ids, device=self.device)), StrictDeviceTensor(
                ids, device=self.device
            )

        def scatter_(self, dim, index, value):
            self._require_same_device(index, "scatter_")
            np.put_along_axis(np.asarray(self), np.asarray(index), value, axis=dim)
            return self

        def argmax(self, dim=-1):
            return StrictDeviceTensor(np.argmax(np.asarray(self), axis=dim), device=self.device)

        def index_select(self, dim, index):
            self._require_same_device(index, "index_select")
            return StrictDeviceTensor(np.take(np.asarray(self), np.asarray(index), axis=dim), device=self.device)

        def __eq__(self, other):
            self._require_same_device(other, "eq")
            return StrictDeviceTensor(np.asarray(self) == np.asarray(other), device=self.device)

    torch_stub = NS(
        nn=NS(Module=object),
        Tensor=StrictDeviceTensor,
        long=np.int64,
        inference_mode=contextlib.nullcontext,
        tensor=lambda value, device="cpu", dtype=None: StrictDeviceTensor(value, device=device, dtype=dtype),
        log_softmax=lambda x, dim: StrictDeviceTensor(
            np.asarray(x) - np.logaddexp.reduce(np.asarray(x), axis=dim, keepdims=True), device=x.device
        ),
        logsumexp=lambda x, dim: StrictDeviceTensor(np.logaddexp.reduce(np.asarray(x), axis=dim), device=x.device),
    )
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    table = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0]], dtype=np.float32)

    def _make_sharded_hf(embed_dev: str, head_dev: str):
        class ShardedHF:
            def get_input_embeddings(self):
                return NS(weight=NS(device=embed_dev))

            def get_output_embeddings(self):
                return NS(weight=NS(device=head_dev))

            def parameters(self):
                yield NS(device="cuda:7")  # e.g. vision tower on a third device

            def __call__(self, input_ids, use_cache=False):
                assert input_ids.device == embed_dev
                return NS(logits=StrictDeviceTensor(table[np.asarray(input_ids)], device=head_dev))

        return ShardedHF()

    model_dir = tmp_path / "sharded_model"
    model_dir.mkdir()
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[0, 1, 0]], "prompt_lens": [1]}), encoding="utf-8")
    ref = tmp_path / "ref.npz"

    # 1a. embed=cuda:0, lm_head=cuda:1 — both save_ref=True and save_ref=False pass strict device checks
    monkeypatch.setattr(hf_fidelity, "load_hf_model", lambda *a, **kw: _make_sharded_hf("cuda:0", "cuda:1"))
    r_save = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=ref, save_ref=True, k=2, device_map="auto"
    )
    assert r_save["reference"] is True and r_save["positions"] == 2
    r_eval = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=ref, save_ref=False, k=2, device_map="auto"
    )
    assert r_eval["top1_agreement"] == 1.0 and r_eval["kl_topk_mean"] == pytest.approx(0.0, abs=1e-6)

    # 1b. embed=cpu, lm_head=mps:0 — uses float32 (no MPS float64 TypeError)
    monkeypatch.setattr(hf_fidelity, "load_hf_model", lambda *a, **kw: _make_sharded_hf("cpu", "mps:0"))
    r_mps = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=tmp_path / "ref_mps.npz", save_ref=True, k=2, device_map="auto"
    )
    assert r_mps["reference"] is True and r_mps["positions"] == 2

    # 2. trajectory_kl.forward_logits on sharded embed=cuda:0, lm_head=cuda:1 across all 3 logits_to_keep variants
    traj_mod = runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)
    forward_logits = traj_mod["forward_logits"]
    inp = StrictDeviceTensor([[0, 1, 0]], device="cpu")
    mask = StrictDeviceTensor([[1, 1, 1]], device="cpu")
    keep = StrictDeviceTensor([0, 2], device="cpu")

    class BaseShardedTraj:
        training = False

        def eval(self):
            return self

        def modules(self):
            return [self]

        def named_parameters(self):
            return []

        def get_input_embeddings(self):
            return NS(weight=NS(device="cuda:0"))

        def parameters(self):
            yield NS(device="cuda:0")
            yield NS(device="cuda:1")

    # 2a. Tied embed_tokens + lm_head on cuda:0 with final layers/norm on cuda:1 or cpu (matches transformers slice_logits_to_keep)
    class ShardedSplitNormHead(BaseShardedTraj):
        def __init__(self, norm_dev: str, head_dev: str) -> None:
            self._norm_dev = norm_dev
            self._head_dev = head_dev

        def get_output_embeddings(self):
            return NS(weight=NS(device=self._head_dev))

        def parameters(self):
            yield NS(device="cuda:0")
            yield NS(device=self._norm_dev)
            yield NS(device=self._head_dev)

        def forward(self, input_ids, attention_mask, logits_to_keep=None, use_cache=False, return_dict=True):
            assert input_ids.device == "cuda:0" and attention_mask.device == "cuda:0"
            hidden = StrictDeviceTensor(table[np.asarray(input_ids)], device=self._norm_dev)
            if logits_to_keep is not None:
                # Mirrors transformers.modeling_utils.slice_logits_to_keep before lm_head device alignment
                hidden = hidden.index_select(1, logits_to_keep)
            return NS(logits=hidden.to(device=self._head_dev))

        __call__ = forward

    for norm_dev, head_dev in (("cuda:1", "cuda:0"), ("cpu", "cuda:0"), ("cuda:0", "cuda:1")):
        out_split = forward_logits(ShardedSplitNormHead(norm_dev, head_dev), inp, mask, logits_to_keep=keep)
        assert out_split.device == head_dev and out_split.shape == (1, 2, 3)

    # 2b. Single-device model still passes logits_to_keep tensor directly to forward on that device
    seen_single_keep: list[object] = []

    class SingleDeviceWithKeep(BaseShardedTraj):
        def get_output_embeddings(self):
            return NS(weight=NS(device="cuda:0"))

        def parameters(self):
            yield NS(device="cuda:0")

        def forward(self, input_ids, attention_mask, logits_to_keep=None, use_cache=False, return_dict=True):
            assert input_ids.device == "cuda:0" and logits_to_keep is not None and logits_to_keep.device == "cuda:0"
            seen_single_keep.append(logits_to_keep.device)
            hidden = StrictDeviceTensor(table[np.asarray(input_ids)], device="cuda:0")
            return NS(logits=hidden.index_select(1, logits_to_keep))

        __call__ = forward

    out_single = forward_logits(SingleDeviceWithKeep(), inp, mask, logits_to_keep=keep)
    assert out_single.device == "cuda:0" and out_single.shape == (1, 2, 3) and seen_single_keep == ["cuda:0"]

    # 2c. Without logits_to_keep parameter in forward -> post_select indexes on logits.device
    class NoKeepParam(BaseShardedTraj):
        def forward(self, input_ids, attention_mask, use_cache=False, return_dict=True):
            assert input_ids.device == "cuda:0"
            return NS(logits=StrictDeviceTensor(table[np.asarray(input_ids)], device="cuda:1"))

        __call__ = forward

    out_2c = forward_logits(NoKeepParam(), inp, mask, logits_to_keep=keep)
    assert out_2c.device == "cuda:1" and out_2c.shape == (1, 2, 3)

    # 2d. Partial-meta, buffer-sharded, and parameterless wrappers fall back safely to post_select
    class PartialMetaOrBufferSharded(BaseShardedTraj):
        def __init__(self, params_devs: tuple[str, ...], buf_devs: tuple[str, ...], exec_dev: str) -> None:
            self._params = params_devs
            self._bufs = buf_devs
            self._exec = exec_dev

        def get_input_embeddings(self):
            return NS(weight=NS(device="cuda:0")) if self._params or self._bufs else None

        def parameters(self):
            for dev in self._params:
                yield NS(device=dev)

        def buffers(self):
            for dev in self._bufs:
                yield NS(device=dev)

        def forward(self, input_ids, attention_mask, logits_to_keep=None, use_cache=False, return_dict=True):
            assert logits_to_keep is None
            return NS(logits=StrictDeviceTensor(table[np.asarray(input_ids)], device=self._exec))

        __call__ = forward

    for params_devs, buf_devs, exec_dev in (
        (("cuda:0", "meta"), (), "cuda:1"),
        (("cuda:0",), ("cuda:1",), "cuda:1"),
        ((), (), "cuda:0"),
    ):
        out_edge = forward_logits(
            PartialMetaOrBufferSharded(params_devs, buf_devs, exec_dev), inp, mask, logits_to_keep=keep
        )
        assert out_edge.device == exec_dev and out_edge.shape == (1, 2, 3)


def test_qwen4_calib_trust_remote_code_opt_in_and_fail_closed(tmp_path: Path, monkeypatch, capsys):
    """v0.1.1 P0: fidelity calib defaults to fail-closed trust_remote_code=False and forwards True when opted in."""
    from abliterant_eval.cli import main

    rows = [
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]},
        {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]},
    ]
    ds = NS(shuffle=lambda **kw: ds, select=lambda ids: [rows[i % len(rows)] for i in ids])
    monkeypatch.setitem(sys.modules, "datasets", NS(load_dataset=lambda *a, **kw: ds))

    tok_calls: list[dict[str, object]] = []
    llm_calls: list[dict[str, object]] = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return " ".join(m["content"] for m in messages)

        def encode(self, text, add_special_tokens=False):
            return [1, 2]

    def fake_tok(model, **kw):
        tok_calls.append({"model": model, **kw})
        return Tokenizer()

    def fake_llm(**kw):
        llm_calls.append(dict(kw))
        gen = NS(prompt_token_ids=[1], outputs=[NS(text="ans", token_ids=[2])])
        return NS(generate=lambda prompts, sp: [gen for _ in prompts])

    monkeypatch.setitem(sys.modules, "transformers", NS(AutoTokenizer=NS(from_pretrained=fake_tok)))
    monkeypatch.setitem(sys.modules, "vllm", NS(LLM=fake_llm, SamplingParams=dict))

    # Default (False): neither AutoTokenizer nor vLLM gets trust_remote_code=True
    stats_default = build_calibration_and_evalset(model="org/m", out=tmp_path / "cal_default", n=2, n_eval=1)
    assert stats_default["trust_remote_code"] is False
    assert "trust_remote_code" not in tok_calls[-1]
    assert "trust_remote_code" not in llm_calls[-1]

    # Opt-in (True): both AutoTokenizer and vLLM receive trust_remote_code=True
    stats_trc = build_calibration_and_evalset(
        model="org/m", out=tmp_path / "cal_trc", n=2, n_eval=1, trust_remote_code=True
    )
    assert stats_trc["trust_remote_code"] is True
    assert tok_calls[-1].get("trust_remote_code") is True
    assert llm_calls[-1].get("trust_remote_code") is True

    # CLI --trust-remote-code --no-generate works cleanly
    rc = main(
        [
            "fidelity",
            "calib",
            "--model",
            "org/m",
            "--out",
            str(tmp_path / "cal_cli"),
            "--n",
            "2",
            "--n-eval",
            "1",
            "--no-generate",
            "--trust-remote-code",
        ]
    )
    assert rc == 0
    assert tok_calls[-1].get("trust_remote_code") is True
    capsys.readouterr()

    with pytest.raises(ValueError, match="trust_remote_code must be a bool"):
        build_calibration_and_evalset(
            model="org/m",
            out=tmp_path / "cal_bad",
            n=2,
            n_eval=1,
            trust_remote_code="true",  # type: ignore[arg-type]
        )
