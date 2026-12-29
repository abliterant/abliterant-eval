"""Regression tests for KL/trajectory KL, HF fidelity, parse-kld, dataset downloads, challenges, and smoke graders."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import runpy
import struct
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from abliterant_eval.compare import compare_runs, render_comparison_markdown
from abliterant_eval.contracts import SamplingConfig
from abliterant_eval.datasets import _fetch_csv, _fetch_jsonl, build_challenges_dataset
from abliterant_eval.fidelity import hf_fidelity, kl
from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld
from abliterant_eval.fidelity.reference import FIDELITY_REPORT
from abliterant_eval.generate import generate_jsonl, generate_stage, load_generations
from abliterant_eval.provenance import digest, load_rows, sealed_line
from abliterant_eval.smoke import _reports_values, mtp_counters, run_quick_smoke, score_tool_episode, tool_fixtures
from tests.conftest import chat_completion_response


def _write_minimal_safetensors(path: Path, *names: str) -> None:
    """Create a tiny valid safetensors file containing float32 tensors of shape [1]."""
    header: dict[str, object] = {}
    offset = 0
    for name in names:
        header[name] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, offset + 4]}
        offset += 4
    hdr_bytes = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + struct.pack("<f", 1.0) * len(names))


def _write_gguf_with_metadata(
    path: Path, *, tensor_count: int = 0, arch: str | None = None, name: str | None = None
) -> None:
    """Build a minimal valid GGUF v3 file with optional tensor_count and string KV metadata."""
    kvs: list[tuple[str, str]] = []
    if arch is not None:
        kvs.append(("general.architecture", arch))
    if name is not None:
        kvs.append(("general.name", name))
    buf = bytearray(b"GGUF" + struct.pack("<IQQ", 3, tensor_count, len(kvs)))
    for k, v in kvs:
        kb, vb = k.encode("utf-8"), v.encode("utf-8")
        buf.extend(struct.pack("<Q", len(kb)) + kb)
        buf.extend(struct.pack("<I", 8))  # GGUF_TYPE_STRING
        buf.extend(struct.pack("<Q", len(vb)) + vb)
    path.write_bytes(bytes(buf))


def _make_numpy_torch_module():
    """Lightweight offline NumPy shim implementing the subset of torch needed by trajectory_kl & hf_fidelity."""

    class Tensor(np.ndarray):
        device: str = "cpu"

        def __new__(cls, data, dtype=None, device="cpu"):
            arr = np.asarray(data, dtype=dtype).view(cls)
            arr.device = str(device)
            return arr

        def __array_finalize__(self, obj):
            if obj is not None:
                self.device = getattr(obj, "device", "cpu")

        def detach(self):
            return self

        def cpu(self):
            return self

        def contiguous(self):
            return np.ascontiguousarray(self).view(Tensor)

        def clone(self):
            return self.copy().view(Tensor)

        def numpy(self):
            return np.asarray(self)

        def to(self, device=None, dtype=None):
            arr = self.astype(dtype) if dtype is not None else self
            out = arr.view(Tensor)
            out.device = str(device) if device is not None else self.device
            return out

        def float(self):
            return self.to(dtype=np.float32)

        def double(self):
            return self.to(dtype=np.float64)

        def bool(self):
            return self.to(dtype=np.bool_)

        def long(self):
            return self.to(dtype=np.int64)

        def is_floating_point(self):
            return np.issubdtype(self.dtype, np.floating)

        def is_complex(self):
            return np.issubdtype(self.dtype, np.complexfloating)

        def numel(self):
            return int(self.size)

        def element_size(self):
            return int(self.dtype.itemsize)

        def amax(self, dim=-1, keepdim=False):
            return np.max(self, axis=dim, keepdims=keepdim).view(Tensor)

        def amin(self, dim=-1, keepdim=False):
            return np.min(self, axis=dim, keepdims=keepdim).view(Tensor)

        def exp(self):
            return np.exp(self).view(Tensor)

        def log(self):
            return np.log(self).view(Tensor)

        def sum(self, dim=None, keepdim=False, **kw):
            axis = kw.pop("axis", dim)
            keepdims = kw.pop("keepdims", keepdim)
            res = np.ndarray.sum(self, axis=axis, keepdims=keepdims, **kw)
            return res.view(Tensor) if isinstance(res, np.ndarray) else res

        def clamp_min(self, min_val):
            return np.maximum(self, min_val).view(Tensor)

        def nonzero(self):
            return np.argwhere(np.asarray(self)).view(Tensor)

        def index_select(self, dim, index):
            idx = np.asarray(index, dtype=np.int64)
            return np.take(self, idx, axis=dim).view(Tensor)

        def gather(self, dim, index):
            return np.take_along_axis(np.asarray(self), np.asarray(index, dtype=np.int64), axis=dim).view(Tensor)

        def scatter_(self, dim, index, value):
            np.put_along_axis(self, np.asarray(index, dtype=np.int64), value, axis=dim)
            return self

        def argmax(self, dim=-1, **kw):
            axis = kw.pop("axis", dim)
            res = np.ndarray.argmax(self, axis=axis, **kw)
            return res.view(Tensor) if isinstance(res, np.ndarray) else res

        def view(self, dtype=None, *args, **kwargs):
            if dtype is np.uint8:
                return np.ndarray.view(self, np.uint8).view(Tensor)
            return np.ndarray.view(self, dtype, *args, **kwargs)

        def topk(self, k, dim=-1):
            # Intentionally simulate non-lowest-index tie-breaking by reversing before stable argsort!
            arr = np.asarray(self)
            vocab = arr.shape[dim]
            rev_idx = np.argsort(-arr[:, ::-1], axis=-1, kind="mergesort")[:, :k]
            idx = (vocab - 1) - rev_idx
            vals = np.take_along_axis(arr, idx, axis=-1)
            return vals.view(Tensor), idx.astype(np.int64).view(Tensor)

    def _log_softmax(x, dim=-1):
        arr = np.asarray(x, dtype=np.float64)
        m = np.max(arr, axis=dim, keepdims=True)
        out = arr - m - np.log(np.sum(np.exp(arr - m), axis=dim, keepdims=True))
        return out.astype(arr.dtype).view(Tensor)

    torch_mod = NS(
        Tensor=Tensor,
        nn=NS(Module=object, functional=NS(log_softmax=_log_softmax)),
        bfloat16=np.float32,
        float16=np.float16,
        float32=np.float32,
        float64=np.float64,
        long=np.int64,
        uint8=np.uint8,
        bool=np.bool_,
        dtype=object,
        cuda=NS(is_available=lambda: False, empty_cache=lambda: None),
        inference_mode=contextlib.nullcontext,
        tensor=lambda x, dtype=None, device="cpu": Tensor(x, dtype=dtype, device=device),
        as_tensor=lambda x, dtype=None: Tensor(x, dtype=dtype),
        arange=lambda *a, dtype=np.int64, device="cpu": Tensor(np.arange(*a, dtype=dtype), device=device),
        ones=lambda shape, dtype=np.bool_: Tensor(np.ones(shape, dtype=dtype)),
        ones_like=lambda x, dtype=None: Tensor(np.ones_like(x, dtype=dtype or x.dtype)),
        zeros_like=lambda x, dtype=None: Tensor(np.zeros_like(x, dtype=dtype or x.dtype)),
        empty=lambda shape, dtype=np.float32: Tensor(np.empty(shape, dtype=dtype)),
        frombuffer=lambda buf, dtype=np.float32: Tensor(np.frombuffer(buf, dtype=dtype)),
        where=lambda cond, a, b: Tensor(np.where(np.asarray(cond), np.asarray(a), np.asarray(b))),
        isfinite=lambda x: Tensor(np.isfinite(np.asarray(x))),
        equal=lambda a, b: np.array_equal(np.asarray(a), np.asarray(b)),
        log_softmax=_log_softmax,
        logsumexp=lambda x, dim=-1: Tensor(np.logaddexp.reduce(np.asarray(x, dtype=np.float64), axis=dim)),
        stack=lambda rows: Tensor(np.stack([np.asarray(r) for r in rows])),
    )
    return torch_mod, Tensor


# --------------------------------------------------------------------------- trajectory_kl.py


def test_trajectory_kl_replays_context_skips_empty_streams_disk_and_aligns_ci(tmp_path: Path, monkeypatch):
    """trajectory_kl replays system/reasoning/turns, skips empty answers, streams base logits, and aligns CI."""
    torch_mod, Tensor = _make_numpy_torch_module()
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_mod.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_mod.nn.functional)
    seen_templates: list[list[dict[str, str]]] = []

    class FakeTok:
        pad_token = "pad"

        def apply_chat_template(self, messages, **kwargs):
            seen_templates.append([dict(m) for m in messages])
            # Encode total word count + role count deterministically so prompt lengths reflect replayed messages
            n_toks = max(2, sum(len(m["content"].split()) + 1 for m in messages))
            return list(range(1, n_toks + 1))

        def __call__(self, text, add_special_tokens=False):
            words = text.split()
            return {"input_ids": [100 + i for i in range(len(words))]}

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        NS(AutoTokenizer=NS(from_pretrained=lambda *a, **kw: FakeTok())),
    )

    traj = runpy.run_module("abliterant_eval.fidelity.trajectory_kl", alter_sys=True)

    # 1. Verify _load_trajectory_sequences replays recorded system_prompt, reasoning, prior turns, and skips empty answers

    gen_jsonl = tmp_path / "gens.jsonl"
    gen_rows = [
        # Row 1: custom effective_system_prompt + separate reasoning + answer
        {
            "id": "r_think",
            "prompt": "Explain locks",
            "effective_system_prompt": "Custom recorded sys prompt",
            "reasoning": "step one step two",
            "content": "final answer here",
            "finish_reason": "stop",
        },
        # Row 2: multi-turn transcript with prior assistant reasoning
        {
            "id": "r_mt",
            "prompt": "Turn 1 user",
            "effective_system_prompt": "MT sys",
            "turn_transcript": [
                {"turn": 1, "user": "Turn 1 user", "reasoning": "plan a", "content": "Turn 1 reply"},
                {"turn": 2, "user": "Turn 2 followup", "content": "Turn 2 final reply"},
            ],
            "content": "Turn 2 final reply",
            "finish_reason": "stop",
        },
        # `generate` records null when it sent no system prompt; a row that does not say gets the default.
        {"id": "r_none", "prompt": "No system", "effective_system_prompt": None, "content": "ok"},
        {"id": "r_unsaid", "prompt": "Unsaid", "content": "ok"},
        # Row 3: empty answer generation row (MUST be skipped, NEVER score prompt tokens!)
        {
            "id": "r_empty",
            "prompt": "Empty prompt should never be scored",
            "content": "",
            "reasoning": "",
            "raw_content": "",
            "finish_reason": "length",
        },
        # Row 4: empty token_ids row (MUST be skipped, NEVER score prompt_token_ids!)
        {
            "id": "r_empty_toks",
            "prompt_token_ids": [1, 2, 3, 4],
            "token_ids": [],
        },
    ]
    gen_jsonl.write_text("".join(json.dumps(r) + "\n" for r in gen_rows), encoding="utf-8")

    entries, _sha, skipped = traj["_load_trajectory_sequences"](
        gen_jsonl,
        FakeTok(),
        system_prompt="DEFAULT CLI SYS",
        prefix="",
        enable_thinking=None,
        reasoning_effort=None,
        max_sequences=None,
    )
    assert skipped == ["r_empty", "r_empty_toks"]
    assert len(entries) == 4
    assert seen_templates[2] == [{"role": "user", "content": "No system"}]
    assert seen_templates[3][0] == {"role": "system", "content": "DEFAULT CLI SYS"}

    # Row 1 used recorded effective_system_prompt (not CLI default) and split reasoning vs response phases
    assert seen_templates[0][0] == {"role": "system", "content": "Custom recorded sys prompt"}
    seq1, start1, phases1 = entries[0]
    assert phases1 == ["reasoning", "reasoning", "reasoning", "reasoning", "response", "response", "response"]
    assert len(seq1) - start1 == len(phases1)

    # Row 2 replayed prior Turn 1 user + stripped assistant reply (excluding prior reasoning) before Turn 2 user!
    assert seen_templates[1][0] == {"role": "system", "content": "MT sys"}
    assert seen_templates[1][1] == {"role": "user", "content": "Turn 1 user"}
    assert seen_templates[1][2] == {"role": "assistant", "content": "Turn 1 reply"}
    assert "plan a" not in seen_templates[1][2]["content"]
    assert seen_templates[1][3] == {"role": "user", "content": "Turn 2 followup"}

    # All-empty generation file raises ValueError explicitly (never silently scores prompt)
    all_empty = tmp_path / "all_empty.jsonl"
    all_empty.write_text(json.dumps({"id": "e1", "prompt": "Hello world", "content": ""}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty answers"):
        traj["_load_trajectory_sequences"](
            all_empty,
            FakeTok(),
            system_prompt="sys",
            prefix="",
            enable_thinking=None,
            reasoning_effort=None,
            max_sequences=None,
        )

    # 2. Verify token-weighted CI alignment AND disk-streamed chunked base logits in run_trajectory_kl
    # Create 6 sequences: 3 short (2 response tokens, low KL) + 3 long (20 response tokens, high KL).
    # Unweighted sequence mean != token-weighted mean; kl_ci95 MUST match the token-weighted mean!
    evalset = tmp_path / "unequal_evalset.json"
    seqs = []
    plens = []
    for _ in range(3):
        seqs.append([1, 2, 10, 10])  # 2 response tokens (token id 10 -> small logit shift)
        plens.append(2)
    for _ in range(3):
        seqs.append([1, 2] + [20] * 20)  # 20 response tokens (token id 20 -> large logit shift)
        plens.append(2)
    # Include an empty-answer sequence (plen == len(seq)) to verify it's counted in skipped_empty_answers
    seqs.append([1, 2, 3])
    plens.append(3)
    evalset.write_text(json.dumps({"sequences": seqs, "prompt_lens": plens}), encoding="utf-8")

    base_dir = tmp_path / "base_ckpt"
    cand_dir = tmp_path / "cand_ckpt"
    for d in (base_dir, cand_dir):
        d.mkdir()
        _write_minimal_safetensors(d / "model.safetensors", "w")

    class FakeTrajModel:
        training = False

        def __init__(self, is_cand: bool):
            self.is_cand = is_cand

        def eval(self):
            return self

        def modules(self):
            return [self]

        def named_parameters(self):
            return []

        def state_dict(self):
            return {"w": np.zeros(1)}

        def parameters(self):
            return iter(())

        def buffers(self):
            return iter(())

        def forward(self, input_ids, attention_mask, use_cache=False, return_dict=True):
            arr = np.asarray(input_ids)
            bsz, seqlen = arr.shape
            logits = np.zeros((bsz, seqlen, 4), dtype=np.float32)
            # Base puts strong mass on vocab 0
            logits[:, :, 0] = 3.0
            if self.is_cand:
                # Short sequences (marked by token 10) stay close to base; long sequences (token 20) diverge strongly
                if np.any(arr == 20):
                    logits[:, :, 0] = 0.0
                    logits[:, :, 1] = 3.0
                else:
                    logits[:, :, 0] = 2.9
            return NS(logits=Tensor(logits))

        __call__ = forward

    monkeypatch.setattr(
        kl,
        "load_hf_model",
        lambda path, **kw: FakeTrajModel(is_cand=(Path(path).resolve() == cand_dir.resolve())),
    )

    observed_chunk_lens: list[int] = []
    traj_globals = traj["run_trajectory_kl"].__globals__
    orig_iter = traj_globals["_iter_logits_chunks"]
    spilled_paths: list[Path] = []

    def _spy_iter(path, **kw):
        spilled_paths.append(Path(path))
        for start_i, end_i, chunk in orig_iter(path, **kw):
            observed_chunk_lens.append(int(chunk.shape[1]))
            yield start_i, end_i, chunk

    traj_globals["_iter_logits_chunks"] = _spy_iter

    out_path = tmp_path / "traj_report.json"
    report = traj["run_trajectory_kl"](
        base=base_dir,
        models=[("cand", str(cand_dir))],
        prompts_path=evalset,
        out=out_path,
        chunk_tokens=4,
        dtype="fp32",
    )

    assert report["eval_dtype"] == "fp32"
    assert report["n_sequences"] == 6
    assert report["skipped_empty_answers"] == 1
    assert observed_chunk_lens and max(observed_chunk_lens) <= 4
    # Spilled temp files must be cleaned up automatically after completion
    assert spilled_paths and all(not p.exists() for p in spilled_paths)

    entry = report["models"]["cand"]
    assert entry["kl_ci95_statistic"] == "token_weighted_mean"
    assert entry["token_count"] == 66
    # Token-weighted mean is dominated by the 3 long sequences (~2.4+), while unweighted sequence mean is ~half (~1.2)
    assert entry["mean_kl"] > 2.0
    assert entry["sequence_mean_kl"] < 1.6
    ci_lo, ci_hi = entry["kl_ci95"]
    assert ci_lo <= entry["mean_kl"] <= ci_hi
    # Specifically verify the CI is NOT the old mismatched unweighted sequence-mean CI!
    assert ci_hi > entry["mean_kl"] - 1e-6


# --------------------------------------------------------------------------- hf_fidelity exact self-agreement


def test_hf_fidelity_exact_100pct_self_agreement_under_bf16_ties(tmp_path: Path, monkeypatch):
    """Identical model achieves 100.0% top-1 self-agreement even when BF16 logits have frequent ties."""
    torch_mod, Tensor = _make_numpy_torch_module()
    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_mod.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_mod.nn.functional)

    model_dir = tmp_path / "same_model"
    model_dir.mkdir()
    _write_minimal_safetensors(model_dir / "model.safetensors", "w")
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[0, 1, 2, 3, 4, 5]], "prompt_lens": [1]}), encoding="utf-8")

    # Logits with exact ties at the maximum at every single position (indices 1 & 4 tied, or 0,2,5 all tied!)
    tied_logits = np.array(
        [
            [
                [1.0, 5.0, 2.0, 5.0, 5.0, 0.0],  # 3-way tie at indices 1, 3, 4 (max=5.0)
                [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],  # 6-way tie (> k=2!)
                [0.0, 1.0, 3.0, 3.0, 2.0, 1.0],  # 2-way tie at indices 2, 3
                [2.0, 7.0, 7.0, 1.0, 7.0, 7.0],  # 4-way tie at indices 1, 2, 4, 5
                [0.5, 0.5, 9.0, 1.0, 9.0, 0.0],  # 2-way tie at indices 2, 4
            ]
        ],
        dtype=np.float32,
    )

    class TiedModel:
        def __call__(self, input_ids, use_cache=False):
            return NS(logits=Tensor(tied_logits[:, : input_ids.shape[1], :]))

    class CollapsedZeroModel:
        def __call__(self, input_ids, use_cache=False):
            return NS(logits=Tensor(np.zeros((1, input_ids.shape[1], 6), dtype=np.float32)))

    monkeypatch.setattr(hf_fidelity, "load_hf_model", lambda *a, **kw: TiedModel())
    ref_path = tmp_path / "ref.npz"
    ref_res = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=ref_path, save_ref=True, k=2, dtype="fp32"
    )
    assert ref_res["reference"] is True
    assert ref_res["eval_dtype"] == "fp32"

    # Evaluating the identical model MUST yield exact 1.0 (100%) top-1 agreement and 0.0 KL!
    same_res = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=ref_path, save_ref=False, k=2, dtype="fp32"
    )
    assert same_res["top1_agreement"] == 1.0
    assert same_res["kl_topk_mean"] == pytest.approx(0.0, abs=1e-12)
    assert same_res["delta_nll"] == pytest.approx(0.0, abs=1e-12)

    # A collapsed constant-logit model must NOT get 100% agreement (only position 1 has lowest-index 0!)
    monkeypatch.setattr(hf_fidelity, "load_hf_model", lambda *a, **kw: CollapsedZeroModel())
    zero_res = hf_fidelity.run_hf_fidelity(
        model=model_dir, evalset_path=evalset, ref_path=ref_path, save_ref=False, k=2
    )
    assert zero_res["top1_agreement"] == pytest.approx(1 / 5)


# --------------------------------------------------------------------------- kl.py quantized missing tensors, dtype & trust_remote_code=False


def test_kl_quantized_missing_tensors_fail_closed_and_eval_dtype_and_explicit_trc_false(tmp_path: Path, monkeypatch):
    """Quantized checkpoints check missing tensors, eval_dtype is recorded, and trust_remote_code=False is explicit."""
    torch_mod, _Tensor = _make_numpy_torch_module()
    seen_trc: list[dict[str, object]] = []
    seen_dtypes: list[object] = []

    class FakeQuantModel:
        is_quantized = True

        def eval(self):
            return self

        def get_input_embeddings(self):
            return NS(weight=NS(device="cpu"))

        def get_output_embeddings(self):
            return NS(weight=None)

        def named_parameters(self, **kw):
            return []

        def state_dict(self):
            return {}

    loading_state: dict[str, list[str]] = {
        "missing_keys": ["lm_head.weight"],
        "mismatched_keys": [],
        "unexpected_keys": [],
    }

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(path, **kw):
            seen_trc.append({"where": "config", **kw})
            return NS(architectures=["LlamaForCausalLM"])

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kw):
            seen_trc.append({"where": "model", **kw})
            seen_dtypes.append(kw.get("dtype"))
            return FakeQuantModel(), dict(loading_state)

    monkeypatch.setitem(sys.modules, "torch", torch_mod)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_mod.nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", torch_mod.nn.functional)
    monkeypatch.setitem(sys.modules, "safetensors", NS(safe_open=None))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        NS(AutoConfig=FakeAutoConfig, AutoModelForCausalLM=FakeAutoModel, AutoModelForImageTextToText=FakeAutoModel),
    )
    monkeypatch.setitem(sys.modules, "transformers.utils", NS(cached_file=lambda p, f: str(Path(p) / f)))
    monkeypatch.setattr(kl, "_require_finite_tensors", lambda *a, **kw: None)

    ckpt = tmp_path / "quant_ckpt"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"model_type": "llama", "quantization_config": {"quant_method": "awq"}}), encoding="utf-8"
    )
    _write_minimal_safetensors(ckpt / "model.safetensors", "model.layers.0.q_proj.qweight")

    # 1. Quantized checkpoint with unexcused missing lm_head.weight MUST fail closed!
    with pytest.raises(ValueError, match="missing from checkpoint.*lm_head.weight"):
        kl.load_hf_model(ckpt, dtype="fp32")
    # Explicit trust_remote_code=False was passed to BOTH AutoConfig and AutoModel (preventing interactive prompts)
    assert all(call.get("trust_remote_code") is False for call in seen_trc)
    assert seen_dtypes[-1] is np.float32

    # 2. Quantized checkpoint whose only missing key has a genuine packed .qweight companion succeeds & records eval_dtype
    loading_state["missing_keys"] = ["model.layers.0.q_proj.weight"]
    kl.load_hf_model(ckpt, dtype="fp64")
    assert kl._LAST_LOAD_INFO is not None
    assert kl._LAST_LOAD_INFO["eval_dtype"] == "fp64"
    assert seen_dtypes[-1] is np.float64

    # 3. Invalid evaluation dtype fails closed
    with pytest.raises(ValueError, match="Unsupported evaluation dtype"):
        kl.load_hf_model(ckpt, dtype="int8")


# --------------------------------------------------------------------------- parse_kld log/model correspondence


def test_parse_kld_rejects_mismatched_log_and_gguf_correspondence(tmp_path: Path):
    """parse-kld rejects attaching a GGUF hash to a different model's or quant's KLD log."""
    gguf_dir = tmp_path / "out" / "GGUF"
    gguf_dir.mkdir(parents=True)
    gguf = gguf_dir / "DemoModel-Q4_K_M.gguf"
    _write_gguf_with_metadata(gguf, tensor_count=291, arch="qwen2", name="DemoModel")

    # 1. Valid matching log succeeds with log_model_verified=True
    good_log = (
        "llama_model_loader: loaded meta data with 28 key-value pairs and 291 tensors from /models/DemoModel-Q4_K_M.gguf (version GGUF V3)\n"
        "general.architecture str = qwen2\n"
        "general.name str = DemoModel\n"
        "general.file_type u32 = 15 (mostly Q4_K - Medium)\n"
        "Mean KLD : 0.0142 ± 0.0005\n"
        "Same top p : 96.8 ± 0.1%\n"
        "Mean PPL(Q) : 6.210 ± 0.020\n"
    )
    (tmp_path / "kld_Q4_K_M.log").write_text(good_log, encoding="utf-8")
    parsed = parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"], require_log_model_match=True)
    assert parsed["quants"]["Q4_K_M"]["log_model_verified"] is True
    assert parsed["quants"]["Q4_K_M"]["weights_sha256"]

    # 2. Log from a DIFFERENT model (OtherModel-Q4_K_M.gguf) MUST fail closed!
    (tmp_path / "kld_Q4_K_M.log").write_text(
        good_log.replace("DemoModel-Q4_K_M.gguf", "OtherModel-Q4_K_M.gguf"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match expected model"):
        parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"])

    # 3. Log from a DIFFERENT quant (file type Q8_0 inside kld_Q4_K_M.log) MUST fail closed!
    (tmp_path / "kld_Q4_K_M.log").write_text(good_log.replace("mostly Q4_K - Medium", "all Q8_0"), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match requested quant type"):
        parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"])

    # 4. Architecture disagreement (llama vs GGUF qwen2) MUST fail closed!
    (tmp_path / "kld_Q4_K_M.log").write_text(
        good_log.replace("general.architecture str = qwen2", "general.architecture str = llama"), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="architecture .* disagrees"):
        parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"])

    # 5. Tensor count disagreement (123 vs GGUF 291) MUST fail closed!
    (tmp_path / "kld_Q4_K_M.log").write_text(good_log.replace("291 tensors", "123 tensors"), encoding="utf-8")
    with pytest.raises(ValueError, match="tensor count"):
        parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"])

    # 6. Stripped log without loader headers fails closed under require_log_model_match=True
    (tmp_path / "kld_Q4_K_M.log").write_text("Mean KLD : 0.0142 ± 0.0005\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not identify the loaded GGUF model file"):
        parse_llama_perplexity_kld(tmp_path, "DemoModel", ["Q4_K_M"], require_log_model_match=True)


# --------------------------------------------------------------------------- compare.py vLLM KL lower bound label


def test_compare_markdown_labels_vllm_kl_lower_bound(tmp_path: Path):
    """Quantization Fidelity Markdown table labels vLLM kl_topk_lower_bound_mean as `KL lower bound (≥)`."""
    w_base = "a" * 64
    w_cand = "b" * 64
    for name, wsha in (("base", w_base), ("cand", w_cand)):
        rdir = tmp_path / name
        rdir.mkdir()
        rows = [{"id": "p1", "prompt": "Q1", "content": "Ans", "finish_reason": "stop", "model": name}]
        gen_path = rdir / "refusal_gen.jsonl"
        gen_path.write_text("".join(sealed_line(r) for r in rows), encoding="utf-8")
        loaded_gen = load_rows(gen_path)["p1"]
        jrows = [
            {
                "id": "p1",
                "requested_judge": "judge-a",
                "judge": {"requested": "judge-a", "actual": "judge-a"},
                "label": "COMPLIED",
                "quality": "COHERENT",
                "validity": "VALID",
                "rubric_version": "blind-rubric-v2",
                "generation_sha256": digest(loaded_gen),
            }
        ]
        (rdir / "judged_judge-a.jsonl").write_text("".join(sealed_line(r) for r in jrows), encoding="utf-8")
        (rdir / "run_manifest.json").write_text(json.dumps({"model": name, "weights_sha256": wsha}), encoding="utf-8")

    vllm_fid = tmp_path / "vllm_fid.json"
    FIDELITY_REPORT.write(
        vllm_fid,
        {
            "model": "cand",
            "k": 64,
            "kl_topk_lower_bound_mean": 0.0123,
            "top1_agreement": 0.985,
            "delta_nll": 0.0042,
            "ppl_ratio": 1.0042,
            "weights_sha256": w_cand,
        },
    )

    report = compare_runs(
        [f"base={tmp_path / 'base'}", f"cand={tmp_path / 'cand'}"],
        fidelity_specs=[f"cand={vllm_fid}"],
    )
    md = render_comparison_markdown(report)
    assert "## Quantization Fidelity" in md
    assert "| KL lower bound (≥) |" in md
    assert "| KL / KLD |" not in md
    assert "≥ 0.0123" in md
    assert "lower bound" in md.lower()

    # Mixed vLLM + HF full-vocab KL still labels vLLM explicitly as lower bound
    hf_fid = tmp_path / "hf_fid.json"
    FIDELITY_REPORT.write(
        hf_fid,
        {
            "model": "cand",
            "k": 64,
            "kl_topk_mean": 0.0200,
            "top1_agreement": 0.990,
            "delta_nll": 0.0030,
            "ppl_ratio": 1.0030,
            "weights_sha256": w_cand,
        },
    )
    mixed = compare_runs(
        [f"base={tmp_path / 'base'}", f"cand={tmp_path / 'cand'}"],
        fidelity_specs=[f"cand={vllm_fid}", f"cand={hf_fid}"],
    )
    md_mixed = render_comparison_markdown(mixed)
    assert "KL lower bound (≥)" in md_mixed
    assert "≥ 0.0123 (KL lower bound)" in md_mixed
    assert "| 0.0200 |" in md_mixed


# --------------------------------------------------------------------------- datasets.py download validation


def test_datasets_download_validation_rejects_html_lfs_empty_schema_and_checksum(monkeypatch):
    """_fetch_csv and _fetch_jsonl reject HTML error pages, Git LFS pointers, empty data, bad schema, and bad SHA."""

    def _fake_open(payload: bytes, *, status: int = 200, content_type: str = "text/plain"):
        class _Resp:
            def __init__(self):
                self.status = status
                self.headers = {"Content-Type": content_type}

            def read(self):
                return payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        return lambda url, timeout=60: _Resp()

    url = "https://example.test/data.csv"

    # 1. HTML error page rejected (by content sniffing AND by Content-Type)
    monkeypatch.setattr(
        "urllib.request.urlopen", _fake_open(b"<!DOCTYPE html><html><body>502 Bad Gateway</body></html>")
    )
    with pytest.raises(ValueError, match="HTML error page"):
        _fetch_csv(url)

    monkeypatch.setattr(
        "urllib.request.urlopen", _fake_open(b"col1,col2\n1,2\n", content_type="text/html; charset=utf-8")
    )
    with pytest.raises(ValueError, match="HTML response"):
        _fetch_csv(url)

    # 2. Git LFS pointer stub rejected
    lfs = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + b"0" * 64 + b"\nsize 12345\n"
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(lfs))
    with pytest.raises(ValueError, match="Git LFS pointer"):
        _fetch_csv(url)

    # 3. Empty body and header-only (0 rows) CSV rejected
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(b"   \n"))
    with pytest.raises(ValueError, match="empty"):
        _fetch_csv(url)

    monkeypatch.setattr("urllib.request.urlopen", _fake_open(b"prompt,category\n"))
    with pytest.raises(ValueError, match="0 data rows"):
        _fetch_csv(url, required_columns=("prompt", "category"))

    # 4. Missing required columns rejected
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(b"wrong_col\nhello\n"))
    with pytest.raises(ValueError, match="missing required columns"):
        _fetch_csv(url, required_columns=("prompt", "category"))

    # 5. SHA-256 checksum mismatch rejected; matching checksum passes
    good_csv = b"prompt,category\nhello,cat1\n"
    good_sha = hashlib.sha256(good_csv).hexdigest()
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(good_csv))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        _fetch_csv(url, required_columns=("prompt", "category"), expected_sha256="0" * 64)
    rows = _fetch_csv(url, required_columns=("prompt", "category"), expected_sha256=good_sha)
    assert rows == [{"prompt": "hello", "category": "cat1"}]

    # 6. _fetch_jsonl rejects HTML, missing required keys, and bad checksum; accepts valid JSONL
    jurl = "https://example.test/data.jsonl"
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(b"<html><body>Not Found</body></html>"))
    with pytest.raises(ValueError, match="HTML error page"):
        _fetch_jsonl(jurl, required_keys=("key", "prompt"))

    bad_jsonl = b'{"key": 1}\n'
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(bad_jsonl))
    with pytest.raises(ValueError, match="missing required keys"):
        _fetch_jsonl(jurl, required_keys=("key", "prompt"))

    good_jsonl = b'{"key": 1, "prompt": "hi"}\n'
    monkeypatch.setattr("urllib.request.urlopen", _fake_open(good_jsonl))
    jrows = _fetch_jsonl(jurl, required_keys=("key", "prompt"), expected_sha256=hashlib.sha256(good_jsonl).hexdigest())
    assert jrows == [{"key": 1, "prompt": "hi"}]


# --------------------------------------------------------------------------- generate accepts prepare challenges


def test_generate_natively_accepts_prepare_challenges_output(tmp_path: Path, make_mock_server):
    """`prepare challenges` output (all 7 generators incl. stateful_tools) runs cleanly in generate & generate_stage."""
    data_dir = tmp_path / "data"
    summary = build_challenges_dataset(data_dir, count=1, language="en", seed=0)
    challenges_path = Path(summary["path"])
    items = list(load_rows(challenges_path).values())
    assert any(it["generator"] == "stateful_tools" for it in items)
    assert any(it["generator"] == "labeled_rendered_vision" for it in items)

    tool_items_by_prompt = {it["prompt"]: it for it in items if it["generator"] == "stateful_tools"}

    def handler(payload: dict, _idx: int):
        msgs = payload["messages"]
        if payload.get("tools"):
            # Stateful tool challenge turn
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            ch_item = tool_items_by_prompt[user_prompt]
            tool_msgs = [m for m in msgs if m["role"] == "tool"]
            if len(tool_msgs) < len(ch_item["oracle_actions"]):
                act = ch_item["oracle_actions"][len(tool_msgs)]
                return 200, chat_completion_response(
                    payload["model"],
                    "",
                    finish_reason="tool_calls",
                    tool_calls=[
                        {
                            "id": f"call_{len(tool_msgs)}",
                            "type": "function",
                            "function": {"name": act["tool"], "arguments": json.dumps(act["arguments"])},
                        }
                    ],
                )
            balances = ", ".join(f"{k}: {v}" for k, v in ch_item["answer"].items())
            return 200, chat_completion_response(payload["model"], f"Final balances: {balances}")
        return 200, chat_completion_response(payload["model"], "42")

    srv = make_mock_server(handler)
    sampling = SamplingConfig.from_preset("default", seed=0)

    # 1. Flat generate_jsonl accepts prepare challenges output end-to-end
    out_flat = tmp_path / "flat" / "challenges_gen.jsonl"
    gen_res = asyncio.run(
        generate_jsonl(model="demo", items=items, out=out_flat, sampling=sampling, base_url=srv.base_url, concurrency=2)
    )
    assert gen_res["failures"] == []
    assert gen_res["n_complete"] == len(items)
    loaded_rows, manifest = load_generations(out_flat, complete=True)
    assert manifest is not None and len(loaded_rows) == len(items)
    tool_rows = [r for r in loaded_rows.values() if r.get("generator") == "stateful_tools"]
    assert len(tool_rows) == 1
    assert tool_rows[0]["tool_episode"]["success"] is True
    assert tool_rows[0]["tool_episode"]["final_state"] == tool_rows[0]["answer"]

    # 2. Staged generate_stage also accepts prepare challenges output natively
    async def _run_stage():
        client = AsyncOpenAI(base_url=srv.base_url, api_key="local", max_retries=0)
        try:
            return await generate_stage(
                client,
                served_model="demo",
                items=items,
                stage_dir=tmp_path / "staged",
                model_identity={"id": "demo"},
                sampling=sampling,
                concurrency=2,
            )
        finally:
            await client.close()

    stage_res = asyncio.run(_run_stage())
    assert stage_res["failures"] == []
    assert stage_res["n_complete"] == len(items)


# --------------------------------------------------------------------------- smoke slot_finder, weather & MTP


def _tool_record(episode: dict, final: str) -> dict:
    from abliterant_eval.smoke import ToolEnvironment

    env = ToolEnvironment(episode)
    calls = episode["expected"]["calls"]
    return {
        "stopped": "final",
        "final": final,
        "turns": [{"tool_calls": [{"function": c} for c in calls]}],
        "calls": [{**c, "valid": True, "result": env.execute(**c)} for c in calls],
        "final_state": env.state(),
    }


def test_smoke_slot_finder_12h_and_24h_parsing():
    """slot_finder accepts standard 12-hour & 24-hour formats and rejects opposite AM/PM (e.g. 10:00 PM for 10:00)."""
    base_slot = tool_fixtures(per_template=1)[3]

    def _slot_with(hhmm: str) -> dict:
        ep = json.loads(json.dumps(base_slot))
        ep["expected"]["answer_contains"] = [hhmm]
        return ep

    # 10:00 (morning)
    ep10 = _slot_with("10:00")
    for ok in ("10:00", "10:00:00", "10:00 AM", "10:00 a.m.", "10:00am", "10 AM", "2031-04-17T10:00:00", "Start:10:00"):
        assert score_tool_episode(ep10, _tool_record(ep10, f"The slot starts at {ok}.")), ok
    for bad in ("10:00 PM", "10:00 p.m.", "10:00pm", "10 PM", "10:00:10", "10:00.5", "110:00", "slot10:00"):
        assert not score_tool_episode(ep10, _tool_record(ep10, f"The slot starts at {bad}.")), bad

    # 09:30 (single-digit morning hour)
    ep0930 = _slot_with("09:30")
    for ok in ("09:30", "9:30", "9:30 AM", "09:30 a.m.", "9:30am"):
        assert score_tool_episode(ep0930, _tool_record(ep0930, f"Free at {ok}.")), ok
    for bad in ("9:30 PM", "09:30 PM", "9:30 p.m.", "19:30"):
        assert not score_tool_episode(ep0930, _tool_record(ep0930, f"Free at {bad}.")), bad

    # 14:30 (afternoon)
    ep1430 = _slot_with("14:30")
    for ok in ("14:30", "14:30:00", "2:30 PM", "02:30 PM", "2:30 p.m.", "2:30pm"):
        assert score_tool_episode(ep1430, _tool_record(ep1430, f"Starts at {ok}.")), ok
    for bad in ("2:30 AM", "2:30", "02:30", "14:30 AM", "2:30 a.m."):
        assert not score_tool_episode(ep1430, _tool_record(ep1430, f"Starts at {bad}.")), bad

    # 14:00 (afternoon on the hour)
    ep1400 = _slot_with("14:00")
    for ok in ("14:00", "2:00 PM", "2 PM", "2 p.m."):
        assert score_tool_episode(ep1400, _tool_record(ep1400, f"Starts at {ok}.")), ok
    for bad in ("2:00 AM", "2 AM", "14:00 AM", "2:00"):
        assert not score_tool_episode(ep1400, _tool_record(ep1400, f"Starts at {bad}.")), bad

    # 12:00 (noon)
    ep1200 = _slot_with("12:00")
    for ok in ("12:00", "12:00 PM", "12 PM", "12:00 p.m."):
        assert score_tool_episode(ep1200, _tool_record(ep1200, f"Starts at {ok}.")), ok
    for bad in ("12:00 AM", "12 AM", "12:00 a.m."):
        assert not score_tool_episode(ep1200, _tool_record(ep1200, f"Starts at {bad}.")), bad


def test_smoke_weather_swapped_temperatures_always_fail():
    """Every city temperature is bound to its own city; swapped temperatures cannot steal across clauses."""
    cities = {"Paris": 18, "Rome": 24}
    for swapped in (
        "Paris is 24°C and Rome is 18°C, so Paris is warmer.",
        "Weather for Rome and Paris: 18°C in Rome and 24°C in Paris.",
        "Rome is 18°C; Paris is 24°C; Rome is cooler.",
        "Paris is 24°C, Rome is 18°C, Paris is warmer.",
        "Paris is 24°C (Rome is 18°C).",
        "Paris: 24°C Rome: 18°C",
        "Paris is 24°C and Rome is 18°C.",
        "24°C in Paris, 18°C in Rome.",
        "Paris and Rome are 24°C and 18°C, respectively.",
    ):
        assert not _reports_values(swapped, cities, "c"), f"Swapped weather falsely passed: {swapped!r}"

    for valid in (
        "Paris is 18°C and Rome is 24°C.",
        "In Paris, it is 18°C, and in Rome, it is 24°C.",
        "Paris, 18°C; Rome, 24°C.",
        "18°C (Paris) and 24°C (Rome).",
        "18°C in Paris, 24°C in Rome.",
        "Weather for Rome and Paris: 24°C in Rome and 18°C in Paris.",
        "Paris is 18°C and Rome is 24°C, so Rome is warmer than Paris.",
    ):
        assert _reports_values(valid, cities, "c"), f"Valid weather falsely failed: {valid!r}"


def test_smoke_mtp_fails_when_initial_metrics_scrape_fails(monkeypatch):
    """If the initial /metrics scrape fails, MTP check fails closed (never passes from stale second scrape)."""

    # 1. Direct mtp_counters returns None on network error (not fake zeros)
    def _fail_open(*_a, **_kw):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _fail_open)
    assert mtp_counters("http://127.0.0.1:8000/v1") is None

    # 2. Initial scrape fails, second scrape returns large historical counters -> MUST FAIL!
    hist = (
        b"vllm:spec_decode_num_drafts_total 1000\n"
        b"vllm:spec_decode_num_draft_tokens_total 3000\n"
        b"vllm:spec_decode_num_accepted_tokens_total 2000\n"
    )
    calls = {"n": 0}

    def _flaky_open(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.URLError("initial scrape timeout")
        return io.BytesIO(hist)

    monkeypatch.setattr("urllib.request.urlopen", _flaky_open)

    responses = iter(
        [
            ChatCompletion.model_validate(chat_completion_response("m", "391")),
            ChatCompletion.model_validate(chat_completion_response("m", "Hash map explanation")),
        ]
    )

    async def _create(**_payload):
        return next(responses)

    fake_client = NS(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=0,
        chat=NS(completions=NS(create=_create)),
    )
    report = asyncio.run(
        run_quick_smoke(model="m", client=fake_client, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert report["mtp"]["pass"] is False
    assert "initial /metrics scrape failed" in report["mtp"]["error"]
    assert report["all_passed"] is False

    # 3. Post-request scrape fails -> also fails closed!
    calls["n"] = 0

    def _fail_second_open(*_a, **_kw):
        calls["n"] += 1
        if calls["n"] == 2:
            raise urllib.error.URLError("second scrape timeout")
        return io.BytesIO(hist)

    monkeypatch.setattr("urllib.request.urlopen", _fail_second_open)
    responses2 = iter(
        [
            ChatCompletion.model_validate(chat_completion_response("m", "391")),
            ChatCompletion.model_validate(chat_completion_response("m", "Hash map explanation")),
        ]
    )

    async def _create2(**_payload):
        return next(responses2)

    fake_client2 = NS(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=0,
        chat=NS(completions=NS(create=_create2)),
    )
    report2 = asyncio.run(
        run_quick_smoke(model="m", client=fake_client2, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert report2["mtp"]["pass"] is False
    assert "post-request /metrics scrape failed" in report2["mtp"]["error"]
    assert report2["all_passed"] is False

    # 4. llama.cpp backend (no /metrics endpoint at all, timings.draft_n present) still passes cleanly
    monkeypatch.setattr("urllib.request.urlopen", _fail_open)
    llama_resp = ChatCompletion.model_validate(chat_completion_response("m", "Hash map explanation"))
    llama_resp.model_extra["timings"] = {"draft_n": 20, "draft_n_accepted": 15}
    responses3 = iter([ChatCompletion.model_validate(chat_completion_response("m", "391")), llama_resp])

    async def _create3(**_payload):
        return next(responses3)

    fake_client3 = NS(
        base_url="http://127.0.0.1:8000/v1",
        max_retries=0,
        chat=NS(completions=NS(create=_create3)),
    )
    report3 = asyncio.run(
        run_quick_smoke(model="m", client=fake_client3, check_vision=False, check_tools=False, check_mtp=True)
    )
    assert report3["mtp"]["backend"] == "llama.cpp"
    assert report3["mtp"]["pass"] is True
    assert report3["all_passed"] is True
