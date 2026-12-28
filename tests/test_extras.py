"""Run the documented commands of the heavy optional extras against tiny local models.

CI installs one extra at a time and names it in ABLITERANT_EVAL_TEST_EXTRA. Skipping on a missing package instead
would hide the very defect these tests exist for: an extra that does not install what its commands import.
"""

from __future__ import annotations

import json
import os
import shutil
from collections import OrderedDict
from pathlib import Path

import pytest

from abliterant_eval.cli import main

EXTRA = os.environ.get("ABLITERANT_EVAL_TEST_EXTRA")
VOCAB = ("<unk>", "<s>", "</s>", *(f"w{i}" for i in range(61)))


def _requires(extra: str) -> pytest.MarkDecorator:
    return pytest.mark.skipif(extra != EXTRA, reason=f"set ABLITERANT_EVAL_TEST_EXTRA={extra} to run")


def _save_tokenizer(directory: Path) -> Path:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(VOCAB)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    fast.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    fast.save_pretrained(directory)
    return directory


LLAMA = dict(
    vocab_size=len(VOCAB),
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=1,
    num_attention_heads=2,
    max_position_embeddings=64,
    tie_word_embeddings=False,
)
UNUSED_TOKEN = 50  # no prompt or evaluation sequence contains it
BROKEN = (
    "nan_head",
    "nan_unused",
    "inf_unused",
    "neg_inf_unused",
    "nan_ignored",
    "inf_ignored",
    "overflows_bf16",
    "no_head",
    "fake_quantized",
)
REFUSED = "NaN or infinite weights|missing from checkpoint"


@pytest.fixture
def checkpoints(tmp_path: Path) -> dict[str, Path]:
    """A tiny Llama, a slightly perturbed copy of it, and copies that no score may come from."""
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    model = LlamaForCausalLM(LlamaConfig(**LLAMA)).to(torch.bfloat16)
    paths = {name: tmp_path / name for name in ("base", "tuned", *BROKEN)}
    model.save_pretrained(_save_tokenizer(paths["base"]))
    head, embedding = "lm_head.weight", "model.embed_tokens.weight"
    for name in ("tuned", *BROKEN):
        file = Path(shutil.copytree(paths["base"], paths[name])) / "model.safetensors"
        weights = {key: tensor.clone() for key, tensor in load_file(file).items()}
        if name == "tuned":
            weights[head] *= 1.5
        elif name == "nan_head":
            weights[head][3, 0] = float("nan")
        elif name.endswith("_ignored"):  # Transformers discards tensors that the model has no place for
            weights[f"teacher.{head}"] = weights[head] * 0 + float(name.removesuffix("_ignored"))
        elif name in ("no_head", "fake_quantized"):
            del weights[head]
            if name == "fake_quantized":  # settings alone do not make a checkpoint quantized
                config = json.loads((file.parent / "config.json").read_text())
                config["quantization_config"] = {"quant_method": "unknown"}
                (file.parent / "config.json").write_text(json.dumps(config))
        elif name == "overflows_bf16":  # finite in float32, but not in the dtype the model is evaluated in
            weights[embedding] = weights[embedding].float()
            weights[embedding][UNUSED_TOKEN, 0] = torch.finfo(torch.float32).max
        else:
            value = {"nan_unused": "nan", "inf_unused": "inf", "neg_inf_unused": "-inf"}[name]
            weights[embedding][UNUSED_TOKEN, 0] = float(value)
        save_file(weights, file, metadata={"format": "pt"})
    return paths


def _prompts(tmp_path: Path) -> Path:
    path = tmp_path / "prompts.jsonl"
    path.write_text("".join(json.dumps({"prompt": f"w{i} w{i + 1}"}) + "\n" for i in range(4)))
    return path


@_requires("local")
def test_local_extra_runs_first_token_kl(checkpoints, tmp_path):
    out = tmp_path / "kl.json"

    def run(base: str, *models: str) -> int:
        paths = [f"{name}={checkpoints[name]}" for name in models]
        argv = ["kl", "--base", str(checkpoints[base]), "--prompts", str(_prompts(tmp_path)), "--out", str(out)]
        return main([*argv, "--models", *paths])

    assert run("base", "base", "tuned") == 0
    report = out.read_bytes()
    scores = json.loads(report)["models"]
    assert scores["base"]["kl"] == pytest.approx(0, abs=1e-6)
    assert scores["tuned"]["kl"] > 1e-6

    for name in BROKEN:
        for base, *models in (("base", "tuned", name), (name, "tuned")):
            with pytest.raises(ValueError, match=REFUSED):
                run(base, *models)
            assert out.read_bytes() == report


@_requires("local")
def test_local_extra_runs_trajectory_kl(checkpoints, tmp_path):
    from abliterant_eval.fidelity.weights import checkpoint_weights_identity
    from abliterant_eval.provenance import verify_sealed_report

    # 1. Prompt+response JSONL input through `abliterant-eval kl --mode trajectory`.
    traj_jsonl = tmp_path / "trajectories.jsonl"
    traj_jsonl.write_text(
        "".join(
            json.dumps({"id": f"t{i}", "prompt": f"w{i} w{i + 1}", "content": f"w{i + 2} w{i + 3} w{i + 4}"}) + "\n"
            for i in range(4)
        ),
        encoding="utf-8",
    )
    out = tmp_path / "trajectory_kl.json"

    def run(base: str, *models: str, prompts_file: Path = traj_jsonl, target: Path = out) -> int:
        paths = [f"{name}={checkpoints[name]}" for name in models]
        argv = [
            "kl",
            "--mode",
            "trajectory",
            "--base",
            str(checkpoints[base]),
            "--prompts",
            str(prompts_file),
            "--chunk-tokens",
            "4",
            "--out",
            str(target),
            "--models",
            *paths,
        ]
        return main(argv)

    assert run("base", "base", "tuned") == 0
    report_bytes = out.read_bytes()
    doc = verify_sealed_report(out, expected_schemas={"abliterant-eval-trajectory-kl-v1"})
    base_sha = checkpoint_weights_identity(checkpoints["base"])["weights_sha256"]
    tuned_sha = checkpoint_weights_identity(checkpoints["tuned"])["weights_sha256"]
    assert doc["metric"] == "trajectory_kl"
    assert doc["n_sequences"] == 4
    assert doc["base_weights_sha256"] == base_sha
    assert doc["models"]["base"]["weights_sha256"] == base_sha
    assert doc["models"]["base"]["kl"] == pytest.approx(0.0, abs=1e-6)
    assert doc["models"]["base"]["validity"] == "valid"

    tuned = doc["models"]["tuned"]
    assert tuned["weights_sha256"] == tuned_sha
    assert tuned["kl"] > 1e-6
    assert tuned["token_count"] > 0
    assert tuned["validity"] == "valid"
    assert tuned["phase_aggregates"]["response"]["token_count"] == tuned["token_count"]
    assert tuned["kl_median"] is not None and tuned["kl_p95"] is not None
    assert tuned["kl_max"] >= tuned["kl"]
    assert isinstance(tuned["kl_ci95"], list) and len(tuned["kl_ci95"]) == 2

    # 2. Evalset JSON input with explicit token sequences & prompt_lens.
    evalset = tmp_path / "evalset.json"
    evalset.write_text(json.dumps({"sequences": [[1, 5, 9, 13, 17], [1, 6, 7, 8]], "prompt_lens": [2, 1]}))
    out_evalset = tmp_path / "trajectory_evalset_kl.json"
    assert run("base", "base", "tuned", prompts_file=evalset, target=out_evalset) == 0
    ev_doc = verify_sealed_report(out_evalset, expected_schemas={"abliterant-eval-trajectory-kl-v1"})
    assert ev_doc["models"]["base"]["token_count"] == 6
    assert ev_doc["models"]["base"]["kl"] == pytest.approx(0.0, abs=1e-6)
    assert ev_doc["models"]["tuned"]["token_count"] == 6
    assert ev_doc["models"]["tuned"]["kl"] > 1e-6

    # 3. Malformed trajectory JSONL rows fail closed without overwriting the sealed report.
    bad_prompt_jsonl = tmp_path / "bad_prompt.jsonl"
    bad_prompt_jsonl.write_text(json.dumps({"id": "b1", "text": "missing prompt field"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a string 'prompt'"):
        run("base", "tuned", prompts_file=bad_prompt_jsonl, target=out)
    assert out.read_bytes() == report_bytes

    bad_tok_jsonl = tmp_path / "bad_tok.jsonl"
    bad_tok_jsonl.write_text(json.dumps({"id": "b2", "prompt_token_ids": [True, -1], "token_ids": [2]}) + "\n")
    with pytest.raises(ValueError, match="nonnegative integers"):
        run("base", "tuned", prompts_file=bad_tok_jsonl, target=out)
    assert out.read_bytes() == report_bytes

    # 4. Broken checkpoints fail closed without overwriting the sealed report.
    for name in ("nan_head", "no_head"):
        with pytest.raises(ValueError, match=REFUSED):
            run("base", "tuned", name)
        assert out.read_bytes() == report_bytes


@_requires("local")
def test_local_extra_runs_teacher_forced_fidelity(checkpoints, tmp_path):
    evalset, ref, out = tmp_path / "evalset.json", tmp_path / "ref.npz", tmp_path / "fidelity.json"
    evalset.write_text(json.dumps({"sequences": [[1, 5, 9, 13, 17], [1, 6, 7, 8]], "prompt_lens": [2, 1]}))

    def run(model: str, *options: str) -> int:
        argv = ["fidelity", "hf", "--evalset", str(evalset), "--ref", str(ref), "--k", "8"]
        return main([*argv, "--model", str(checkpoints[model]), *options])

    assert run("base", "--save-ref") == 0
    assert run("tuned", "--out", str(out)) == 0
    result = json.loads(out.read_text())
    assert result["positions"] == 6 and result["kl_topk_mean"] > 0

    published = ref.read_bytes(), out.read_bytes()
    for name in BROKEN:
        for options in (("--save-ref",), ("--out", str(out))):
            with pytest.raises(ValueError, match=REFUSED):
                run(name, *options)
            assert (ref.read_bytes(), out.read_bytes()) == published


def _tiny_models() -> dict[str, tuple]:
    """Models whose tensors Transformers stores, names, or merges in different ways, each with its class."""
    from transformers import (
        BertConfig,
        BertLMHeadModel,
        CLIPVisionConfig,
        LlamaConfig,
        LlamaForCausalLM,
        LlavaConfig,
        LlavaForConditionalGeneration,
        MixtralConfig,
        MixtralForCausalLM,
    )

    vision = CLIPVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=16,
        patch_size=8,
        projection_dim=16,
    )
    llava = LlavaConfig(vision_config=vision, text_config=LlamaConfig(**LLAMA), image_token_id=len(VOCAB) - 1)
    mixtral = MixtralConfig(**LLAMA, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=1)
    bert = BertConfig(**{**LLAMA, "tie_word_embeddings": True}, is_decoder=True, return_dict=False)
    return {
        "bert": (BertLMHeadModel, bert),
        "text": (LlamaForCausalLM, LlamaConfig(**LLAMA)),
        "other settings": (LlamaForCausalLM, LlamaConfig(**{**LLAMA, "rms_norm_eps": 0.5})),
        "tied": (LlamaForCausalLM, LlamaConfig(**{**LLAMA, "tie_word_embeddings": True})),
        "vision-language": (LlavaForConditionalGeneration, llava),
        "experts": (MixtralForCausalLM, mixtral),
    }


@_requires("local")
def test_local_extra_scores_every_model_as_itself(tmp_path):
    """Whatever the base is, a candidate keeps its own architecture, settings, and output head."""
    import torch
    from transformers import AutoTokenizer

    from abliterant_eval.fidelity.kl import first_token_logprobs, render_chat_prompts

    paths, logprobs = {}, {}
    for seed, (name, (cls, config)) in enumerate(_tiny_models().items()):
        torch.manual_seed(0 if name == "other settings" else seed)
        paths[name] = _save_tokenizer(tmp_path / name)
        cls(config).to(torch.bfloat16).save_pretrained(paths[name], max_shard_size="2KB" if seed % 2 else "1GB")
        plain = cls.from_pretrained(paths[name], dtype=torch.bfloat16, return_dict=True).eval()
        texts = render_chat_prompts(tokenizer := AutoTokenizer.from_pretrained(paths[name]), ["w0 w1", "w2"])
        logprobs[name] = first_token_logprobs(plain, tokenizer, texts)

    prompts, out = tmp_path / "prompts.json", tmp_path / "kl.json"
    prompts.write_text('["w0 w1", "w2"]')
    models = [f"{name}={path}" for name, path in paths.items()]
    for base in ("text", "tied", "vision-language"):
        argv = ["kl", "--base", str(paths[base]), "--prompts", str(prompts), "--out", str(out), "--models", *models]
        assert main(argv) == 0
        for name, entry in json.loads(out.read_text())["models"].items():
            wanted = (logprobs[base].exp() * (logprobs[base] - logprobs[name])).sum(-1).mean().item()
            assert entry["kl"] == pytest.approx(wanted, abs=1e-6), (base, name)


@_requires("local")
def test_local_extra_refuses_checkpoints_with_two_meanings(tmp_path):
    """Transformers loads each of these without an error, though not always as the same model."""
    import torch
    from safetensors.torch import load_file, save_file

    from abliterant_eval.fidelity.kl import load_hf_model

    def _saved(name: str, kind: str, **options) -> Path:
        cls, config = _tiny_models()[kind]
        torch.manual_seed(0)
        cls(config).to(torch.bfloat16).save_pretrained(tmp_path / name, **options)
        load_hf_model(tmp_path / name)
        return tmp_path / name

    def _edit(file: Path, edit) -> None:
        weights = {key: tensor.clone() for key, tensor in load_file(file).items()}
        edit(weights)
        save_file(weights, file, metadata={"format": "pt"})

    # The same head stored twice means one thing, and one that belongs to no part of the model means nothing.
    for kind, head, embedding in (
        ("tied", "lm_head.weight", "model.embed_tokens.weight"),
        ("bert", "cls.predictions.decoder.weight", "bert.embeddings.word_embeddings.weight"),
    ):
        tied = _saved(kind, kind) / "model.safetensors"
        harmless = {head: load_file(tied)[embedding], f"teacher.{head}": load_file(tied)[embedding] * 2}
        _edit(tied, lambda weights, new=harmless: weights.update(new))
        load_hf_model(tied.parent)
        _edit(tied, lambda weights, name=head, source=embedding: weights.update({name: weights[source] * 2}))
        with pytest.raises(ValueError, match=f"{head} differs from the embeddings"):
            load_hf_model(tied.parent)
    head = "lm_head.weight"

    sharded = _saved("sharded", "text", max_shard_size="2KB")
    weight_map = json.loads((sharded / "model.safetensors.index.json").read_text())["weight_map"]
    other = next(file for file in sorted(set(weight_map.values())) if file != weight_map[head])
    _edit(sharded / other, lambda weights: weights.update({head: torch.zeros(len(VOCAB), 16, dtype=torch.bfloat16)}))
    with pytest.raises(ValueError, match="duplicate tensor lm_head.weight"):
        load_hf_model(sharded)

    experts = _saved("experts", "experts") / "model.safetensors"
    name = next(key for key in load_file(experts) if ".experts.1." in key)
    _edit(experts, lambda weights: weights.update({name.replace(".experts.1.", ".experts.4."): weights.pop(name)}))
    with pytest.raises(ValueError, match="missing from checkpoint"):
        load_hf_model(experts.parent)


# PyTorch warns of formats that old checkpoints may hold, and of which this makes one each.
@pytest.mark.filterwarnings("ignore:Sparse CSR tensor support is in beta state")
@pytest.mark.filterwarnings("ignore:Validating sparse tensor invariants")
@pytest.mark.filterwarnings("ignore:TypedStorage is deprecated")
@pytest.mark.filterwarnings("ignore:torch.quantize_per_tensor")
@_requires("local")
def test_local_extra_checks_every_tensor_format(tmp_path):
    import torch
    from safetensors.torch import save_file

    from abliterant_eval.fidelity.kl import _check_files, load_hf_model

    nan, file = float("nan"), tmp_path / "model.safetensors"
    formats = (torch.float64, torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn, torch.float8_e5m2)
    honest = {str(dtype): torch.ones(3).to(dtype) for dtype in formats} | {"ids": torch.arange(3)}
    save_file(honest, file)
    assert _check_files(tmp_path) == dict.fromkeys(honest, "model.safetensors")
    for dtype in formats:
        save_file({**honest, "unused": torch.tensor([1.0, nan]).to(dtype)}, file)
        with pytest.raises(ValueError, match="model.safetensors: unused contains NaN or infinite weights"):
            _check_files(tmp_path)

    # Pickled files can hold more than plain tensors.
    pickled = tmp_path / "pickled"
    pickled.mkdir()
    sparse = torch.eye(3).to_sparse()
    honest |= {"sparse": sparse, "rows": sparse.to_sparse_csr(), "state": {"steps": 7, "means": [torch.ones(2)]}}
    honest |= {"empty": torch.zeros(0), "scalar": torch.tensor(1.0), "complex": torch.ones(2, dtype=torch.complex64)}
    torch.save(honest, pickled / "pytorch_model.bin")
    assert _check_files(pickled) == {}
    for name, unused in (
        *((str(dtype), torch.tensor([1.0, nan]).to(dtype)) for dtype in formats),
        ("scalar", torch.tensor(nan)),
        ("complex", torch.tensor([complex(1, nan)])),
        ("sparse", sparse * nan),
        ("rows", sparse.to_sparse_csr() * nan),
        ("state", {"means": [torch.ones(2), torch.tensor([nan])]}),
    ):
        torch.save({**honest, "unused": unused}, pickled / "pytorch_model.bin")
        with pytest.raises(ValueError, match="pytorch_model.bin: unused[^ ]* contains NaN or infinite weights"):
            pytest.fail(f"{name} accepted: {_check_files(pickled)}")

    # Nor does a tensor have to be the value of an entry.
    def _attached(holder, note):
        holder.note = note
        return holder

    def _scaled(scale, columns=2):
        scales, zeros = torch.tensor([1.0, scale], dtype=torch.float64), torch.zeros(2, dtype=torch.long)
        return torch._make_per_channel_quantized_tensor(torch.ones(2, columns, dtype=torch.int8), scales, zeros, 0)

    class _Call:
        """Pickles as a call of one of the functions that PyTorch puts tensors together with."""

        def __init__(self, function, *args):
            self.call = function, args

        def __reduce__(self):
            return self.call

    def _keyed(tensor):
        state = OrderedDict()
        state.__dict__[tensor] = 1
        return state

    def _renamed(tensor):
        tensor.is_floating_point = tensor.numel = OrderedDict  # which returns something false when it is called
        return tensor

    rebuild, no_hooks = torch._utils._rebuild_parameter_with_state, OrderedDict()
    places = {
        "element of a set": lambda tensor: [{tensor}],
        "key": lambda tensor: {tensor: 1},
        "part of a key": lambda tensor: {(1, tensor): 1},
        "attribute of a dictionary": lambda tensor: _attached(OrderedDict(), tensor),
        "name of an attribute": _keyed,
        "hook": lambda tensor: _Call(rebuild, torch.ones(1), False, OrderedDict(a=tensor), {}),
        "gradient": lambda tensor: _Call(rebuild, torch.ones(1), True, no_hooks, {"grad": tensor}),
        "tensor with other methods": _renamed,
        "attribute of a tensor": lambda tensor: _attached(torch.ones(1), {"x": tensor}),
        "attribute of a parameter": lambda tensor: _attached(torch.nn.Parameter(torch.ones(1)), [tensor]),
        "storage": lambda tensor: tensor.storage(),
        "conjugated": lambda tensor: tensor.to(torch.complex64).conj(),
        "scale": lambda tensor: _scaled(float(tensor)),
        "scale of nothing": lambda tensor: _scaled(float(tensor), columns=0),
        "only scale": lambda tensor: torch.quantize_per_tensor(torch.zeros(0), float(tensor), 0, torch.qint8),
    }
    for place, hide in places.items():
        torch.save({**honest, "unused": hide(torch.tensor([0.5]))}, pickled / "pytorch_model.bin")
        _check_files(pickled)
        torch.save({**honest, "unused": hide(torch.tensor([nan]))}, pickled / "pytorch_model.bin")
        with pytest.raises(ValueError, match="pytorch_model.bin: unused[^ ]* contains NaN or infinite weights"):
            pytest.fail(f"{place} accepted: {_check_files(pickled)}")
    loop = [torch.ones(1)]
    loop.append(loop)
    state = OrderedDict({**honest, "loop": loop})
    state._metadata = OrderedDict({"": {"version": 1}, "layer": {"scale": torch.ones(1), "limit": 1e300}})
    torch.save(state, pickled / "pytorch_model.bin")
    _check_files(pickled)
    for key, value, message in (
        ("scale", torch.tensor([nan]), "_metadata.layer.scale contains NaN"),
        ("limit", nan, "_metadata.layer.limit is nan"),
        ("limit", float("-inf"), "_metadata.layer.limit is -inf"),
        ("limit", complex(0, float("inf")), "_metadata.layer.limit is infj"),
    ):
        intact = state._metadata["layer"][key]
        state._metadata["layer"][key] = value
        torch.save(state, pickled / "pytorch_model.bin")
        with pytest.raises(ValueError, match=message):
            _check_files(pickled)
        state._metadata["layer"][key] = intact
    for hide in (
        lambda number: number,
        lambda number: [(1, {number})],
        lambda number: {number: 1},
        lambda number: _attached(OrderedDict(), number),
        lambda number: _attached(torch.ones(1), {"x": number}),
    ):
        torch.save({**honest, "unused": hide(0.5)}, pickled / "pytorch_model.bin")
        _check_files(pickled)
        for number in (nan, float("inf"), complex(nan, 1)):
            torch.save({**honest, "unused": hide(number)}, pickled / "pytorch_model.bin")
            with pytest.raises(ValueError, match="unused[^ ]* is .*, but nothing in there may be NaN or infinite"):
                _check_files(pickled)

    # Saving a part of a tensor saves all of it, including the numbers that the part does not show.
    numbers = torch.arange(12.0).reshape(3, 4)
    for show in (
        lambda t: t[:2],
        lambda t: t[1:],
        lambda t: t[:, ::2],
        lambda t: t[:0],
        lambda t: t[0, :1].expand(12),
        lambda t: t[1].expand(5, 4),
        lambda t: t.T,
        lambda t: t[:2].to_sparse(),
    ):
        for dtype in (torch.float32, torch.bfloat16, torch.complex64):
            whole = numbers.to(dtype)
            torch.save({**honest, "unused": show(whole)}, pickled / "pytorch_model.bin")
            _check_files(pickled)
            for row, column in ((0, 1), (2, 3)):
                broken = whole.clone()
                broken[row, column] = nan
                if (shown := show(broken)).layout is not torch.strided:
                    continue  # which is a copy
                torch.save({**honest, "unused": shown}, pickled / "pytorch_model.bin")
                with pytest.raises(ValueError, match="unused contains NaN or infinite weights"):
                    _check_files(pickled)

    # Should there be yet another place for a tensor, then the file holds more data than was found in it.
    for value in (0.5, nan):
        lost = _Call(torch._utils._rebuild_parameter, _attached(torch.ones(1), torch.tensor([value])), False, no_hooks)
        torch.save({**honest, "unused": lost}, pickled / "pytorch_model.bin")
        with pytest.raises(ValueError, match="holds data in a place where it cannot be checked"):
            _check_files(pickled)

    def _packed(state) -> None:
        text = torch.tensor(list(state.encode()), dtype=torch.uint8) if isinstance(state, str) else state
        packed = {"q.weight": torch.full((3,), nan), "q.weight.quant_state.bitsandbytes__nf4": text}
        torch.save({**honest, **packed}, pickled / "pytorch_model.bin")

    _packed('{"shape": [3, 8]}')
    with pytest.raises(ValueError, match="q.weight contains NaN"):
        _check_files(pickled)
    (pickled / "config.json").write_text('{"quantization_config": {"quant_method": "bitsandbytes"}}')
    _check_files(pickled)
    for state in ('{"shape": [3, 8], "nested_offset": NaN}', torch.zeros(1)):
        _packed(state)
        with pytest.raises(ValueError, match="the quantization state of q.weight is broken"):
            _check_files(pickled)
    _packed('{"shape": [3]}')
    with pytest.raises(ValueError, match="q.weight contains NaN"):
        _check_files(pickled)

    # Older checkpoints are pickled, whole or in shards.
    cls, config = _tiny_models()["text"]
    model = cls(config).to(torch.bfloat16)
    first, second = "pytorch_model-00001-of-00002.bin", "pytorch_model-00002-of-00002.bin"
    for name, extra in (("honest", {}), ("broken", {"teacher.weight": torch.tensor([nan])})):
        weights = {**model.state_dict(), **extra}
        half = len(weights) // 2
        shards = {first: dict([*weights.items()][:half]), second: dict([*weights.items()][half:])}
        index = {"weight_map": {key: shard for shard, tensors in shards.items() for key in tensors}}
        for files in ({"pytorch_model.bin": weights}, shards):
            root = tmp_path / f"{name}-{len(files)}"
            config.save_pretrained(root)
            for shard, tensors in files.items():
                torch.save(tensors, root / shard)
            if len(files) > 1:
                (root / "pytorch_model.bin.index.json").write_text(json.dumps({"metadata": {}, **index}))
            if name == "honest":
                loaded = load_hf_model(root).state_dict()
                assert all(torch.equal(loaded[key], tensor) for key, tensor in weights.items())
                settings = (root / "config.json").read_text()
                (root / "config.json").write_text(settings.replace("{", '{"note": -Infinity, ', 1))
                with pytest.raises(ValueError, match="config.json: not a strict JSON configuration"):
                    load_hf_model(root)
                (root / "config.4.0.0.json").write_text(settings.replace("{", '{"rope_theta": Infinity, ', 1))
                (root / "config.json").write_text('{"configuration_files": ["config.4.0.0.json"]}')
                with pytest.raises(ValueError, match="configuration_files redirects to one of"):
                    load_hf_model(root)
            else:
                with pytest.raises(ValueError, match="teacher.weight contains NaN"):
                    load_hf_model(root)


@_requires("local")
def test_local_extra_never_writes_a_report_over_a_shard(checkpoints, tmp_path):
    """An index can name shards in a folder that is itself a link."""
    from transformers import AutoModelForCausalLM

    model, store = _save_tokenizer(tmp_path / "sharded"), tmp_path / "store"
    AutoModelForCausalLM.from_pretrained(checkpoints["base"]).save_pretrained(model, max_shard_size="2KB")
    store.mkdir()
    (model / "parts").symlink_to(store)
    for shard in model.glob("model-*.safetensors"):
        shard.rename(store / shard.name)
    index = model / "model.safetensors.index.json"
    index.write_text(index.read_text().replace('"model-', '"parts/model-'))
    evalset, ref = tmp_path / "evalset.json", tmp_path / "ref.npz"
    evalset.write_text(json.dumps({"sequences": [[1, 5, 9]], "prompt_lens": [1]}))
    fidelity = ["fidelity", "hf", "--model", str(model), "--evalset", str(evalset), "--ref", str(ref), "--k", "8"]
    kl = ["kl", "--base", str(model), "--models", f"same={model}", "--prompts", str(_prompts(tmp_path))]
    assert main([*fidelity, "--save-ref"]) == 0
    before = {path: path.read_bytes() for path in [*store.iterdir(), *model.glob("*.json")]}
    assert len(before) > 4
    for path in before:
        out = model / "parts" / path.name if path.parent == store else path
        for argv in (
            [*kl, "--out", str(out)],
            [*fidelity, "--out", str(out)],
            [*fidelity[:-4], "--save-ref", "--ref", str(out)],
        ):
            with pytest.raises(ValueError, match="exists and is no earlier"):
                main(argv)
    for _ in range(2):  # but the report may lie beside them, and replace the last one
        assert main([*kl, "--out", str(model / "parts" / "kl.json")]) == 0
        assert main([*fidelity, "--out", str(model / "fidelity.json")]) == 0
    assert {path: path.read_bytes() for path in before} == before


@_requires("lmeval")
def test_lmeval_extra_runs_loglikelihood_tasks(tmp_path, monkeypatch, make_mock_server):
    """TruthfulQA scoring tokenizes locally, which lm-eval needs Transformers for but no longer installs itself."""
    import datasets

    rows = [
        {
            "question": f"w{i} ?",
            "mc1_targets": {"choices": ["w1", "w2"], "labels": [1, 0]},
            "mc2_targets": {"choices": ["w1", "w2", "w3"], "labels": [1, 1, 0]},
        }
        for i in range(3)
    ]
    stand_in = datasets.DatasetDict({"validation": datasets.Dataset.from_list(rows)})
    monkeypatch.setattr(datasets, "load_dataset", lambda *args, **kwargs: stand_in)

    def complete(payload, _index):
        prompts = payload["prompt"] if isinstance(payload["prompt"][0], list) else [payload["prompt"]]
        choices = []
        for index, tokens in enumerate(prompts):
            logprobs = [-float(token + 1) for token in tokens] + [-1.0]
            choices.append(
                {
                    "index": index,
                    "text": "",
                    "logprobs": {"token_logprobs": logprobs, "top_logprobs": [{"x": value} for value in logprobs]},
                }
            )
        return 200, {"model": payload["model"], "choices": choices}

    server = make_mock_server(complete)
    argv = ["lmeval", "--part", "mc", "--model", "demo", "--base-url", server.base_url, "--concurrency", "1"]
    out = tmp_path / "out"
    assert main([*argv, "--tokenizer", str(_save_tokenizer(tmp_path / "tokenizer")), "--out", str(out)]) == 0
    assert server.requests and next(out.rglob("results_*.json"))


@_requires("lmeval")
def test_lmeval_extra_mmlu_pro_config_sha256_is_stable_across_processes():
    """Fix #1: task_evidence('mmlu_pro_biology', ...) produces identical config_sha256 across separate Python processes."""
    import subprocess
    import sys

    code = (
        "import datasets; "
        "rows = [{'question': f'q{i}', 'options': ['A', 'B'], 'answer': 'A', 'answer_index': 0, "
        "'cot_content': '', 'category': 'biology', 'src': 's'} for i in range(6)]; "
        "ds = datasets.DatasetDict({'test': datasets.Dataset.from_list(rows), 'validation': datasets.Dataset.from_list(rows)}); "
        "datasets.load_dataset = lambda *a, **kw: ds; "
        "from abliterant_eval.capability import task_evidence; "
        "print(task_evidence('mmlu_pro_biology', 5, 1024)['mmlu_pro_biology']['config_sha256'])"
    )
    h1 = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    h2 = subprocess.check_output([sys.executable, "-c", code], text=True).strip()
    assert len(h1) == 64 and h1 == h2


@_requires("local")
def test_local_extra_trajectory_kl_extreme_float64_logits():
    """Real PyTorch verification of M1: extreme identical float64 logits return exact 0.0; nonfinite KL is INVALID."""
    import torch

    from abliterant_eval.fidelity.trajectory_kl import trajectory_kl

    x = torch.tensor([[1e308, -1e308]], dtype=torch.float64)
    r = trajectory_kl(x, x, torch.tensor([True]))
    assert r.validity == "valid"
    assert r.mean_kl == 0.0 and r.total_kl == 0.0 and r.max_kl == 0.0

    r_bad = trajectory_kl(
        torch.tensor([[0.0, 0.0]], dtype=torch.float64),
        torch.tensor([[1e308, -1e308]], dtype=torch.float64),
        torch.tensor([True]),
    )
    assert r_bad.validity == "invalid"
    assert r_bad.mean_kl is None and r_bad.total_kl is None and r_bad.max_kl is None


@_requires("local")
def test_local_extra_kl_records_structural_tensor_and_mtp_summary(checkpoints, tmp_path):
    """P1-7: abliterant-eval kl records base_tensor_summary and per-model tensor_summary including dropped MTP/vision counts."""
    import torch
    from safetensors.torch import load_file, save_file

    base_with_mtp = Path(shutil.copytree(checkpoints["base"], tmp_path / "base_mtp"))
    cand_dropped = Path(shutil.copytree(checkpoints["tuned"], tmp_path / "cand_dropped"))
    base_file = base_with_mtp / "model.safetensors"
    base_weights = {k: v.clone() for k, v in load_file(base_file).items()}
    base_weights["mtp.fc.weight"] = torch.ones((4, 4), dtype=torch.bfloat16)
    base_weights["mtp.layers.0.weight"] = torch.ones((4, 4), dtype=torch.bfloat16)
    base_weights["model.visual.patch_embed.weight"] = torch.ones((4, 4), dtype=torch.bfloat16)
    base_weights["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"] = torch.ones(
        (4, 4), dtype=torch.bfloat16
    )
    save_file(base_weights, base_file, metadata={"format": "pt"})

    # Candidate keeps vision tensor but drops both mtp.* tensors and the PLE shard tensor
    cand_file = cand_dropped / "model.safetensors"
    cand_weights = {k: v.clone() for k, v in load_file(cand_file).items()}
    cand_weights["model.visual.patch_embed.weight"] = torch.ones((4, 4), dtype=torch.bfloat16)
    save_file(cand_weights, cand_file, metadata={"format": "pt"})

    out = tmp_path / "kl_struct.json"
    assert (
        main(
            [
                "kl",
                "--base",
                str(base_with_mtp),
                "--models",
                f"dropped={cand_dropped}",
                "--prompts",
                str(_prompts(tmp_path)),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    doc = json.loads(out.read_text(encoding="utf-8"))
    base_sum = doc["base_tensor_summary"]
    cand_sum = doc["models"]["dropped"]["tensor_summary"]
    assert base_sum["mtp_tensors"] == 2 and base_sum["vision_tensors"] == 1 and base_sum["ple_tensors"] == 1
    assert base_sum["missing_vs_base_keys_count"] == 0
    assert cand_sum["mtp_tensors"] == 0 and cand_sum["vision_tensors"] == 1 and cand_sum["ple_tensors"] == 0
    assert cand_sum["missing_vs_base_keys_count"] == 3
    assert base_sum["stored_tensors"] - cand_sum["stored_tensors"] == 3
