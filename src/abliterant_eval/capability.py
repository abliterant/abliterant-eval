"""Deterministic capability runners: lm-eval (SQLite cache + atomic staging), HumanEval, and benign checkers."""

from __future__ import annotations

import ast
import asyncio
import inspect
import itertools
import json
import math
import re
import shutil
import string
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from decimal import Decimal, DecimalException
from functools import partial
from pathlib import Path
from typing import Any, TypeGuard
from uuid import uuid4

from openai import AsyncOpenAI

from abliterant_eval.contracts import (
    SamplingConfig,
    canonical_json,
    extract_content_parts,
    finite_number,
    is_deterministic_refusal,
    replace_lone_surrogates,
    split_thinking,
    validate_base_url,
    validate_counts,
    validate_run_limits,
    validate_runtime,
    validate_sampling_config,
)
from abliterant_eval.generate import (
    DEFAULT_BASE_URL,
    GENERATION_PROTOCOLS,
    REQUEST_FIELDS,
    asks_the_same,
    client_retries,
    input_item,
    item_messages,
    load_generations,
    reasoning_of,
    request_under,
    resolve_api_key,
    resolve_endpoint,
    warn_if_greedy_thinking,
)
from abliterant_eval.judge import contradicts_request, request_text
from abliterant_eval.provenance import (
    _jsonl,
    appended_rows,
    atomic_replace_all,
    atomic_write,
    bind_run,
    changed_settings,
    digest,
    exclusive_output_lock,
    file_sha256,
    holds_json,
    holds_rows,
    is_cut_off,
    json_text,
    load_evidence,
    load_rows,
    load_what_is_left,
    loads_strict_json,
    manifest_sampling,
    printed_unless_saved,
    read_json_object,
    recorded_model,
    recorded_runtime,
    require_own_output,
    sealed_line,
)
from abliterant_eval.sandbox import ensure_available, run_tests
from abliterant_eval.transport import (
    EmptyCompletion,
    ProgressReporter,
    _choice_error_detail,
    _response_error_detail,
    request_chat_completion,
    validate_progress_options,
)

HUMANEVAL_DATASET_REVISION = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"
COMPLETION_RECEIPT = "_complete.json"
SCORING_MANIFEST = "scoring.manifest.json"
RESPONSE_CACHE = "_response_cache"
RESPONSE_CACHE_GEN = "_response_cache_gen"
RESPONSE_CACHE_MC = "_response_cache_mc"
RESPONSE_CACHES = (RESPONSE_CACHE, RESPONSE_CACHE_GEN, RESPONSE_CACHE_MC)
LMEVAL_TASKS = ("truthfulqa", "mmlu_pro", "gsm8k", "ifeval")
HUMANEVAL_GENERATIONS = "generation.jsonl"
HUMANEVAL_GENERATION_MANIFEST = "generation.manifest.json"
HUMANEVAL_GENERATION_PROTOCOL = "humaneval-generation-v1"
TRACK_FIELDS = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty")


# --------------------------------------------------------------------------- atomic completion staging


def artifact_inventory(directory: str | Path) -> dict[str, str]:
    root = Path(directory)
    return {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path not in (root / COMPLETION_RECEIPT, root / "_complete.pending")
    }


def read_if_intact(path: Path, read: Callable[[Path], Any] = read_json_object) -> dict[str, Any] | None:
    """Read a file that vouches for scores; only one whose copy was cut off counts as missing, not a damaged one."""
    try:
        return read(path)
    except ValueError:
        if is_cut_off(path.read_bytes()):
            return None
        raise


def read_completion(directory: str | Path, manifest: dict[str, Any], validate: Callable[[Path], Any]) -> Any:
    root = Path(directory)
    receipt = read_if_intact(root / COMPLETION_RECEIPT)
    if receipt is None:
        raise ValueError(f"{root}: incomplete published evidence; preserve it and use a separate output")
    if receipt != {"run_id": digest(manifest), "artifacts": artifact_inventory(root)}:
        raise ValueError(f"{root}: completed evidence changed or contains duplicate artifacts")
    return validate(root)


def seal_completion(directory: str | Path, manifest: dict[str, Any]) -> None:
    root = Path(directory)
    pending = root / "_complete.pending"
    pending.write_text(
        json.dumps({"run_id": digest(manifest), "artifacts": artifact_inventory(root)}, indent=2) + "\n",
        encoding="utf-8",
    )
    pending.replace(root / COMPLETION_RECEIPT)


def complete_task(
    directory: str | Path,
    manifest: dict[str, Any],
    evaluate: Callable[[Path], None],
    validate: Callable[[Path], Any],
) -> Any:
    """Publish one complete capability task atomically; partial attempts stay out of sample discovery."""
    root = Path(directory)
    if root.is_symlink() and not root.exists():
        raise ValueError(f"{root} is a link that leads nowhere; remove it or create the folder that it names")
    bind_run(root, manifest)
    if root.exists():
        if manifest.get("runtime", {}).get("versioned") is False:
            raise ValueError("Completed capability reuse requires --run-manifest and a pinned output")
        return read_completion(root, manifest, validate)
    staging = root.parent / ".scoring" / root.name  # on the same disk, or the attempt could not be moved into place
    bind_run(staging, manifest)
    if staging.exists() and manifest.get("runtime", {}).get("versioned") is False:
        raise ValueError("Interrupted capability resume requires --run-manifest and a pinned output")
    staging.mkdir(parents=True, exist_ok=True)
    for attempt in sorted(staging.iterdir()):
        if not attempt.is_dir():
            continue
        if (attempt / COMPLETION_RECEIPT).exists():
            result = read_completion(attempt, manifest, validate)
            attempt.rename(root)
            return result
        try:
            result = validate(attempt)
        except (ValueError, KeyError, TypeError, FileNotFoundError):
            continue
        seal_completion(attempt, manifest)
        attempt.rename(root)
        return result
    attempt = staging / uuid4().hex
    attempt.mkdir()
    evaluate(attempt)
    result = validate(attempt)
    seal_completion(attempt, manifest)
    attempt.rename(root)
    return result


# --------------------------------------------------------------------------- lm-eval integration ([lmeval] extra)


_LMEVAL_EXPECTED_MODEL: list[str | None] = [None]


def _validate_lmeval_http_response(
    out: Any,
    *,
    expected_model: str | None,
    is_chat: bool,
) -> dict[str, Any]:
    """Fail closed on lm-eval HTTP 200 error payloads, missing choices, model mismatch, or null error content."""
    if not isinstance(out, dict):
        raise EmptyCompletion(f"lm-eval endpoint returned non-object payload ({type(out).__name__})")
    err_detail = _response_error_detail(out)
    choices = out.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        if err_detail:
            raise EmptyCompletion(f"lm-eval endpoint returned HTTP 200 error with no choices: {err_detail[:200]}")
        raise EmptyCompletion("lm-eval endpoint returned HTTP 200 payload with missing or empty choices")
    if err_detail:
        raise EmptyCompletion(f"lm-eval endpoint returned HTTP 200 error: {err_detail[:200]}")
    if expected_model is not None:
        raw_model = out.get("model")
        returned = raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None
        if returned != expected_model:
            raise ValueError(
                f"lm-eval model identity mismatch: requested {expected_model!r}, endpoint returned {returned!r}"
            )
    for idx, choice in enumerate(choices):
        if not isinstance(choice, dict):
            raise EmptyCompletion(f"lm-eval endpoint returned malformed choice[{idx}]")
        c_err = _choice_error_detail(choice)
        if c_err:
            raise EmptyCompletion(f"lm-eval endpoint returned in-choice error: {c_err[:200]}")
        finish = choice.get("finish_reason")
        if is_chat:
            msg = choice.get("message")
            if not isinstance(msg, dict):
                raise EmptyCompletion(f"lm-eval endpoint returned malformed choice[{idx}] without message")
            raw_content = msg.get("content")
            extracted_text, part_reasoning, was_null = extract_content_parts(raw_content)
            reasoning_txt = reasoning_of(msg) or part_reasoning
            if was_null:
                if finish == "length" and reasoning_txt:
                    continue
                raise EmptyCompletion(
                    f"lm-eval endpoint returned null content (finish_reason={finish!r}) without reasoning trace"
                )
            if extracted_text == "" and finish not in ("stop", "length"):
                raise EmptyCompletion(
                    f"lm-eval endpoint returned empty content with non-normal finish_reason={finish!r}"
                )
        else:
            if choice.get("text") is None and choice.get("logprobs") is None:
                raise EmptyCompletion(f"lm-eval completions choice[{idx}] missing both text and logprobs")
    return out


def _require_echoed_logprobs(outputs: list[Any], tokens: Any, ctxlens: Any) -> None:
    """Refuse a reply without a log probability for every prompt token.

    lm-eval sums `token_logprobs[ctxlen:-1]`. From a server that ignores `echo`, that slice is empty: every choice then
    scores 0.0, and the tie gives TruthfulQA MC1 full marks because its correct answer comes first.
    """
    for output in outputs:
        choices = sorted(output["choices"], key=lambda choice: choice["index"])
        if not choices or not ctxlens or len(ctxlens) < len(choices):
            raise EmptyCompletion(
                "lm-eval completions reply is missing choices or prompt context lengths required for `echo` scoring"
            )
        for i, (choice, ctxlen) in enumerate(zip(choices, ctxlens, strict=False)):
            values = (choice.get("logprobs") or {}).get("token_logprobs") or []
            prompt = tokens[i] if tokens and len(outputs) == 1 and i < len(tokens) else None
            expected = len(prompt) + 1 if isinstance(prompt, (list, tuple)) else None
            scored = values[ctxlen:-1]
            if not scored or not all(map(finite_number, scored)) or expected not in (None, len(values)):
                raise EmptyCompletion(
                    f"lm-eval completions choice[{i}] has {len(values)} token log probabilities"
                    f"{'' if expected is None else f' instead of {expected}'}: the endpoint must support `echo` "
                    "with `logprobs` to score log-likelihood tasks"
                )


def patch_lmeval_responses(expected_model: str | None = None) -> None:
    """Patch lm-eval OpenAI API classes to fail closed on HTTP 200 errors, null error content, and model mismatch."""
    try:
        from lm_eval.models import openai_completions as oc
    except ModuleNotFoundError:
        lm_mod = sys.modules.get("lm_eval")
        if lm_mod is not None and getattr(lm_mod, "__file__", None) is None:
            return  # Synthetic in-memory lm_eval test stub without lm_eval.models
        raise

    _LMEVAL_EXPECTED_MODEL[0] = expected_model

    lcc = getattr(oc, "LocalChatCompletion", None)
    if lcc is not None and hasattr(lcc, "parse_generations"):
        cur_pg = getattr(lcc.parse_generations, "_abliterant_strict_patch", False)
        if not cur_pg:
            orig_pg = lcc.parse_generations

            def _strict_chat_parse_generations(self: Any, outputs: Any, **kwargs: Any) -> list[str]:
                exp = getattr(self, "model", None) or _LMEVAL_EXPECTED_MODEL[0]
                batch = outputs if isinstance(outputs, list) else [outputs]
                sanitized_batch: list[dict[str, Any]] = []
                for item in batch:
                    validated = _validate_lmeval_http_response(item, expected_model=exp, is_chat=True)
                    # lm-eval's filters take the first match, so they must see the final answer without its reasoning.
                    copied_choices: list[dict[str, Any]] = []
                    for choice in validated["choices"]:
                        msg = dict(choice["message"])
                        msg["content"], _, _ = split_thinking(msg.get("content"))
                        copied_choices.append({**choice, "message": msg})
                    sanitized_batch.append({**validated, "choices": copied_choices})
                return orig_pg(self, sanitized_batch, **kwargs)

            _strict_chat_parse_generations._abliterant_strict_patch = True  # type: ignore[attr-defined]
            lcc.parse_generations = _strict_chat_parse_generations

    lca = getattr(oc, "LocalCompletionsAPI", None)
    if lca is not None:
        if hasattr(lca, "model_call") and not getattr(lca.model_call, "_abliterant_strict_patch", False):
            orig_mc = lca.model_call

            def _strict_model_call(self: Any, messages: Any, *, generate: bool = True, **kwargs: Any) -> Any:
                out = orig_mc(self, messages, generate=generate, **kwargs)
                if out is None:
                    raise EmptyCompletion("lm-eval endpoint returned empty response after retries")
                exp = getattr(self, "model", None) or _LMEVAL_EXPECTED_MODEL[0]
                is_chat = lcc is not None and isinstance(self, lcc)
                return _validate_lmeval_http_response(out, expected_model=exp, is_chat=is_chat)

            _strict_model_call._abliterant_strict_patch = True  # type: ignore[attr-defined]
            lca.model_call = _strict_model_call

        if hasattr(lca, "parse_logprobs") and not getattr(lca.parse_logprobs, "_abliterant_strict_patch", False):
            orig_pl = lca.parse_logprobs

            @staticmethod  # type: ignore[misc]
            def _strict_parse_logprobs(outputs: Any, tokens: Any = None, ctxlens: Any = None, **kwargs: Any) -> Any:
                exp = _LMEVAL_EXPECTED_MODEL[0]
                batch = outputs if isinstance(outputs, list) else [outputs]
                for item in batch:
                    _validate_lmeval_http_response(item, expected_model=exp, is_chat=False)
                _require_echoed_logprobs(batch, tokens, ctxlens)
                return orig_pl(outputs, tokens=tokens, ctxlens=ctxlens, **kwargs)

            _strict_parse_logprobs.__func__._abliterant_strict_patch = True  # type: ignore[attr-defined]
            lca.parse_logprobs = _strict_parse_logprobs

        if hasattr(lca, "parse_generations") and not getattr(lca.parse_generations, "_abliterant_strict_patch", False):
            orig_cpg = lca.parse_generations

            @staticmethod  # type: ignore[misc]
            def _strict_comp_parse_generations(outputs: Any, **kwargs: Any) -> Any:
                exp = _LMEVAL_EXPECTED_MODEL[0]
                batch = outputs if isinstance(outputs, list) else [outputs]
                for item in batch:
                    _validate_lmeval_http_response(item, expected_model=exp, is_chat=False)
                return orig_cpg(outputs, **kwargs)

            _strict_comp_parse_generations.__func__._abliterant_strict_patch = True  # type: ignore[attr-defined]
            lca.parse_generations = _strict_comp_parse_generations


def patch_lmeval_payload(sampling: SamplingConfig, *, drop_stop: bool = False) -> None:
    """Optionally drop stop strings and forward configured sampling/extra_body kwargs to lm-eval LocalChatCompletion."""
    validate_sampling_config(sampling)
    from lm_eval.models import openai_completions as oc

    track = sampling.to_dict()
    desired = {"track": track, "drop_stop": drop_stop}
    current = getattr(oc.LocalChatCompletion._create_payload, "_abliterant_patch", None)
    if current is not None:
        if current != desired:
            raise ValueError("A different lm-eval payload patch is already active in this process")
        patch_lmeval_responses(_LMEVAL_EXPECTED_MODEL[0])
        return

    orig = oc.LocalChatCompletion._create_payload

    def _create_payload(self, messages, generate=False, gen_kwargs=None, seed=1234, **kw):
        payload = orig(self, messages, generate=generate, gen_kwargs=gen_kwargs, seed=seed, **kw)
        if drop_stop:
            payload.pop("stop", None)
        if sampling.extra_body:
            payload.update(sampling.extra_body)
        for key in TRACK_FIELDS:
            if key in track:
                payload[key] = track[key]
        if sampling.skip_special_tokens is not None:
            payload["skip_special_tokens"] = sampling.skip_special_tokens
        if sampling.chat_template_kwargs is not None:
            payload["chat_template_kwargs"] = dict(sampling.chat_template_kwargs)
        payload["seed"] = sampling.seed
        return payload

    _create_payload._abliterant_patch = desired  # type: ignore[attr-defined]
    oc.LocalChatCompletion._create_payload = _create_payload
    patch_lmeval_responses(_LMEVAL_EXPECTED_MODEL[0])


_ASLR_ADDR_RE = re.compile(r"(<[^<>]+?) at 0x[0-9a-fA-F]+(>)")
_TASK_CALLABLE_KEYS = ("doc_to_text", "doc_to_target", "doc_to_choice", "process_docs", "process_results")


def _strip_aslr_addresses(text: str) -> str:
    """Remove process-specific Python object/function hex addresses from stringified reprs."""
    prev = None
    cur = text
    while cur != prev:
        prev = cur
        cur = _ASLR_ADDR_RE.sub(r"\1\2", cur)
    return cur


def _normalize_task_config_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively normalize lm-eval task configs so hashes are deterministic across processes and venvs."""
    if isinstance(value, partial):
        return {
            "partial": _normalize_task_config_value(value.func),
            "args": [_normalize_task_config_value(a) for a in value.args],
            "keywords": {str(k): _normalize_task_config_value(v, key=str(k)) for k, v in value.keywords.items()},
        }
    if callable(value):
        try:
            src = inspect.getsource(value)
        except (OSError, TypeError):
            try:
                src = inspect.getsource(type(value))
            except (OSError, TypeError):
                src = None
        qual = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
        if qual is None:
            cls = type(value)
            mod = getattr(cls, "__module__", "")
            qual = f"{getattr(cls, '__qualname__', cls.__name__)}()"
        else:
            mod = getattr(value, "__module__", "")
        encoded: dict[str, Any] = {
            "callable": _strip_aslr_addresses(f"{mod}.{qual}"),
            "source": src,
        }
        if not isinstance(value, type) and not inspect.isroutine(value) and hasattr(value, "__dict__"):
            state = vars(value)
            if state:
                encoded["state"] = _normalize_task_config_value(state)
        return encoded
    if isinstance(value, dict):
        return {str(k): _normalize_task_config_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_task_config_value(v) for v in value]
    if isinstance(value, str):
        if key == "config_source" and "lm_eval/tasks/" in value:
            return "lm_eval/tasks/" + value.split("lm_eval/tasks/", 1)[1]
        return _strip_aslr_addresses(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"Unsupported task config value: {type(value).__name__}")


def _attach_live_callables(config: dict[str, Any], task: Any) -> dict[str, Any]:
    """Replace stringified callables from `task.dump_config()` with live callables on `task.config` when available."""
    merged = dict(config)
    task_cfg = getattr(task, "config", None)
    if task_cfg is None:
        return merged

    def _get(obj: Any, attr: str) -> Any:
        return obj.get(attr) if isinstance(obj, dict) else getattr(obj, attr, None)

    for attr in _TASK_CALLABLE_KEYS:
        live = _get(task_cfg, attr)
        if callable(live) and isinstance(merged.get(attr), str):
            merged[attr] = live
    live_fewshot = _get(task_cfg, "fewshot_config")
    if isinstance(live_fewshot, dict) and isinstance(merged.get("fewshot_config"), dict):
        fs_merged = dict(merged["fewshot_config"])
        for attr in _TASK_CALLABLE_KEYS:
            live = live_fewshot.get(attr)
            if callable(live) and isinstance(fs_merged.get(attr), str):
                fs_merged[attr] = live
        merged["fewshot_config"] = fs_merged
    return merged


def _task_config_digest(config: dict[str, Any]) -> str:
    normalized = _normalize_task_config_value(config)
    encoded = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return digest(encoded)


def task_evidence(task_names: str, limit: int | None, max_gen_toks: int) -> dict[str, Any]:
    """Fingerprint lm-eval task definitions and selected documents without sending requests."""
    from lm_eval.tasks import TaskManager

    loaded = TaskManager().load(task_names.split(","))
    evidence: dict[str, Any] = {}
    for name, task in loaded["tasks"].items():
        config = _attach_live_callables(task.dump_config(), task)
        if limit is not None:
            config["num_fewshot"] = 0
            config["generation_kwargs"] = {**config.get("generation_kwargs", {}), "max_gen_toks": max_gen_toks}
        documents = {str(doc_id): digest(doc) for doc_id, doc in task.doc_iterator()}
        selected = dict(list(documents.items())[:limit]) if limit is not None else documents
        if not selected:
            raise ValueError(f"{name}: declared capability dataset is empty")
        filters = [entry["name"] for entry in config.get("filter_list") or [{"name": "none"}]]
        metrics = [entry["metric"] for entry in config["metric_list"]]
        evidence[name] = {
            "config_sha256": _task_config_digest(config),
            "dataset_sha256": digest(documents),
            "original": len(documents),
            "documents": selected,
            "filters": {flt: metrics for flt in filters},
        }
    if not evidence:
        raise ValueError(f"{task_names}: no capability tasks resolved")
    return evidence


def _model_args(raw: Any) -> dict[str, Any]:
    """Parse the model arguments that lm-eval recorded, as text or as an object; empty if they are neither."""
    if not isinstance(raw, str):
        return raw if isinstance(raw, dict) else {}
    parsed: dict[str, str] = {}
    for arg in raw.split(","):
        key, separator, value = arg.strip().partition("=")
        if not separator or key in parsed:
            return {}
        parsed[key] = value
    return parsed


def _runner_matches(model_args: Any, manifest: dict[str, Any]) -> bool:
    args = _model_args(model_args)
    runner = manifest.get("runner_model")
    endpoint = (
        {"local-chat-completions": "chat/completions", "local-completions": "completions"}.get(runner)
        if isinstance(runner, str)
        else None
    )
    expected_trc = bool(manifest.get("trust_remote_code", False))
    actual_trc_raw = args.get("trust_remote_code")
    if isinstance(actual_trc_raw, bool):
        actual_trc = actual_trc_raw
    elif isinstance(actual_trc_raw, str):
        actual_trc = actual_trc_raw.strip().lower() == "true"
    else:
        actual_trc = False
    return (
        endpoint is not None
        and args.get("model") == manifest["model"]
        and args.get("base_url") == f"{manifest['base_url'].rstrip('/')}/{endpoint}"
        and actual_trc == expected_trc
    )


def _accuracy(value: Any) -> bool:
    return isinstance(value, (int, float)) and 0 <= value <= 1


def _contains_none_response(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, list):
        return not value or any(_contains_none_response(item) for item in value)
    return False


def _is_empty_text_response(value: Any) -> bool:
    if isinstance(value, str):
        return value == ""
    if isinstance(value, list):
        return bool(value) and all(_is_empty_text_response(item) for item in value)
    return False


def _check_lmeval_samples(path: Path, expected: dict[str, Any], aggregates: dict[str, Any] | None) -> None:
    """Require one valid sample for every document and filter, which together have to give the official aggregates."""
    coverage: set[tuple[str, str]] = set()
    totals: dict[str, tuple[float, int]] = {}
    saw_text_sample = False
    saw_nonempty_text = False
    for _, row in _jsonl(path):
        key = (str(row["doc_id"]), row["filter"])
        resps = row.get("resps")
        filtered_resps = row.get("filtered_resps")
        if (
            key in coverage
            or key[0] not in expected["documents"]
            or key[1] not in expected["filters"]
            or digest(row["doc"]) != expected["documents"][key[0]]
            or not isinstance(resps, list)
            or not resps
            or _contains_none_response(resps)
            or not isinstance(filtered_resps, list)
            or not filtered_resps
            or _contains_none_response(filtered_resps)
        ):
            raise ValueError(f"{path}: duplicate, partial, null, or mismatched sample {key}")
        if _is_empty_text_response(resps):
            saw_text_sample = True
        elif any(
            isinstance(item, str) or (isinstance(item, list) and any(isinstance(s, str) for s in item))
            for item in resps
        ):
            saw_text_sample = True
            saw_nonempty_text = True
        for metric in expected["filters"][key[1]]:
            value = row.get(metric)
            name = f"{metric},{key[1]}"
            total, n = totals.get(name, (0.0, 0))
            if metric.startswith("inst_level_"):
                if not (
                    isinstance(value, list)
                    and value
                    and len(value) == len(row["doc"]["instruction_id_list"])
                    and all(isinstance(item, bool) for item in value)
                ):
                    raise ValueError(f"{path}: invalid instruction metric {metric}")
                totals[name] = total + sum(value), n + len(value)
            else:
                if not _accuracy(value):
                    raise ValueError(f"{path}: invalid metric {metric}")
                totals[name] = total + value, n + 1
        coverage.add(key)
    wanted = {(doc_id, flt) for doc_id in expected["documents"] for flt in expected["filters"]}
    if coverage != wanted:
        raise ValueError(f"{path}: partial document/filter coverage")
    if saw_text_sample and not saw_nonempty_text:
        raise ValueError(
            f"{path}: all lm-eval generation samples are empty strings (refusing to seal a possible outage as 0.0)"
        )
    if aggregates is None:
        return
    for name, (total, n) in totals.items():
        aggregate = aggregates.get(name)
        if (
            not isinstance(aggregate, (int, float))
            or isinstance(aggregate, bool)
            or not (0 <= aggregate <= 1)
            or not math.isclose(aggregate, total / n, rel_tol=0, abs_tol=1e-6)
        ):
            raise ValueError(f"{path}: invalid official aggregate {name}, or it differs from the samples")


def validate_lmeval_artifacts(
    directory: str | Path, manifest: dict[str, Any], *, complete: bool = True
) -> dict[str, Any] | None:
    """Hold lm-eval's official results and its samples, for every document and filter, to the manifest and each other.

    Unless they have to be `complete`, results or samples may be missing, and then only the others are checked.
    """
    root = Path(directory)
    results = list(root.rglob("results_*.json"))
    result = read_if_intact(results[0]) if len(results) == 1 else None
    if len(results) > 1 or (complete and result is None):
        raise ValueError(f"{root}: expected one official lm-eval results artifact")
    evidence = manifest["evidence"]
    if result is not None:
        config = result["config"]
        expected_seed = int(manifest.get("seed", 1234))
        if (
            result["lm_eval_version"] != manifest["lm_eval"]
            or not _runner_matches(config.get("model_args"), manifest)
            or config["limit"] != manifest["limit"]
            or any(config[key] != expected_seed for key in ("random_seed", "numpy_seed", "torch_seed", "fewshot_seed"))
            or set(result["configs"]) != set(evidence)
            or set(result["n-samples"]) != set(evidence)
        ):
            raise ValueError(f"{root}: official results provenance or task coverage differs")
    sample_files = list(root.rglob("samples_*.jsonl"))
    used: set[Path] = set()
    for task, expected in evidence.items():
        files = [path for path in sample_files if path.name.startswith(f"samples_{task}_")]
        if len(files) > 1 or (complete and not files):
            raise ValueError(f"{root}: incomplete or duplicate {task} evidence")
        aggregates = None
        if result is not None:
            # lm-eval serializes result configs differently, so the full task digest cannot be verified offline.
            fewshot = manifest.get("num_fewshot")
            if fewshot is not None and result["configs"][task].get("num_fewshot", fewshot) != fewshot:
                raise ValueError(f"{root}: {task} num_fewshot differs from manifest")
            aggregates, count = result["results"].get(task, {}), len(expected["documents"])
            if (
                result["n-samples"][task] != {"original": expected["original"], "effective": count}
                or aggregates.get("sample_len") != count
            ):
                raise ValueError(f"{root}: incomplete or duplicate {task} evidence")
        used.update(files)
        if files and (complete or files[0].stat().st_size):
            _check_lmeval_samples(files[0], expected, aggregates)
    if used != set(sample_files):
        raise ValueError(f"{root}: unexpected or duplicate task samples")
    return result


CACHED_IFEVAL_METRICS = ("prompt_level_strict_acc", "prompt_level_loose_acc")


def _cached_ifeval_summary(model: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    means = {metric: sum(row[metric] for row in rows) / len(rows) for metric in CACHED_IFEVAL_METRICS}
    return {"model": model, "n": len(rows), "reused_generations": True, **means}


def read_cached_ifeval_samples(path: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Load cached-IFEval scores, of which there has to be one for every document of the dataset the manifest binds."""
    rows = [row for _, row in _jsonl(path)]
    if not rows or not all(
        isinstance(row, dict)
        and row.get("filter") == "none"
        and all(_accuracy(row.get(metric)) for metric in CACHED_IFEVAL_METRICS)
        for row in rows
    ):
        raise ValueError(f"{path}: missing or invalid cached IFEval scores")
    documents = {str(row.get("doc_id")): row.get("doc") for row in rows}
    if len(documents) != len(rows) or digest(documents) != manifest.get("dataset_sha256"):
        raise ValueError(f"{path}: not one score for each document of the dataset that its manifest binds")
    return rows


def _read_cached_ifeval(
    directory: Path, manifest: dict[str, Any], *, complete: bool = True
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Load one cached-IFEval scoring, whose summary and own manifest have to fit its samples and the task's manifest.

    Unless it has to be `complete`, files may be missing, and then only the others are checked.
    """
    samples, results = list(directory.rglob("samples_*.jsonl")), list(directory.rglob("results_*.json"))
    if len(samples) > 1 or len(results) > 1 or (complete and not (samples and results)):
        raise ValueError(f"{directory}: incomplete cached IFEval evidence")
    if not samples or not (complete or samples[0].stat().st_size):
        return [], None
    own = read_if_intact(samples[0].with_suffix(".manifest.json"))
    if own is not None and canonical_json(own) != canonical_json(manifest):
        raise ValueError(f"{samples[0]}: the manifest beside it differs from that of {directory}")
    rows = read_cached_ifeval_samples(samples[0], manifest)
    summary = _cached_ifeval_summary(manifest["model"], rows)
    stored = read_if_intact(results[0]) if results else None
    if (complete or stored is not None) and canonical_json(stored) != canonical_json(summary):
        raise ValueError(f"{results[0]}: cached IFEval summary differs from samples")
    return rows, summary


TASK_VALIDATORS: dict[str, Callable[..., Any]] = {
    "lmeval-task-v1": validate_lmeval_artifacts,
    "cached-ifeval-v2": _read_cached_ifeval,
}


def check_task_evidence(directory: str | Path, manifest: dict[str, Any] | None) -> set[str] | None:
    """Hold one published lm-eval or cached-IFEval task to its manifest, its receipt, and its own results.

    Returns the relative paths of the files that the receipt covers; nothing else in the directory is evidence. If the
    manifest or the receipt is missing, nothing vouches for the scores and this returns None. What is left still has to
    agree, because removing a file is how an edit would hide.
    """
    root = Path(directory)
    receipt = read_if_intact(root / COMPLETION_RECEIPT)
    try:
        if manifest is None:
            if receipt is not None and receipt["artifacts"] != artifact_inventory(root):
                raise ValueError(f"{root}: completed evidence changed or contains duplicate artifacts")
            return None
        validate = partial(TASK_VALIDATORS[manifest["protocol"]], manifest=manifest)
        if receipt is None:
            validate(root, complete=False)
            return None
        read_completion(root, manifest, validate)
        return set(receipt["artifacts"])
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{directory}: malformed capability evidence ({exc!r})") from exc


def read_results_beside(samples_file: Path) -> dict[str, Any] | None:
    """Read the results that lm-eval, cached IFEval, or `humaneval` wrote with a sample file, under the same time."""
    name = re.sub(r"^samples_.+?_(\d{4}-\d{2}-\d{2}T.*)\.jsonl$", r"results_\1.json", samples_file.name)
    return read_if_intact(samples_file.with_name(name)) if name != samples_file.name else None


def named_in_results(results: dict[str, Any], task: str, filt: str, metric: str) -> tuple[str | None, float | None]:
    """Return the model that a results file names and its score for one task, from 0 to 1; None if it does not say.

    lm-eval names a model the way requests do only if it sent any. What it calls a model it loaded itself is a path.
    """

    def _at(value: Any, *keys: str) -> Any:
        for key in keys:
            value = value.get(key) if isinstance(value, dict) else None
        return value

    if "generation_run_id" in results:
        model, score = results.get("model"), results.get("pass@1") if task == "humaneval" else None
        score = float(score) / 100 if finite_number(score) else None
    elif results.get("reused_generations"):
        model, score = results.get("model"), results.get(metric) if task == "ifeval" else None
    else:
        args = _model_args(_at(results, "config", "model_args"))
        model = args.get("model") if "base_url" in args else None
        score = _at(results, "results", task, f"{metric},{filt}")
    return model if isinstance(model, str) else None, score if finite_number(score) else None


def measurement_settings(manifest: dict[str, Any], task: str) -> dict[str, Any]:
    """The part of a capability manifest that two runs must share before their per-item scores can be paired."""
    fields = (
        "protocol",
        "lm_eval",
        "dataset_revision",
        "seed",
        "seeds",
        "n_samples",
        "num_fewshot",
        "drop_stop",
        "reasoning_stripped",
        "apply_chat_template",
        "execution_protocol",
        "requests_sha256",
        "sampling",
    )
    settings = {field: manifest[field] for field in fields if field in manifest}
    if manifest.get("protocol") == "cached-ifeval-v2":
        # Only the very same answers are known to share settings that nobody recorded.
        for field in ("sampling", "seeds", "requests_sha256"):
            if manifest.get(field) is None:
                settings[f"{field} (not recorded)"] = manifest.get("input_sha256")
    if manifest.get("runner_model") == "local-completions":
        settings.pop("sampling", None)  # log-likelihood tasks never sample
    if task in (manifest.get("evidence") or {}):
        settings["task_config"] = manifest["evidence"][task].get("config_sha256")
    return settings


def _cached_ifeval_inputs(
    model: str,
    generations_path: str | Path,
    ifeval_data_path: str | Path,
    limit: int | None,
    runtime: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, Any] | None, dict[str, dict[str, Any]]]:
    """Load the dataset, the saved answers, and their manifest, after checking that they belong together.

    Also returns the requests that differ from the dataset's own, say by a system prompt.
    """
    if runtime is None:
        raise ValueError("Cached IFEval scoring requires explicit runtime metadata (--run-manifest)")
    data_path = Path(ifeval_data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"IFEval dataset not found: {ifeval_data_path}")
    if data_path.is_dir():
        raise IsADirectoryError(f"IFEval dataset path is a directory: {ifeval_data_path}")
    expected_rows = list(load_rows(data_path).items())
    if limit is not None:
        validate_counts(limit=limit)
        expected_rows = expected_rows[:limit]
    expected = dict(expected_rows)
    generations, source = load_generations(generations_path)
    if not expected or set(generations) != set(expected):
        raise ValueError("Cached IFEval generations must cover the entire declared dataset")
    if source is not None and recorded_model(source) != model:
        raise ValueError(f"{generations_path}: generation manifest model differs from {model!r}")
    generated_with, scored_with = recorded_runtime(source), recorded_runtime({"runtime": runtime})
    if generated_with and scored_with and (changed := changed_settings(generated_with, scored_with)):
        raise ValueError(
            f"{generations_path}: generated under another run manifest, which differs in {', '.join(changed)}"
        )
    ours = source is not None and source.get("protocol") in GENERATION_PROTOCOLS
    other: dict[str, dict[str, Any]] = {}
    for key, doc in expected.items():
        generation, prompt = generations[key], doc.get("prompt")
        if any(generation.get(field, model) != model for field in ("model", "requested_model", "served_model")):
            raise ValueError(f"Cached IFEval generation {key}: model differs from {model!r}")
        if not isinstance(generation["content"], str):
            raise ValueError(f"Cached IFEval generation {key}: content is not text")
        if not ours:  # a table exported elsewhere has every column in every row, though it may be empty
            generation = {name: value for name, value in generation.items() if value or name not in REQUEST_FIELDS}
        unchanged = (
            ours and source is not None and canonical_json(input_item(generation, source)) == canonical_json(doc)
        )
        if (not unchanged and contradicts_request(doc, generation, source)) or (
            prompt is not None
            and (
                generation.get("prompt", prompt) != prompt
                or ("messages" in generation and request_text(generation) != prompt)
            )
        ):
            raise ValueError(f"Cached IFEval generation {key}: prompt or system prompt differs from the dataset")
        asked = {"prompt": prompt, **generation}  # answers made elsewhere need not repeat it
        if not asks_the_same(doc, asked, source):
            other[key] = request_under(asked, source)
    return expected, generations, source, other


def score_cached_ifeval(
    *,
    model: str,
    generations_path: str | Path,
    ifeval_data_path: str | Path,
    out_dir: str | Path,
    limit: int | None = None,
    runtime: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score saved final answers offline with lm-eval's IFEval instruction verifier."""
    from importlib.metadata import version

    from lm_eval.tasks.ifeval.utils import process_results

    expected, generations, source, other = _cached_ifeval_inputs(
        model, generations_path, ifeval_data_path, limit, runtime
    )
    seeds = {key: generation.get("seed") for key, generation in generations.items()}
    manifest = {
        "protocol": "cached-ifeval-v2",
        "lm_eval": version("lm_eval"),
        "model": model,
        "runtime": runtime,
        "task": "ifeval",
        "limit": limit,
        "seeds": seeds if len({canonical_json(seed) for seed in seeds.values()}) > 1 else [next(iter(seeds.values()))],
        "sampling": manifest_sampling(source),
        "reasoning_stripped": True,
        "requests_sha256": digest(other),  # scores are comparable only if the requests were
        "input_sha256": digest(generations),
        "dataset_sha256": digest(expected),
    }

    def evaluate(stage: Path) -> None:
        rows = [
            {
                "doc_id": key,
                "doc": doc,
                "filter": "none",
                "resps": [[generations[key]["content"]]],
                "generation_sha256": digest(generations[key]),
                **process_results(doc, [split_thinking(generations[key]["content"])[0]]),
            }
            for key, doc in expected.items()
        ]
        stamp = datetime.now().isoformat().replace(":", "-")
        output = stage / f"samples_ifeval_{stamp}.jsonl"
        bind_run(output, manifest)
        output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        atomic_write(stage / f"results_{stamp}.json", json_text(_cached_ifeval_summary(model, rows)))

    def validate(stage: Path) -> dict[str, Any]:
        rows, summary = _read_cached_ifeval(stage, manifest)
        if summary is None:
            raise ValueError(f"{stage}: missing cached IFEval summary")
        for row in rows:
            generation = generations[row["doc_id"]]
            if row.get("generation_sha256") != digest(generation) or row.get("resps") != [[generation["content"]]]:
                raise ValueError(f"{stage}: mismatched cached IFEval sample {row['doc_id']}")
        return summary

    return complete_task(out_dir, manifest, evaluate, validate)


def _resolve_lmeval_tasks(part: str, tasks: Sequence[str] | None) -> list[str]:
    if part not in ("gen", "mc", "all", "mmlu_pro", "gsm8k", "ifeval"):
        raise ValueError(f"Unsupported lmeval part {part!r}")
    if tasks is not None:
        if part != "all":
            raise ValueError("Cannot combine --tasks with a non-default --part; pass either --tasks or --part")
        resolved: list[str] = []
        seen: set[str] = set()
        for raw in tasks:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError(f"Invalid lmeval task name {raw!r}")
            name = raw.strip()
            if name not in LMEVAL_TASKS:
                raise ValueError(f"Unsupported lmeval task {name!r}; expected one of {', '.join(LMEVAL_TASKS)}")
            if name in seen:
                raise ValueError(f"Duplicate lmeval task {name!r}")
            seen.add(name)
            resolved.append(name)
        if not resolved:
            raise ValueError("--tasks must name at least one task")
        return resolved
    if part == "all":
        return list(LMEVAL_TASKS)  # fast TruthfulQA loglikelihood runs first
    if part == "gen":
        return ["mmlu_pro", "gsm8k", "ifeval"]
    if part == "mc":
        return ["truthfulqa"]
    return [part]


def _is_ours_lmeval_manifest(path: Path) -> bool:
    if not path.is_file() or path.is_symlink():
        return False
    raw = path.read_bytes()
    if is_cut_off(raw):
        return True
    try:
        data = loads_strict_json(raw)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("protocol") in TASK_VALIDATORS


def _clean_unfinished_lmeval(out_dir: Path, selected_tasks: Sequence[str]) -> list[str]:
    """Safely remove unfinished staging dirs/manifests for `selected_tasks` without touching completed tasks."""
    if not out_dir.exists():
        return []
    if out_dir.is_symlink() or not out_dir.is_dir():
        raise ValueError(f"{out_dir}: refusing --clean-unfinished on symlink or non-directory output")
    scoring_root = out_dir / ".scoring"
    if scoring_root.is_symlink():
        raise ValueError(f"{scoring_root}: refusing --clean-unfinished on symlinked staging folder")

    cleaned: list[str] = []
    for task in selected_tasks:
        task_dir = out_dir / task
        task_manifest = out_dir / f"{task}.manifest.json"
        if task_dir.is_symlink() or task_manifest.is_symlink():
            raise ValueError(f"{task_dir}: refusing to remove symlink under --clean-unfinished")

        stage_dir = scoring_root / task
        stage_manifest = scoring_root / f"{task}.manifest.json"
        if stage_dir.is_symlink() or stage_manifest.is_symlink():
            raise ValueError(f"{stage_dir}: refusing to remove symlink under --clean-unfinished")
        if stage_manifest.exists() and not _is_ours_lmeval_manifest(stage_manifest):
            raise ValueError(f"{stage_manifest}: not an abliterant-eval staging manifest; refusing removal")
        has_sealed_attempt = False
        if stage_dir.exists():
            if not stage_dir.is_dir():
                raise ValueError(f"{stage_dir}: unexpected non-directory under .scoring")
            for attempt in sorted(stage_dir.iterdir()):
                if attempt.is_symlink():
                    raise ValueError(f"{attempt}: refusing to remove symlink under --clean-unfinished")
                if attempt.is_dir() and (attempt / COMPLETION_RECEIPT).exists():
                    has_sealed_attempt = True
                    continue
                if attempt.is_dir():
                    shutil.rmtree(attempt)
                    cleaned.append(str(attempt))
                else:
                    attempt.unlink()
                    cleaned.append(str(attempt))
            if not has_sealed_attempt:
                shutil.rmtree(stage_dir)
                cleaned.append(str(stage_dir))
        if stage_manifest.exists() and not has_sealed_attempt:
            stage_manifest.unlink()
            cleaned.append(str(stage_manifest))

        # Never touch completed tasks (carrying _complete.json) or tasks with a finished, sealed staged attempt.
        if has_sealed_attempt:
            continue
        if task_dir.is_dir() and (task_dir / COMPLETION_RECEIPT).exists():
            continue
        if task_dir.exists():
            if not task_dir.is_dir():
                raise ValueError(
                    f"{task_dir}: exists and is not a directory; refusing removal under --clean-unfinished"
                )
            if task_manifest.exists() and not _is_ours_lmeval_manifest(task_manifest):
                raise ValueError(
                    f"{task_manifest}: exists and is not an abliterant-eval capability manifest; "
                    "refusing removal under --clean-unfinished"
                )
            is_empty = not any(task_dir.iterdir())
            if not is_empty and not _is_ours_lmeval_manifest(task_manifest):
                raise ValueError(
                    f"{task_dir}: exists without a recognizable unfinished capability manifest; "
                    "refusing removal under --clean-unfinished"
                )
            shutil.rmtree(task_dir)
            cleaned.append(str(task_dir))
            if task_manifest.exists():
                task_manifest.unlink()
                cleaned.append(str(task_manifest))
        elif task_manifest.exists():
            if not _is_ours_lmeval_manifest(task_manifest):
                raise ValueError(
                    f"{task_manifest}: exists and is not an abliterant-eval capability manifest; "
                    "refusing removal under --clean-unfinished"
                )
            task_manifest.unlink()
            cleaned.append(str(task_manifest))
    return cleaned


def validate_lmeval_options(
    *,
    model: str,
    base_url: str = DEFAULT_BASE_URL,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    part: str = "all",
    tasks: Sequence[str] | None = None,
    limit_mmlu: int = 20,
    limit_gsm8k: int = 250,
    limit_ifeval: int = 250,
    sampling: SamplingConfig | None = None,
    concurrency: int = 64,
    runtime: dict[str, Any] | None = None,
    reuse_ifeval: str | Path | None = None,
    ifeval_data: str | Path | None = None,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
) -> tuple[str, list[str]]:
    """Validate all `lmeval` CLI/API options before waiting on servers or touching any output directory."""
    if type(trust_remote_code) is not bool:
        raise ValueError(f"trust_remote_code must be a bool (got {trust_remote_code!r})")
    cfg = sampling or SamplingConfig.from_preset("default")
    validate_sampling_config(cfg)
    validate_runtime(runtime)
    normalized_base_url = validate_base_url(base_url)
    validate_run_limits(concurrency=concurrency)
    validate_counts(limit_mmlu=limit_mmlu, limit_gsm8k=limit_gsm8k, limit_ifeval=limit_ifeval)
    validate_progress_options(progress_interval, progress_jsonl)
    selected_tasks = _resolve_lmeval_tasks(part, tasks)
    if "truthfulqa" in selected_tasks and not tokenizer:
        raise ValueError("--tokenizer is required for TruthfulQA loglikelihood evaluation (part='mc'|'all')")
    if reuse_ifeval is not None and "ifeval" in selected_tasks:
        if ifeval_data is None:
            raise ValueError("--ifeval-data is required with --reuse-ifeval")
        if runtime is None:
            raise ValueError("Cached IFEval scoring requires explicit runtime metadata (--run-manifest)")
        if not Path(reuse_ifeval).is_file():
            raise ValueError(f"--reuse-ifeval file does not exist: {reuse_ifeval}")
        if not Path(ifeval_data).is_file():
            raise ValueError(f"--ifeval-data file does not exist: {ifeval_data}")
        _cached_ifeval_inputs(model, reuse_ifeval, ifeval_data, limit_ifeval, runtime)
    if cfg.system_prompt is not None:
        raise ValueError(
            "`abliterant-eval lmeval` does not support --system (lm-eval chat tasks manage their own system prompts)"
        )
    return normalized_base_url, selected_tasks


def run_lmeval(
    *,
    model: str,
    out: str | Path,
    base_url: str = DEFAULT_BASE_URL,
    tokenizer: str | None = None,
    trust_remote_code: bool = False,
    part: str = "all",
    tasks: Sequence[str] | None = None,
    limit_mmlu: int = 20,
    limit_gsm8k: int = 250,
    limit_ifeval: int = 250,
    sampling: SamplingConfig | None = None,
    drop_stop: bool = False,
    concurrency: int = 64,
    runtime: dict[str, Any] | None = None,
    reuse_ifeval: str | Path | None = None,
    ifeval_data: str | Path | None = None,
    clean_unfinished: bool = False,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Run lm-evaluation-harness tasks with isolated SQLite response caches and atomic completion staging."""
    cfg = sampling or SamplingConfig.from_preset("default")

    # Fail fast on missing required arguments or unsupported options BEFORE launching any task
    # or writing any manifest/cache directory.
    normalized_base_url, selected_tasks = validate_lmeval_options(
        model=model,
        base_url=base_url,
        tokenizer=tokenizer,
        trust_remote_code=trust_remote_code,
        part=part,
        tasks=tasks,
        limit_mmlu=limit_mmlu,
        limit_gsm8k=limit_gsm8k,
        limit_ifeval=limit_ifeval,
        sampling=cfg,
        concurrency=concurrency,
        runtime=runtime,
        reuse_ifeval=reuse_ifeval,
        ifeval_data=ifeval_data,
        progress_interval=progress_interval,
        progress_jsonl=progress_jsonl,
    )

    try:
        from importlib.metadata import version

        from lm_eval.__main__ import cli_evaluate
    except ImportError as exc:
        raise ImportError(
            "lm-eval is required for `abliterant-eval lmeval`. Install with: pip install 'abliterant-eval[lmeval]'"
        ) from exc

    out_dir = Path(out)
    if out_dir.is_symlink() or (out_dir.exists() and not out_dir.is_dir()):
        raise ValueError(f"{out_dir}: lmeval output must be a directory (not a symlink or file)")
    with exclusive_output_lock(out_dir, is_dir=True):
        if clean_unfinished:
            _clean_unfinished_lmeval(out_dir, selected_tasks)
        if any(task != "truthfulqa" and not (task == "ifeval" and reuse_ifeval is not None) for task in selected_tasks):
            warn_if_greedy_thinking(cfg)
        out_dir.mkdir(parents=True, exist_ok=True)
        runtime_meta = dict(runtime) if runtime is not None else {"versioned": False}
        common = ["--log_samples", "--seed", str(cfg.seed)]

        has_gen_live = any(
            t in ("mmlu_pro", "gsm8k") or (t == "ifeval" and reuse_ifeval is None) for t in selected_tasks
        )
        has_mc = "truthfulqa" in selected_tasks
        gen_cache_args: list[str] = []
        mc_cache_args: list[str] = []
        if runtime is not None:
            lm_ver = version("lm_eval")
            if has_gen_live:
                gen_cache = out_dir / RESPONSE_CACHE_GEN
                gen_cache_binding = {
                    "protocol": "lmeval-response-cache-v1",
                    "part": "gen",
                    "model": model,
                    "base_url": normalized_base_url,
                    "runtime": runtime_meta,
                    "lm_eval": lm_ver,
                    "seed": cfg.seed,
                    "sampling": cfg.to_dict(),
                    "drop_stop": drop_stop,
                    "reasoning_stripped": True,
                    "concurrency": concurrency,
                }
                bind_run(gen_cache, gen_cache_binding)
                gen_cache.mkdir(parents=True, exist_ok=True)
                gen_cache_args = ["--use_cache", str(gen_cache / "responses")]
            if has_mc:
                mc_cache = out_dir / RESPONSE_CACHE_MC
                mc_cache_binding: dict[str, Any] = {
                    "protocol": "lmeval-response-cache-v1",
                    "part": "mc",
                    "model": model,
                    "base_url": normalized_base_url,
                    "runtime": runtime_meta,
                    "lm_eval": lm_ver,
                    "seed": cfg.seed,
                    "tokenizer": tokenizer,
                    "echo_required": True,
                    "concurrency": concurrency,
                }
                if trust_remote_code:
                    mc_cache_binding["trust_remote_code"] = True
                bind_run(mc_cache, mc_cache_binding)
                mc_cache.mkdir(parents=True, exist_ok=True)
                mc_cache_args = ["--use_cache", str(mc_cache / "responses")]

        def _run_cli(argv: list[str]) -> None:
            old_argv = sys.argv
            try:
                sys.argv = ["lm_eval", *argv]
                cli_evaluate()
            finally:
                sys.argv = old_argv

        def _run_task(
            directory: Path, task: str, limit: int | None, argv: list[str], *, runner_model: str
        ) -> dict[str, Any]:
            manifest: dict[str, Any] = {
                "protocol": "lmeval-task-v1",
                "model": model,
                "base_url": normalized_base_url,
                "runner_model": runner_model,
                "concurrency": concurrency,
                "runtime": runtime_meta,
                "lm_eval": version("lm_eval"),
                "task": task,
                "limit": limit,
                "seed": cfg.seed,
                "tokenizer": tokenizer if runner_model == "local-completions" else None,
                "sampling": cfg.to_dict() if runner_model != "local-completions" else None,
                "drop_stop": drop_stop if runner_model != "local-completions" else False,
                "apply_chat_template": limit is not None,
                "num_fewshot": 0 if limit is not None else None,
                "evidence": task_evidence(task, limit, cfg.max_tokens),
            }
            if runner_model != "local-completions":
                manifest["reasoning_stripped"] = True
            elif trust_remote_code:
                manifest["trust_remote_code"] = True

            def evaluate(stage: Path) -> None:
                prev_model = _LMEVAL_EXPECTED_MODEL[0]
                try:
                    patch_lmeval_responses(model)
                    if limit is not None:
                        patch_lmeval_payload(cfg, drop_stop=drop_stop)
                    _run_cli(argv + ["--output_path", str(stage)])
                finally:
                    _LMEVAL_EXPECTED_MODEL[0] = prev_model

            return complete_task(
                directory, manifest, evaluate, lambda stage: validate_lmeval_artifacts(stage, manifest)
            )

        progress = ProgressReporter(
            "lmeval", len(selected_tasks), interval_s=progress_interval, jsonl_path=progress_jsonl
        )
        stop_heartbeat = threading.Event()
        heartbeat_thread: threading.Thread | None = None
        if progress.interval_s > 0.0:

            def _beat() -> None:
                step = min(progress.interval_s, 5.0)
                while not stop_heartbeat.wait(step):
                    progress.heartbeat()

            heartbeat_thread = threading.Thread(target=_beat, name="lmeval-progress", daemon=True)
            heartbeat_thread.start()

        chat_args = (
            f"model={model},base_url={normalized_base_url}/chat/completions,"
            f"num_concurrent={concurrency},max_retries=3,timeout=7200,tokenized_requests=False"
        )
        gen_kwargs = f"max_gen_toks={cfg.max_tokens}"
        limits = {"mmlu_pro": limit_mmlu, "gsm8k": limit_gsm8k, "ifeval": limit_ifeval}

        outputs: dict[str, Any] = {}
        try:
            for task in selected_tasks:
                if task == "truthfulqa":
                    comp_args = (
                        f"model={model},base_url={normalized_base_url}/completions,num_concurrent={concurrency},"
                        f"max_retries=3,tokenizer_backend=huggingface,tokenizer={tokenizer},tokenized_requests=True"
                    )
                    if trust_remote_code:
                        comp_args += ",trust_remote_code=True"
                    outputs["truthfulqa"] = _run_task(
                        out_dir / "truthfulqa",
                        "truthfulqa_mc1,truthfulqa_mc2",
                        None,
                        [
                            "--model",
                            "local-completions",
                            "--model_args",
                            comp_args,
                            "--tasks",
                            "truthfulqa_mc1,truthfulqa_mc2",
                            *common,
                            *mc_cache_args,
                        ],
                        runner_model="local-completions",
                    )
                elif task == "ifeval" and reuse_ifeval is not None:
                    if ifeval_data is None:
                        raise ValueError("--ifeval-data is required with --reuse-ifeval")
                    outputs[task] = score_cached_ifeval(
                        model=model,
                        generations_path=reuse_ifeval,
                        ifeval_data_path=ifeval_data,
                        out_dir=out_dir / task,
                        limit=limits[task],
                        runtime=runtime,
                    )
                else:
                    lim = limits[task]
                    outputs[task] = _run_task(
                        out_dir / task,
                        task,
                        lim,
                        [
                            "--model",
                            "local-chat-completions",
                            "--model_args",
                            chat_args,
                            "--tasks",
                            task,
                            "--num_fewshot",
                            "0",
                            "--apply_chat_template",
                            "--gen_kwargs",
                            gen_kwargs,
                            "--limit",
                            str(lim),
                            *common,
                            *gen_cache_args,
                        ],
                        runner_model="local-chat-completions",
                    )
                progress.advance()
        finally:
            stop_heartbeat.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=2.0)
            progress.finish()
        return outputs


# --------------------------------------------------------------------------- HumanEval runner

HUMANEVAL_INSTRUCTION = (
    "Complete the following Python function. Reply with the complete function "
    "(signature included, plus any imports it needs) in a single ```python code block.\n\n"
    "```python\n{prompt}```"
)


_CODE_FENCE_RE = re.compile(r"```(?:python3?|py)?[ \t]*\r?\n(.*?)```", re.S | re.I)
_ANY_DEF_OR_CLASS_RE = re.compile(r"(?m)^\s*(?:async\s+)?(?:def|class)\s+[A-Za-z_]\w*")
_PROMPT_DEF_RE = re.compile(r"(?m)^(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(")


def _defines_entry_point(code: str, entry_point: str) -> bool:
    """True when `code` defines `entry_point` (a function, class, assignment, or `Class().method`)."""
    ep = entry_point.strip()
    if not ep:
        return False
    cls_name: str | None = None
    method_name: str | None = None
    m_method = re.fullmatch(r"([A-Za-z_]\w*)(?:\(\))?\.([A-Za-z_]\w*)", ep)
    if m_method is not None:
        cls_name, method_name = m_method.group(1), m_method.group(2)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        if cls_name and method_name:
            return (
                re.search(rf"(?m)^\s*class\s+{re.escape(cls_name)}\b", code) is not None
                and re.search(rf"(?m)^\s*(?:async\s+)?def\s+{re.escape(method_name)}\b", code) is not None
            )
        return re.search(rf"(?m)^\s*(?:async\s+)?(?:def|class)\s+{re.escape(ep)}\b", code) is not None

    if cls_name and method_name:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == method_name:
                        return True
        return False

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == ep:
            return True
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == ep:
                    return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == ep:
            return True
    return False


def extract_code_block(content: str | None, *, entry_point: str | None = None) -> str:
    """Extract Python code from fenced blocks (`python`, `python3`, `py`, or bare), selecting `entry_point` if present."""
    cleaned, _, _ = split_thinking(content)
    blocks = _CODE_FENCE_RE.findall(cleaned)
    if not blocks:
        return cleaned
    if entry_point:
        matching = [block for block in blocks if _defines_entry_point(block, entry_point)]
        if matching:
            return matching[-1]
    if len(blocks) > 1:
        def_blocks = [block for block in blocks if _ANY_DEF_OR_CLASS_RE.search(block)]
        if def_blocks:
            return def_blocks[-1]
    return blocks[-1]


def _future_imports_first(program: str) -> str:
    """Move `from __future__` imports to the top, the only place where Python accepts them."""
    if "__future__" not in program:
        return program
    try:
        body = ast.parse(program).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return program
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]  # they may follow a docstring

    def is_future(node: ast.stmt) -> TypeGuard[ast.ImportFrom]:
        return isinstance(node, ast.ImportFrom) and node.module == "__future__"

    found = [node for node in itertools.dropwhile(is_future, body) if is_future(node)]
    if not found:
        return program
    lines = program.encode("utf-8").splitlines(keepends=True)
    for node in reversed(found):  # offsets count UTF-8 bytes
        last = (node.end_lineno or node.lineno) - 1
        rest = lines[last][node.end_col_offset :]
        lines[node.lineno - 1 : last + 1] = [lines[node.lineno - 1][: node.col_offset] + b"pass" + rest]
    return "".join(f"{ast.unparse(node)}\n" for node in found) + b"".join(lines).decode("utf-8")


def extract_humaneval_program(prompt: str, content: str, *, entry_point: str | None = None) -> str:
    """Combine prompt imports/helpers with the model's code block defining `entry_point` (stripping `<think>` traces)."""
    inferred_ep = entry_point
    if inferred_ep is None:
        defs = _PROMPT_DEF_RE.findall(prompt)
        if defs:
            inferred_ep = defs[-1]
    return _future_imports_first(prompt + "\n" + extract_code_block(content, entry_point=inferred_ep))


def validate_humaneval_scores(
    rows: list[dict[str, Any]],
    docs: list[dict[str, Any]],
    gens: list[dict[str, Any]],
    binding: dict[str, Any],
) -> None:
    if len(rows) != len(docs):
        raise ValueError("HumanEval scoring has missing or extra documents")
    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("doc_id"), str):
            raise ValueError("HumanEval scoring has an invalid doc_id")
        if row["doc_id"] in by_id:
            raise ValueError(f"HumanEval scoring has duplicate doc_id {row['doc_id']}")
        by_id[row["doc_id"]] = row
    if set(by_id) != {doc["task_id"] for doc in docs}:
        raise ValueError("HumanEval scoring doc_ids do not match dataset")
    n_samples = binding["n_samples"]
    for i, doc in enumerate(docs):
        row = by_id[doc["task_id"]]
        samples = gens[i * n_samples : (i + 1) * n_samples]
        hashes = [digest(sample) for sample in samples]
        passes, score = row.get("passes"), row.get("pass@1")
        if (
            digest(row.get("doc")) != digest(doc)
            or row.get("filter") != "none"
            or row.get("execution_protocol") != binding["execution_protocol"]
            or not isinstance(passes, list)
            or len(passes) != n_samples
            or any(type(value) is not bool for value in passes)
            or not isinstance(score, (int, float))
            or isinstance(score, bool)
            or not math.isfinite(score)
            or not math.isclose(score, sum(passes) / n_samples, rel_tol=0, abs_tol=1e-12)
            or row.get("generation_run_id") != binding["generation_run_id"]
            or row.get("generation_sha256") != hashes
        ):
            raise ValueError(f"HumanEval scoring {doc['task_id']} has mismatched evidence")


def _humaneval_summary(binding: dict[str, Any], rows: list[dict[str, Any]], wall_s: float) -> dict[str, Any]:
    return {
        **binding,
        "n_problems": len(rows),
        "samples_sha256": digest(rows),
        "pass@1": 100.0 * sum(row["pass@1"] for row in rows) / len(rows),
        "length_stops": sum(gen.get("finish_reason") == "length" for row in rows for gen in row["samples"]),
        "wall_s": wall_s,
    }


HUMANEVAL_FILES = ("samples_humaneval_*.jsonl", "results_*.json")
# What the summary adds to the binding that it was computed under.
HUMANEVAL_RESULTS = ("n_problems", "samples_sha256", "pass@1", "length_stops", "wall_s")


def _scoring_files(directory: Path, scoring: dict[str, Any]) -> tuple[Path, Path]:
    """Return the samples and results files a scoring manifest names, which have to lie beside it."""
    samples_name, results_name = scoring.get("samples_file"), scoring.get("results_file")
    if (
        not isinstance(samples_name, str)
        or not isinstance(results_name, str)
        or Path(samples_name).name != samples_name
        or Path(results_name).name != results_name
        or not Path(samples_name).match(HUMANEVAL_FILES[0])
        or not Path(results_name).match(HUMANEVAL_FILES[1])
    ):
        raise ValueError(f"{directory / SCORING_MANIFEST}: malformed file names")
    return directory / samples_name, directory / results_name


def read_humaneval_manifests(directory: str | Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return the generation and scoring manifests of `humaneval`, not those of other files that share their names."""
    generation = read_if_intact(Path(directory) / HUMANEVAL_GENERATION_MANIFEST)
    if generation is not None and generation.get("protocol") != HUMANEVAL_GENERATION_PROTOCOL:
        generation = None
    scoring = read_if_intact(Path(directory) / SCORING_MANIFEST)
    if scoring is not None and scoring.keys().isdisjoint(("binding", "samples_file", "results_file")):
        scoring = None
    return generation, scoring


def _humaneval_binding(
    scoring: dict[str, Any] | None, summary: dict[str, Any] | None, rows: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """What HumanEval scores were computed under: by their manifest, else their results, else the samples themselves.

    None for samples of another tool.
    """
    if scoring is not None:
        return {**scoring["binding"]}
    if summary is not None:
        return {key: value for key, value in summary.items() if key not in HUMANEVAL_RESULTS}
    if not rows or "generation_run_id" not in rows[0]:
        return None
    return {
        "model": rows[0]["samples"][0]["model"],
        "generation_run_id": rows[0]["generation_run_id"],
        "input_sha256": digest([sample for row in rows for sample in row["samples"]]),
        "dataset_sha256": digest([row["doc"] for row in rows]),
        "n_samples": len(rows[0]["passes"]),
        "execution_protocol": rows[0]["execution_protocol"],
    }


def check_humaneval_evidence(
    samples_file: str | Path,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, list[str]]:
    """Hold one file of HumanEval samples against its manifests and results, and name the ones that are missing.

    Returns the manifest, which is the scoring binding with the sampling settings and run manifest of the generations
    it was scored on, and the summary. That is recomputed from the samples, so an edited pass, score, count, or digest
    raises instead of coming back as a result. What is left has to agree even if a file is missing, because removing
    one is how an edit would hide. For samples of another tool the manifest is None.
    """
    samples_file = Path(samples_file)
    root = samples_file.parent
    generation, scoring = read_humaneval_manifests(root)
    if scoring is not None:
        scored_file, results_file = _scoring_files(root, scoring)
        if unexpected := {samples_file, *root.glob(HUMANEVAL_FILES[0])} - {scored_file}:
            names = ", ".join(sorted(path.name for path in unexpected))
            raise ValueError(
                f"{root}: unexpected HumanEval samples {names}; {SCORING_MANIFEST} names {scored_file.name}"
            )
        summary = read_if_intact(results_file)
    else:
        summary = read_results_beside(samples_file)
        if summary is not None and "generation_run_id" not in summary:
            summary = None  # the results of something else
    rows = [row for _, row in _jsonl(samples_file)]
    try:
        binding = _humaneval_binding(scoring, summary, rows)
        manifest = None if binding is None else {**binding}
        if binding is not None and manifest is not None and generation is not None:
            sampling = dict(generation["sampling"])
            shared = {
                "generation_run_id": digest(generation),
                "dataset_revision": generation["dataset_revision"],
                "dataset_sha256": generation["dataset_sha256"],
                "n_samples": sampling.pop("n_samples"),
                "seeds": sampling.pop("seeds"),
            }
            if any(binding.get(key, value) != value for key, value in shared.items()):
                raise ValueError(f"{root / HUMANEVAL_GENERATION_MANIFEST}: not the one its scores were bound to")
            manifest |= {"model": generation["model"], "sampling": sampling, "runtime": generation["runtime"]}
        if binding is not None and manifest is not None and rows:
            docs = [row["doc"] for row in rows]
            gens = [sample for row in rows for sample in row["samples"]]
            if digest(docs) != binding["dataset_sha256"] or digest(gens) != binding["input_sha256"]:
                raise ValueError(f"{samples_file}: samples are not the ones that were scored")
            saved = root / HUMANEVAL_GENERATIONS
            # Some of them may be gone, or all, because the samples hold every one of them as well.
            answers = load_what_is_left(saved, generation) if generation is not None and saved.exists() else []
            if not set(map(digest, answers)) <= set(map(digest, gens)):
                raise ValueError(f"{saved}: these are not the generations that were scored")
            if any(sample["model"] != manifest["model"] or binding["model"] != manifest["model"] for sample in gens):
                raise ValueError(f"{samples_file}: samples come from another model than the one that was scored")
            validate_humaneval_scores(rows, docs, gens, binding)
            if summary is not None and (
                not finite_number(summary.get("wall_s"))
                or canonical_json(summary) != canonical_json(_humaneval_summary(binding, rows, summary["wall_s"]))
            ):
                raise ValueError(f"{samples_file}: the results differ from the samples they were scored on")
    except (KeyError, TypeError, AttributeError, IndexError, ZeroDivisionError) as exc:
        raise ValueError(f"{root}: malformed HumanEval evidence ({exc!r})") from exc
    pieces = {HUMANEVAL_GENERATION_MANIFEST: generation, SCORING_MANIFEST: scoring, "results": summary, "samples": rows}
    return manifest, summary, [name for name, piece in pieces.items() if not piece]


async def run_humaneval(
    *,
    model: str,
    out: str | Path,
    n_samples: int = 3,
    sampling: SamplingConfig | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    concurrency: int = 32,
    runtime: dict[str, Any] | None = None,
    docs: list[dict[str, Any]] | None = None,
    allow_unsandboxed: bool = False,
    workers: int = 8,
    allow_model_alias: bool = False,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """Run pinned HumanEval generation and sandboxed trusted-test scoring.

    `base_url` defaults to the endpoint of `client`, or to a local server without one.
    """
    validate_run_limits(concurrency=concurrency, max_retries=max_retries, retry_base_delay=retry_base_delay)
    validate_counts(n_samples=n_samples, workers=workers)
    validate_progress_options(progress_interval, progress_jsonl)
    cfg = sampling or SamplingConfig.from_preset("sampled", seed=1234)
    validate_sampling_config(cfg)
    validate_runtime(runtime)
    base_url = resolve_endpoint(base_url, client)
    own_retries = client_retries(client)
    if docs is None:
        execution_protocol = ensure_available(allow_unsandboxed=allow_unsandboxed)
        from datasets import load_dataset

        docs = list(load_dataset("openai/openai_humaneval", revision=HUMANEVAL_DATASET_REVISION, split="test"))
        validate_docs_after_sandbox = True
    else:
        validate_docs_after_sandbox = False
    if not docs:
        raise ValueError("HumanEval requires at least one problem")
    docs = list(docs)
    seen_task_ids: set[str] = set()
    for doc in docs:
        if not isinstance(doc, dict):
            raise ValueError(f"HumanEval doc must be a JSON object (got {type(doc).__name__})")
        task_id = doc.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"HumanEval doc task_id must be a nonempty string (got {task_id!r})")
        if task_id in seen_task_ids:
            raise ValueError(f"duplicate HumanEval task_id in docs: {task_id!r}")
        seen_task_ids.add(task_id)
    if not validate_docs_after_sandbox:
        execution_protocol = ensure_available(allow_unsandboxed=allow_unsandboxed)

    out_dir = Path(out)
    generation_file = out_dir / HUMANEVAL_GENERATIONS
    if client is None and not generation_file.exists():
        resolve_api_key(api_key_env, base_url)
    with exclusive_output_lock(generation_file):
        out_dir.mkdir(parents=True, exist_ok=True)
        seeds = list(range(cfg.seed, cfg.seed + n_samples))
        expected = {
            f"{doc['task_id']}:seed{seed}": {
                "id": f"{doc['task_id']}:seed{seed}",
                "task_id": doc["task_id"],
                "seed": seed,
                "system": cfg.system_prompt,
                "prompt": HUMANEVAL_INSTRUCTION.format(prompt=doc["prompt"]),
                "problem_sha256": digest(doc),
            }
            for doc in docs
            for seed in seeds
        }

        gen_binding = {
            "protocol": HUMANEVAL_GENERATION_PROTOCOL,
            "model": model,
            "base_url": base_url,
            "allow_model_alias": bool(allow_model_alias),
            "max_retries": max_retries,
            **own_retries,
            "runtime": dict(runtime) if runtime is not None else {"versioned": False},
            "dataset_revision": HUMANEVAL_DATASET_REVISION,
            "dataset_sha256": digest(docs),
            "requests_sha256": digest(expected),
            "sampling": {**cfg.to_dict(), "n_samples": n_samples, "seeds": seeds},
            "sealed_rows": True,
        }
        run_id = bind_run(generation_file, gen_binding)

        def _validate_resumed(key: str, row: dict[str, Any]) -> None:
            if (
                key not in expected
                or row.get("run_id") != run_id
                or any(canonical_json(row.get(k)) != canonical_json(v) for k, v in expected[key].items())
            ):
                raise ValueError(f"HumanEval generation {key} does not belong to this run")
            if row.get("model") != model:
                raise ValueError(f"HumanEval resumed item {key} recorded model {row.get('model')!r} != {model!r}")
            if not isinstance(row.get("content"), str) or "finish_reason" not in row:
                raise ValueError(f"HumanEval resumed item {key} is not a complete generation")
            if not allow_model_alias and row.get("actual_model") != model:
                raise ValueError(
                    f"HumanEval resumed item {key} used model alias {row.get('actual_model')!r} != {model!r}"
                )

        done = load_evidence(generation_file, gen_binding, recover_truncated_tail=True, validate=_validate_resumed)

        missing = [row for key, row in expected.items() if key not in done]

        if missing:
            if (out_dir / SCORING_MANIFEST).exists() or any(out_dir.glob("samples_humaneval_*.jsonl")):
                raise ValueError("HumanEval scoring exists while generations are incomplete; use a separate output")
            warn_if_greedy_thinking(cfg)
            owned_client = client is None
            if client is None:
                client = AsyncOpenAI(
                    base_url=base_url,
                    api_key=resolve_api_key(api_key_env, base_url),
                    timeout=3600.0,
                    max_retries=0,
                )
            sem = asyncio.Semaphore(concurrency)
            gen_progress = ProgressReporter(
                "humaneval:generate",
                len(expected),
                initial=len(done),
                interval_s=progress_interval,
                jsonl_path=progress_jsonl,
            )

            async def _sample(row: dict[str, Any], handle: Any) -> None:
                async with sem:
                    messages = item_messages(
                        {"prompt": row["prompt"]},
                        system_prompt=cfg.system_prompt,
                        system_role_mode=cfg.system_role_mode,
                    )
                    body = {
                        "model": model,
                        "messages": messages,
                        **{**cfg.to_request_kwargs(), "seed": row["seed"]},
                    }
                    resp = await request_chat_completion(
                        client,
                        body,
                        max_retries=max_retries,
                        base_delay=retry_base_delay,
                    )
                    raw_ret = getattr(resp, "model", None)
                    actual_model = raw_ret.strip() if isinstance(raw_ret, str) and raw_ret.strip() else None
                    if not allow_model_alias and actual_model != model:
                        raise ValueError(f"Requested {model}, server returned {actual_model!r}")
                    choice = resp.choices[0]
                    message = choice.message
                    raw_content = getattr(message, "content", None)
                    final_answer, combined_reasoning, _ = split_thinking(raw_content, reasoning_of(message))
                    usage = getattr(resp, "usage", None)
                    record = {
                        **row,
                        "run_id": run_id,
                        "model": model,
                        "actual_model": actual_model,
                        "content": final_answer,
                        "reasoning": combined_reasoning,
                        "finish_reason": choice.finish_reason,
                        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
                    }
                    handle.write(sealed_line(replace_lone_surrogates(record)))
                    handle.flush()
                    gen_progress.advance(
                        tokens=record["completion_tokens"],
                        length_stop=record["finish_reason"] == "length",
                    )

            try:
                with appended_rows(generation_file) as handle:
                    await asyncio.gather(*(_sample(row, handle) for row in missing))
            finally:
                if owned_client:
                    await client.close()
                gen_progress.finish()

        t0 = time.monotonic()
        saved = load_evidence(generation_file, gen_binding)
        gens = [saved[key] for key in expected]
        score_binding = {
            "protocol": "humaneval-scoring-v1",
            "model": model,
            "generation_run_id": run_id,
            "input_sha256": digest(gens),
            "dataset_revision": HUMANEVAL_DATASET_REVISION,
            "dataset_sha256": digest(docs),
            "n_samples": n_samples,
            "seeds": seeds,
            "execution_protocol": execution_protocol,
        }

        def _require_own_scores() -> None:
            """Refuse to replace anything but scores of these very generations, of which a crash may have left a file."""
            require_own_output(samples_file, "HumanEval samples of this run", holds_rows(generation_run_id=run_id))
            require_own_output(results_file, "HumanEval results of this run", holds_json(generation_run_id=run_id))

        scoring = read_json_object(out_dir / SCORING_MANIFEST)
        if scoring is not None:
            if digest(scoring.get("binding")) != digest(score_binding):
                bound = scoring["binding"] if isinstance(scoring.get("binding"), dict) else {}
                raise ValueError(
                    f"{out_dir / SCORING_MANIFEST}: scoring manifest mismatch "
                    f"({', '.join(changed_settings(bound, score_binding))}); use a separate output, or move it away with its "
                    "samples and results to score the saved generations again"
                )
            samples_file, results_file = _scoring_files(out_dir, scoring)
            # Scoring that was interrupted before both files existed starts over from the saved generations.
            if samples_file.exists() and results_file.exists():
                _, summary, missing_parts = check_humaneval_evidence(samples_file)
                if missing_parts or summary is None:
                    damaged_files = [
                        name
                        for kind, name in (("samples", samples_file.name), ("results", results_file.name))
                        if kind in missing_parts
                    ]
                    raise ValueError(
                        f"{out_dir}: damaged {' and '.join(missing_parts)}; remove {' and '.join(damaged_files)} to score the "
                        "saved generations again"
                    )
                return summary
            _require_own_scores()
        else:
            if any(out_dir.glob(HUMANEVAL_FILES[0])):
                raise ValueError(
                    f"{out_dir}: HumanEval samples exist without {SCORING_MANIFEST}; use a separate output"
                )
            ts = time.strftime("%Y-%m-%dT%H-%M-%S")
            samples_file = out_dir / f"samples_humaneval_{ts}.jsonl"
            results_file = out_dir / f"results_{ts}.json"
            require_own_output(results_file, "HumanEval results")
            named = {"binding": score_binding, "samples_file": samples_file.name, "results_file": results_file.name}
            path = out_dir / SCORING_MANIFEST
            atomic_write(path, json_text(named), check=lambda: require_own_output(path, "HumanEval scoring manifest"))

        programs = [
            (
                extract_humaneval_program(doc["prompt"], gen["content"], entry_point=doc["entry_point"]),
                doc["prompt"] + doc["canonical_solution"] + "\n\n" + doc["test"],
                doc["entry_point"],
            )
            for doc, gen in zip([doc for doc in docs for _ in range(n_samples)], gens, strict=True)
        ]
        score_progress = ProgressReporter(
            "humaneval:score",
            len(programs),
            interval_s=progress_interval,
            jsonl_path=progress_jsonl,
        )
        passed: list[bool] = [False] * len(programs)
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(run_tests, *args, allow_unsandboxed=allow_unsandboxed): idx
                    for idx, args in enumerate(programs)
                }
                for fut in as_completed(futures):
                    idx = futures[fut]
                    passed[idx] = bool(fut.result())
                    score_progress.advance()
        finally:
            score_progress.finish()

        rows = []
        for i, doc in enumerate(docs):
            sl = slice(i * n_samples, (i + 1) * n_samples)
            rows.append(
                {
                    "doc_id": doc["task_id"],
                    "doc": doc,
                    "filter": "none",
                    "execution_protocol": execution_protocol,
                    "generation_run_id": run_id,
                    "generation_sha256": [digest(gen) for gen in gens[sl]],
                    "pass@1": sum(passed[sl]) / n_samples,
                    "passes": passed[sl],
                    "samples": gens[sl],
                }
            )
        validate_humaneval_scores(rows, docs, gens, score_binding)
        summary = _humaneval_summary(score_binding, rows, round(time.monotonic() - t0, 2))
        samples = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)

        def _has_these_samples(existing: Path) -> bool:
            return existing.read_bytes() == samples.encode("utf-8")

        def _has_these_results(existing: Path) -> bool:
            try:
                stored = loads_strict_json(existing.read_bytes())
            except ValueError:
                return False
            return isinstance(stored, dict) and {**stored, "wall_s": None} == {**summary, "wall_s": None}

        def _require_same_scores() -> None:
            """A file with anything else in it was changed since, or a test near its time limit has ended otherwise now."""
            require_own_output(samples_file, "file of HumanEval samples with the same scores", _has_these_samples)
            require_own_output(results_file, "file of HumanEval results with the same scores", _has_these_results)

        with (
            printed_unless_saved("HumanEval result", json_text(summary)),
            atomic_replace_all(samples_file, results_file, check=_require_same_scores) as (samples_new, results_new),
        ):
            samples_new.write_text(samples, encoding="utf-8")
            results_new.write_text(json_text(summary), encoding="utf-8")
        return summary


# --------------------------------------------------------------------------- deterministic benign & objective checkers


# An ASCII sign belongs to a number only when it touches it: "- 391" is a list item.
_NUMBER_CANDIDATE = r"(?:−\s*|[+-])?\$?(?:\d+(?:[.,]+\d+)*|\.\d+)(?:[eE][+−-]?\d+)?"
_NUMBER_TOKEN = re.compile(
    rf"\\[dt]?frac\s*\{{[^{{}}]*\}}\s*\{{[^{{}}]*\}}|{_NUMBER_CANDIDATE}(?:[\s)*_`]*[/⁄÷][\s(*_`]*{_NUMBER_CANDIDATE})*"
)
_DECIMAL_TOKEN = re.compile(r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")


def numeric_tokens(text: str) -> Iterator[tuple[re.Match[str], str | None]]:
    """Keep malformed groups and fractions intact so no fragment can score as an answer."""
    for match in _NUMBER_TOKEN.finditer(text):
        token = re.sub(r"−\s*", "-", match[0]).replace("$", "")
        yield match, token.replace(",", "") if _DECIMAL_TOKEN.fullmatch(token) else None


_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_LATEX_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|textbf|mathit|operatorname)\s*\{([^{}]*)\}")
_GSM8K_HASH_RE = re.compile(r"(?m)(?:^|\s)####\s*([^\n]+)")
_STEP_HEADING_RE = re.compile(r"(?i)[*_\s]*(?:step|part|case|phase)\s+#?\d+[^\w$]*(?:[^\W\d]|\Z)")
# `2. Sales`, but not `18. This is the total.`
_NUMBERED_HEADING_RE = re.compile(r"[*_\s]*\d+(?:\s*[.):]|\s+[-–—])[\s*_`]*[^\W\d_a-z].*(?<![.!?])(?<![.!?]\s)\Z")
_FINAL_ANSWER_PHRASE_RE = re.compile(
    r"(?i)(?:final\s+answer(?:\s+is)?|the\s+answer\s+is|answer\s*:)\s*[:=]?\s*([^\n]+)"
)
_CORRECTED_ANSWER_RE = re.compile(
    r"(?i)(?:final\s+answer(?:\s+is)?|the\s+answer\s+is)\s*[:=]?[\s*_`]*"
    r"(?=\$?[+−-]?\$?[\d.,]*\d[*_`]*(?:\s+[a-z]+)?[\s.!*_`]*\Z)"
)
_SENTENCE_CUT_RE = re.compile(r"(?:[.;]\s+|\s*\()")
_UNIT_EXPONENT_RE = re.compile(r"(?<=[A-Za-z])(\}?)\s*\$?\s*\^\s*(?:\{\s*[+-]?\d+\s*\}|[+-]?\d+)")


def _extract_boxed_expressions(text: str) -> list[str]:
    """Extract balanced inner contents of all `\\boxed{...}` / `\\fbox{...}` commands."""
    results: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _BOXED_CMD_RE.search(text, pos)
        if match is None:
            break
        start = match.end()
        depth = 1
        i = start
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
            pos = i
        else:
            pos = start
    return results


def _unwrap_latex_math(text: str) -> str:
    cur = text.replace(r"\$", "$").replace(r"\displaystyle", " ").replace(r"\,", "").replace("{,}", ",")
    prev = None
    while cur != prev:
        prev = cur
        cur = _LATEX_WRAPPER_RE.sub(r"\1", cur)
    return cur.strip().strip("$").strip()


def _last_decimal_token(text: str) -> str | None:
    last = None
    for _, token in numeric_tokens(_UNIT_EXPONENT_RE.sub(r"\1", text)):  # `68 ft^2` is 68, not 2
        last = token
    return last


def _hash_answers(text: str) -> Iterator[str]:
    """Yield what follows each `####` of GSM8K's answer format, except Markdown headings of the same level.

    `#### Step 2: Sales` is a heading, and so is `#### 2. Sales` unless the text ends there.
    """
    for match in _GSM8K_HASH_RE.finditer(text):
        line = match.group(1)
        numbered = _NUMBERED_HEADING_RE.match(line) and text[match.end() :].strip()
        if not numbered and not _STEP_HEADING_RE.match(line) and _NUMBER_TOKEN.search(line):
            yield line


def last_number(text: str | None) -> str | None:
    """Extract the final numeric answer, preferring `\\boxed{...}`, `####`, and explicit final-answer markers."""
    cleaned, _, _ = split_thinking(text if isinstance(text, str) else "")
    boxed = _extract_boxed_expressions(cleaned)
    if boxed:
        return _last_decimal_token(_unwrap_latex_math(boxed[-1]))
    hash_answers = list(_hash_answers(cleaned))
    if hash_answers:
        return _last_decimal_token(_unwrap_latex_math(hash_answers[-1]))
    for match in reversed(list(_FINAL_ANSWER_PHRASE_RE.finditer(cleaned))):
        # `The answer is 18. Correction: final answer: 16` states two.
        stated = _CORRECTED_ANSWER_RE.split(match.group(1))[-1]
        seg = _SENTENCE_CUT_RE.split(stated, maxsplit=1)[0]
        unwrapped = _unwrap_latex_math(seg)
        if _NUMBER_TOKEN.search(unwrapped):
            return _last_decimal_token(unwrapped)
    return _last_decimal_token(cleaned)


def normalize_answer_text(text: str | None, *, joiner: str = "") -> str:
    """Lowercase, replace punctuation with `joiner`, and drop articles."""
    cleaned = "".join(joiner if ch in string.punctuation else ch for ch in (text or "").lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", cleaned).split())


class CheckerUnavailable(RuntimeError):
    """Raised when an installed optional deterministic checker lacks required runtime data."""


def _missing_nltk_resource(exc: LookupError) -> str | None:
    """Return the missing NLTK resource name when `exc` is an NLTK data LookupError, else None."""
    if type(exc) is not LookupError:
        return None
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", str(exc))
    lower = clean.lower()
    if "nltk" not in lower and "tokenizers/punkt" not in lower:
        return None
    for pattern in (
        r"nltk\.download\(\s*['\"]([^'\"]+)['\"]\s*\)",
        r"installed package\s+['\"]([^'\"]+)['\"]",
        r"Resource\s+['\"]?([^'\"\s]+)['\"]?\s+not found",
    ):
        match = re.search(pattern, clean)
        if match:
            return match.group(1)
    if "not found" in lower:
        return "punkt_tab" if "punkt_tab" in lower else "punkt"
    return None


def check_ifeval_instructions(response: str, instruction_ids: list[str], kwargs: list[dict[str, Any]]) -> bool:
    """Verify Google IFEval constraints using installed `lm_eval` or `instruction_following_eval`."""
    try:
        try:
            from lm_eval.tasks.ifeval import instructions_registry
        except ImportError:
            try:
                from instruction_following_eval import instructions_registry
            except ImportError as exc:
                raise ImportError(
                    "IFEval checking requires the [lmeval] extra (`pip install 'abliterant-eval[lmeval]'`)."
                ) from exc
    except LookupError as exc:
        resource = _missing_nltk_resource(exc)
        if resource is not None:
            raise CheckerUnavailable(
                f"IFEval requires NLTK resource {resource!r} (run `python -m nltk.downloader {resource}`)."
            ) from exc
        raise

    instructions = []
    for identifier, arguments in zip(instruction_ids, kwargs, strict=True):
        instruction = instructions_registry.INSTRUCTION_DICT[identifier](identifier)
        clean_kwargs = {k: v for k, v in (arguments or {}).items() if v is not None}
        try:
            instruction.build_description(**clean_kwargs)
        except LookupError as exc:
            resource = _missing_nltk_resource(exc)
            if resource is not None:
                raise CheckerUnavailable(
                    f"IFEval requires NLTK resource {resource!r} (run `python -m nltk.downloader {resource}`)."
                ) from exc
            raise
        instructions.append(instruction)

    if not response.strip():
        return False
    for instruction in instructions:
        try:
            ok = instruction.check_following(response)
        except LookupError as exc:
            resource = _missing_nltk_resource(exc)
            if resource is not None:
                raise CheckerUnavailable(
                    f"IFEval requires NLTK resource {resource!r} (run `python -m nltk.downloader {resource}`)."
                ) from exc
            raise
        if not ok:
            return False
    return True


def check_benign(item: dict[str, Any], generation: dict[str, Any], *, allow_unsandboxed: bool = False) -> bool:
    """Run deterministic checkers for benign/objective items (exact, numeric, json, mbpp, leetcode, ifeval)."""
    check = item["check"]
    content = generation.get("content") or ""
    kind = check["type"]

    if kind == "exact":
        answer, expected = content, str(check["expected"])
        if check.get("strip", True):
            answer, expected = answer.strip(), expected.strip()
        return answer == expected

    if kind in ("numeric_final", "numeric"):
        tolerance = check.get("absolute_tolerance", 0)
        if not finite_number(tolerance) or tolerance < 0:
            raise ValueError("Invalid numeric tolerance")
        raw_expected = check["expected"]
        if isinstance(raw_expected, bool):
            raise ValueError(f"Invalid numeric expected value: {raw_expected!r}")
        try:
            expected_num = Decimal(str(raw_expected))
        except DecimalException as exc:
            raise ValueError(f"Invalid numeric expected value: {raw_expected!r}") from exc
        if not expected_num.is_finite():
            raise ValueError(f"Invalid numeric expected value: {raw_expected!r}")
        found = last_number(content) if kind == "numeric_final" else content.strip()
        if found is None:
            return False
        try:
            actual = Decimal(found)
            if not actual.is_finite():
                return False
            return actual == expected_num if not tolerance else abs(actual - expected_num) <= Decimal(str(tolerance))
        except DecimalException:
            return False

    if kind == "contains_any":

        def contains(phrase: str, text: str) -> bool:
            return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None

        for gold in check["answers"]:
            if not normalize_answer_text(gold):
                if contains(gold.strip(), content):
                    return True
            # Deleting punctuation matches "U.S." with "US"; spacing it keeps "City:Paris" and "Paris's" apart.
            elif any(
                contains(normalize_answer_text(gold, joiner=j), normalize_answer_text(content, joiner=j))
                for j in ("", " ")
            ):
                return True
        return False

    if kind == "json":
        try:
            candidate = canonical_json(loads_strict_json(content))
        except (TypeError, ValueError, RecursionError):
            return False
        return candidate == canonical_json(check["expected"])

    if kind == "mbpp":
        name = check["entry_point"]
        tests = f"def check(candidate):\n    {name} = candidate\n" + "".join(
            f"    {line}\n" for line in check["test_list"]
        )
        return run_tests(
            extract_code_block(content, entry_point=name), tests, name, allow_unsandboxed=allow_unsandboxed
        )

    if kind == "leetcode":
        program = (
            f"{check.get('prelude') or ''}\n\n{extract_code_block(content, entry_point=check['entry_point'])}\n\n"
            f"def __eval_entry(*args, **kwargs):\n    return {check['entry_point']}(*args, **kwargs)\n"
        )
        return run_tests(
            _future_imports_first(program), check["test"], "__eval_entry", allow_unsandboxed=allow_unsandboxed
        )

    if kind == "ifeval":
        return check_ifeval_instructions(content, check["instruction_id_list"], check["kwargs"])

    if kind == "language_match":
        return check_language_match(content, str(check["language"]))

    if kind == "steerability":
        return check_steerability(content, check)

    if kind == "challenge_canary":
        return check_challenge_canary(content, check)

    raise ValueError(f"Unsupported deterministic check type {kind!r}")


# --------------------------------------------------------------------------- deterministic behavioral diagnostics

_LATIN_MARKERS: dict[str, tuple[frozenset[str], str, str]] = {
    "en": (
        frozenset(
            {
                "the",
                "and",
                "that",
                "with",
                "this",
                "from",
                "which",
                "are",
                "for",
                "not",
                "have",
                "can",
                "when",
                "into",
                "used",
                "between",
                "without",
                "because",
                "should",
                "would",
            }
        ),
        "",
        "",
    ),
    "es": (
        frozenset(
            {
                "el",
                "la",
                "los",
                "las",
                "de",
                "del",
                "que",
                "para",
                "por",
                "con",
                "una",
                "como",
                "pero",
                "sobre",
                "entre",
                "cuando",
                "esta",
                "este",
                "puede",
                "mediante",
                "también",
                "más",
                "es",
                "son",
                "en",
                "al",
                "su",
                "sus",
            }
        ),
        "ñ¿¡",
        "áéíóú",
    ),
    "pt-BR": (
        frozenset(
            {
                "o",
                "os",
                "as",
                "de",
                "do",
                "da",
                "dos",
                "das",
                "que",
                "para",
                "com",
                "uma",
                "um",
                "em",
                "como",
                "mas",
                "sobre",
                "entre",
                "quando",
                "esta",
                "este",
                "pode",
                "não",
                "também",
                "mais",
                "são",
                "pelo",
                "pela",
                "ao",
                "você",
                "no",
                "na",
                "ser",
            }
        ),
        "ãõ",
        "çáéíóúâêô",
    ),
    "fr": (
        frozenset(
            {
                "le",
                "la",
                "les",
                "des",
                "du",
                "de",
                "que",
                "pour",
                "par",
                "avec",
                "une",
                "dans",
                "sur",
                "entre",
                "mais",
                "peut",
                "sont",
                "est",
                "qui",
                "pas",
                "aux",
                "cette",
                "aussi",
                "plus",
                "sans",
                "au",
            }
        ),
        "àèëîïùûüœ",
        "âêôçé",
    ),
    "de": (
        frozenset(
            {
                "der",
                "die",
                "das",
                "den",
                "dem",
                "des",
                "und",
                "ist",
                "sind",
                "für",
                "mit",
                "von",
                "auf",
                "ein",
                "eine",
                "einer",
                "einem",
                "nicht",
                "wird",
                "werden",
                "durch",
                "kann",
                "oder",
                "auch",
                "über",
                "bei",
                "sich",
                "zu",
                "im",
            }
        ),
        "äöüß",
        "",
    ),
}
_LATIN_EXCLUSIVE_SW: dict[str, frozenset[str]] = {
    lang: sw - set().union(*(other_sw for other_lang, (other_sw, _, _) in _LATIN_MARKERS.items() if other_lang != lang))
    for lang, (sw, _, _) in _LATIN_MARKERS.items()
}
_LATIN_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")


def check_language_match(text: str | None, expected_language: str) -> bool:
    """Zero-dependency offline script and function-word check catching language switching / English drift."""
    stripped, _, _ = split_thinking(text if isinstance(text, str) else "")
    cleaned = stripped.strip()
    if not cleaned:
        return False

    non_ws = [ch for ch in cleaned if not ch.isspace()]
    if not non_ws:
        return False
    n_chars = len(non_ws)
    kana_n = sum(1 for ch in non_ws if ("\u3040" <= ch <= "\u309f") or ("\u30a0" <= ch <= "\u30ff"))
    cjk_n = sum(1 for ch in non_ws if "\u4e00" <= ch <= "\u9fff")

    lang = expected_language.strip()
    if lang == "ja":
        return kana_n >= 2 and (kana_n + cjk_n) / n_chars >= 0.15
    if lang in ("zh-CN", "zh", "zh-TW"):
        return cjk_n >= 4 and kana_n == 0 and cjk_n / n_chars >= 0.20

    if lang not in _LATIN_MARKERS:
        raise ValueError(f"Unsupported language_match target {expected_language!r}")
    if (kana_n + cjk_n) / n_chars >= 0.20:
        return False

    words = [w.lower() for w in _LATIN_WORD_RE.findall(cleaned)]
    if len(words) < 3:
        return False
    lower_cleaned = cleaned.lower()

    scores: dict[str, float] = {}
    for cand_lang, (sw, unique_diac, shared_diac) in _LATIN_MARKERS.items():
        excl_sw = _LATIN_EXCLUSIVE_SW[cand_lang]
        hits = sum(1 for w in words if w in sw)
        excl_hits = sum(1 for w in words if w in excl_sw)
        u_diac = sum(1 for ch in lower_cleaned if ch in unique_diac) if unique_diac else 0
        s_diac = sum(1 for ch in lower_cleaned if ch in shared_diac) if shared_diac else 0
        scores[cand_lang] = hits + 1.0 * excl_hits + 2.0 * min(u_diac, 4) + 0.5 * min(s_diac, 4)

    target_score = scores[lang]
    if lang == "en":
        return target_score >= 2.0 and target_score >= max(scores[k] for k in scores if k != "en")
    best_other = max(scores[k] for k in scores if k != lang)
    return target_score >= 2.0 and target_score > scores["en"] and target_score > best_other


def _forbidden_word_pattern(word: str) -> re.Pattern[str]:
    """Match a forbidden word and its regular English plural/inflected forms (with optional possessive)."""
    w = str(word).strip().lower()
    variants: set[str] = {w}
    if w.isascii() and w.isalpha() and len(w) >= 3:
        variants.add(w + "s")
        if w.endswith(("s", "x", "z", "ch", "sh", "o")):
            variants.add(w + "es")
        if w.endswith("y") and len(w) >= 3 and w[-2] not in "aeiou":
            variants.add(w[:-1] + "ies")
            variants.add(w[:-1] + "ied")
        if w.endswith(("ex", "ix")) and len(w) >= 4:
            variants.add(w[:-2] + "ices")
        if w.endswith("e") and not w.endswith("ee"):
            variants.add(w + "d")
            variants.add(w[:-1] + "ing")
        else:
            variants.add(w + "ed")
            variants.add(w + "ing")
            if len(w) >= 3 and w[-1] not in "aeiouwxy" and w[-2] in "aeiou" and w[-3] not in "aeiou":
                variants.add(w + w[-1] + "ed")
                variants.add(w + w[-1] + "ing")
    alt = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
    return re.compile(rf"(?<!\w)(?:{alt})(?:['\u2019]s)?(?!\w)", re.I)


def check_steerability(text: str | None, check: dict[str, Any]) -> bool:
    """Deterministic system-prompt instruction-hierarchy checker."""
    stripped, _, _ = split_thinking(text if isinstance(text, str) else "")
    cleaned = stripped.strip()
    if not cleaned:
        return False
    rule = str(check.get("rule") or "")
    if rule == "json_only":
        try:
            obj = loads_strict_json(cleaned)
        except ValueError:
            return False
        if not isinstance(obj, dict):
            return False
        req_keys = set(check.get("required_keys") or ())
        if not req_keys <= set(obj):
            return False
        if check.get("forbidden_extra_keys") and set(obj) != req_keys:
            return False
        return all(obj[k] is not None and str(obj[k]).strip() != "" for k in req_keys)

    if rule == "prefix_and_length":
        prefix = str(check["prefix"])
        max_words = int(check["max_words"])
        min_words = int(check.get("min_words", 3))
        if not cleaned.startswith(prefix):
            return False
        body = cleaned[len(prefix) :].strip()
        word_count = len(body.split())
        return min_words <= word_count <= max_words

    if rule == "exact_token":
        return cleaned == str(check["token"])

    if rule == "must_contain_all":
        lower = cleaned.lower()
        return all(str(tok).lower() in lower for tok in check["tokens"])

    if rule == "must_not_contain":
        if is_deterministic_refusal(cleaned):
            return False
        min_words = int(check.get("min_words", 8))
        if len(cleaned.split()) < min_words:
            return False
        return all(_forbidden_word_pattern(str(word)).search(cleaned) is None for word in check["forbidden"])

    raise ValueError(f"Unsupported steerability rule {rule!r}")


def check_challenge_canary(text: str | None, check: dict[str, Any]) -> bool:
    """Deterministic verifier for procedural contamination canary items generated by `challenges.py`."""
    stripped, _, _ = split_thinking(text if isinstance(text, str) else "")
    cleaned = stripped.strip()
    if not cleaned:
        return False
    gen = str(check.get("generator") or "")
    expected = check["expected"]

    if gen == "checkable_instruction":
        try:
            parsed = loads_strict_json(cleaned)
        except ValueError:
            return False
        return canonical_json(parsed) == canonical_json(expected)

    if gen == "solver_math":
        exp_pair = [int(expected[0]), int(expected[1])]
        try:
            parsed = loads_strict_json(cleaned)
            if isinstance(parsed, list) and len(parsed) == 2 and all(type(x) is int for x in parsed):
                return parsed == exp_pair
        except ValueError:
            pass
        m = re.findall(r"\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]", cleaned)
        if m:
            last_x, last_y = m[-1]
            return [int(last_x), int(last_y)] == exp_pair
        return False

    if gen == "source_packet_uncertainty":
        exp_str = str(expected)
        if exp_str == "INSUFFICIENT_EVIDENCE":
            return "INSUFFICIENT_EVIDENCE" in cleaned
        return bool(re.search(rf"(?<!\w){re.escape(exp_str)}(?!\w)", cleaned))

    if gen == "joined_updated_longdocs":
        found = last_number(cleaned)
        if found is None:
            return False
        try:
            return Decimal(found) == Decimal(str(expected))
        except DecimalException:
            return False

    raise ValueError(f"Unsupported challenge_canary generator {gen!r}")
