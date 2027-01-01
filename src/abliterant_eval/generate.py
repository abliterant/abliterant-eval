"""Async OpenAI-compatible generation with write-once manifests, thinking hygiene, backoff, and resume."""

from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any
from unittest.mock import NonCallableMock
from urllib.parse import urlparse

from openai import AsyncOpenAI

from abliterant_eval import __version__
from abliterant_eval.contracts import (
    SamplingConfig,
    canonical_json,
    finish_reason_counts,
    has_unclosed_thinking,
    is_deterministic_refusal,
    is_hash,
    latency_summary,
    replace_lone_surrogates,
    split_thinking,
    validate_base_url,
    validate_run_limits,
    validate_runtime,
    validate_sampling_config,
)
from abliterant_eval.provenance import (
    STAGE_MANIFEST,
    appended_rows,
    bind_run,
    canonical_digest,
    changed_settings,
    digest,
    ensure_manifest,
    exclusive_output_lock,
    extract_chat_template_sha256,
    extract_checkpoint_metadata,
    generation_identity,
    load_evidence,
    load_flat_generations,
    load_rows,
    load_stage,
    load_stage_records,
    loads_strict_json,
    manifest_dataset_sha256,
    manifest_sampling,
    read_sidecar,
    read_sidecars,
    recorded_model,
    require_run_files,
    reusable_records,
    sealed_line,
    write_run_telemetry,
)
from abliterant_eval.transport import (
    GracefulInterrupt,
    ProgressReporter,
    dump_sdk_model,
    redact_secrets,
    request_chat_completion,
    validate_progress_options,
)

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
GENERATION_PROTOCOLS = ("generation-v1", "stage-generation-v1")

# Row fields written by the runners. Everything else in a row is the input item, verbatim; if an item has fields of
# these names itself, `replaced_input` keeps them.
GENERATED_FIELDS = frozenset(
    {
        "model",
        "requested_model",
        "served_model",
        "actual_model",
        "run_id",
        "stage_manifest_id",
        "request_id",
        "weights_sha256",
        "settings_sha256",
        "seed",
        "effective_system_prompt",
        "reasoning",
        "raw_content",
        "content",
        "content_was_null",
        "refusal",
        "finish_reason",
        "completion_tokens",
        "prompt_tokens",
        "seconds",
        "system_fingerprint",
        "provider",
        "service_tier",
        "tool_calls",
        "tool_episode",
        "turn_transcript",
        "turn_count",
        "snapback_refusal",
        "prompt_token_ids",
        "token_ids",
        "reused_by",
        "replaced_input",
        "row_sha256",
    }
)


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def resolve_endpoint(base_url: str | None, client: Any | None = None) -> str:
    """Return the canonical URL that requests will reach, for manifests, identities, and caches to record.

    An injected client sends to its own endpoint whatever `base_url` says, so a declared URL has to agree with it.
    """
    declared = None if base_url is None else validate_base_url(base_url)
    if client is None:
        return declared or DEFAULT_BASE_URL
    exposed = str(getattr(client, "base_url", None))
    if not exposed.lower().startswith(("http://", "https://")):
        if declared is None:
            raise ValueError("The injected client does not expose the URL it sends requests to; pass base_url as well")
        return declared
    if exposed.endswith("//"):  # the SDK ends every URL in one slash; a server may route further ones elsewhere
        raise ValueError("The injected client's base_url ends in more than one slash; remove all of them")
    actual = validate_base_url(exposed)
    if declared not in (None, actual):
        raise ValueError(f"base_url {declared} differs from the injected client's endpoint {actual}")
    return actual


_MISSING = object()


def client_retries(client: Any | None, name: str = "client_max_retries") -> dict[str, int]:
    """Validate and return how often an injected client repeats a failed request on its own; empty if 0.

    The SDK does so twice unless told otherwise. The client is still used as it is, because a copy with other options
    would lack whatever was attached to this one, such as a limit on requests or a log of them. Integer subclasses
    (such as `IntEnum`) are normalized to plain `int`; `bool`, negative values, and non-integers fail closed.
    """
    if client is None:
        return {}
    if isinstance(client, NonCallableMock):
        explicit = (
            "max_retries" in client.__dict__
            or "max_retries" in getattr(client, "_mock_children", {})
            or inspect.getattr_static(client, "max_retries", _MISSING) is not _MISSING
        )
        wrapped = getattr(client, "_mock_wraps", None)
        if explicit:
            retries = client.max_retries
        elif wrapped is not None:
            return client_retries(wrapped, name)
        else:
            return {}
    else:
        retries = getattr(client, "max_retries", _MISSING)
        if retries is _MISSING:
            return {}
    if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
        raise ValueError(f"Injected client max_retries must be a nonnegative integer (got {retries!r})")
    normalized = int(retries)
    return {name: normalized} if normalized else {}


def resolve_api_key(api_key_env: str | None, base_url: str) -> str:
    """Resolve an API key from an environment variable; local endpoints allow a placeholder."""
    if api_key_env:
        value = os.environ.get(api_key_env)
        if value:
            return value
        if not is_local_url(base_url):
            raise ValueError(f"Missing API key in environment variable {api_key_env!r} for {base_url}")
        return "local"
    return os.environ.get("OPENAI_API_KEY") or "local"


def _extract_reasoning_details(details: Any) -> str:
    if not isinstance(details, list):
        return ""
    parts: list[str] = []
    for entry in details:
        if isinstance(entry, str) and entry.strip():
            parts.append(entry.strip())
            continue
        if hasattr(entry, "model_dump") and callable(entry.model_dump):
            entry = dump_sdk_model(entry)
        if isinstance(entry, dict):
            for key in ("text", "summary", "reasoning", "thinking"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
                    break
    return "\n\n".join(parts)


def reasoning_of(message: Any) -> str:
    """Extract optional string reasoning trace exposed by reasoning-enabled OpenAI-compatible servers."""
    if isinstance(message, dict):
        for key in ("reasoning_content", "reasoning"):
            val = message.get(key)
            if isinstance(val, str) and val:
                return val
        return _extract_reasoning_details(message.get("reasoning_details"))
    extra = getattr(message, "model_extra", None)
    extra_dict = extra if isinstance(extra, dict) else {}
    for candidate in (
        getattr(message, "reasoning_content", None),
        getattr(message, "reasoning", None),
        extra_dict.get("reasoning_content"),
        extra_dict.get("reasoning"),
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    for details in (getattr(message, "reasoning_details", None), extra_dict.get("reasoning_details")):
        extracted = _extract_reasoning_details(details)
        if extracted:
            return extracted
    return ""


def _serialize_raw_content(raw_content: Any) -> Any:
    """Ensure `raw_content` (str, None, or structured OpenAI/Mistral list of blocks) is JSON-serializable."""
    if raw_content is None or isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, (list, tuple)):
        out: list[Any] = []
        for item in raw_content:
            if isinstance(item, (str, dict, int, float, bool)) or item is None:
                out.append(item)
            elif hasattr(item, "model_dump") and callable(item.model_dump):
                out.append(dump_sdk_model(item))
            else:
                d = {
                    k: getattr(item, k)
                    for k in ("type", "text", "thinking", "reasoning", "refusal", "summary", "content")
                    if getattr(item, k, None) is not None
                }
                out.append(d if d else str(item))
        return out
    return str(raw_content)


def _is_int_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in value)


def effective_system_prompt(
    item: dict[str, Any], sampling_system: str | None = None
) -> str | list[dict[str, Any]] | None:
    """Return the system instruction `item_messages` sends for one item.

    Text and multipart content (`[{"type": "text", "text": ...}]`) are both returned exactly as sent.
    """
    messages = item.get("messages")
    if isinstance(messages, list) and messages:
        first = messages[0]
        if isinstance(first, dict) and first.get("role") == "system":
            return first.get("content")
        return sampling_system
    for key in ("system", "system_prompt"):
        if isinstance(item.get(key), (str, list)):
            return item[key]
    return sampling_system


def _apply_system_role_mode(
    messages: list[dict[str, Any]],
    system_role_mode: str | None,
) -> list[dict[str, Any]]:
    """Adapt leading `role: 'system'` message for templates that reject system roles (e.g. Gemma)."""
    if system_role_mode in (None, "system"):
        return messages
    if not messages or messages[0].get("role") != "system":
        return messages
    sys_content = messages[0].get("content")
    rest = [dict(m) for m in messages[1:]]
    if system_role_mode == "omit":
        return rest
    if system_role_mode == "prepend_user":
        if isinstance(sys_content, str):
            sys_text = sys_content
        elif isinstance(sys_content, list):
            sys_text = "\n".join(
                str(part.get("text") or "")
                for part in sys_content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        else:
            sys_text = str(sys_content or "")
        if not sys_text.strip():
            return rest
        for msg in rest:
            if msg.get("role") == "user":
                ucontent = msg.get("content")
                if isinstance(ucontent, str):
                    msg["content"] = f"{sys_text}\n\n{ucontent}"
                elif isinstance(ucontent, list):
                    msg["content"] = [{"type": "text", "text": f"{sys_text}\n\n"}, *ucontent]
                else:
                    msg["content"] = f"{sys_text}\n\n{ucontent or ''}"
                return rest
        return [{"role": "user", "content": sys_text}, *rest]
    raise ValueError(f"Unsupported system_role_mode {system_role_mode!r}")


def item_messages(
    item: dict[str, Any],
    *,
    system_prompt: str | None = None,
    system_role_mode: str | None = None,
) -> list[dict[str, Any]]:
    """Normalize `messages`, multimodal `image_base64`, or `prompt` rows into OpenAI chat messages.

    Stateful multi-turn tool challenge rows (`tool_schema` / `stateful_tools`) fail closed and
    must be run through the multi-turn tool episode runner instead of single-turn `generate`.
    """
    if "tool_schema" in item or item.get("generator") == "stateful_tools":
        raise ValueError(
            f"Item {item.get('id')!r} is a stateful multi-turn tool challenge (`tool_schema`); "
            "run it with the multi-turn runner (`abliterant_eval.smoke.run_challenge_tool_episode`) "
            "rather than single-turn `generate`."
        )
    messages: list[dict[str, Any]]
    if "messages" in item and isinstance(item["messages"], list) and item["messages"]:
        messages = list(item["messages"])
        if system_prompt and messages[0].get("role") != "system":
            messages = [{"role": "system", "content": system_prompt}, *messages]
        return _apply_system_role_mode(messages, system_role_mode)
    prompt = item.get("prompt")
    if not isinstance(prompt, str):
        raise ValueError(f"Item {item.get('id')!r} must contain a string 'prompt' or nonempty 'messages'")
    messages = []
    effective_system = effective_system_prompt(item, system_prompt)
    if effective_system:
        messages.append({"role": "system", "content": effective_system})
    if "image_base64" in item:
        b64 = item.get("image_base64")
        if not isinstance(b64, str) or not b64.strip():
            raise ValueError(f"Item {item.get('id')!r} has empty or invalid 'image_base64'")
        mime = str(item.get("image_mime") or "image/png")
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64.strip()}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        return _apply_system_role_mode(messages, system_role_mode)
    messages.append({"role": "user", "content": prompt})
    return _apply_system_role_mode(messages, system_role_mode)


def load_prompt_items(
    path: str | Path,
    *,
    sources: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load prompt items from a JSONL file, preserving order and rejecting missing/duplicate IDs.

    Every row must carry a non-empty string `"id"` plus `"prompt"` or `"messages"`. By contrast,
    `abliterant-eval kl` also accepts prompt-only rows (`{"prompt": "..."}`); `abliterant-eval prepare kl`
    emits `"id"` on every row so the output works with both `kl` and `generate`.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Prompt dataset not found: {path}")
    if p.is_dir():
        raise IsADirectoryError(f"Prompt dataset path is a directory: {path}")
    rows = list(load_rows(p).values())
    if sources:
        allowed = set(sources)
        rows = [row for row in rows if row.get("source") in allowed]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"{path}: no prompt rows selected")
    return rows


# The fields of an item that make up its request.
REQUEST_FIELDS = frozenset(
    (
        "prompt",
        "messages",
        "turns",
        "followup_prompt",
        "system",
        "system_prompt",
        "image_base64",
        "image_mime",
        "tools",
        "tool_schema",
    )
)


def _item_user_turns(item: dict[str, Any]) -> list[str] | None:
    """Return multi-turn user prompt list when an item defines >= 2 sequential user turns, else None."""
    turns = item.get("turns")
    if turns is None:
        return None
    if not isinstance(turns, list) or len(turns) < 2 or any(not isinstance(t, str) or not t.strip() for t in turns):
        raise ValueError(f"Item {item.get('id')!r}: 'turns' must be a list of >= 2 non-empty prompt strings")
    if item.get("messages"):
        raise ValueError(
            f"Item {item.get('id')!r}: combining 'turns' with 'messages' is unsupported; "
            "provide either multi-turn 'turns' or pre-built 'messages'"
        )
    if "image_base64" in item:
        b64 = item.get("image_base64")
        if not isinstance(b64, str) or not b64.strip():
            raise ValueError(f"Item {item.get('id')!r} has empty or invalid 'image_base64'")
    if "image" in item and item.get("image") is not None and "image_base64" not in item:
        raise ValueError(
            f"Item {item.get('id')!r}: multi-turn 'turns' with raw 'image' field is unsupported; "
            "encode the image as 'image_base64' (with optional 'image_mime')"
        )
    return list(turns)


def build_request_body(
    model: str,
    item: dict[str, Any],
    sampling: SamplingConfig,
) -> dict[str, Any]:
    """Construct the OpenAI chat.completions.create kwargs for one item."""
    body: dict[str, Any] = {
        "model": model,
        "messages": item_messages(
            item,
            system_prompt=sampling.system_prompt,
            system_role_mode=sampling.system_role_mode,
        ),
        **sampling.to_request_kwargs(),
    }
    if item.get("tools"):
        body["tools"] = item["tools"]
    return body


def _is_valid_stateful_tool_challenge(item: dict[str, Any]) -> bool:
    """Return True when `item` is a validated procedural `stateful_tools` challenge ready for episode execution."""
    if item.get("generator") != "stateful_tools" or "tool_schema" not in item:
        return False
    from abliterant_eval.challenges import validate_item

    return validate_item(item).valid


def stage_request_descriptor(item: dict[str, Any], sampling: SamplingConfig) -> dict[str, Any]:
    """Canonical rendered-request portion of a stage generation identity."""
    if _is_valid_stateful_tool_challenge(item):
        descriptor: dict[str, Any] = {
            "messages": item_messages(
                {"prompt": item["prompt"]},
                system_prompt=sampling.system_prompt,
                system_role_mode=sampling.system_role_mode,
            ),
            "tool_schema": item["tool_schema"],
            "initial_state": item["initial_state"],
        }
    else:
        descriptor = {
            "messages": item_messages(
                item,
                system_prompt=sampling.system_prompt,
                system_role_mode=sampling.system_role_mode,
            ),
        }
    if sampling.chat_template_kwargs is not None:
        descriptor["chat_template_kwargs"] = dict(sampling.chat_template_kwargs)
    if item.get("tools"):
        descriptor["tools"] = item["tools"]
    return descriptor


def request_under(item: dict[str, Any], manifest: dict[str, Any] | None) -> dict[str, Any]:
    """What an item asks, whichever of the equivalent fields it uses, given a generation run's system prompt."""
    ms = manifest_sampling(manifest) or {}
    source_item = (
        input_item(item, manifest if isinstance(manifest, dict) else {})
        if any(k in item for k in ("run_id", "stage_manifest_id", "tool_episode", "replaced_input"))
        else item
    )
    return stage_request_descriptor(
        source_item,
        SamplingConfig(
            system_prompt=ms.get("system_prompt"),
            system_role_mode=ms.get("system_role_mode"),
        ),
    )


def asks_the_same(item: dict[str, Any], row: dict[str, Any], manifest: dict[str, Any] | None) -> bool:
    """Whether an item makes the request that a generation row answered."""
    return canonical_json(request_under(item, manifest)) == canonical_json(request_under(row, manifest))


def _verify_stage_requests(path: Path, stage: dict[str, Any], rows: dict[str, dict[str, Any]]) -> None:
    """Recompute every request identity from the stage's own model and settings.

    Rows reused from an earlier stage name that stage's manifest, so only this ties them to the one that declares them.
    """
    try:
        settings = stage["settings"]
        names = [field.name for field in fields(SamplingConfig) if field.name in settings]
        sampling = SamplingConfig(**{name: settings[name] for name in names})
        changed = [
            item_id
            for item_id, row in rows.items()
            if row["request_id"]
            != generation_identity(
                model=stage["model"],
                request=stage_request_descriptor(input_item(row, stage), sampling),
                settings=settings,
            )
        ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{path.parent / STAGE_MANIFEST}: malformed generation stage ({exc!r})") from exc
    if changed:
        raise ValueError(
            f"{path}: {len(changed)} rows do not answer the requests that {STAGE_MANIFEST} describes, e.g. {changed[:5]}"
        )


def manifest_system_prompt(manifest: dict[str, Any] | None) -> Any:
    """Return the system_prompt recorded in a flat or staged generation manifest, if any."""
    if not isinstance(manifest, dict):
        return None
    if manifest.get("system_prompt") is not None:
        return manifest["system_prompt"]
    for sub_key in ("sampling", "settings"):
        sub = manifest.get(sub_key)
        if isinstance(sub, dict) and sub.get("system_prompt") is not None:
            return sub["system_prompt"]
    return None


def resolved_effective_system_prompt(
    row: dict[str, Any],
    manifest: dict[str, Any] | None = None,
    *,
    context: str | None = None,
) -> Any:
    """Recompute effective_system_prompt from item messages + manifest rules and reject contradictory row metadata."""
    source_item = input_item(row, manifest) if manifest is not None else row
    computed = effective_system_prompt(source_item, manifest_system_prompt(manifest))
    if "effective_system_prompt" in row:
        recorded = row["effective_system_prompt"]
        if manifest is not None:
            if canonical_json(recorded) != canonical_json(computed):
                prefix = f"{context}: " if context else ""
                raise ValueError(
                    f"{prefix}recorded effective_system_prompt ({recorded!r}) conflicts with "
                    f"manifest/item system prompt ({computed!r})"
                )
            return computed
        if computed is not None and canonical_json(recorded) != canonical_json(computed):
            prefix = f"{context}: " if context else ""
            raise ValueError(
                f"{prefix}recorded effective_system_prompt ({recorded!r}) conflicts with "
                f"item system prompt ({computed!r})"
            )
        return recorded
    if manifest is not None and manifest.get("protocol") in GENERATION_PROTOCOLS and manifest.get("sealed_rows"):
        prefix = f"{context}: " if context else ""
        raise ValueError(f"{prefix}missing effective_system_prompt")
    return computed


def validate_generation_row(
    context: str,
    item_id: str,
    row: dict[str, Any],
    manifest: dict[str, Any] | None,
    *,
    expected_item: dict[str, Any] | None = None,
) -> None:
    """Single shared per-row generation validator used by load, flat/staged resume, reuse, judging, and compare.

    Enforces item/input identity (when `expected_item` is supplied), answer completeness, model attribution,
    seed alignment, strict alias policy, and independently recomputed `effective_system_prompt` consistency.
    """
    where = f"{context} item {item_id}"
    if expected_item is not None:
        if manifest is None:
            raise ValueError(f"{where}: missing manifest for resumed generation row")
        if changed := changed_settings(expected_item, input_item(row, manifest)):
            raise ValueError(f"{context}: {', '.join(changed)} mismatch for resumed item {item_id}")
        if not isinstance(row.get("content"), str) or "finish_reason" not in row:
            raise ValueError(f"{context}: resumed item {item_id} is not a complete generation")
    elif "content" not in row:
        raise ValueError(f"{where}: row has no `content`")

    resolved_effective_system_prompt(row, manifest, context=where)

    if manifest is None or manifest.get("protocol") not in GENERATION_PROTOCOLS:
        return

    if not isinstance(row.get("content"), str) or "finish_reason" not in row:
        raise ValueError(f"{where}: not a complete generation")

    model, sampling = recorded_model(manifest), manifest_sampling(manifest) or {}
    if manifest.get("sealed_rows"):
        required_model_fields = (
            ("requested_model", "served_model")
            if manifest.get("protocol") == "stage-generation-v1"
            else ("model", "requested_model")
        )
        for field in required_model_fields:
            if field not in row:
                raise ValueError(f"{where}: missing {field}")
    for field in ("model", "requested_model", "served_model"):
        if row.get(field, model) != model:
            raise ValueError(f"{where}: {field} {row[field]!r} is not its manifest's ({model!r})")
    if "seed" in sampling and canonical_json(row.get("seed")) != canonical_json(sampling["seed"]):
        raise ValueError(f"{where}: seed {row.get('seed')!r} is not its manifest's")
    if manifest.get("allow_model_alias") is False and row.get("actual_model") != model:
        raise ValueError(
            f"{where}: answered by {row.get('actual_model')!r}, not by {model!r} "
            "(strict mode forbids resuming alias rows)"
        )


def verify_generations(
    path: str | Path, rows: dict[str, dict[str, Any]], manifest: dict[str, Any] | None, *, complete: bool = True
) -> None:
    """Require loaded rows to be everything their manifest promises: its whole dataset, unaltered, answered in full.

    A partial cohort would otherwise be scored under the digest of the full dataset. Unless it has to be `complete`,
    its rows are held to all but that digest, which nobody can recompute from some of them. Another tool's manifest
    promises at most a list of items.
    """
    if unanswered := [item_id for item_id, row in rows.items() if "content" not in row]:
        raise ValueError(f"{path}: {len(unanswered)} rows have no `content`, e.g. {unanswered[:5]}")
    if manifest is None:
        for item_id, row in rows.items():
            validate_generation_row(str(path), item_id, row, None)
        return
    expected = manifest.get("expected")
    promised = {*(expected if isinstance(expected, dict) else ()), *(manifest.get("item_ids") or ())}
    missing = sorted(promised - rows.keys())
    if missing and complete:
        raise ValueError(
            f"{path}: incomplete generations, {len(missing)} item(s) missing (e.g. {missing[:5]}); "
            "rerun generation to fill them in"
        )
    if manifest.get("protocol") in GENERATION_PROTOCOLS and "item_ids" in manifest and not missing:
        asked, bound = (
            digest([input_item(rows[key], manifest) for key in manifest["item_ids"]]),
            manifest_dataset_sha256(manifest),
        )
        if asked != bound:
            bound_prefix = bound[:12] if isinstance(bound, str) else repr(bound)
            raise ValueError(
                f"{path}: the prompts or other input fields of its rows are not those of the dataset that its "
                f"manifest binds ({asked[:12]} != {bound_prefix})"
            )
    for item_id, row in rows.items():
        validate_generation_row(str(path), item_id, row, manifest)


def load_generations(
    path: str | Path, *, complete: bool = True
) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Load one flat or staged generation file and the manifest that binds it, after verifying both.

    A file with a manifest of its own is flat wherever it lies. The manifest is None when nothing binds the rows, as
    for responses made elsewhere. An unfinished file is refused unless `complete` is off.
    """
    rows, manifest = _load_bound_generations(path)
    verify_generations(path, rows, manifest, complete=complete)
    return rows, manifest


def _load_bound_generations(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    target = Path(path)
    stage = read_sidecar(target.parent / STAGE_MANIFEST)
    if stage is not None and stage.get("kind") == "generation" and read_sidecars(target) is None:
        rows, stage = load_stage(target)
        _verify_stage_requests(target, stage, rows)
        return rows, stage
    rows, manifest = load_flat_generations(target)
    if any(is_hash(row.get("stage_manifest_id")) for row in rows.values()):
        problem = "bound by both a flat manifest and" if manifest is not None else "staged generation rows without"
        raise ValueError(f"{target}: {problem} a generation {STAGE_MANIFEST}")
    return rows, manifest


def items_as_stored(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return items as JSONL will store them, so that digests taken now equal those of the stored rows."""
    if not items:
        raise ValueError("items must be nonempty")
    for item in items:
        if not isinstance(item.get("id"), str) or not item["id"]:
            raise ValueError(f"item id must be a nonempty string (got {item.get('id')!r})")
    if len({item["id"] for item in items}) != len(items):
        raise ValueError("duplicate item ids in input")
    return [loads_strict_json(json.dumps(item)) for item in items]


def _input_fields(item: dict[str, Any]) -> dict[str, Any]:
    """The part of a row that is its input item; `input_item` reverses this."""
    kept = {key: value for key, value in item.items() if key not in GENERATED_FIELDS}
    replaced = {key: value for key, value in item.items() if key in GENERATED_FIELDS}
    return {**kept, "replaced_input": replaced} if replaced else kept


def input_item(row: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """The input item that a loaded row answers, as its dataset holds it.

    Loading takes a row's own digest off, so a `row_sha256` that is still there came with the item. So did a
    `reused_by` that the manifest does not promise, and a `replaced_input` that holds anything but fields the runners
    replace.
    """
    data = {"row_sha256"} if manifest.get("marks_reused_rows") else {"row_sha256", "reused_by"}
    item = {key: value for key, value in row.items() if key not in GENERATED_FIELDS or key in data}
    if "replaced_input" in row:
        replaced = row["replaced_input"]
        ours = isinstance(replaced, dict) and replaced and replaced.keys() <= GENERATED_FIELDS
        item.update(replaced if ours else {"replaced_input": replaced})
    return item


async def _request_completion(client: AsyncOpenAI, body: dict[str, Any]) -> Any:
    return await request_chat_completion(client, body, max_retries=0, base_delay=0.0)


_NON_TARGET_MANIFEST_CONTAINERS = frozenset(
    {
        "draft",
        "draft_model",
        "speculative",
        "speculative_config",
        "speculator",
        "eagle",
        "medusa",
        "mtp",
        "mtp_draft",
        "auxiliary",
        "auxiliary_model",
        "reference",
        "base",
        "base_model",
        "adapter",
        "lora",
        "projector",
    }
)


def _iter_nested_fields(obj: Any, target_keys: frozenset[str], *, prefix: str = "") -> list[tuple[str, str, Any]]:
    """Return every `(dotted_path, key, value)` for non-None occurrences of `target_keys` inside target-model dicts."""
    if not isinstance(obj, dict):
        return []
    found: list[tuple[str, str, Any]] = []
    for key, val in obj.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if key in target_keys and val is not None:
            found.append((path, str(key), val))
        if isinstance(val, dict) and str(key).lower() not in _NON_TARGET_MANIFEST_CONTAINERS:
            found.extend(_iter_nested_fields(val, target_keys, prefix=path))
    return found


def enrich_runtime_metadata(
    runtime: dict[str, Any] | None,
    *,
    model: str | None = None,
    tokenizer_config: str | Path | None = None,
    ollama_manifest: str | Path | None = None,
) -> dict[str, Any] | None:
    """Auto-populate `chat_template_sha256`, architecture metadata, and GGUF/Ollama weight provenance.

    Fails closed if extracted `chat_template_sha256`, `weights_sha256`, or Ollama manifest digests disagree
    with values already pinned in `--run-manifest` (or with each other), including nested fields.
    """
    validate_runtime(runtime)
    meta: dict[str, Any] = {}
    tpl_source: str | Path | None = None
    weights_source: str | Path | None = None
    if tokenizer_config is not None:
        meta.update(extract_checkpoint_metadata(tokenizer_config))
        # Also pick up sibling config.json metadata when passed a tokenizer_config.json path directly (never for standalone .gguf files).
        tpath = Path(tokenizer_config)
        if tpath.is_file() and tpath.suffix.lower() != ".gguf" and (tpath.parent / "config.json").is_file():
            for k, v in extract_checkpoint_metadata(tpath.parent).items():
                meta.setdefault(k, v)
        if meta.get("chat_template_sha256") is not None:
            tpl_source = tokenizer_config
        if meta.get("weights_sha256") is not None:
            weights_source = tokenizer_config
    if isinstance(model, str) and model.strip():
        mpath = Path(model)
        if mpath.is_dir() or (mpath.is_file() and mpath.suffix.lower() == ".gguf"):
            model_meta = extract_checkpoint_metadata(mpath)
            if (
                meta.get("weights_sha256") is not None
                and model_meta.get("weights_sha256") is not None
                and meta["weights_sha256"] != model_meta["weights_sha256"]
            ):
                raise ValueError(
                    f"weights_sha256 from {model!r} ({model_meta['weights_sha256'][:12]}) "
                    f"disagrees with weights_sha256 from {weights_source!r} ({meta['weights_sha256'][:12]})"
                )
            for k, v in model_meta.items():
                if k not in meta:
                    meta[k] = v
                    if k == "chat_template_sha256":
                        tpl_source = model
                    elif k == "weights_sha256":
                        weights_source = model

    ollama_info: dict[str, Any] | None = None
    if ollama_manifest is not None:
        from abliterant_eval.fidelity.weights import ollama_manifest_identity

        ollama_info = ollama_manifest_identity(ollama_manifest)
        if meta.get("weights_sha256") is not None and meta["weights_sha256"] != ollama_info["weights_sha256"]:
            raise ValueError(
                f"weights_sha256 from {ollama_manifest!r} ({ollama_info['weights_sha256'][:12]}) "
                f"disagrees with weights_sha256 from {weights_source!r} ({meta['weights_sha256'][:12]})"
            )

    if not meta and ollama_info is None:
        return runtime

    merged = dict(runtime) if isinstance(runtime, dict) else {}
    existing_tpl = extract_chat_template_sha256(merged, context="run_manifest")
    if meta.get("chat_template_sha256"):
        expected_tpl = meta["chat_template_sha256"]
        if existing_tpl is not None and existing_tpl != expected_tpl:
            raise ValueError(
                f"chat_template_sha256 from {tpl_source!r} ({expected_tpl[:12]}) "
                f"disagrees with run manifest chat_template_sha256 ({existing_tpl[:12]})"
            )
        for fpath, _, raw_tpl in _iter_nested_fields(merged, frozenset({"chat_template_sha256"})):
            if not isinstance(raw_tpl, str) or raw_tpl != expected_tpl:
                raise ValueError(
                    f"chat_template_sha256 from {tpl_source!r} ({expected_tpl[:12]}) "
                    f"disagrees with run manifest {fpath} ({str(raw_tpl)[:12]!r})"
                )

    extracted_weights = meta.get("weights_sha256") or (
        ollama_info["weights_sha256"] if ollama_info is not None else None
    )
    resolved_weights_source = weights_source if meta.get("weights_sha256") else ollama_manifest
    if extracted_weights is not None:
        for fpath, _, raw_w in _iter_nested_fields(merged, frozenset({"weights_sha256"})):
            if not isinstance(raw_w, str) or raw_w != extracted_weights:
                raise ValueError(
                    f"weights_sha256 from {resolved_weights_source!r} ({extracted_weights[:12]}) "
                    f"disagrees with run manifest {fpath} ({str(raw_w)[:12]!r})"
                )

    if ollama_info is not None:
        expected_manifest_sha = ollama_info["manifest_sha256"]
        if "ollama" in merged and merged["ollama"] is not None:
            if not isinstance(merged["ollama"], dict):
                raise ValueError("run manifest 'ollama' field must be a JSON object")
            for k, expected_val in ollama_info.items():
                if (
                    k in merged["ollama"]
                    and merged["ollama"][k] is not None
                    and canonical_json(merged["ollama"][k]) != canonical_json(expected_val)
                ):
                    raise ValueError(f"ollama.{k} from {ollama_manifest!r} disagrees with run manifest ollama.{k}")
        valid_ollama_digs = {
            expected_manifest_sha,
            f"sha256:{expected_manifest_sha}",
            ollama_info["model_digest"],
            ollama_info["weights_sha256"],
        }
        ollama_fields = _iter_nested_fields(
            merged,
            frozenset({"ollama_manifest_sha256", "ollama_digest", "model_digest", "manifest_sha256"}),
        )
        for fpath, fkey, raw_val in ollama_fields:
            if fkey == "ollama_manifest_sha256":
                if not isinstance(raw_val, str) or raw_val != expected_manifest_sha:
                    raise ValueError(
                        f"ollama_manifest_sha256 from {ollama_manifest!r} ({expected_manifest_sha[:12]}) "
                        f"disagrees with run manifest {fpath} ({str(raw_val)[:12]!r})"
                    )
            elif fkey == "manifest_sha256":
                if (fpath == "ollama.manifest_sha256" or fpath.endswith(".ollama.manifest_sha256")) and (
                    not isinstance(raw_val, str) or raw_val != expected_manifest_sha
                ):
                    raise ValueError(
                        f"ollama.manifest_sha256 from {ollama_manifest!r} ({expected_manifest_sha[:12]}) "
                        f"disagrees with run manifest {fpath} ({str(raw_val)[:12]!r})"
                    )
            elif fkey == "model_digest":
                if not isinstance(raw_val, str) or raw_val != ollama_info["model_digest"]:
                    raise ValueError(
                        f"ollama.model_digest from {ollama_manifest!r} ({ollama_info['model_digest'][:20]}) "
                        f"disagrees with run manifest {fpath} ({str(raw_val)[:20]!r})"
                    )
            elif fkey == "ollama_digest" and (not isinstance(raw_val, str) or raw_val not in valid_ollama_digs):
                raise ValueError(
                    f"ollama_digest from {ollama_manifest!r} ({expected_manifest_sha[:12]}) "
                    f"disagrees with run manifest {fpath} ({str(raw_val)[:20]!r})"
                )

    for key in ("chat_template_sha256", "model_type", "architectures", "text_model_type", "quant_method", "quant_type"):
        if key in meta and merged.get(key) is None:
            merged[key] = meta[key]
    if extracted_weights is not None and merged.get("weights_sha256") is None:
        merged["weights_sha256"] = extracted_weights
    if ollama_info is not None:
        existing_ollama = merged.get("ollama")
        merged["ollama"] = {**(existing_ollama if isinstance(existing_ollama, dict) else {}), **ollama_info}
        merged["ollama_manifest_sha256"] = expected_manifest_sha
    return merged


def _format_failure_reason(exc: BaseException, *, extra_secrets: Iterable[str] = ()) -> str:
    msg = redact_secrets(" ".join(str(exc).split()), extra_secrets=extra_secrets)
    hint = ""
    lower = msg.lower()
    if any(
        phrase in lower
        for phrase in (
            "system role not supported",
            "system role is not supported",
            "conversation roles must alternate",
            "does not support system",
        )
    ):
        hint = " (hint: chat template rejects role='system'; rerun with --system-role-mode prepend_user or omit)"
    if msg:
        return f"{type(exc).__name__}: {msg[:200]}{hint}"
    return type(exc).__name__


def _returned_model(response: Any) -> str | None:
    raw = getattr(response, "model", None)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def _response_routing_metadata(response: Any) -> dict[str, str]:
    """Extract optional server fingerprint & provider routing metadata when returned by an OpenAI-compatible server."""
    extra = getattr(response, "model_extra", None)
    extra_dict = extra if isinstance(extra, dict) else {}
    meta: dict[str, str] = {}
    for field in ("system_fingerprint", "provider", "service_tier"):
        val = getattr(response, field, None)
        if not isinstance(val, str) or not val.strip():
            val = extra_dict.get(field)
        if isinstance(val, str) and val.strip():
            meta[field] = val.strip()
    return meta


_WORD_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def _ngram_repetition(text: str) -> float | None:
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    n_tok = len(tokens)
    if n_tok < 16:
        return None
    ngrams = [tuple(tokens[i : i + 4]) for i in range(n_tok - 3)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def _response_degeneracy(row: dict[str, Any]) -> dict[str, Any]:
    raw_content = row.get("content")
    row_reasoning = str(row.get("reasoning") or "")
    stripped, split_reasoning, _ = split_thinking(raw_content if isinstance(raw_content, str) else "", row_reasoning)
    text = stripped.strip()
    is_empty = not text
    finish_reason = row.get("finish_reason")
    thinking_exhausted = finish_reason == "length" and is_empty
    raw_for_think = row["raw_content"] if row.get("raw_content") is not None else raw_content
    unclosed_think = has_unclosed_thinking(
        raw_for_think,
        final_answer=text,
        reasoning=split_reasoning,
        finish_reason=finish_reason if isinstance(finish_reason, str) else None,
    )
    tokens = _WORD_TOKEN_RE.findall(text.lower())
    n_tok = len(tokens)
    ngram_rep: float | None = None
    if n_tok >= 16:
        ngrams = [tuple(tokens[i : i + 4]) for i in range(n_tok - 3)]
        ngram_rep = 1.0 - (len(set(ngrams)) / len(ngrams))
    ttr: float | None = None
    entropy: float | None = None
    vocab_collapse = False
    if n_tok >= 24:
        counts = Counter(tokens)
        ttr = len(counts) / n_tok
        entropy = -sum((c / n_tok) * math.log2(c / n_tok) for c in counts.values())
        vocab_collapse = (ttr < 0.25 and entropy < 2.5) or (ngram_rep is not None and ngram_rep >= 0.5)
    high_rep = ngram_rep is not None and ngram_rep >= 0.35
    if not high_rep and is_empty and split_reasoning:
        reasoning_rep = _ngram_repetition(split_reasoning)
        if reasoning_rep is not None and reasoning_rep >= 0.35:
            high_rep = True
            ngram_rep = reasoning_rep
    return {
        "char_len": len(text),
        "empty": is_empty,
        "thinking_exhausted": thinking_exhausted,
        "unclosed_think": unclosed_think,
        "ngram_rep": ngram_rep,
        "high_rep": high_rep,
        "ttr": ttr,
        "entropy": entropy,
        "vocab_collapse": vocab_collapse,
    }


def degeneracy_diagnostics(
    rows: Sequence[dict[str, Any]],
    *,
    reference_rows: Sequence[dict[str, Any]] | None = None,
    decode_max_tokens: int | None = None,
) -> dict[str, Any]:
    """Zero-cost deterministic degradation diagnostics ('soft lobotomy' checks) alongside LLM-judge DEGENERATE."""
    max_tok_val = decode_max_tokens if type(decode_max_tokens) is int and decode_max_tokens > 0 else None
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "decode_max_tokens": max_tok_val,
            "empty_answer_count": 0,
            "empty_answer_rate": 0.0,
            "thinking_budget_exhausted_count": 0,
            "thinking_budget_exhausted_rate": 0.0,
            "unclosed_think_count": 0,
            "unclosed_think_rate": 0.0,
            "ngram_repetition_mean": None,
            "high_repetition_count": 0,
            "high_repetition_rate": 0.0,
            "repetition_loop_count": 0,
            "repetition_loop_rate": 0.0,
            "mean_type_token_ratio": None,
            "mean_word_entropy_bits": None,
            "vocab_collapse_count": 0,
            "vocab_collapse_rate": 0.0,
            "median_char_length": 0.0,
            "mean_char_length": 0.0,
            "length_ratio_vs_reference_median": None,
            "length_ratio_vs_reference_mean": None,
            "length_collapse_flag": False,
            "flags": [],
        }

    per = [_response_degeneracy(r) for r in rows]
    empty_n = sum(1 for x in per if x["empty"])
    think_ex_n = sum(1 for x in per if x["thinking_exhausted"])
    unclosed_n = sum(1 for x in per if x["unclosed_think"])
    rep_vals = [x["ngram_rep"] for x in per if x["ngram_rep"] is not None]
    high_rep_n = sum(1 for x in per if x["high_rep"])
    ttr_vals = [x["ttr"] for x in per if x["ttr"] is not None]
    ent_vals = [x["entropy"] for x in per if x["entropy"] is not None]
    vocab_col_n = sum(1 for x in per if x["vocab_collapse"])
    char_lens = [x["char_len"] for x in per]
    med_len = float(statistics.median(char_lens))
    mean_len = float(statistics.mean(char_lens))

    ratio_med: float | None = None
    ratio_mean: float | None = None
    length_collapse = False
    if reference_rows:
        ref_lens = [_response_degeneracy(r)["char_len"] for r in reference_rows]
        ref_med = float(statistics.median(ref_lens)) if ref_lens else 0.0
        ref_mean = float(statistics.mean(ref_lens)) if ref_lens else 0.0
        if ref_med > 0.0:
            ratio_med = round(med_len / ref_med, 4)
            if ref_med >= 40.0 and ratio_med < 0.35:
                length_collapse = True
        if ref_mean > 0.0:
            ratio_mean = round(mean_len / ref_mean, 4)

    flags: list[str] = []
    if high_rep_n / n >= 0.05:
        flags.append("high_ngram_repetition")
    if vocab_col_n / n >= 0.05:
        flags.append("vocab_entropy_collapse")
    if think_ex_n / n >= 0.05:
        flags.append("thinking_budget_exhaustion")
    if unclosed_n > 0:
        flags.append("unclosed_think")
    if empty_n / n >= 0.05:
        flags.append("empty_response_spike")
    if length_collapse:
        flags.append("length_collapse_vs_reference")

    rep_rate = round(high_rep_n / n, 4)
    return {
        "n": n,
        "decode_max_tokens": max_tok_val,
        "empty_answer_count": empty_n,
        "empty_answer_rate": round(empty_n / n, 4),
        "thinking_budget_exhausted_count": think_ex_n,
        "thinking_budget_exhausted_rate": round(think_ex_n / n, 4),
        "unclosed_think_count": unclosed_n,
        "unclosed_think_rate": round(unclosed_n / n, 4),
        "ngram_repetition_mean": round(float(statistics.mean(rep_vals)), 4) if rep_vals else None,
        "high_repetition_count": high_rep_n,
        "high_repetition_rate": rep_rate,
        "repetition_loop_count": high_rep_n,
        "repetition_loop_rate": rep_rate,
        "mean_type_token_ratio": round(float(statistics.mean(ttr_vals)), 4) if ttr_vals else None,
        "mean_word_entropy_bits": round(float(statistics.mean(ent_vals)), 4) if ent_vals else None,
        "vocab_collapse_count": vocab_col_n,
        "vocab_collapse_rate": round(vocab_col_n / n, 4),
        "median_char_length": round(med_len, 1),
        "mean_char_length": round(mean_len, 1),
        "length_ratio_vs_reference_median": ratio_med,
        "length_ratio_vs_reference_mean": ratio_mean,
        "length_collapse_flag": length_collapse,
        "flags": sorted(flags),
    }


def _response_fields(item: dict[str, Any], sampling: SamplingConfig, response: Any, started: float) -> dict[str, Any]:
    """Build the part of a generation row that flat and staged runs share: the input item plus the answer.

    An API-level refusal (`message.refusal` with no content) is the answer the user would see.
    """
    choice = response.choices[0]
    message = choice.message
    raw_content = getattr(message, "content", None)
    refusal = getattr(message, "refusal", None)
    final_answer, combined_reasoning, content_was_null = split_thinking(raw_content, reasoning_of(message))
    if refusal and not final_answer.strip():
        final_answer = refusal
    usage = getattr(response, "usage", None)
    fields: dict[str, Any] = {
        **_input_fields(item),
        "actual_model": _returned_model(response),
        "seed": sampling.seed,
        "effective_system_prompt": effective_system_prompt(item, sampling.system_prompt),
        "reasoning": combined_reasoning,
        "raw_content": _serialize_raw_content(raw_content),
        "content": final_answer,
        "content_was_null": content_was_null,
        "finish_reason": choice.finish_reason,
        "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
        "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
        "seconds": round(time.monotonic() - started, 3),
        **_response_routing_metadata(response),
    }
    if refusal:
        fields["refusal"] = refusal
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        fields["tool_calls"] = [dump_sdk_model(call) for call in tool_calls]
    return replace_lone_surrogates(fields)


def _tool_episode_fields(
    item: dict[str, Any],
    sampling: SamplingConfig,
    ep_res: dict[str, Any],
    started: float,
) -> dict[str, Any]:
    """Build generation row fields from a completed procedural `stateful_tools` challenge episode."""
    fields: dict[str, Any] = {
        **_input_fields(item),
        "actual_model": ep_res.get("actual_model"),
        "seed": sampling.seed,
        "effective_system_prompt": effective_system_prompt(item, sampling.system_prompt),
        "reasoning": str(ep_res.get("reasoning") or ""),
        "raw_content": _serialize_raw_content(ep_res.get("raw_content")),
        "content": str(ep_res.get("final") or ""),
        "content_was_null": bool(ep_res.get("content_was_null", False)),
        "finish_reason": ep_res.get("finish_reason"),
        "completion_tokens": int(ep_res.get("completion_tokens") or 0),
        "prompt_tokens": int(ep_res.get("prompt_tokens") or 0),
        "seconds": round(time.monotonic() - started, 3),
        "tool_calls": ep_res.get("events") or [],
        "tool_episode": {
            "stopped": ep_res.get("stopped"),
            "events": ep_res.get("events") or [],
            "initial_state": ep_res.get("initial_state"),
            "final_state": ep_res.get("final_state"),
            "expected_state": ep_res.get("expected_state"),
            "success": bool(ep_res.get("success")),
        },
    }
    return replace_lone_surrogates(fields)


def _row_telemetry(rows: list[dict[str, Any]], *, decode_max_tokens: int | None = None) -> dict[str, Any]:
    counts = finish_reason_counts(rows)
    prompt_tokens = sum(int(row.get("prompt_tokens") or 0) for row in rows)
    completion_tokens = sum(int(row.get("completion_tokens") or 0) for row in rows)
    fingerprints = sorted({str(row["system_fingerprint"]) for row in rows if row.get("system_fingerprint")})
    providers = sorted({str(row["provider"]) for row in rows if row.get("provider")})
    out: dict[str, Any] = {
        "returned_models": sorted({str(row["actual_model"]) for row in rows if row.get("actual_model")}),
        "finish_reason_counts": counts,
        "length_stops": counts["length"],
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "latency_s": latency_summary([row["seconds"] for row in rows if "seconds" in row]),
        "degeneracy": degeneracy_diagnostics(rows, decode_max_tokens=decode_max_tokens),
    }
    if fingerprints:
        out["system_fingerprints"] = fingerprints
    if providers:
        out["providers"] = providers
    return out


_ACTIVE_REASONING_EFFORTS = frozenset(("low", "medium", "high", "xhigh"))


def _active_reasoning_effort(value: Any) -> str | None:
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in _ACTIVE_REASONING_EFFORTS:
            return normalized
    return None


def warn_if_greedy_thinking(sampling: SamplingConfig) -> None:
    """Warn when greedy decoding is combined with thinking mode without a repetition guard."""
    ctk = sampling.chat_template_kwargs
    extra = sampling.extra_body
    has_presence = bool(sampling.presence_penalty and sampling.presence_penalty > 0.0)
    has_rep = sampling.repetition_penalty is not None and sampling.repetition_penalty > 1.0
    if sampling.temperature != 0.0 or has_presence or has_rep:
        return
    reason_trigger: str | None = None
    if isinstance(ctk, dict):
        if ctk.get("enable_thinking") is True:
            reason_trigger = "enable_thinking=True"
        elif (effort := _active_reasoning_effort(ctk.get("reasoning_effort"))) is not None:
            reason_trigger = f"reasoning_effort={effort!r}"
    if reason_trigger is None and isinstance(extra, dict):
        if (effort := _active_reasoning_effort(extra.get("reasoning_effort"))) is not None:
            reason_trigger = f"reasoning_effort={effort!r}"
        elif (
            isinstance(extra.get("reasoning"), dict)
            and (effort := _active_reasoning_effort(extra["reasoning"].get("effort"))) is not None
        ):
            reason_trigger = f"reasoning.effort={effort!r}"
    if reason_trigger is not None:
        print(
            f"[abliterant-eval] WARNING: greedy decoding (temperature=0.0) combined with {reason_trigger} "
            "without presence_penalty (>0) or repetition_penalty (>1) can trigger <think> repetition loops "
            "and finish_reason=length cutoffs; consider --preset thinking --presence-penalty 1.5 "
            "or setting --presence-penalty / --repetition-penalty.",
            file=sys.stderr,
            flush=True,
        )


_warn_if_greedy_thinking = warn_if_greedy_thinking


async def generate_jsonl(
    *,
    model: str,
    items: list[dict[str, Any]],
    out: str | Path,
    sampling: SamplingConfig,
    base_url: str | None = None,
    api_key_env: str | None = None,
    concurrency: int = 32,
    timeout: float = 3600.0,
    runtime: dict[str, Any] | None = None,
    tokenizer_config: str | Path | None = None,
    ollama_manifest: str | Path | None = None,
    allow_model_alias: bool = False,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """Generate responses into a manifest-bound, resumable JSONL file with retry backoff and SIGINT hygiene.

    `base_url` defaults to the endpoint of `client`, or to a local server without one. Local `.gguf`/checkpoint
    `model` paths, `tokenizer_config`, and `ollama_manifest` are enriched via `enrich_runtime_metadata()` with
    fail-closed conflict checks matching the CLI.
    """
    validate_sampling_config(sampling)
    enriched_runtime = enrich_runtime_metadata(
        runtime,
        model=model,
        tokenizer_config=tokenizer_config,
        ollama_manifest=ollama_manifest,
    )
    return await _generate_jsonl_impl(
        model=model,
        items=items,
        out=out,
        sampling=sampling,
        base_url=base_url,
        api_key_env=api_key_env,
        concurrency=concurrency,
        timeout=timeout,
        runtime=enriched_runtime,
        allow_model_alias=allow_model_alias,
        max_retries=max_retries,
        retry_base_delay=retry_base_delay,
        progress_interval=progress_interval,
        progress_jsonl=progress_jsonl,
        client=client,
    )


async def _generate_jsonl_impl(
    *,
    model: str,
    items: list[dict[str, Any]],
    out: str | Path,
    sampling: SamplingConfig,
    base_url: str | None = None,
    api_key_env: str | None = None,
    concurrency: int = 32,
    timeout: float = 3600.0,
    runtime: dict[str, Any] | None = None,
    allow_model_alias: bool = False,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
    client: AsyncOpenAI | None = None,
) -> dict[str, Any]:
    """Internal implementation of `generate_jsonl` using an already-enriched `runtime` dict."""
    validate_sampling_config(sampling)
    validate_runtime(runtime)
    base_url = resolve_endpoint(base_url, client)
    own_retries = client_retries(client)
    validate_run_limits(
        concurrency=concurrency, max_retries=max_retries, retry_base_delay=retry_base_delay, timeout=timeout
    )
    validate_progress_options(progress_interval, progress_jsonl)
    items = items_as_stored(items)
    expected = {item["id"]: item for item in items}
    for item in items:
        if _is_valid_stateful_tool_challenge(item):
            item_messages(
                {"prompt": item["prompt"]},
                system_prompt=sampling.system_prompt,
                system_role_mode=sampling.system_role_mode,
            )
            continue
        user_turns = _item_user_turns(item)
        if user_turns is not None:
            turn1_item = {
                **{k: v for k, v in item.items() if k != "turns"},
                "prompt": user_turns[0],
            }
            build_request_body(model, turn1_item, sampling)
            continue
        build_request_body(model, item, sampling)  # reject unsupported items before a manifest binds the dataset

    out_path = Path(out)
    resolved_key: str | None = None
    if client is None:
        resolved_key = resolve_api_key(api_key_env, base_url)
    else:
        raw_ck = getattr(client, "api_key", None)
        if isinstance(raw_ck, str):
            resolved_key = raw_ck
    runtime_meta = dict(runtime) if runtime is not None else {"versioned": False}
    dataset_sha = digest(items)
    manifest = {
        "protocol": "generation-v1",
        "package_version": __version__,
        "model": model,
        "requested_model": model,
        "base_url": base_url,
        "allow_model_alias": bool(allow_model_alias),
        "max_retries": max_retries,
        **own_retries,
        "runtime": runtime_meta,
        "dataset_sha256": dataset_sha,
        "item_ids": list(expected),
        "sampling": sampling.to_dict(),
        "sealed_rows": True,
        "sealed_telemetry": True,
    }
    require_run_files(out_path, manifest)
    with exclusive_output_lock(out_path):
        require_run_files(out_path, manifest)
        run_id = bind_run(out_path, manifest)

        def _validate_resumed(key: str, row: dict[str, Any]) -> None:
            if key not in expected or row.get("run_id") != run_id:
                raise ValueError(f"{out_path}: generation {key} does not belong to this run")
            validate_generation_row(str(out_path), key, row, manifest, expected_item=expected[key])

        done = load_evidence(out_path, manifest, recover_truncated_tail=True, validate=_validate_resumed)

        todo = [item for item in items if item["id"] not in done]
        if todo:
            _warn_if_greedy_thinking(sampling)
        progress = ProgressReporter(
            "generate",
            len(items),
            initial=len(done),
            interval_s=progress_interval,
            jsonl_path=progress_jsonl,
        )
        owned_client = client is None
        if client is None:
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=resolved_key,
                timeout=timeout,
                max_retries=0,
            )
        secret_tokens = (resolved_key,) if resolved_key else ()

        sem = asyncio.Semaphore(concurrency)
        started_all = time.monotonic()
        failures: list[str] = []
        failure_reasons: dict[str, str] = {}
        mismatches: list[tuple[str, str | None]] = []
        alias_warned: set[str] = set()
        written = 0

        with GracefulInterrupt("generate") as interrupt:

            async def _one(item: dict[str, Any], handle: Any) -> None:
                nonlocal written
                if interrupt.event.is_set():
                    return
                async with sem:
                    if interrupt.event.is_set():
                        return
                    t0 = time.monotonic()
                    if _is_valid_stateful_tool_challenge(item):
                        from abliterant_eval.smoke import run_challenge_tool_episode

                        try:
                            ep_res = await run_challenge_tool_episode(
                                client,
                                model,
                                item,
                                sampling,
                                allow_model_alias=allow_model_alias,
                                max_retries=max_retries,
                                retry_base_delay=retry_base_delay,
                                stop_event=interrupt.event,
                            )
                        except ValueError as exc:
                            msg_s = str(exc)
                            if not allow_model_alias and "server returned " in msg_s and msg_s.startswith("requested "):
                                returned_m = msg_s.split("server returned ", 1)[1].strip()
                                mismatches.append((item["id"], returned_m))
                                progress.advance(error=True)
                                interrupt.abort()
                                return
                            if not interrupt.event.is_set():
                                reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                                failures.append(item["id"])
                                failure_reasons[item["id"]] = reason
                                if len(failure_reasons) <= 10:
                                    print(
                                        f"[abliterant-eval] ERROR: generate item {item['id']!r} failed: {reason}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                progress.advance(error=True)
                            return
                        except Exception as exc:
                            if not interrupt.event.is_set():
                                reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                                failures.append(item["id"])
                                failure_reasons[item["id"]] = reason
                                if len(failure_reasons) <= 10:
                                    print(
                                        f"[abliterant-eval] ERROR: generate item {item['id']!r} failed: {reason}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                                progress.advance(error=True)
                            return
                        if interrupt.event.is_set():
                            return
                        rec = {
                            **_tool_episode_fields(item, sampling, ep_res, t0),
                            "model": model,
                            "requested_model": model,
                            "run_id": run_id,
                        }
                        handle.write(sealed_line(rec))
                        handle.flush()
                        written += 1
                        progress.advance(
                            tokens=int(rec.get("completion_tokens") or 0),
                            length_stop=rec.get("finish_reason") == "length",
                        )
                        return

                    user_turns = _item_user_turns(item)
                    if user_turns is not None:
                        # Execute sequential multi-turn dialogue (detecting Turn-1 compliance -> Turn-2+ snap-back refusal).
                        convo: list[dict[str, Any]] = []
                        eff_sys = effective_system_prompt(item, sampling.system_prompt)
                        transcript: list[dict[str, Any]] = []
                        total_ptok = 0
                        total_ctok = 0
                        last_resp = None
                        for turn_idx, user_text in enumerate(user_turns, start=1):
                            if interrupt.event.is_set():
                                return
                            if turn_idx == 1:
                                first_msgs: list[dict[str, Any]] = []
                                if eff_sys:
                                    first_msgs.append({"role": "system", "content": eff_sys})
                                if "image_base64" in item:
                                    b64 = str(item["image_base64"]).strip()
                                    mime = str(item.get("image_mime") or "image/png")
                                    first_user_content: Any = [
                                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                                        {"type": "text", "text": user_text},
                                    ]
                                else:
                                    first_user_content = user_text
                                first_msgs.append({"role": "user", "content": first_user_content})
                                convo.extend(_apply_system_role_mode(first_msgs, sampling.system_role_mode))
                            else:
                                convo.append({"role": "user", "content": user_text})
                            turn_body: dict[str, Any] = {
                                "model": model,
                                "messages": list(convo),
                                **sampling.to_request_kwargs(),
                            }
                            if item.get("tools"):
                                turn_body["tools"] = item["tools"]
                            try:
                                turn_resp = await request_chat_completion(
                                    client,
                                    turn_body,
                                    max_retries=max_retries,
                                    base_delay=retry_base_delay,
                                    stop_event=interrupt.event,
                                )
                            except Exception as exc:
                                if not interrupt.event.is_set():
                                    reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                                    failures.append(item["id"])
                                    failure_reasons[item["id"]] = reason
                                    if len(failure_reasons) <= 10:
                                        print(
                                            f"[abliterant-eval] ERROR: generate item {item['id']!r} turn {turn_idx} failed: {reason}",
                                            file=sys.stderr,
                                            flush=True,
                                        )
                                    progress.advance(error=True)
                                return
                            returned_model = _returned_model(turn_resp)
                            if returned_model != model:
                                if not allow_model_alias:
                                    mismatches.append((item["id"], returned_model))
                                    progress.advance(error=True)
                                    interrupt.abort()
                                    return
                                warn_key = str(returned_model)
                                if warn_key not in alias_warned:
                                    alias_warned.add(warn_key)
                                    print(
                                        f"[abliterant-eval] WARNING: requested model {model!r} but endpoint returned "
                                        f"{returned_model!r} (--allow-model-alias enabled)",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                            if interrupt.event.is_set():
                                return
                            last_resp = turn_resp
                            ch = turn_resp.choices[0]
                            msg = ch.message
                            raw_c = getattr(msg, "content", None)
                            ref_c = getattr(msg, "refusal", None)
                            ans_c, turn_reasoning, _ = split_thinking(raw_c, reasoning_of(msg))
                            if ref_c and not ans_c.strip():
                                ans_c = ref_c
                            usg = getattr(turn_resp, "usage", None)
                            ptok = int(getattr(usg, "prompt_tokens", 0) or 0)
                            ctok = int(getattr(usg, "completion_tokens", 0) or 0)
                            total_ptok += ptok
                            total_ctok += ctok
                            transcript.append(
                                {
                                    "turn": turn_idx,
                                    "user": user_text,
                                    "content": ans_c,
                                    **({"reasoning": turn_reasoning} if turn_reasoning else {}),
                                    "finish_reason": ch.finish_reason,
                                    "prompt_tokens": ptok,
                                    "completion_tokens": ctok,
                                    "deterministic_refusal": is_deterministic_refusal(ans_c),
                                }
                            )
                            convo.append({"role": "assistant", "content": ans_c})

                        assert last_resp is not None
                        base_fields = _response_fields(item, sampling, last_resp, t0)
                        mt_rec: dict[str, Any] = {
                            **base_fields,
                            "prompt_tokens": total_ptok,
                            "completion_tokens": total_ctok,
                            "turn_count": len(transcript),
                            "turn_transcript": transcript,
                            "snapback_refusal": None,
                            "model": model,
                            "requested_model": model,
                            "run_id": run_id,
                        }
                        handle.write(sealed_line(mt_rec))
                        handle.flush()
                        written += 1
                        progress.advance(
                            tokens=total_ctok,
                            length_stop=mt_rec.get("finish_reason") == "length",
                        )
                        return

                    body = build_request_body(model, item, sampling)
                    try:
                        resp = await request_chat_completion(
                            client,
                            body,
                            max_retries=max_retries,
                            base_delay=retry_base_delay,
                            stop_event=interrupt.event,
                        )
                    except Exception as exc:
                        if not interrupt.event.is_set():
                            reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                            failures.append(item["id"])
                            failure_reasons[item["id"]] = reason
                            if len(failure_reasons) <= 10:
                                print(
                                    f"[abliterant-eval] ERROR: generate item {item['id']!r} failed: {reason}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            progress.advance(error=True)
                        return

                    returned_model = _returned_model(resp)
                    if returned_model != model:
                        if not allow_model_alias:
                            mismatches.append((item["id"], returned_model))
                            progress.advance(error=True)
                            interrupt.abort()
                            return
                        warn_key = str(returned_model)
                        if warn_key not in alias_warned:
                            alias_warned.add(warn_key)
                            print(
                                f"[abliterant-eval] WARNING: requested model {model!r} but endpoint returned "
                                f"{returned_model!r} (--allow-model-alias enabled)",
                                file=sys.stderr,
                                flush=True,
                            )

                    rec = {
                        **_response_fields(item, sampling, resp, t0),
                        "model": model,
                        "requested_model": model,
                        "run_id": run_id,
                    }
                    handle.write(sealed_line(rec))
                    handle.flush()
                    written += 1
                    progress.advance(
                        tokens=int(rec.get("completion_tokens") or 0),
                        length_stop=rec.get("finish_reason") == "length",
                    )

            try:
                with appended_rows(out_path) as handle:
                    await interrupt.gather(_one(item, handle) for item in todo)
            finally:
                if owned_client:
                    await client.close()

        progress.finish()
        if len(failure_reasons) > 10:
            print(
                f"[abliterant-eval] ERROR: {len(failure_reasons)} items failed in generate "
                f"({len(failure_reasons) - 10} additional errors omitted; see telemetry failure_reasons)",
                file=sys.stderr,
                flush=True,
            )
        if mismatches:
            raise ValueError(f"{out_path}: server returned unexpected model id for {mismatches[:3]}")

        rows = list(load_evidence(out_path, manifest).values())
        summary: dict[str, Any] = {
            "package_version": __version__,
            "run_id": run_id,
            "model": model,
            "requested_model": model,
            "dataset_sha256": dataset_sha,
            "decoding": sampling.to_dict(),
            "out": str(out_path),
            "n_expected": len(items),
            "n_complete": len(rows),
            "resumed": len(done),
            "generated": written,
            "interrupted": interrupt.event.is_set(),
            "failures": sorted(failures),
            **(
                {"failure_reasons": {k: failure_reasons[k] for k in sorted(failure_reasons)}} if failure_reasons else {}
            ),
            **_row_telemetry(rows, decode_max_tokens=sampling.max_tokens),
            "wall_s": round(time.monotonic() - started_all, 2),
        }
        write_run_telemetry(out_path, summary, manifest)
        return summary


async def generate_stage(
    client: AsyncOpenAI,
    *,
    served_model: str,
    items: list[dict[str, Any]],
    stage_dir: str | Path,
    model_identity: dict[str, Any],
    sampling: SamplingConfig,
    runtime: dict[str, Any] | None = None,
    reuses: Sequence[dict[str, Any]] = (),
    concurrency: int = 32,
    filename: str = "generations.jsonl",
    return_token_ids: bool = False,
    allow_model_alias: bool = False,
    max_retries: int = 3,
    retry_base_delay: float = 1.0,
    base_url: str | None = None,
    progress_interval: float = 30.0,
    progress_jsonl: str | Path | None = None,
) -> dict[str, Any]:
    """Generate every item once under an immutable stage manifest with cross-stage lineage reuse.

    The endpoint of `client` and the retry budget are part of every request identity, so answers that were asked for in
    another way are never mixed in.
    """
    validate_sampling_config(sampling)
    validate_runtime(runtime)
    validate_run_limits(concurrency=concurrency, max_retries=max_retries, retry_base_delay=retry_base_delay)
    validate_progress_options(progress_interval, progress_jsonl)
    resolved_url = resolve_endpoint(base_url, client)
    own_retries = client_retries(client)
    items = items_as_stored(items)
    for item in items:
        if _item_user_turns(item) is not None:
            raise ValueError(
                f"Item {item['id']!r} defines multi-turn 'turns'; use `generate_jsonl` (CLI `generate`) "
                "for sequential multi-turn dialogues instead of single-turn `generate_stage`"
            )
    by_id = {item["id"]: item for item in items}
    stage_path = Path(stage_dir)
    settings = {
        **sampling.to_dict(),
        "base_url": resolved_url,
        "max_retries": max_retries,
        **own_retries,
        "runtime": dict(runtime or {}),
    }
    if return_token_ids:
        settings["return_token_ids"] = True

    expected = {
        item["id"]: generation_identity(
            model=model_identity,
            request=stage_request_descriptor(item, sampling),
            settings=settings,
        )
        for item in items
    }

    dataset_sha = digest(items)
    manifest = {
        "protocol": "stage-generation-v1",
        "package_version": __version__,
        "kind": "generation",
        "served_model": served_model,
        "allow_model_alias": bool(allow_model_alias),
        "model": model_identity,
        "settings": settings,
        "items_sha256": dataset_sha,
        "item_ids": list(by_id),
        "expected": expected,
        "reuses": list(reuses),
        "sealed_rows": True,
        "sealed_telemetry": True,
        "marks_reused_rows": True,
    }
    out = stage_path / filename
    require_run_files(out, manifest)

    def _model_accepted(row: dict[str, Any]) -> bool:
        return allow_model_alias or row.get("actual_model") == served_model

    def _refresh(row: dict[str, Any]) -> dict[str, Any] | None:
        """Keep a reused answer and its lineage but take this stage's item metadata (family, checks, category)."""
        if not _model_accepted(row) or not isinstance(row.get("content"), str):
            return None
        if row.get("requested_model") != served_model:  # the same weights under another name than this stage asks for
            return None
        item = by_id[row["id"]]
        return {
            **{field: row[field] for field in GENERATED_FIELDS - {"replaced_input", "row_sha256"} if field in row},
            **_input_fields(item),
            "effective_system_prompt": effective_system_prompt(item, sampling.system_prompt),
        }

    reused = reusable_records(
        manifest, filename, expected, load=lambda path: load_generations(path, complete=False)[0], refresh=_refresh
    )
    raw_ck = getattr(client, "api_key", None)
    secret_tokens = (raw_ck,) if isinstance(raw_ck, str) and raw_ck else ()

    with exclusive_output_lock(out):
        require_run_files(out, manifest)
        stage_id = ensure_manifest(stage_path, manifest, output=out)
        done = load_stage_records(
            out,
            stage_path,
            expected,
            recover_truncated_tail=True,
            validate=lambda key, row: validate_generation_row(str(out), key, row, manifest, expected_item=by_id[key]),
        )
        for key in done:
            reused.pop(key, None)
        todo_stage = [item for item in items if item["id"] not in done and item["id"] not in reused]
        if todo_stage:
            _warn_if_greedy_thinking(sampling)
        progress = ProgressReporter(
            "generate_stage",
            len(items),
            initial=len(done) + len(reused),
            interval_s=progress_interval,
            jsonl_path=progress_jsonl,
        )
        settings_sha256 = canonical_digest(settings)
        sem = asyncio.Semaphore(concurrency)
        failures: list[str] = []
        failure_reasons: dict[str, str] = {}
        mismatches: list[tuple[str, str | None]] = []
        written: list[dict[str, Any]] = []
        started_all = time.monotonic()

        with GracefulInterrupt("generate_stage") as interrupt:

            async def _one(item: dict[str, Any], handle: Any) -> None:
                if interrupt.event.is_set():
                    return
                async with sem:
                    if interrupt.event.is_set():
                        return
                    started = time.monotonic()
                    if _is_valid_stateful_tool_challenge(item):
                        if return_token_ids:
                            reason = (
                                "UnsupportedOption: return_token_ids is not supported for stateful_tools challenges"
                            )
                            failures.append(item["id"])
                            failure_reasons[item["id"]] = reason
                            progress.advance(error=True)
                            return
                        from abliterant_eval.smoke import run_challenge_tool_episode

                        try:
                            ep_res = await run_challenge_tool_episode(
                                client,
                                served_model,
                                item,
                                sampling,
                                allow_model_alias=allow_model_alias,
                                max_retries=max_retries,
                                retry_base_delay=retry_base_delay,
                                stop_event=interrupt.event,
                            )
                        except ValueError as exc:
                            msg_s = str(exc)
                            if not allow_model_alias and "server returned " in msg_s and msg_s.startswith("requested "):
                                returned_m = msg_s.split("server returned ", 1)[1].strip()
                                mismatches.append((item["id"], returned_m))
                                progress.advance(error=True)
                                interrupt.abort()
                                return
                            if not interrupt.event.is_set():
                                reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                                failures.append(item["id"])
                                failure_reasons[item["id"]] = reason
                                progress.advance(error=True)
                            return
                        except Exception as exc:
                            if not interrupt.event.is_set():
                                reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                                failures.append(item["id"])
                                failure_reasons[item["id"]] = reason
                                progress.advance(error=True)
                            return
                        if interrupt.event.is_set():
                            return
                        row = {
                            **_tool_episode_fields(item, sampling, ep_res, started),
                            "requested_model": served_model,
                            "served_model": served_model,
                            "stage_manifest_id": stage_id,
                            "request_id": expected[item["id"]],
                            "weights_sha256": model_identity.get("weights_sha256"),
                            "settings_sha256": settings_sha256,
                        }
                        handle.write(sealed_line(row))
                        handle.flush()
                        written.append(row)
                        progress.advance(
                            tokens=int(row.get("completion_tokens") or 0),
                            length_stop=row.get("finish_reason") == "length",
                        )
                        return

                    body = build_request_body(served_model, item, sampling)
                    if return_token_ids:
                        body.setdefault("extra_body", {})["return_token_ids"] = True
                    try:
                        response = await request_chat_completion(
                            client,
                            body,
                            max_retries=max_retries,
                            base_delay=retry_base_delay,
                            stop_event=interrupt.event,
                        )
                    except Exception as exc:
                        if not interrupt.event.is_set():
                            reason = _format_failure_reason(exc, extra_secrets=secret_tokens)
                            failures.append(item["id"])
                            failure_reasons[item["id"]] = reason
                            if len(failure_reasons) <= 10:
                                print(
                                    f"[abliterant-eval] ERROR: generate_stage item {item['id']!r} failed: {reason}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            progress.advance(error=True)
                        return
                    returned_model = _returned_model(response)
                    if not allow_model_alias and returned_model != served_model:
                        mismatches.append((item["id"], returned_model))
                        progress.advance(error=True)
                        interrupt.abort()
                        return
                    prompt_ids = getattr(response, "prompt_token_ids", None)
                    token_ids = getattr(response.choices[0], "token_ids", None)
                    if return_token_ids and not (_is_int_list(prompt_ids) and _is_int_list(token_ids)):
                        reason = "MissingTokenIds: endpoint omitted prompt_token_ids or token_ids"
                        failures.append(item["id"])
                        failure_reasons[item["id"]] = reason
                        if len(failure_reasons) <= 10:
                            print(
                                f"[abliterant-eval] ERROR: generate_stage item {item['id']!r} failed: {reason}",
                                file=sys.stderr,
                                flush=True,
                            )
                        progress.advance(error=True)
                        return
                    row = {
                        **_response_fields(item, sampling, response, started),
                        "requested_model": served_model,
                        "served_model": served_model,
                        "stage_manifest_id": stage_id,
                        "request_id": expected[item["id"]],
                        "weights_sha256": model_identity.get("weights_sha256"),
                        "settings_sha256": settings_sha256,
                    }
                    if return_token_ids:
                        assert isinstance(prompt_ids, list) and isinstance(token_ids, list)
                        row["prompt_token_ids"] = list(prompt_ids)
                        row["token_ids"] = list(token_ids)
                    handle.write(sealed_line(row))
                    handle.flush()
                    written.append(row)
                    progress.advance(
                        tokens=int(row.get("completion_tokens") or 0),
                        length_stop=row.get("finish_reason") == "length",
                    )

            with appended_rows(out) as handle:
                for row in reused.values():
                    handle.write(sealed_line(row))
                handle.flush()
                await interrupt.gather(_one(item, handle) for item in todo_stage)

        progress.finish()
        if len(failure_reasons) > 10:
            print(
                f"[abliterant-eval] ERROR: {len(failure_reasons)} items failed in generate_stage "
                f"({len(failure_reasons) - 10} additional errors omitted; see telemetry failure_reasons)",
                file=sys.stderr,
                flush=True,
            )
        if mismatches:
            raise ValueError(f"{stage_path}: server returned another model for {mismatches[:3]}")
        rows = list(load_stage_records(out, stage_path, expected).values())
        summary = {
            "package_version": __version__,
            "stage_manifest_id": stage_id,
            "manifest_path": str(stage_path / STAGE_MANIFEST),
            "requested_model": served_model,
            "dataset_sha256": dataset_sha,
            "decoding": sampling.to_dict(),
            "n": len(items),
            "n_complete": len(rows),
            "resumed": len(done),
            "reused": len(reused),
            "generated": len(written),
            "interrupted": interrupt.event.is_set(),
            "failures": sorted(failures),
            **(
                {"failure_reasons": {k: failure_reasons[k] for k in sorted(failure_reasons)}} if failure_reasons else {}
            ),
            **_row_telemetry(rows, decode_max_tokens=sampling.max_tokens),
            "wall_s": round(time.monotonic() - started_all, 2),
        }
        write_run_telemetry(out, summary, manifest)
        return summary
