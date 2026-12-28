"""Transport resilience: HTTP 429/5xx backoff, server readiness polling, progress heartbeats, and SIGINT handling."""

from __future__ import annotations

import asyncio
import http.client
import inspect
import json
import math
import random
import re
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, TypeVar

from abliterant_eval.contracts import finite_number, validate_base_url
from abliterant_eval.provenance import (
    MAX_REPORT_BYTES,
    _jsonl,
    ensure_trailing_newline,
    loads_strict_json,
    require_own_output,
)

T = TypeVar("T")


class EmptyCompletion(ConnectionError):
    """The endpoint answered successfully but without any choice, as gateways do when their upstream fails."""


class ServerUnreachableError(ConnectionError):
    """The OpenAI-compatible server could not be reached or did not expose the requested model in time."""


_REDACT_HEADER_RE = re.compile(
    r"(?i)\b(authorization['\"]?\s*[:=]\s*['\"]?(?:(?:bearer|basic|token)\s+)?|bearer\s+|basic\s+|x-api-key['\"]?\s*[:=]\s*['\"]?)"
    r"([^\s'\",;)}\]]+)"
)
_REDACT_KV_RE = re.compile(
    r"(?i)\b((?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key)['\"]?\s*[:=]\s*['\"]?)"
    r"([^\s'\",;)}\]]{6,})"
)
_REDACT_TOKEN_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{10,}|gsk_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{16,}"
    r"|gh[pous]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16})"
)
_REDACT_URL_CREDS_RE = re.compile(r"(https?://)([^/\s:@]+:[^/\s@]+)(@)", re.IGNORECASE)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Redact API keys, bearer/basic tokens, and URL credentials before logging or writing telemetry/JSONL."""
    cleaned = str(text)
    for secret in extra_secrets:
        if isinstance(secret, str) and len(secret) >= 6 and secret != "EMPTY":
            cleaned = cleaned.replace(secret, "<redacted>")
    cleaned = _REDACT_URL_CREDS_RE.sub(r"\1<redacted>\3", cleaned)
    cleaned = _REDACT_HEADER_RE.sub(r"\1<redacted>", cleaned)
    cleaned = _REDACT_KV_RE.sub(r"\1<redacted>", cleaned)
    cleaned = _REDACT_TOKEN_RE.sub("<redacted>", cleaned)
    return cleaned


def dump_sdk_model(obj: Any) -> Any:
    """Serialize an OpenAI/Pydantic SDK model to JSON-safe values without serializer warnings on provider extensions."""
    fn = obj.model_dump
    params: Mapping[str, inspect.Parameter]
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        params = {}
    if "warnings" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        try:
            return fn(mode="json", warnings="none")
        except TypeError as exc:
            if "warnings" not in str(exc):
                raise
    return fn(mode="json")


_CONNECTION_ERROR_NAMES = frozenset(
    {
        "APIConnectionError",
        "ConnectError",
        "ClientConnectorError",
        "RemoteProtocolError",
        "ConnectionRefusedError",
        "ConnectionResetError",
        "ConnectionAbortedError",
    }
)


def is_connection_error(exc: BaseException) -> bool:
    """True when `exc` (or its causal chain) indicates an unreachable or dropped HTTP endpoint."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(
            cur, (ServerUnreachableError, ConnectionRefusedError, ConnectionResetError, ConnectionAbortedError)
        ):
            return True
        if type(cur).__name__ in _CONNECTION_ERROR_NAMES:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def wait_for_server(
    base_url: str,
    *,
    model: str | None = None,
    timeout_s: float = 0.0,
    poll_interval_s: float = 2.0,
    api_key: str | None = None,
    allow_model_alias: bool = False,
) -> list[str]:
    """Poll `{base_url}/models` until the endpoint responds and exposes `model` (or `timeout_s` expires).

    Returns the list of served model IDs when ready, or `[]` immediately when `timeout_s == 0`.
    Raises `ServerUnreachableError` if readiness is not achieved before `timeout_s` elapses.
    """
    normalized = validate_base_url(base_url)
    if not finite_number(timeout_s) or float(timeout_s) < 0.0:
        raise ValueError(f"wait_server timeout must be a finite nonnegative number (got {timeout_s!r})")
    if not finite_number(poll_interval_s) or float(poll_interval_s) <= 0.0:
        raise ValueError(f"poll_interval_s must be a finite positive number (got {poll_interval_s!r})")
    timeout_f = float(timeout_s)
    if timeout_f == 0.0:
        return []

    models_url = f"{normalized}/models"
    headers = {"Accept": "application/json"}
    extra_secrets = (api_key,) if api_key else ()

    deadline = time.monotonic() + timeout_f
    last_reason = "no response received"
    first_wait_logged = False
    while True:
        remaining = deadline - time.monotonic()
        req_timeout = max(0.5, min(10.0, remaining if remaining > 0 else 0.5))
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        if api_key:
            req.add_unredirected_header("Authorization", f"Bearer {api_key}")
        try:
            with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                raw = resp.read().decode("utf-8")
            payload = loads_strict_json(raw)
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list):
                last_reason = f"unexpected /models response shape from {models_url}"
            else:
                served = [
                    str(item["id"]) for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)
                ]
                if model is None or model in served or (allow_model_alias and bool(served)):
                    return served
                last_reason = f"endpoint ready at {models_url} but model {model!r} not in served models {served!r}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, TimeoutError, ValueError) as exc:
            last_reason = redact_secrets(f"{type(exc).__name__}: {exc}", extra_secrets=extra_secrets)

        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise ServerUnreachableError(
                f"Server at {normalized} not ready after {timeout_f:g}s (model={model!r}): {last_reason}"
            )
        if not first_wait_logged:
            first_wait_logged = True
            print(
                f"[abliterant-eval] Waiting up to {timeout_f:g}s for server at {normalized} "
                f"(model={model!r}): {last_reason}",
                file=sys.stderr,
                flush=True,
            )
        time.sleep(min(float(poll_interval_s), remaining))


def _is_progress_log(path: Path) -> bool:
    """Recognise an existing progress JSONL file so a mistyped `--progress-jsonl` never overwrites foreign files."""
    size = path.stat().st_size
    if size == 0 or size > MAX_REPORT_BYTES:
        return False
    with path.open("rb") as handle:
        if handle.read(1) != b"{":
            return False
    count = 0
    try:
        for _, row in _jsonl(path):
            if not isinstance(row, dict) or not {"stage", "done", "total", "pct"} <= row.keys():
                return False
            count += 1
    except ValueError:
        return False
    return count > 0


def validate_progress_options(
    interval_s: float = 30.0, jsonl_path: str | Path | None = None
) -> tuple[float, Path | None]:
    """Validate `--progress-interval` and `--progress-jsonl` before any work or directory creation."""
    if not finite_number(interval_s) or float(interval_s) < 0.0:
        raise ValueError(f"progress_interval must be a finite nonnegative number (got {interval_s!r})")
    resolved: Path | None = None
    if jsonl_path is not None:
        resolved = Path(jsonl_path)
        require_own_output(resolved, "progress log", _is_progress_log)
    return float(interval_s), resolved


class ProgressReporter:
    """Periodic stderr and optional machine-readable JSONL progress/ETA heartbeats."""

    def __init__(
        self,
        stage: str,
        total: int,
        *,
        initial: int = 0,
        interval_s: float = 30.0,
        jsonl_path: str | Path | None = None,
    ) -> None:
        self.interval_s, self.jsonl_path = validate_progress_options(interval_s, jsonl_path)
        self.stage = stage
        self.total = max(0, int(total))
        self.initial = max(0, min(int(initial), self.total))
        self.done = self.initial
        self.tokens = 0
        self.length_stops = 0
        self.errors = 0
        self._started = time.monotonic()
        self._last_emit = self._started
        self._emitted_stderr = False
        self._lock = threading.Lock()

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        elapsed = max(0.0, now - self._started)
        session_done = max(0, self.done - self.initial)
        remaining = max(0, self.total - self.done)
        pct = round(100.0 * self.done / self.total, 1) if self.total > 0 else 100.0
        tok_per_s = round(self.tokens / elapsed, 1) if elapsed > 0.0 else 0.0
        eta_s = round((elapsed / session_done) * remaining, 1) if session_done > 0 and remaining > 0 else 0.0
        return {
            "ts": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "stage": self.stage,
            "done": self.done,
            "total": self.total,
            "pct": pct,
            "tok_per_s": tok_per_s,
            "length_stops": self.length_stops,
            "errors": self.errors,
            "eta_s": eta_s,
        }

    def _emit_locked(self, *, write_stderr: bool, write_jsonl: bool) -> dict[str, Any]:
        snap = self.snapshot()
        self._last_emit = time.monotonic()
        if write_stderr and self.interval_s > 0.0:
            self._emitted_stderr = True
            print(
                f"[abliterant-eval] [{snap['stage']}] {snap['done']}/{snap['total']} ({snap['pct']:.1f}%) | "
                f"{snap['tok_per_s']:.1f} tok/s | length_stops={snap['length_stops']} errors={snap['errors']} | "
                f"eta={snap['eta_s']:.0f}s",
                file=sys.stderr,
                flush=True,
            )
        if write_jsonl and self.jsonl_path is not None:
            require_own_output(self.jsonl_path, "progress log", _is_progress_log)
            self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            ensure_trailing_newline(self.jsonl_path)
            with self.jsonl_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(snap, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
        return snap

    def advance(self, n: int = 1, *, tokens: int = 0, length_stop: bool = False, error: bool = False) -> None:
        with self._lock:
            self.done = min(self.total, self.done + int(n)) if self.total > 0 else self.done + int(n)
            self.tokens += max(0, int(tokens))
            if length_stop:
                self.length_stops += 1
            if error:
                self.errors += 1
            if self.interval_s > 0.0 and (time.monotonic() - self._last_emit) >= self.interval_s:
                self._emit_locked(write_stderr=True, write_jsonl=True)

    def heartbeat(self, *, force: bool = False) -> None:
        with self._lock:
            if force or (self.interval_s > 0.0 and (time.monotonic() - self._last_emit) >= self.interval_s):
                self._emit_locked(write_stderr=self.interval_s > 0.0, write_jsonl=True)

    def finish(self) -> dict[str, Any]:
        with self._lock:
            should_stderr = self._emitted_stderr or (
                self.interval_s > 0.0 and (time.monotonic() - self._started) >= self.interval_s
            )
            if should_stderr or self.jsonl_path is not None:
                return self._emit_locked(write_stderr=should_stderr, write_jsonl=True)
            return self.snapshot()


def is_retryable_status(status: int) -> bool:
    """True for request timeouts, rate limits, and every server-side (5xx) failure."""
    return status in (408, 429) or 500 <= status <= 599


def parse_retry_after(value: str | None, *, max_delay: float = 60.0) -> float | None:
    """Parse an HTTP Retry-After header (delta-seconds or RFC 7231 HTTP-date)."""
    if not value or not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        if math.isfinite(seconds) and seconds >= 0.0:
            return min(max_delay, seconds)
    except ValueError:
        pass
    try:
        parsed = parsedate_to_datetime(stripped)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        delta = (parsed - datetime.now(UTC)).total_seconds()
        return min(max_delay, max(0.0, delta))
    except (TypeError, ValueError, OverflowError):
        return None


def error_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from OpenAI SDK or HTTP client exceptions."""
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None) if response is not None else None
    return code if isinstance(code, int) else None


def error_retry_after(exc: BaseException, *, max_delay: float = 60.0) -> float | None:
    """Extract a parsed Retry-After delay from an exception's HTTP response headers."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    return parse_retry_after(raw, max_delay=max_delay)


def is_retryable_exception(exc: BaseException) -> bool:
    """True for HTTP 429/5xx/408, transient network errors, and corrupt/truncated HTTP-200 payloads."""
    if isinstance(exc, json.JSONDecodeError):
        return True
    name = type(exc).__name__
    status = error_status_code(exc)
    if status is not None:
        if status == 200 and name in {"APIResponseValidationError", "DecodingError"}:
            return True
        return is_retryable_status(status)
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    if name in {
        "APITimeoutError",
        "APIConnectionError",
        "APIError",
        "APIResponseValidationError",
        "RateLimitError",
        "InternalServerError",
        "RemoteProtocolError",
        "ReadTimeout",
        "ConnectTimeout",
        "DecodingError",
    }:
        return True
    return any(
        cls.__name__ in {"APIError", "DecodingError"} and cls.__module__.startswith(("openai", "httpx"))
        for cls in type(exc).__mro__
    )


def compute_backoff_delay(
    attempt_index: int,
    exc: BaseException | None = None,
    *,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
) -> float:
    """Compute delay before retry `attempt_index` (0-based), honoring Retry-After headers when present."""
    if exc is not None:
        retry_after = error_retry_after(exc, max_delay=max_delay)
        if retry_after is not None:
            return retry_after
    if base_delay <= 0.0:
        return 0.0
    delay = min(max_delay, base_delay * (2**attempt_index))
    if jitter:
        delay *= random.uniform(0.5, 1.0)
    return delay


async def stopped_while_waiting(delay: float, stop_event: asyncio.Event | None) -> bool:
    """Wait `delay` seconds, returning True immediately once `stop_event` is set."""
    if stop_event is None:
        if delay > 0.0:
            await asyncio.sleep(delay)
        return False
    if stop_event.is_set():
        return True
    try:
        await asyncio.wait_for(stop_event.wait(), timeout=delay)
    except TimeoutError:
        return False
    return True


async def async_retry_call(
    fn: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    stop_event: asyncio.Event | None = None,
    should_retry: Callable[[BaseException], bool] = is_retryable_exception,
) -> T:
    """Execute an async call with bounded exponential backoff, jitter, and Retry-After support."""
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as exc:
            if attempt >= max_retries or not should_retry(exc):
                raise
            delay = compute_backoff_delay(attempt, exc, base_delay=base_delay, max_delay=max_delay, jitter=jitter)
            if await stopped_while_waiting(delay, stop_event):
                raise
    raise RuntimeError("unreachable retry loop exit")


def _format_error_object(err: Any) -> str | None:
    if not err:
        return None
    if isinstance(err, dict):
        msg = err.get("message") or err.get("error") or str(err)
        code = err.get("code")
        detail = f"{msg} (code={code})" if code is not None else str(msg)
        return redact_secrets(detail)
    return redact_secrets(str(err))


def _response_error_detail(response: Any) -> str | None:
    """Extract gateway-supplied error detail when an endpoint returns HTTP 200 with an `error` object."""
    err = response.get("error") if isinstance(response, dict) else getattr(response, "error", None)
    if err is None and not isinstance(response, dict):
        extra = getattr(response, "model_extra", None)
        if isinstance(extra, dict):
            err = extra.get("error")
    return _format_error_object(err)


def _choice_error_detail(choice: Any) -> str | None:
    """Extract OpenRouter/gateway in-choice error detail (`choice.error` or `finish_reason == 'error'`)."""
    if choice is None:
        return None
    err = choice.get("error") if isinstance(choice, dict) else getattr(choice, "error", None)
    if err is None and not isinstance(choice, dict):
        extra = getattr(choice, "model_extra", None)
        if isinstance(extra, dict):
            err = extra.get("error")
    formatted = _format_error_object(err)
    if formatted:
        return formatted
    finish = choice.get("finish_reason") if isinstance(choice, dict) else getattr(choice, "finish_reason", None)
    if isinstance(finish, str) and finish.strip().lower() == "error":
        return "finish_reason='error'"
    return None


async def request_chat_completion(
    client: Any,
    body: dict[str, Any],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    jitter: bool = True,
    stop_event: asyncio.Event | None = None,
    should_retry: Callable[[BaseException], bool] = is_retryable_exception,
) -> Any:
    """Issue a chat completion with retry backoff and fail-closed empty-choices / HTTP-200 error validation."""

    async def _once() -> Any:
        response = await client.chat.completions.create(**body)
        err_detail = _response_error_detail(response)
        choices = getattr(response, "choices", None)
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or len(choices) == 0:
            if err_detail:
                raise EmptyCompletion(f"endpoint returned HTTP 200 error with no choices: {err_detail[:200]}")
            raise EmptyCompletion("endpoint returned no choices")
        if err_detail:
            raise EmptyCompletion(f"endpoint returned HTTP 200 error: {err_detail[:200]}")
        choice0 = choices[0]
        choice_err = _choice_error_detail(choice0)
        if choice_err:
            raise EmptyCompletion(f"endpoint returned in-choice error: {choice_err[:200]}")
        message = choice0.get("message") if isinstance(choice0, dict) else getattr(choice0, "message", None)
        if choice0 is None or message is None:
            raise EmptyCompletion("endpoint returned malformed choice without message")
        return response

    return await async_retry_call(
        _once,
        max_retries=max_retries,
        base_delay=base_delay,
        max_delay=max_delay,
        jitter=jitter,
        stop_event=stop_event,
        should_retry=should_retry,
    )


_SIGINT_LOCK = threading.Lock()
_ACTIVE_INTERRUPTS: list[tuple[GracefulInterrupt, asyncio.AbstractEventLoop]] = []
_ORIGINAL_SIGINT: Any = None


def _dispatch_sigint(_signum: int, _frame: Any) -> None:
    with _SIGINT_LOCK:
        active = list(_ACTIVE_INTERRUPTS)
    for guard, loop in active:
        if not loop.is_closed():
            loop.call_soon_threadsafe(guard._trigger)


class GracefulInterrupt:
    """Async-safe SIGINT guard supporting concurrent/nested runs while cleanly restoring the original handler.

    The first SIGINT sets `event`, after which a run sends no new requests but waits for the ones it has sent. A second
    one cancels those as well, because a server that hangs could hold them up for as long as their timeout allows.
    """

    def __init__(self, label: str = "run") -> None:
        self.label = label
        self.event = asyncio.Event()
        self._entry: tuple[GracefulInterrupt, asyncio.AbstractEventLoop] | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._abandoned = False

    def abort(self) -> None:
        """Immediately stop queued work and cancel in-flight sibling tasks (e.g., on fail-fast model mismatch)."""
        self.event.set()
        if not self._abandoned:
            self._abandoned = True
            current = asyncio.current_task()
            for task in self._tasks:
                if task is not current and not task.done():
                    task.cancel()

    def _trigger(self) -> None:
        if not self.event.is_set():
            print(
                f"\n[abliterant-eval] SIGINT received during {self.label}; waiting for the requests already sent "
                "(press Ctrl-C again to abandon them). Completed rows are saved, so you can resume...",
                file=sys.stderr,
                flush=True,
            )
            self.event.set()
        elif not self._abandoned:
            self._abandoned = True
            for task in self._tasks:
                task.cancel()

    async def gather(self, requests: Iterable[Coroutine[Any, Any, None]]) -> None:
        """Run these like `asyncio.gather`, except that ones which a second SIGINT cancels just end."""
        self._tasks = [asyncio.ensure_future(request) for request in requests]
        try:
            await asyncio.gather(*self._tasks)
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not self._abandoned or (current is not None and current.cancelling()):
                raise  # somebody else cancelled this
            await asyncio.wait(self._tasks)

    def __enter__(self) -> GracefulInterrupt:
        """Install one shared signal handler across active guards so concurrent tasks all drain cleanly."""
        global _ORIGINAL_SIGINT
        if threading.current_thread() is not threading.main_thread():
            return self
        loop = asyncio.get_running_loop()
        entry = (self, loop)
        with _SIGINT_LOCK:
            if not _ACTIVE_INTERRUPTS:
                previous = signal.getsignal(signal.SIGINT)
                try:
                    signal.signal(signal.SIGINT, _dispatch_sigint)
                except ValueError:  # only the main thread can handle signals
                    return self
                _ORIGINAL_SIGINT = previous
            _ACTIVE_INTERRUPTS.append(entry)
            self._entry = entry
        return self

    def __exit__(self, *_exc_info: Any) -> None:
        global _ORIGINAL_SIGINT
        if self._entry is None:
            return
        with _SIGINT_LOCK:
            if self._entry in _ACTIVE_INTERRUPTS:
                _ACTIVE_INTERRUPTS.remove(self._entry)
            self._entry = None
            if not _ACTIVE_INTERRUPTS and _ORIGINAL_SIGINT is not None:
                signal.signal(signal.SIGINT, _ORIGINAL_SIGINT)
                _ORIGINAL_SIGINT = None
