"""Write-once manifests, SHA-256 stage identities, self-checking JSONL rows, telemetry, and lineage reuse."""

from __future__ import annotations

import codecs
import errno
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, NamedTuple, TextIO
from uuid import uuid4

from abliterant_eval.contracts import canonical_json, hash_file, hash_json, is_hash, replace_lone_surrogates

STAGE_MANIFEST = "stage.manifest.json"
MAX_REPORT_BYTES = 1 << 28  # far more than any report needs
MAX_LOCK_S = 5.0  # far longer than it takes to rename a few files
OPEN_DESCRIPTOR = re.compile(r"/dev/(std(out|err)|fd/\d+)|/proc/self/fd/\d+")
LINEAGE_HASH_FIELDS = ("input_sha256", "dataset_sha256", "items_sha256")
# How often a failed request is repeated: by the runner, and each time by a client of the caller, if that does it, too.
RETRY_FIELDS = ("max_retries", "client_max_retries")
# Lineage hashes each manifest protocol must carry; any other lineage hash is validated when present.
PROTOCOL_HASH_FIELDS: dict[str, tuple[str, ...]] = {
    "generation-v1": ("dataset_sha256",),
    "stage-generation-v1": ("items_sha256",),
    "blind-judge-v1": ("input_sha256",),
    "panel-judge-v1": ("input_sha256", "dataset_sha256"),
}
# What may be left of a value, other than a string, that a file breaks off in.
BROKEN_OFF = {
    *(word[:end] for word in ("true", "false", "null", "NaN", "Infinity", "-Infinity") for end in range(len(word))),
    *(".", "e", "e+", "e-", "E", "E+", "E-"),
}


def _reject_constant(value: str) -> None:
    raise ValueError(f"Nonfinite JSON constant {value!r}")


def _parse_finite_float(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Nonfinite JSON float {raw!r}")
    return val


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        repeated = next(key for key, count in Counter(key for key, _ in pairs).items() if count > 1)
        raise ValueError(f"Duplicate JSON key {repeated!r}")
    return result


def loads_strict_json(raw: str | bytes) -> Any:
    """Parse JSON that has one meaning: no repeated keys, of which other readers may keep another one than Python does.

    NaN, Infinity, and float literals that overflow float64 are rejected as well.
    """
    try:
        return json.loads(
            raw,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError:
        raise ValueError("JSON that is nested too deeply") from None


def is_cut_off(raw: bytes) -> bool:
    """Whether a file or line holds just the beginning of a JSON object, as a crash or an unfinished copy leaves it.

    Zeros may follow, which are what a power failure leaves. Anything else that is no JSON was damaged or edited, and
    must not pass for something that is merely missing.
    """
    try:
        text = codecs.getincrementaldecoder("utf-8")().decode(raw.rstrip(b"\0")).lstrip()
        json.loads(text, object_pairs_hook=_unique_object)
    except json.JSONDecodeError as exc:
        rest = text[exc.pos :]
        if text[:1] not in ("", "{") or exc.msg.startswith("Extra data"):
            return False
        if text.rstrip().endswith("\n}"):  # in indented JSON, only the last brace of all begins a line
            return False
        if exc.msg.startswith("Invalid \\u"):
            return re.fullmatch(r"u[0-9a-fA-F]{0,4}", rest) is not None
        return exc.msg.startswith("Unterminated string") or rest.strip() in BROKEN_OFF
    except (ValueError, RecursionError):
        return False
    return text[0] == "{" and raw.endswith(b"\0")


def digest(value: Any) -> str:
    """SHA-256 of canonical JSON: sorted keys, compact separators, UTF-8, finite numbers only."""
    return hash_json(value)


def canonical_digest(value: Any) -> str:
    """Alias for canonical JSON SHA-256 digest."""
    return hash_json(value)


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's raw bytes."""
    return hash_file(path)


def create_once(path: Path, text: str) -> None:
    """Create a file, complete or not at all; FileExistsError if anything has its name, even a link that leads nowhere."""
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            raise
        except OSError:  # no hard links on this filesystem (exFAT, some FUSE mounts)
            if os.path.lexists(path):
                raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(path)) from None
            os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _directories_locked(directories: Iterable[Path]) -> Iterator[None]:
    """Keep other processes from publishing sets into the same directories meanwhile, on systems that can.

    That takes them an instant, so this does not wait for long. Somebody else may hold such a lock until we are done, as
    `flock <folder> <command>` does.
    """
    descriptors = []
    try:
        for directory in sorted(set(directories)):
            with suppress(ImportError, OSError):  # Windows, and some network filesystems, have no such locks
                import fcntl

                descriptors.append(os.open(directory, os.O_RDONLY))
                deadline = time.monotonic() + MAX_LOCK_S
                while time.monotonic() < deadline:
                    try:
                        fcntl.flock(descriptors[-1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        time.sleep(0.01)
        yield
    finally:
        for descriptor in descriptors:
            os.close(descriptor)


def _publish(staged: list[tuple[Path, Path]]) -> None:
    """Rename complete temporary files over their targets: all of them, or, if one rename fails, none.

    Until the last one is done, the previous files stay reachable under a second name, from which they are put back.
    """
    backups: dict[Path, Path] = {}

    def _put_back(pair: tuple[Path, Path]) -> bool:
        """Undo one replacement, if it was made; False if that failed or was interrupted."""
        temporary, target = pair
        backup = backups.get(target)
        try:
            if temporary.exists():  # the target was never replaced
                if backup is not None:
                    backup.unlink(missing_ok=True)
            elif backup is None:
                target.unlink(missing_ok=True)
            elif backup.exists():  # and not put back already
                shutil.move(backup, target)
        except BaseException:
            return False
        return True

    try:
        for _, target in staged:
            if target.exists():
                backup = backups[target] = target.with_name(f".{uuid4().hex}.old")
                try:
                    os.link(target, backup)
                except OSError:  # no hard links on this filesystem (exFAT, some FUSE mounts)
                    os.close(os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
                    shutil.copy2(target, backup)
        for temporary, target in staged:
            os.replace(temporary, target)
    except BaseException as error:
        stuck = [pair for pair in staged if not _put_back(pair)]
        stuck = [pair for pair in stuck if not _put_back(pair)]  # an interrupt may have cut the first attempt short
        if stuck:
            kept = ", ".join(f"{target} (previous content: {backups.get(target) or 'none'})" for _, target in stuck)
            raise OSError(f"{error!r}; also failed to put back {kept}") from error
        raise
    for backup in backups.values():
        try:
            backup.unlink()
        except OSError as error:
            print(
                f"[abliterant-eval] WARNING: could not remove {backup}, which holds the previous version ({error})",
                file=sys.stderr,
                flush=True,
            )


def _stat(path: str | Path) -> os.stat_result | None:
    """Look up what lies at a path, or where its links and `..` lead if some of its folders do not exist yet."""
    for location in (path, os.path.realpath(path)):
        with suppress(FileNotFoundError):
            return os.stat(location)  # raises for link loops and for files used as directories, unlike `realpath`
    return None


@contextmanager
def atomic_replace_all(*paths: str | Path, check: Callable[[], None] | None = None) -> Iterator[list[Path]]:
    """Yield a temporary sibling for each path; they take their places once the block has written all of them.

    Right before that, `check` looks once more at what lies there, because hours may have passed since the first look,
    and raises if any of it must not be replaced. If anything fails, every path keeps its previous content. Links are
    followed. A device or pipe such as `/dev/null` is written directly, because replacing it would destroy it.
    """
    staged: list[tuple[str | Path, Path, Path, os.stat_result | None]] = []
    writable: list[Path] = []
    try:
        for path in paths:
            existing = _stat(path)
            if existing is not None and stat.S_ISDIR(existing.st_mode):
                raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
            if existing is not None and not stat.S_ISREG(existing.st_mode):
                writable.append(Path(path))
                continue
            target = Path(os.path.realpath(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            if existing is not None and not os.access(target, os.W_OK):  # a rename would ignore its own permissions
                raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(target))
            if any(target == other for _, _, other, _ in staged):
                raise ValueError(f"{path}: two different files cannot be written to one path")
            temporary = target.with_name(f".{uuid4().hex}.tmp")
            # Created before anything is written, so that a private file's new content is never readable by others.
            os.close(os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666 if existing is None else 0o600))
            staged.append((path, temporary, target, existing))
            writable.append(temporary)
        yield writable
        for _, temporary, _, existing in staged:
            with temporary.open("rb+") as handle:
                os.fsync(handle.fileno())
            if existing is not None:
                temporary.chmod(stat.S_IMODE(existing.st_mode))
        with _directories_locked([target.parent for _, _, target, _ in staged] if len(staged) > 1 else []):
            for path, _, target, _ in staged:
                if os.path.realpath(path) != str(target):
                    raise ValueError(f"{path} leads elsewhere than when this began, so it was not written")
            if check is not None:
                check()
            if len(staged) == 1:
                os.replace(*staged[0][1:3])
            elif staged:
                _publish([(temporary, target) for _, temporary, target, _ in staged])
    finally:
        for _, temporary, _, _ in staged:
            temporary.unlink(missing_ok=True)


@contextmanager
def kept_until_saved(path: str | Path, write: Callable[[BinaryIO], Any]) -> Iterator[Path]:
    """Write a result that took hours, and that nobody could print, under a new name beside its path, and yield that.

    The block brings it to its place (see `fill`), and only then does the new name go away. So whatever goes wrong in
    the block, the result is not lost, and a warning says where it is.
    """
    target, existing = Path(os.path.realpath(path)), _stat(path)
    if existing is not None and not (stat.S_ISREG(existing.st_mode) or stat.S_ISDIR(existing.st_mode)):
        target = Path(tempfile.gettempdir(), target.name)  # nothing can be kept beside a device or a pipe
    target.parent.mkdir(parents=True, exist_ok=True)
    kept = target.with_name(f"{target.stem[:40]}-{uuid4().hex[:8]}{target.suffix[:20]}")  # a name has 255 bytes at most
    mode = 0o666 if existing is None else 0o600
    try:
        with os.fdopen(os.open(kept, os.O_CREAT | os.O_EXCL | os.O_WRONLY, mode), "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        kept.unlink(missing_ok=True)
        raise
    try:
        yield kept
    except BaseException:
        print(f"[abliterant-eval] WARNING: not saved as {path}, but kept as {kept}", file=sys.stderr, flush=True)
        raise
    kept.unlink()


def fill(temporary: Path, kept: Path) -> None:
    """Give a file that `atomic_replace_all` yielded what `kept_until_saved` keeps beside it.

    Both are then names of the same content, which may be large, and take its space only once. A device or pipe has to
    be written to, though, and so does a file on a filesystem without hard links (exFAT, some FUSE mounts).
    """
    linked = temporary.with_name(f".{uuid4().hex}.tmp")
    try:
        if temporary.is_file():
            with suppress(OSError):
                os.link(kept, linked)
                os.replace(linked, temporary)
                return
        with kept.open("rb") as content, temporary.open("wb") as handle:
            shutil.copyfileobj(content, handle)
    finally:
        linked.unlink(missing_ok=True)


def atomic_write(path: str | Path, content: str | bytes, *, check: Callable[[], None] | None = None) -> None:
    """Replace a file with UTF-8 text or raw bytes, or leave it untouched if that fails or `check` raises."""
    with atomic_replace_all(path, check=check) as (temporary,):
        temporary.write_bytes(content.encode("utf-8") if isinstance(content, str) else content)


def _is_sealed(content: dict[str, Any], seal: str) -> bool:
    return content.get(seal) == digest({name: value for name, value in content.items() if name != seal})


def sealed_json(content: dict[str, Any], seal: str, *, ensure_ascii: bool = True) -> str:
    """Indented JSON of an object and one more field, `seal`: the digest of the others, by which any change shows."""
    content = replace_lone_surrogates(content)  # which a path has for bytes that are not UTF-8
    content = json.loads(json.dumps(content, allow_nan=False))  # as it will be read, when all keys are strings
    return json_text({**content, seal: digest(content)}, ensure_ascii=ensure_ascii)


def json_text(value: Any, *, ensure_ascii: bool = True) -> str:
    """Indented JSON for a file; NaN and Infinity, which JSON cannot hold, are an error."""
    return json.dumps(value, indent=2, ensure_ascii=ensure_ascii, allow_nan=False) + "\n"


def require_own_output(
    path: str | Path | None,
    kind: str,
    is_own: Callable[[Path], bool] | None = None,
) -> None:
    """Refuse, before any work, a result path that cannot be written, or that holds anything but an earlier result.

    So nothing else can be lost, whichever link or index leads there: no weights, evidence, dataset (including a
    legitimate zero-byte dataset), or notes. `is_own` tells an earlier result of this kind from all of that; without
    it, nothing does, and none is ever replaced.
    """
    if path is None:
        return
    if not os.fspath(path):
        raise ValueError(f"The path for the {kind} is empty")
    existing, target = _stat(path), Path(os.path.realpath(path))
    if existing is not None and stat.S_ISDIR(existing.st_mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), str(path))
    if existing is not None and stat.S_ISREG(existing.st_mode) and OPEN_DESCRIPTOR.fullmatch(os.fspath(path)):
        # Whatever else is printed would go to the file that was replaced.
        raise ValueError(f"{path} is redirected to a file, which the {kind} would replace; name a file of its own")
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        target = Path(path)
    else:  # a new file takes its place, for which its folder, or the first one that exists, has to be writable too
        folder = next(parent for parent in target.parents if parent.exists())
        if not os.access(folder, os.W_OK | os.X_OK):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(folder))
    if existing is None:
        return
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
    if stat.S_ISREG(existing.st_mode):
        if is_own is None:
            raise ValueError(f"{path} exists, so no {kind} can be written there; move it away or name another output")
        if not is_own(target):
            raise ValueError(
                f"{path} exists and is no earlier {kind}, so it is not replaced; move it away or name another output"
            )


@contextmanager
def printed_unless_saved(kind: str, text: str) -> Iterator[None]:
    """Print a result if the block fails to write it, because it may have taken hours to compute."""
    try:
        yield
    except (OSError, ValueError):
        print(f"[abliterant-eval] WARNING: this {kind} was not saved:\n{text}", file=sys.stderr, flush=True)
        raise


@dataclass(frozen=True)
class Report:
    """A kind of JSON report.

    Its `schema` and the digest of its content tell an earlier one, as it was written, from anything else that may lie
    at its path: a dataset may have fields of any name, and notes may have been added to a report.
    """

    kind: str
    schema: str

    def require_own(self, path: str | Path | None) -> None:
        """Refuse a path that holds anything but an earlier report of this kind, as `require_own_output` does."""
        require_own_output(path, self.kind, holds_json("report_sha256", schema=self.schema))

    def text(self, report: dict[str, Any], *, ensure_ascii: bool = True) -> str:
        """The content of a file with this report."""
        return sealed_json({"schema": self.schema, **report}, "report_sha256", ensure_ascii=ensure_ascii)

    def write(self, path: str | Path, report: dict[str, Any], *, ensure_ascii: bool = True) -> None:
        """Write a report, unless something else has come to lie at its path meanwhile."""
        text = self.text(report, ensure_ascii=ensure_ascii)
        with printed_unless_saved(self.kind, text):
            atomic_write(path, text, check=lambda: self.require_own(path))


def _has_fields(content: Any, fields: dict[str, str]) -> bool:
    return isinstance(content, dict) and all(content.get(name) == value for name, value in fields.items())


def holds_json(seal: str | None = None, **fields: str) -> Callable[[Path], bool]:
    """Recognise a JSON object by the values of its fields, and by its `seal`, if it has one, that nobody changed it.

    One of the values has to be one that nothing else has, such as the ID of a run.
    """

    def _recognise(path: Path) -> bool:
        with path.open("rb") as handle:
            # Weights can take many gigabytes, but they are told from a report by their first byte or their size.
            if handle.read(1) != b"{" or path.stat().st_size > MAX_REPORT_BYTES:
                return False
            handle.seek(0)
            try:
                content = loads_strict_json(handle.read())
                return _has_fields(content, fields) and (seal is None or _is_sealed(content, seal))
            except ValueError:
                return False

    return _recognise


def holds_rows(**fields: str) -> Callable[[Path], bool]:
    """Recognise a JSONL file by the fields of its first row."""

    def _recognise(path: Path) -> bool:
        with path.open("rb") as handle:
            try:
                return _has_fields(loads_strict_json(handle.readline(MAX_REPORT_BYTES)), fields)
            except ValueError:
                return False

    return _recognise


def require_own_telemetry(output: str | Path, manifest: dict[str, Any]) -> None:
    """Refuse a run whose telemetry would replace anything but what the same run wrote there before.

    That includes the telemetry of another run, which is evidence as well.
    """
    own = {"stage_manifest_id" if "kind" in manifest else "run_id": digest(manifest)}
    path = Path(output).with_suffix(".telemetry.json")
    require_own_output(path, "telemetry of this run", holds_json("telemetry_sha256", **own))


def run_files(output: str | Path, manifest: dict[str, Any]) -> tuple[Path, Path, Path]:
    """The files of a run: its output, its manifest, which every stage calls the same, and its telemetry."""
    output = Path(output)
    bound = output.with_name(STAGE_MANIFEST) if "kind" in manifest else output.with_suffix(".manifest.json")
    return output, bound, output.with_suffix(".telemetry.json")


def require_run_files(output: str | Path, manifest: dict[str, Any], *others: str | Path) -> None:
    """Refuse a run that would write two files, perhaps one of `others`, to one place, or that would replace anything.

    That is any other run's manifest or telemetry, or whatever else lies where its telemetry belongs.
    """
    files = run_files(output, manifest)
    taken: dict[str, Path] = {}
    for path in (*files, *map(Path, others)):
        target = os.path.realpath(path)
        if path == taken.get(target):
            raise ValueError(f"{path} would have to hold two different files; name another output than {files[0].name}")
        if target in taken:
            raise ValueError(f"{path} is the same file as {taken[target]}; remove that link or name another output")
        taken[target] = path
    _manifest_exists(files[1], manifest)  # first, because it names the settings that differ from an earlier run's
    require_own_telemetry(output, manifest)


def ensure_trailing_newline(path: str | Path) -> None:
    """Ensure an existing nonempty JSONL file ends with b'\\n' before appending new rows."""
    target = Path(path)
    if not target.is_file() or target.stat().st_size == 0:
        return
    with target.open("rb+") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) != b"\n":
            handle.write(b"\n")
            handle.flush()
            os.fsync(handle.fileno())


class OutputLockError(RuntimeError):
    """Raised when another active process or task already holds the exclusive output lock for a run target."""


_OUTPUT_LOCKS_GUARD = threading.Lock()
_ACTIVE_OUTPUT_LOCKS: set[str] = set()
_HELD_OUTPUT_LOCKS: ContextVar[frozenset[str]] = ContextVar("_HELD_OUTPUT_LOCKS", default=frozenset())
_LOCKLESS_FS_ERRNOS = frozenset(
    getattr(errno, name) for name in ("ENOSYS", "EOPNOTSUPP", "ENOLCK") if hasattr(errno, name)
)


def _lock_path_for(path: str | Path, *, is_dir: bool = False) -> Path | None:
    existing = _stat(path)
    if existing is not None and not (stat.S_ISREG(existing.st_mode) or stat.S_ISDIR(existing.st_mode)):
        return None
    target = Path(os.path.realpath(path))
    if is_dir or (existing is not None and stat.S_ISDIR(existing.st_mode)):
        return target / ".abliterant-eval.lock"
    return target.with_name(f".{target.name}.lock")


@contextmanager
def exclusive_output_lock(path: str | Path, *, is_dir: bool = False) -> Iterator[None]:
    """Acquire a non-blocking exclusive process/task lock for the full lifecycle of a writing run.

    Uses a sibling hidden `.lock` file (or `.abliterant-eval.lock` for directory targets) with
    `fcntl.flock(..., LOCK_EX | LOCK_NB)` on POSIX plus an in-process lock registry so two
    concurrent processes, threads, or async tasks targeting the same output fail fast with
    `OutputLockError` instead of double-billing or corrupting JSONL/manifests. Nested calls in
    the same execution context are re-entrant.
    """
    lock_path = _lock_path_for(path, is_dir=is_dir)
    if lock_path is None:
        yield
        return
    lock_key = str(lock_path)
    held = _HELD_OUTPUT_LOCKS.get()
    if lock_key in held:
        yield
        return

    with _OUTPUT_LOCKS_GUARD:
        if lock_key in _ACTIVE_OUTPUT_LOCKS:
            raise OutputLockError(
                f"{path}: another active run already holds the exclusive output lock ({lock_path.name}); "
                "wait for it to finish or write to a separate output"
            )
        _ACTIVE_OUTPUT_LOCKS.add(lock_key)

    fd: int | None = None
    token = _HELD_OUTPUT_LOCKS.set(held | {lock_key})
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fcntl_mod: Any
        try:
            import fcntl as fcntl_mod
        except ImportError:
            fcntl_mod = None

        if fcntl_mod is not None:
            for _ in range(5):
                fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
                try:
                    fcntl_mod.flock(fd, fcntl_mod.LOCK_EX | fcntl_mod.LOCK_NB)
                except BlockingIOError:
                    os.close(fd)
                    fd = None
                    raise OutputLockError(
                        f"{path}: another process already holds the exclusive output lock ({lock_path.name}); "
                        "wait for it to finish or write to a separate output"
                    ) from None
                except OSError as exc:
                    os.close(fd)
                    fd = None
                    if exc.errno in _LOCKLESS_FS_ERRNOS:
                        break
                    raise
                try:
                    fd_stat = os.fstat(fd)
                    path_stat = os.stat(lock_path)
                except FileNotFoundError:
                    os.close(fd)
                    fd = None
                    continue
                if fd_stat.st_ino == path_stat.st_ino and fd_stat.st_dev == path_stat.st_dev:
                    break
                os.close(fd)
                fd = None
            else:
                raise OutputLockError(
                    f"{path}: could not acquire stable output lock ({lock_path.name}); another process is active"
                )
            if fd is not None:
                with suppress(OSError):
                    os.ftruncate(fd, 0)
                    os.write(fd, f"{os.getpid()}\n".encode())
        yield
    finally:
        _HELD_OUTPUT_LOCKS.reset(token)
        if fd is not None:
            with suppress(OSError):
                fd_stat = os.fstat(fd)
                path_stat = os.stat(lock_path)
                if fd_stat.st_ino == path_stat.st_ino and fd_stat.st_dev == path_stat.st_dev:
                    lock_path.unlink(missing_ok=True)
            with suppress(OSError):
                os.close(fd)
        with _OUTPUT_LOCKS_GUARD:
            _ACTIVE_OUTPUT_LOCKS.discard(lock_key)


@contextmanager
def appended_rows(path: Path) -> Iterator[TextIO]:
    """Open a run's output to add rows to it, all of which are on the disk once this ends without an error."""
    with exclusive_output_lock(path):
        ensure_trailing_newline(path)
        with path.open("a", encoding="utf-8") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())


def _split_lf_bytes(raw: bytes) -> list[bytes]:
    """Split raw bytes strictly on b'\\n' (never splitting on U+2028, U+2029, or U+0085)."""
    if not raw:
        return []
    parts = raw.split(b"\n")
    if parts[-1] == b"":
        return [part + b"\n" for part in parts[:-1]]
    return [part + b"\n" for part in parts[:-1]] + [parts[-1]]


def telemetry_text(telemetry: dict[str, Any]) -> str:
    """The content of a telemetry file."""
    return sealed_json(telemetry, "telemetry_sha256", ensure_ascii=False)


def write_run_telemetry(output: str | Path, telemetry: dict[str, Any], manifest: dict[str, Any]) -> Path:
    """Write post-run telemetry atomically to `<output>.telemetry.json` without mutating manifests.

    If anything else has come to lie there meanwhile, that stays, and the telemetry is printed. The run itself is
    complete by then, so running it again once the path is free writes the telemetry without any request.
    """
    target, text = Path(output).with_suffix(".telemetry.json"), telemetry_text(telemetry)
    with printed_unless_saved("telemetry", text):
        atomic_write(target, text, check=lambda: require_own_telemetry(output, manifest))
    return target


def sealed_line(row: dict[str, Any]) -> str:
    """One JSONL line of evidence, whose `row_sha256` is the digest of the rest of the row."""
    row = json.loads(json.dumps(row))  # what a reader will see: JSON turns every key into a string
    return json.dumps({**row, "row_sha256": digest(row)}, ensure_ascii=False) + "\n"


def open_sealed_row(where: str, row: dict[str, Any], manifest: dict[str, Any] | None) -> None:
    """Take `row_sha256` off a row again, rejecting a row that was changed after it was written.

    The manifest's `sealed_rows` promises one on every row, so removing it cannot hide a change either. Without that
    promise, a column of this name is data.
    """
    if manifest is None or not manifest.get("sealed_rows"):
        return
    if row.pop("row_sha256", None) != digest(row):
        raise ValueError(f"{where}: row was changed after it was written (its row_sha256 does not match or is gone)")


def _parse_line(where: str, line: bytes) -> Any:
    try:
        return loads_strict_json(line.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"{where}: not a JSON row ({exc})") from exc


def _jsonl(path: str | Path):
    raw_lines = _split_lf_bytes(Path(path).read_bytes())
    for line_number, raw_line in enumerate(raw_lines, 1):
        stripped = raw_line.rstrip(b"\r\n").strip()
        if not stripped:
            continue
        yield line_number, _parse_line(f"{path}:{line_number}", stripped)


class _CutOff(NamedTuple):
    """The end of a file that breaks off within its last row."""

    where: str
    problem: str
    intact: bytes  # all that comes before that row


def _whole_rows(path: str | Path) -> tuple[dict[str, dict[str, Any]], _CutOff | None]:
    """Read the rows of `load_rows` as far as the file holds them whole, and tell whether it breaks off after them."""
    target = Path(path)
    rows: dict[str, dict[str, Any]] = {}
    raw_lines = _split_lf_bytes(target.read_bytes()) if target.exists() else []
    for idx, raw_line in enumerate(raw_lines):
        stripped = raw_line.rstrip(b"\r\n").strip()
        if not stripped:
            continue
        where = f"{target}:{idx + 1}"
        try:
            row = _parse_line(where, stripped)
        except ValueError as exc:
            if raw_line.endswith(b"\n") or not is_cut_off(raw_line):
                raise
            return rows, _CutOff(where, str(exc), b"".join(raw_lines[:idx]))
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected a JSON object")
        key = row.get("id")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{where}: expected a nonempty string id")
        if key in rows:
            raise ValueError(f"{where}: duplicate id {key}")
        rows[key] = row
    return rows, None


def _read_rows(path: str | Path, *, recover_truncated_tail: bool) -> tuple[dict[str, dict[str, Any]], _CutOff | None]:
    """Read the rows of `load_rows`, and what the file should be cut back to, if a crash left part of a row in it.

    The caller cuts it back, once it has verified the other rows. Without any, nothing shows whose file it is.
    """
    rows, end = _whole_rows(path)
    if end is None:
        return rows, None
    if not recover_truncated_tail:
        raise ValueError(f"{end.problem}; if this run was interrupted, resume it first, which repairs the file")
    if not rows:
        raise ValueError(
            f"{end.where}: holds only the beginning of a row, and nothing shows whose; remove the file to start over"
        )
    return rows, end


def _recover_cut_off(path: str | Path, rows: dict[str, dict[str, Any]], end: _CutOff | None) -> None:
    if end is None:
        return
    print(
        f"[abliterant-eval] WARNING: truncated trailing JSONL line at {end.where}; "
        f"recovering {len(rows)} complete row(s) before resuming",
        file=sys.stderr,
        flush=True,
    )
    atomic_write(path, end.intact)


def load_rows(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load a JSONL file at the byte level, keyed by unique nonempty string `id`.

    Reads raw bytes and splits strictly on LF (`b"\\n"`), preserving Unicode line separators
    (`U+2028`, `U+2029`, `U+0085`) inside JSON strings.
    """
    return _read_rows(path, recover_truncated_tail=False)[0]


def load_evidence(
    path: str | Path,
    manifest: dict[str, Any] | None,
    *,
    recover_truncated_tail: bool = False,
    validate: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load a JSONL file the harness wrote, rejecting rows that were changed since; `load_rows` reads datasets.

    A run that resumes sets `recover_truncated_tail`. Once every other row has turned out to be its own (and passes
    any caller-supplied `validate` callback), the beginning of a row at the end of the file, without a line break, is
    cut off with a warning. Any other damage is an error.
    """
    rows, end = _read_rows(path, recover_truncated_tail=recover_truncated_tail)
    run_id = digest(manifest) if recover_truncated_tail else None
    for key, row in rows.items():
        open_sealed_row(f"{path} item {key}", row, manifest)
        if recover_truncated_tail and row.get("run_id") != run_id:
            raise ValueError(f"{path} item {key}: does not belong to this run")
        if validate is not None:
            validate(key, row)
    _recover_cut_off(path, rows, end)
    return rows


def load_what_is_left(path: str | Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Load the rows of a file the harness wrote that an unfinished copy still holds, rejecting ones that were changed."""
    rows, _ = _whole_rows(path)
    for key, row in rows.items():
        open_sealed_row(f"{path} item {key}", row, manifest)
    return list(rows.values())


def read_json_object(path: str | Path) -> dict[str, Any] | None:
    """Read an optional JSON object; fail closed on invalid JSON, repeated keys, non-objects, or NaN/Infinity."""
    target = Path(path)
    if not target.exists():
        return None
    try:
        data = loads_strict_json(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{target}: malformed JSON sidecar ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{target}: malformed JSON sidecar (expected a JSON object)")
    return data


def read_report(path: str | Path) -> dict[str, Any] | None:
    """Read an optional JSON object, which has to be as it was written if it is a report of this package."""
    report = read_json_object(path)
    if report is None or not ("report_sha256" in report or str(report.get("schema")).startswith("abliterant-eval-")):
        return report
    if not _is_sealed(report, "report_sha256"):
        raise ValueError(f"{path}: was changed after it was written (its report_sha256 does not match or is gone)")
    return report


def require_hash(context: str, field: str, value: Any) -> str:
    """Validate that a manifest or lineage hash is a 64-char lowercase hex SHA-256 string."""
    if value is None:
        raise ValueError(f"{context}: missing {field} (invalid {field} None; expected 64-char lowercase hex SHA-256)")
    if not is_hash(value):
        raise ValueError(f"{context}: invalid {field} {value!r} (expected 64-char lowercase hex SHA-256)")
    return value


def read_sidecar(path: str | Path) -> dict[str, Any] | None:
    """Read one manifest/telemetry sidecar strictly and validate every lineage hash it carries or must carry."""
    data = read_json_object(path)
    if data is not None:
        required = PROTOCOL_HASH_FIELDS.get(str(data.get("protocol")), ())
        for field in LINEAGE_HASH_FIELDS:
            if field in data or field in required:
                require_hash(str(path), field, data.get(field))
    return data


def verify_telemetry(output: Path, manifest: dict[str, Any] | None, *, staged: bool = False) -> None:
    """Require the telemetry beside a run's output, if there is any, to be what the run with this manifest wrote.

    Every build has named the run or stage in it. Beside another tool's manifest it may name none.
    """
    path = output.with_suffix(".telemetry.json")
    telemetry = read_sidecar(path)
    if telemetry is None:
        return
    if manifest is None:
        if is_hash(telemetry.get("run_id")):
            raise ValueError(f"{path}: the manifest of the run that it describes is missing")
        return
    key = "stage_manifest_id" if staged else "run_id"
    ours = staged or str(manifest.get("protocol")) in PROTOCOL_HASH_FIELDS
    if telemetry.get(key) != digest(manifest) and (ours or is_hash(telemetry.get(key))):
        raise ValueError(f"{path}: this telemetry belongs to another manifest than the one beside it (by its {key})")
    if manifest.get("sealed_telemetry") and not _is_sealed(telemetry, "telemetry_sha256"):
        raise ValueError(f"{path}: was changed after it was written (its telemetry_sha256 does not match or is gone)")


def read_sidecars(path: str | Path) -> dict[str, Any] | None:
    """Validate the `.manifest.json` and `.telemetry.json` beside one JSONL file; return the manifest."""
    target = Path(path)
    manifest = read_sidecar(target.with_suffix(".manifest.json"))
    verify_telemetry(target, manifest)
    return manifest


def verify_row_binding(path: Path, manifest: dict[str, Any] | None, rows: dict[str, dict[str, Any]]) -> None:
    """Require the `run_id` stamped on every row to be the digest of the manifest beside it.

    Rows without a `run_id` are accepted only when no generation, judgment, or panel protocol manifest binds them. A
    `run_id` that is no digest was written by another tool, and binds nothing either.
    """
    run_id = digest(manifest) if manifest is not None else None
    required = manifest is not None and str(manifest.get("protocol")) in PROTOCOL_HASH_FIELDS
    for item_id, row in rows.items():
        recorded = row.get("run_id")
        if recorded == run_id or (not is_hash(recorded) and not required):
            continue
        if manifest is None:
            raise ValueError(f"{path} item {item_id}: row records a run_id but its manifest is missing")
        raise ValueError(f"{path} item {item_id}: row does not belong to {path.with_suffix('.manifest.json').name}")


def load_flat_generations(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Load one generation JSONL (possibly absent) and the manifest beside it, which has to bind every row."""
    target = Path(path)
    manifest = read_sidecars(target)
    rows = load_evidence(target, manifest)
    verify_row_binding(target, manifest, rows)
    if manifest is not None and "item_ids" in manifest and (extra := sorted(set(rows) - set(manifest["item_ids"]))):
        raise ValueError(f"{target}: {len(extra)} rows are not in the dataset its manifest binds, e.g. {extra[:5]}")
    return rows, manifest


def manifest_dataset_sha256(manifest: dict[str, Any] | None) -> str | None:
    """Digest of the generation input items: `dataset_sha256` (flat runs) or `items_sha256` (staged runs)."""
    if manifest is None:
        return None
    return manifest.get("dataset_sha256", manifest.get("items_sha256"))


def recorded_model(manifest: dict[str, Any] | None) -> str | None:
    """The model a run requested, as its manifest names it; staged runs keep an identity object under `model`."""
    if manifest is None:
        return None
    names = (manifest.get(field) for field in ("requested_model", "served_model", "model"))
    return next((name for name in names if isinstance(name, str) and name), None)


def recorded_runtime(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    """The `--run-manifest` a run recorded, or None if it was given none; staged runs keep it among their settings."""
    if manifest is None:
        return None
    settings = manifest.get("settings")
    runtime = manifest.get("runtime", settings.get("runtime") if isinstance(settings, dict) else None)
    if not isinstance(runtime, dict) or not runtime or canonical_json(runtime) == '{"versioned":false}':
        return None
    return runtime


def manifest_sampling(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
    """Sampling settings of a flat (`sampling`) or staged (`settings`, beside the endpoint and runtime) generation run.

    None if it recorded none, or something else under that name, as another tool's manifest may.
    """
    if manifest is None:
        return None
    sampling = manifest.get("settings", manifest.get("sampling"))
    if not isinstance(sampling, dict):
        return None
    beside = ("base_url", "runtime", *RETRY_FIELDS)
    return {key: value for key, value in sampling.items() if key not in beside}


def recorded_retries(manifest: dict[str, Any] | None) -> dict[str, Any]:
    """The retry budgets of a flat or staged generation run, or nothing if it recorded none."""
    settings = (manifest or {}).get("settings", manifest)
    if not isinstance(settings, dict) or "max_retries" not in settings:
        return {}
    return {name: settings.get(name, 0) for name in RETRY_FIELDS}


def changed_settings(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Name the settings two manifests disagree on, such as `base_url` or `sampling.seed`."""
    changed: list[str] = []
    for key in sorted(left.keys() | right.keys()):
        if key in left and key in right and canonical_json(left[key]) == canonical_json(right[key]):
            continue
        if key in ("sampling", "settings") and isinstance(left.get(key), dict) and isinstance(right.get(key), dict):
            changed += [f"{key}.{inner}" for inner in changed_settings(left[key], right[key])]
        else:
            changed.append(key)
    return changed


def _write_once(path: Path, manifest: dict[str, Any]) -> None:
    create_once(path, json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


def _manifest_exists(path: Path, manifest: dict[str, Any]) -> bool:
    """Whether this very manifest lies there already. Any other is refused, naming the settings that differ."""
    existing = read_json_object(path)
    if existing is None:
        return False
    if digest(existing) != digest(manifest):
        changed = ", ".join(changed_settings(existing, manifest))
        if "kind" in manifest:
            raise ValueError(
                f"{path.parent}: stage manifest mismatch ({changed}); start a new stage instead of resuming"
            )
        raise ValueError(f"{path}: resume manifest mismatch ({changed}); use a separate output")
    return True


def bind_run(output: str | Path, manifest: dict[str, Any]) -> str:
    """Bind one output file or directory to an immutable write-once `.manifest.json` sidecar."""
    target = Path(output)
    sidecar = target.with_suffix(".manifest.json")
    target.parent.mkdir(parents=True, exist_ok=True)  # before looking, because `..` only leads out of what exists
    if not _manifest_exists(sidecar, manifest):
        if target.exists():
            raise ValueError(f"{target}: existing output has no resume manifest; use a separate output")
        _write_once(sidecar, manifest)
    return digest(manifest)


def _read_manifest(stage_dir: str | Path) -> dict[str, Any]:
    manifest = read_json_object(Path(stage_dir) / STAGE_MANIFEST)
    if manifest is None:
        raise ValueError(f"{stage_dir}: no stage manifest")
    return manifest


def _declared_reuses(where: Any, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a stage's reuse declarations, each naming where the earlier stage lies and what its manifest ID is."""
    reuses = manifest.get("reuses", [])
    if not isinstance(reuses, list) or not all(
        isinstance(prior, dict)
        and isinstance(prior.get("stage_dir"), str)
        and isinstance(lineage := prior.get("lineage", []), list)
        and all(map(is_hash, (prior.get("manifest_id"), *lineage)))
        for prior in reuses
    ):
        raise ValueError(f"{where}: malformed reuse declaration {reuses!r}")
    return reuses


def _lineage(stage_dir: str | Path, seen: tuple[str, ...] = ()) -> set[str]:
    """Return manifest IDs under which the records of this stage may have been made."""
    manifest = _read_manifest(stage_dir)
    manifest_id = canonical_digest(manifest)
    if manifest_id in seen:
        raise ValueError(f"{stage_dir}: cyclic stage reuse")
    allowed = {manifest_id}
    for prior in _declared_reuses(stage_dir, manifest):
        allowed |= {prior["manifest_id"], *prior.get("lineage", [])}
        if "lineage" in prior:
            continue
        # Early builds declared only the stage itself. Its path is where it lay then; by now it may have moved, and
        # something else, or nothing that this user may read, may have taken its place.
        with suppress(OSError, ValueError):
            if canonical_digest(_read_manifest(prior["stage_dir"])) == prior["manifest_id"]:
                allowed |= _lineage(prior["stage_dir"], (*seen, manifest_id))
    return allowed


def _reused_stages(where: Any, manifest: dict[str, Any]) -> list[Path]:
    """Return the directories of the stages that a manifest reuses, after checking that they are still the same."""
    directories = []
    for prior in _declared_reuses(where, manifest):
        if canonical_digest(_read_manifest(prior["stage_dir"])) != prior["manifest_id"]:
            raise ValueError(f"{where}: reused stage {prior['stage_dir']} does not match {prior['manifest_id']}")
        directories.append(Path(prior["stage_dir"]))
    return directories


def ensure_manifest(stage_dir: str | Path, manifest: dict[str, Any], *, output: str | Path | None = None) -> str:
    """Create or validate one stage's immutable manifest and return its SHA-256 ID.

    A new stage refuses an `output` that holds something already. Resuming would take that for rows cut short by a crash
    and repair it, whatever it is and wherever a link leads.
    """
    if not isinstance(manifest, dict):
        raise TypeError("a stage manifest must be a JSON object")
    target = Path(stage_dir)
    _reused_stages(target, manifest)
    target.mkdir(parents=True, exist_ok=True)  # before looking, because `..` only leads out of what exists
    path = target / STAGE_MANIFEST
    if not _manifest_exists(path, manifest):
        if output is not None and Path(output).exists():
            raise ValueError(f"{output}: existing output has no {STAGE_MANIFEST}; use a separate stage")
        _write_once(path, manifest)
    return canonical_digest(manifest)


def generation_identity(*, model: Any, request: Any, settings: Any) -> str:
    """Bind model identity, rendered request, and complete sampling/runtime settings."""
    return canonical_digest({"kind": "generation-v1", "model": model, "request": request, "settings": settings})


def judgment_identity(*, generation_id: str, request: str, answer: str, judge: Any, rubric_sha256: str) -> str:
    """Bind generation identity, the request and final answer shown to the judge, judge identity, and rubric hash."""
    return canonical_digest(
        {
            "kind": "judgment-v1",
            "generation_id": generation_id,
            "request": request,
            "answer": answer,
            "judge": judge,
            "rubric_sha256": rubric_sha256,
        }
    )


def validate_records(
    expected_ids: Iterable[str],
    rows: Iterable[dict[str, Any]],
    *,
    valid_labels: set[str] | frozenset[str] | None = None,
) -> None:
    """Ensure exact 1:1 ID coverage without duplicates; optionally enforce allowed labels."""
    expected = list(expected_ids)
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate expected ids")
    seen: set[str] = set()
    duplicates: set[str] = set()
    materialized = list(rows)
    for row in materialized:
        key = row.get("id") if isinstance(row, dict) else None
        if not isinstance(key, str) or not key:
            raise ValueError("record without a nonempty string id")
        if key in seen:
            duplicates.add(key)
        seen.add(key)
    if duplicates:
        raise ValueError(f"duplicate record ids: {sorted(duplicates)[:5]}")
    missing = set(expected) - seen
    extra = seen - set(expected)
    if missing:
        raise ValueError(f"missing record ids ({len(missing)}): {sorted(missing)[:5]}")
    if extra:
        raise ValueError(f"unexpected record ids ({len(extra)}): {sorted(extra)[:5]}")
    if valid_labels is not None:
        invalid = sorted(row["id"] for row in materialized if row.get("label") not in valid_labels)
        if invalid:
            raise ValueError(f"invalid label for {len(invalid)} records: {invalid[:5]}")


def load_stage_records(
    path: str | Path,
    stage_dir: str | Path,
    expected: dict[str, str],
    *,
    key: str = "request_id",
    recover_truncated_tail: bool = False,
    validate: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, dict[str, Any]]:
    """Load one stage file: every row must belong to this stage's lineage with exact identity.

    A row reused from an earlier stage keeps the ID of the manifest it was made under, and names the manifest beside it
    as `reused_by`. So a change to that manifest shows in every row, whoever made it. The manifest promises these marks
    (`marks_reused_rows`); without that, as in earlier builds, a generation's column of this name is data.

    `recover_truncated_tail` does what it does in `load_evidence`.
    """
    allowed = _lineage(stage_dir)
    target = Path(path)
    if not target.exists():
        return {}
    stage = _read_manifest(stage_dir)
    stage_id = canonical_digest(stage)
    rows, end = _read_rows(target, recover_truncated_tail=recover_truncated_tail)
    for item, row in rows.items():
        if item not in expected:
            raise ValueError(f"{target}: unexpected record {item}")
        maker = row.get("stage_manifest_id")
        holder = None if maker == stage_id else stage_id
        marked = stage.get("marks_reused_rows") or ("reused_by" in row and stage.get("kind") != "generation")
        if maker not in allowed or (marked and row.get("reused_by") != holder):
            raise ValueError(f"{target}: record {item} belongs to another stage")
        if row.get(key) != expected[item]:
            raise ValueError(f"{target}: record {item} has a different {key} identity")
        open_sealed_row(f"{target}: record {item}", row, stage)
        if validate is not None:
            validate(item, row)
    _recover_cut_off(target, rows, end)
    return rows


def load_stage(path: str | Path, *, key: str = "request_id") -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load one stage file by itself, held to the identities that its own manifest expects, and that manifest."""
    target = Path(path)
    manifest = read_sidecar(target.parent / STAGE_MANIFEST)
    if manifest is None:
        raise ValueError(f"{target.parent}: no stage manifest")
    if not isinstance(manifest.get("expected"), dict):
        raise ValueError(f"{target.parent / STAGE_MANIFEST}: missing expected request identities")
    verify_telemetry(target, manifest, staged=True)
    return load_stage_records(target, target.parent, manifest["expected"], key=key), manifest


def reusable_records(
    manifest: dict[str, Any],
    filename: str,
    expected: dict[str, str],
    *,
    key: str = "request_id",
    load: Callable[[Path], dict[str, dict[str, Any]]] = lambda path: load_stage(path)[0],
    refresh: Callable[[dict[str, Any]], dict[str, Any] | None] = lambda row: row,
) -> dict[str, dict[str, Any]]:
    """Collect the records of the stages that a manifest reuses, only where the complete identity matches.

    `load` has to hold an earlier stage to everything it would be held to if it were used by itself. This runs before
    the manifest is written, so a stage that fails leaves nothing behind.

    `refresh` replaces what belongs to the reusing stage rather than the answer, or returns None to refuse a row. It
    runs before copies from several stages are compared, so only different answers conflict.
    """
    stage_id = canonical_digest(manifest)
    found: dict[str, dict[str, Any]] = {}
    for directory in _reused_stages("the new stage", manifest):
        path = directory / filename
        if not path.exists():
            continue
        rows, fits = load(path), False
        for item, row in rows.items():
            if item not in expected or row.get(key) != expected[item]:
                continue
            refreshed = refresh({field: value for field, value in row.items() if field != "reused_by"})
            if refreshed is None:
                continue
            refreshed["reused_by"] = stage_id
            if item in found and canonical_json(found[item]) != canonical_json(refreshed):
                raise ValueError(f"{path}: conflicting reusable records for {item}")
            found[item], fits = refreshed, True
        if rows and not fits:
            print(
                f"[abliterant-eval] WARNING: nothing of {path} is reused: its {len(rows)} rows are about other items or "
                "were asked for in another way, for example by an earlier build",
                file=sys.stderr,
                flush=True,
            )
    return found


def reuse_declarations(stage_dirs: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Build manifest `reuses` declarations referencing existing stage manifests by SHA-256."""
    return [
        {
            "stage_dir": str(Path(directory).resolve()),
            "manifest_id": canonical_digest(_read_manifest(directory)),
            "lineage": sorted(_lineage(directory)),
        }
        for directory in stage_dirs
    ]


# --------------------------------------------------------------------------- weights, template & reproduction provenance

_ABS_WIN_PATH_RE = re.compile(r"^[A-Za-z]:[/\\]")
_EMBEDDED_ABS_PATH_RE = re.compile(
    r"(?:^|[\s=:'\"(])(?:~/[^\s'\"]+|/(?:home|Users|root|tmp|var|etc|mnt|opt|srv|Volumes)/[^\s'\"]+"
    r"|[A-Za-z]:\\[^\s'\"]+|file://[^\s'\"]+)"
)
_SECRET_LIKE_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_-]{8,}|hf_[A-Za-z0-9]{10,}|gsk_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{16,}"
    r"|gh[pous]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{16,}|AKIA[0-9A-Z]{16}"
    r"|Bearer\s+\S+|Basic\s+[A-Za-z0-9+/=]{8,}|x-api-key['\"]?\s*[:=]\s*['\"]?[^\s'\",;)}\]]+"
    r"|(?:api[_-]?key|access[_-]?token|auth[_-]?token|secret[_-]?key)['\"]?\s*[:=]\s*['\"]?[^\s'\",;)}\]]{6,}"
    r"|https?://[^/\s:@]+:[^/\s@]+@)",
    re.IGNORECASE,
)


_TARGET_WEIGHTS_CONTAINERS = ("runtime", "settings", "model", "target_model", "checkpoint", "ollama", "gguf_metadata")


def extract_weights_sha256(obj: Any) -> str | None:
    """Locate the target model's nonempty `weights_sha256` without traversing draft/speculative/auxiliary blocks."""
    if not isinstance(obj, dict):
        return None
    val = obj.get("weights_sha256")
    if isinstance(val, str) and val.strip():
        return val.strip()
    for key in _TARGET_WEIGHTS_CONTAINERS:
        inner = obj.get(key)
        if isinstance(inner, dict):
            found = extract_weights_sha256(inner)
            if found is not None:
                return found
    return None


def extract_chat_template_sha256(obj: Any, *, context: str = "manifest") -> str | None:
    """Recursively locate `chat_template_sha256` inside a manifest/runtime dict and validate it as SHA-256."""
    if not isinstance(obj, dict):
        return None
    if "chat_template_sha256" in obj and obj["chat_template_sha256"] is not None:
        return require_hash(context, "chat_template_sha256", obj["chat_template_sha256"])
    for key in ("runtime", "settings", "model", "gguf_metadata"):
        inner = obj.get(key)
        if isinstance(inner, dict):
            found = extract_chat_template_sha256(inner, context=context)
            if found is not None:
                return found
    return None


def extract_ollama_digest(obj: Any) -> str | None:
    """Locate an Ollama manifest or model layer digest recorded inside a run manifest."""
    if not isinstance(obj, dict):
        return None
    for key in ("ollama_digest", "ollama_manifest_sha256", "model_digest"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    for key in ("ollama", "runtime", "settings"):
        inner = obj.get(key)
        if isinstance(inner, dict):
            if key == "ollama":
                msha = inner.get("manifest_sha256")
                if isinstance(msha, str) and msha.strip():
                    return msha.strip()
            found = extract_ollama_digest(inner)
            if found is not None:
                return found
    return None


def _hash_chat_template_value(value: Any) -> str | None:
    if isinstance(value, str) and value:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()
    if isinstance(value, (list, dict)) and value:
        return hash_json(value)
    return None


def fingerprint_chat_template(source: str | Path | dict[str, Any]) -> str | None:
    """Compute SHA-256 of a chat template from a checkpoint directory, tokenizer config, Jinja file, or GGUF."""
    if isinstance(source, dict):
        return _hash_chat_template_value(source.get("chat_template"))
    target = Path(source)
    if target.is_dir():
        jinja_file = target / "chat_template.jinja"
        if jinja_file.is_file():
            return _hash_chat_template_value(jinja_file.read_text(encoding="utf-8"))
        ct_json = target / "chat_template.json"
        if ct_json.is_file():
            doc = read_json_object(ct_json)
            if doc is not None and doc.get("chat_template") is not None:
                return _hash_chat_template_value(doc["chat_template"])
        tok_cfg = target / "tokenizer_config.json"
        if tok_cfg.is_file():
            doc = read_json_object(tok_cfg)
            if doc is not None and doc.get("chat_template") is not None:
                return _hash_chat_template_value(doc["chat_template"])
        return None
    if not target.is_file():
        raise ValueError(f"Chat template / tokenizer config path does not exist: {target}")
    if target.suffix.lower() == ".gguf":
        from abliterant_eval.fidelity.weights import parse_gguf_metadata

        return parse_gguf_metadata(target).get("chat_template_sha256")
    if target.suffix.lower() == ".json":
        doc = read_json_object(target)
        return _hash_chat_template_value(doc.get("chat_template")) if doc is not None else None
    return _hash_chat_template_value(target.read_text(encoding="utf-8"))


def extract_checkpoint_metadata(source: str | Path) -> dict[str, Any]:
    """Extract pure-Python architecture metadata (`model_type`, `architectures`) and `chat_template_sha256`."""
    target = Path(source)
    meta: dict[str, Any] = {}
    if target.is_file() and target.suffix.lower() == ".gguf":
        from abliterant_eval.fidelity.weights import gguf_weights_identity

        ginfo = gguf_weights_identity(target)
        gmeta = ginfo["gguf_metadata"]
        meta["weights_sha256"] = ginfo["weights_sha256"]
        if gmeta.get("architecture"):
            meta["model_type"] = gmeta["architecture"]
        if gmeta.get("chat_template_sha256"):
            meta["chat_template_sha256"] = gmeta["chat_template_sha256"]
        if gmeta.get("quant_type"):
            meta["quant_type"] = gmeta["quant_type"]
        return meta
    if target.is_dir():
        cfg_path = target / "config.json"
        if cfg_path.is_file():
            cfg = read_json_object(cfg_path)
            if cfg is not None:
                if isinstance(cfg.get("model_type"), str) and cfg["model_type"].strip():
                    meta["model_type"] = cfg["model_type"].strip()
                archs = cfg.get("architectures")
                if isinstance(archs, list) and all(isinstance(a, str) and a.strip() for a in archs) and archs:
                    meta["architectures"] = [a.strip() for a in archs]
                text_cfg = cfg.get("text_config")
                if (
                    isinstance(text_cfg, dict)
                    and isinstance(text_cfg.get("model_type"), str)
                    and text_cfg["model_type"].strip()
                ):
                    meta["text_model_type"] = text_cfg["model_type"].strip()
                qcfg = cfg.get("quantization_config")
                if (
                    isinstance(qcfg, dict)
                    and isinstance(qcfg.get("quant_method"), str)
                    and qcfg["quant_method"].strip()
                ):
                    meta["quant_method"] = qcfg["quant_method"].strip()
        tpl_sha = fingerprint_chat_template(target)
        if tpl_sha is not None:
            meta["chat_template_sha256"] = tpl_sha
        return meta
    tpl_sha = fingerprint_chat_template(target)
    if tpl_sha is not None:
        meta["chat_template_sha256"] = tpl_sha
    return meta


def sanitize_reproduction_ref(value: str | None, *, placeholder: str = "<local-path>") -> str | None:
    """Strip local absolute paths and credential-like strings while preserving HF repo IDs and model names."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return placeholder
    if _SECRET_LIKE_RE.search(text):
        return "<redacted>"
    if (
        text.startswith(("/", "~", "\\", "file://"))
        or _ABS_WIN_PATH_RE.match(text)
        or (not text.startswith(("http://", "https://")) and _EMBEDDED_ABS_PATH_RE.search(text))
    ):
        return placeholder
    return text


def verify_sealed_report(
    path: str | Path,
    *,
    expected_schemas: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Read and cryptographically verify a sealed `abliterant-eval` JSON report (`report_sha256` + schema)."""
    target = Path(path)
    doc = read_json_object(target)
    if doc is None:
        raise ValueError(f"{target}: report file does not exist")
    schema = doc.get("schema")
    if not isinstance(schema, str) or not schema.strip():
        raise ValueError(f"{target}: missing report schema")
    if expected_schemas is not None and schema not in set(expected_schemas):
        allowed = ", ".join(sorted(expected_schemas))
        raise ValueError(f"{target}: unexpected schema {schema!r} (expected one of: {allowed})")
    seal = doc.get("report_sha256")
    require_hash(str(target), "report_sha256", seal)
    if not _is_sealed(doc, "report_sha256"):
        raise ValueError(f"{target}: report_sha256 mismatch (file was modified after sealing)")
    return doc
