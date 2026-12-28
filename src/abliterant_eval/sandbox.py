"""Isolated code-execution worker: Linux bubblewrap + libseccomp2 + tagged-JSON RPC.

Candidate code and the tests that judge it run in separate workers. The parent executes neither: it only relays
tagged JSON values between them (never pickle or candidate-defined classes) without decoding them. Unpredictable
128-bit RPC IDs and a final live completion probe prevent prebuffered stdout/early-exit spoofing.

On non-Linux hosts or systems missing `bwrap` / `libseccomp2`, execution fails closed with a clear
SandboxUnavailable error unless the caller explicitly opts in with `allow_unsandboxed=True`.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import functools
import json
import numbers
import os
import secrets
import selectors
import shutil
import signal
import site
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None  # type: ignore[assignment]

MAX_FRAME = 1 << 20
DEFAULT_TIMEOUT = 20
SCRATCH_BYTES = 64 << 20
# All a launched worker inherits. `--clearenv` empties the candidate's environment, but /proc shows it bubblewrap's
# own process, which keeps the environment it was started with. API keys must not be in that one either.
LAUNCH_ENVIRONMENT = ("PATH", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "SYSTEMROOT")
BLOCKED_SYSCALLS = (
    # new processes
    "fork",
    "vfork",
    "clone",
    "clone3",
    "execve",
    "execveat",
    # other processes
    "ptrace",
    "process_vm_readv",
    "process_vm_writev",
    "pidfd_getfd",
    # network
    "socket",
    "connect",
    "bind",
    "socketcall",
    # mounts and namespaces
    "mount",
    "umount2",
    "setns",
    "unshare",
    "open_by_handle_at",
    # System V IPC: segments outlive their mapping, so no resource limit bounds them
    "shmget",
    "semget",
    "msgget",
    "ipc",
    # kernel keyrings: the session keyring is inherited from the host
    "add_key",
    "request_key",
    "keyctl",
    # extended attributes: an access control list sets a file's permissions as `chmod` does
    "setxattr",
    "lsetxattr",
    "fsetxattr",
    "setxattrat",
    "removexattr",
    "lremovexattr",
    "fremovexattr",
    "removexattrat",
    "file_setattr",
    # kernel interfaces that sidestep this filter or that solutions never need
    "bpf",
    "io_uring_setup",
    "perf_event_open",
    "userfaultfd",
    # host-wide effects or information
    "syslog",
    "sync",
    "syncfs",
)
# Reported as successful but never carried out. The kernel lets a file's owner change these on any writable mount or
# inherited descriptor, so under a harness running as root a candidate could close /dev/null to every other user of the
# host. An error instead would fail correct solutions: `shutil.copy` and `dbm.dumb` set the mode of what they write.
# `_check_ignored_targets` keeps the error for a file that does not exist.
IGNORED_SYSCALLS = (
    "chmod",
    "fchmod",
    "fchmodat",
    "fchmodat2",
    "chown",
    "fchown",
    "lchown",
    "fchownat",
    "chown32",
    "fchown32",
    "lchown32",
    "utime",
    "utimes",
    "futimesat",
    "utimensat",
    "utimensat_time64",
)
# Kernels offer these before the libseccomp of current distributions can name them. The numbers are those of x86, ARM,
# RISC-V, POWER, and s390.
NEW_SYSCALLS = {"fchmodat2": 452, "setxattrat": 463, "removexattrat": 466, "file_setattr": 469}
DEVICES = ("null", "zero", "full", "random", "urandom")
# All that stays readable in /proc apart from the sandbox's own processes.
PROC_FILES = ("cpuinfo", "filesystems", "loadavg", "meminfo", "stat", "uptime", "version")
EXECUTION_PROTOCOL_ISOLATED = "isolated-candidate-isolated-checks-v3"
EXECUTION_PROTOCOL_UNSANDBOXED = "unsandboxed-optin-separate-checks-v3"
OPT_IN_HINT = " To run generated code without a sandbox, pass --unsafe-no-sandbox (allow_unsandboxed=True)."


class _Argument(ctypes.Structure):
    """libseccomp's `struct scmp_arg_cmp`: a condition on one syscall argument."""

    _fields_ = [("index", ctypes.c_uint), ("op", ctypes.c_int), ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]


def _differs(index: int, value: int) -> _Argument:
    return _Argument(index, 1, value, 0)  # SCMP_CMP_NE


def _equals_int(index: int, value: int, mask: int = 0xFFFFFFFF) -> _Argument:
    """Compare at most the low 32 bits, because the kernel ignores the rest of an `int` argument."""
    return _Argument(index, 7, mask, value)  # SCMP_CMP_MASKED_EQ


# Refused only when every condition holds.
RESTRICTED_SYSCALLS = (
    # Any other address family would create a socket, and could load a host kernel module to do so.
    ("socketpair", (_differs(0, 1),)),  # AF_UNIX, which asyncio needs
    # So would network-device requests (0x89xx) on the sockets of such a pair.
    ("ioctl", (_equals_int(1, 0x8900, 0xFFFFFF00),)),
    # A lease (F_SETLEASE) on a library makes host processes that open it for writing wait.
    ("fcntl", (_equals_int(1, 1024),)),
    ("fcntl64", (_equals_int(1, 1024),)),
    # The candidate may read RLIMIT_CORE but not undo it.
    ("prlimit64", (_equals_int(1, 4), _differs(2, 0))),
    ("setrlimit", (_equals_int(0, 4),)),
)


class SandboxUnavailable(RuntimeError):
    """Raised when Linux bubblewrap/libseccomp2 isolation is unavailable and opt-in was not granted."""


class UnsupportedCheck(SandboxUnavailable):
    """Raised when trusted tests pass arguments the RPC cannot carry, so the candidate was never exercised."""


class SandboxInfrastructureError(SandboxUnavailable):
    """Raised when the trusted sandbox checker worker dies abnormally or encounters an infrastructure failure."""


class CandidateFailed(RuntimeError):
    """Raised when candidate code fails execution, times out, or violates frame limits."""


def _filter_rules() -> list[tuple[str, tuple[_Argument, ...], int]]:
    """Return (syscall, conditions, errno) for each rule; errno 0 reports success without running the call."""
    return [
        *((name, (), errno.EPERM) for name in BLOCKED_SYSCALLS),
        *((name, (), 0) for name in IGNORED_SYSCALLS),
        *((name, conditions, errno.EPERM) for name, conditions in RESTRICTED_SYSCALLS),
    ]


def _syscall_number(seccomp: ctypes.CDLL, name: str) -> int:
    """Return -1 for an unknown name and another negative number for a syscall this architecture lacks."""
    number = seccomp.seccomp_syscall_resolve_name(name.encode())
    return NEW_SYSCALLS.get(name, -1) if number == -1 else number


def check_sandbox_support() -> tuple[bool, str]:
    """Check whether Linux bubblewrap + libseccomp2 isolation is available on this host."""
    if sys.platform != "linux":
        return (
            False,
            f"Linux bubblewrap ('bwrap') and libseccomp2 are required for sandboxed execution "
            f"(detected platform: {sys.platform}).{OPT_IN_HINT}",
        )
    if not shutil.which("bwrap"):
        return (
            False,
            "Linux 'bwrap' (bubblewrap) binary was not found on PATH. Install bubblewrap "
            f"(e.g. `apt install bubblewrap`).{OPT_IN_HINT}",
        )
    try:
        seccomp = ctypes.CDLL("libseccomp.so.2")
    except OSError:
        return (
            False,
            "Shared library 'libseccomp.so.2' is not available. Install libseccomp2 "
            f"(e.g. `apt install libseccomp2`).{OPT_IN_HINT}",
        )
    unknown = [name for name, _, _ in _filter_rules() if _syscall_number(seccomp, name) == -1]
    if unknown:
        return (
            False,
            f"The installed libseccomp2 is too old to restrict {', '.join(unknown)}. Upgrade it.{OPT_IN_HINT}",
        )
    return True, "ok"


def encode(value: Any) -> dict[str, Any]:
    """Encode a plain Python value into tagged JSON (no pickle, no custom objects)."""
    if value is None or type(value) in (bool, int, str):
        return {"type": "atom", "value": value}
    if isinstance(value, numbers.Integral):
        return {"type": "atom", "value": int(value)}
    if isinstance(value, numbers.Real):
        return {"type": "float", "value": float(value).hex()}
    if isinstance(value, complex):
        return {"type": "complex", "value": [float(value.real).hex(), float(value.imag).hex()]}
    if isinstance(value, (list, tuple, set, frozenset)):
        name = (
            "list"
            if isinstance(value, list)
            else "tuple"
            if isinstance(value, tuple)
            else "set"
            if isinstance(value, set)
            else "frozenset"
        )
        return {"type": name, "value": [encode(x) for x in value]}
    if isinstance(value, dict):
        return {"type": "dict", "value": [[encode(k), encode(v)] for k, v in value.items()]}
    if type(value).__module__.split(".")[0] == "numpy" and hasattr(value, "tolist"):
        return encode(value.tolist())
    raise CandidateFailed(f"Unsupported value type: {type(value).__name__}")


def decode(value: dict[str, Any]) -> Any:
    """Decode tagged JSON produced by `encode`."""
    kind, data = value["type"], value["value"]
    if kind == "atom" and (data is None or type(data) in (bool, int, str)):
        return data
    if kind == "float" and isinstance(data, str):
        return float.fromhex(data)
    if kind == "complex" and isinstance(data, list) and len(data) == 2:
        return complex(float.fromhex(data[0]), float.fromhex(data[1]))
    containers = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}
    if kind in containers and isinstance(data, list):
        return containers[kind](decode(x) for x in data)
    if kind == "dict" and isinstance(data, list):
        return {decode(k): decode(v) for k, v in data}
    raise CandidateFailed("Invalid tagged result")


def _apply_rlimits(timeout: int, *, required: bool) -> None:
    """Lower the resource limits. In the sandbox every one is required; elsewhere some platforms lack a few."""
    if resource is None:
        if required:
            raise SandboxUnavailable("This Python has no resource module to limit the worker with")
        return
    for limit_name, value in (
        ("RLIMIT_AS", 4 << 30),
        ("RLIMIT_CPU", timeout),
        ("RLIMIT_FSIZE", MAX_FRAME),
        ("RLIMIT_NOFILE", 64),
        ("RLIMIT_CORE", 1),  # at 0 the kernel still pipes the dump to a host crash handler; 1 disables that too
    ):
        limit = getattr(resource, limit_name, None)
        if limit is None:
            if required:
                raise SandboxUnavailable(f"This platform cannot limit {limit_name}")
            continue
        try:
            soft, hard = resource.getrlimit(limit)
            target = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(limit, (target, target))
        except (ValueError, OSError):
            if required:
                raise


def restrict_worker(*, apply_seccomp: bool = True, timeout: int = DEFAULT_TIMEOUT) -> None:
    """Apply resource limits and (on Linux sandbox mode) libseccomp2 syscall filtering."""
    _apply_rlimits(timeout, required=apply_seccomp)
    if not apply_seccomp:
        return
    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_Argument),
    ]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    policy = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not policy:
        raise SandboxUnavailable("Cannot create seccomp policy")
    try:
        for name, conditions, error in _filter_rules():
            number = _syscall_number(seccomp, name)
            if number == -1:
                raise SandboxUnavailable(f"This libseccomp is too old to restrict syscall {name}")
            if number < 0:
                continue
            array = (_Argument * len(conditions))(*conditions)
            if seccomp.seccomp_rule_add_array(policy, 0x00050000 | error, number, len(array), array) != 0:
                raise SandboxUnavailable(f"Cannot restrict syscall {name}")
        if seccomp.seccomp_load(policy) != 0:
            raise SandboxUnavailable("Cannot load seccomp policy")
    finally:
        seccomp.seccomp_release(policy)


def _check_ignored_targets() -> None:
    """Make `os` report a missing file again, which it cannot do once the filter ignores the syscall.

    Correct code relies on that error: `Path.touch` creates a file only after `os.utime` fails to find it. This
    protects nothing. Code that goes around it meets the same filter.
    """
    stat = os.stat

    def checked(function: Callable[..., None], **lookup: Any) -> Callable[..., None]:
        @functools.wraps(function)
        def call(*args: Any, **kwargs: Any) -> None:
            function(*args, **kwargs)  # has no effect, but rejects invalid arguments
            target = args[0] if args else kwargs["fd" if "fd" in kwargs else "path"]
            stat(target, **lookup, **{key: kwargs[key] for key in ("dir_fd", "follow_symlinks") if key in kwargs})

        return call

    for name in ("chmod", "fchmod", "chown", "fchown", "lchown", "utime"):
        original = getattr(os, name)
        replacement = checked(original, **({"follow_symlinks": False} if name == "lchown" else {}))
        setattr(os, name, replacement)
        for supported in (os.supports_dir_fd, os.supports_fd, os.supports_follow_symlinks):
            if original in supported:
                supported.add(replacement)


def worker(*, apply_seccomp: bool = True, timeout: int = DEFAULT_TIMEOUT) -> None:
    """Subprocess RPC loop serving a candidate (`load`, `call`) or the tests that judge one (`check`)."""
    # Isolate the RPC channel onto a private duplicated fd so raw os.write(1, ...) from candidate
    # code or C extensions goes to stderr (/dev/null) rather than corrupting JSON frames.
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    output = os.fdopen(rpc_fd, "w", encoding="utf-8")
    source = sys.stdin
    restrict_worker(apply_seccomp=apply_seccomp, timeout=timeout)
    if apply_seccomp:
        _check_ignored_targets()

    def send(message: dict[str, Any]) -> None:
        payload = json.dumps(message, allow_nan=False) + "\n"
        if len(payload.encode()) > MAX_FRAME:
            raise CandidateFailed("Result exceeds frame limit")
        output.write(payload)
        output.flush()

    def run_checks(request: dict[str, Any]) -> None:
        def remote_candidate(*args: Any, **kwargs: Any) -> Any:
            try:
                send({"id": request["id"], "call": {"args": encode(args), "kwargs": encode(kwargs)}})
            except CandidateFailed as exc:
                raise UnsupportedCheck(f"Test arguments cannot cross the sandbox boundary: {exc}") from exc
            reply = json.loads(source.readline())
            if not reply["ok"]:
                raise CandidateFailed(reply["error"])
            return decode(reply["result"])

        tests: dict[str, Any] = {"__name__": "trusted_tests"}
        exec(compile(request["tests"], "<trusted-tests>", "exec"), tests)
        tests["check"](remote_candidate)

    send({"ready": True})
    candidate = None
    for line in iter(source.readline, ""):
        request = json.loads(line)
        try:
            result = None
            with contextlib.redirect_stdout(sys.stderr):
                if request["operation"] == "check":
                    run_checks(request)
                elif request["operation"] == "load":
                    scope: dict[str, Any] = {"__name__": "candidate"}
                    exec(compile(request["program"], "<candidate>", "exec"), scope)
                    candidate = scope[request["entry_point"]]
                    if not callable(candidate):
                        raise CandidateFailed("Entry point is not callable")
                else:
                    if candidate is None:
                        raise CandidateFailed("No candidate function loaded")
                    result = candidate(*decode(request["args"]), **decode(request["kwargs"]))
                encoded = encode(result)
            send({"id": request["id"], "ok": True, "result": encoded})
        except UnsupportedCheck as exc:
            send({"id": request["id"], "ok": False, "unsupported": str(exc)})
        except BaseException as exc:
            send({"id": request["id"], "ok": False, "error": type(exc).__name__})


@functools.lru_cache(maxsize=1)
def _bwrap_supports_tmpfs_size(bwrap: str) -> bool:
    """`--size` arrived in bubblewrap 0.7; older releases reject it as an unknown option."""
    return b"--size" in subprocess.run([bwrap, "--help"], capture_output=True, check=False).stdout


def _runtime_layout() -> tuple[list[Path], list[tuple[str, str]]]:
    """Return (read-only binds, (target, link) symlinks) that make `sys.executable` runnable in the sandbox.

    Only libraries, `pyvenv.cfg`, and the interpreter itself are bound, never whole prefixes: `/usr/local` holds the
    host's own files, an environment's `bin` often holds keys in `activate`, and an environment created in a project
    directory shares its root, and perhaps its `lib`, with the project. An interpreter may be reached through symlinks elsewhere
    (`~/bin/python3`, uv's `~/.local/bin` shim, `/bin`); those links are recreated one by one for the same reason.
    """
    binds: list[Path] = []

    def bound(path: Path) -> bool:
        return any(path.is_relative_to(directory) for directory in binds)

    system = (Path(path) for path in ("/lib", "/lib64", "/usr/lib", "/usr/lib64", "/usr/share/zoneinfo"))
    prefixes = (Path(sys.base_prefix).resolve(), Path(sys.base_prefix))
    runtime = (prefix / name for prefix in prefixes for name in ("lib", "lib64"))
    packages = map(Path, site.getsitepackages([*site.PREFIXES, sys.prefix]))
    for path in (*system, *runtime, Path(sys.prefix) / "pyvenv.cfg", *packages):
        path = Path(os.path.abspath(path))
        if path.exists() and not bound(path):
            binds.append(path)

    links: dict[str, str] = {}
    current, pending = Path("/"), list(Path(_interpreter()).parts[1:])
    hops = 0
    while pending and hops < 40:
        current /= pending.pop(0)
        if any(directory.is_relative_to(current) for directory in binds) or not current.is_symlink():
            continue  # bind points and their parents are plain directories inside the sandbox
        hops += 1
        target = current.readlink()
        if not bound(current):
            links[str(current)] = str(target)
        pending = [*Path(os.path.abspath(current.parent / target)).parts[1:], *pending]
        current = Path("/")
    if not bound(current):
        binds.append(current)  # the interpreter binary itself, installed outside its own prefix
    return binds, [(target, link) for link, target in links.items()]


def _interpreter() -> str:
    """`sys.executable` keeps the `..` of a relative invocation, whose parent directories the sandbox lacks."""
    return os.path.abspath(sys.executable)


def _frame(message: dict[str, Any]) -> bytes:
    return json.dumps(message, allow_nan=False).encode() + b"\n"


def _launch_environment() -> dict[str, str]:
    return {name: os.environ[name] for name in LAUNCH_ENVIRONMENT if name in os.environ}


def _masked_proc() -> list[str]:
    """Hide what /proc shows beyond processes and `PROC_FILES`, such as kernel settings, keyrings, and file locks."""
    masks: list[str] = []
    try:
        for entry in sorted(os.scandir("/proc"), key=lambda entry: entry.name):
            if entry.name.isdigit() or entry.name in PROC_FILES or entry.is_symlink():
                continue
            if entry.is_dir(follow_symlinks=False):
                masks += ["--tmpfs", entry.path, "--remount-ro", entry.path]
            else:
                masks += ["--ro-bind", "/dev/null", entry.path]
    except OSError as exc:
        raise SandboxUnavailable(f"Cannot list /proc to hide it from the worker: {exc}") from exc
    return masks


@functools.lru_cache(maxsize=1)
def _sandbox_starts() -> bool:
    """Decide once per process, so that one run never mixes sandboxed and unsandboxed results or repeats the warning."""
    supported, reason = check_sandbox_support()
    if supported:
        try:
            Session().close()
            return True
        except SandboxUnavailable as exc:
            reason = str(exc)
    reason = reason.removesuffix(OPT_IN_HINT)
    print(f"warning: generated code will run WITHOUT a sandbox, which cannot start here: {reason}", file=sys.stderr)
    return False


def _isolates(*, allow_unsandboxed: bool) -> bool:
    """Decide whether workers are sandboxed. Only an explicit opt-in turns a missing sandbox into an unsandboxed run."""
    if allow_unsandboxed:
        return _sandbox_starts()
    supported, reason = check_sandbox_support()
    if not supported:
        raise SandboxUnavailable(reason)
    return True


class Session:
    """Managed worker subprocess using Linux bubblewrap + seccomp by default."""

    def __init__(
        self, *, timeout: int = DEFAULT_TIMEOUT, allow_unsandboxed: bool = False, deadline: float | None = None
    ) -> None:
        self.isolated = _isolates(allow_unsandboxed=allow_unsandboxed)
        if self.isolated:
            command = self._bwrap_command(timeout)
        else:
            command = [
                _interpreter(),
                "-I",
                str(Path(__file__).resolve()),
                "--worker",
                "--unsandboxed",
                "--timeout",
                str(timeout),
            ]

        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "bufsize": 0,
            "env": _launch_environment(),
        }
        if os.name == "posix":
            popen_kwargs["start_new_session"] = True
        self.deadline = time.monotonic() + timeout if deadline is None else deadline
        self.buffer = b""
        self.selector, self.write_selector = selectors.DefaultSelector(), selectors.DefaultSelector()
        self.process = subprocess.Popen(command, **popen_kwargs)
        try:
            assert self.process.stdout is not None and self.process.stdin is not None
            os.set_blocking(self.process.stdin.fileno(), False)
            self.selector.register(self.process.stdout, selectors.EVENT_READ)
            self.write_selector.register(self.process.stdin, selectors.EVENT_WRITE)
            if self.receive() != {"ready": True}:
                raise CandidateFailed("Missing isolation handshake")
        except BaseException as exc:
            self.close()
            if not isinstance(exc, Exception):
                raise  # Ctrl-C is not a sandbox failure
            detail = self._diagnose_handshake_failure(command) if self.isolated else ""
            suffix = f": {detail}" if detail else ""
            raise SandboxUnavailable(f"Worker failed handshake before executing candidate code{suffix}") from exc

    @staticmethod
    def _diagnose_handshake_failure(command: list[str]) -> str:
        """Capture stderr from a bounded re-probe when sandboxed startup fails (e.g., AppArmor/userns)."""
        try:
            probe = subprocess.run(
                command,
                input=b"",
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env=_launch_environment(),
                timeout=3,
                check=False,
            )
            msg = probe.stderr.decode("utf-8", errors="replace").strip()
            if msg:
                first_line = " ".join(msg.splitlines()[:3]).strip()
                if any(
                    tok in first_line.lower()
                    for tok in ("permission denied", "operation not permitted", "uid map", "namespace")
                ):
                    return (
                        f"{first_line} (host kernel/AppArmor appears to restrict unprivileged user namespaces; "
                        f"enable them for bwrap).{OPT_IN_HINT}"
                    )
                return first_line
        except Exception:
            pass
        return ""

    @staticmethod
    def _bwrap_command(timeout: int) -> list[str]:
        bwrap = shutil.which("bwrap")
        assert bwrap is not None
        # Everything outside a size-limited /tmp ends up read-only. /proc matters most: the kernel gates /proc/sys
        # writes on the host user ID alone, so a harness running as root would otherwise expose core_pattern and
        # modprobe. It stays mounted because some Python builds locate their libraries through it. tmpfs pages escape
        # RLIMIT_AS, so without a size limit /tmp is not writable at all.
        sized = _bwrap_supports_tmpfs_size(bwrap)
        read_only = ["/proc", "/"] if sized else ["/proc", "/tmp", "/"]
        # Mount an empty isolated /tmp BEFORE read-only runtime binds so virtualenvs hosted under
        # /tmp remain mounted read-only rather than being hidden by a subsequent --tmpfs /tmp.
        command = [
            bwrap,
            "--unshare-all",
            "--as-pid-1",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            *(["--size", str(SCRATCH_BYTES)] if sized else []),
            "--tmpfs",
            "/tmp",
        ]
        binds, links = _runtime_layout()
        for path in binds:
            command += ["--ro-bind", str(path), str(path)]
        for target, link in links:
            command += ["--symlink", target, link]
        command += [
            "--ro-bind",
            str(Path(__file__).resolve()),
            "/worker.py",
            "--proc",
            "/proc",
            *_masked_proc(),
            # Not `--dev`, which adds terminals: setting their line discipline can load host kernel modules.
            *(arg for name in DEVICES for arg in ("--dev-bind", f"/dev/{name}", f"/dev/{name}")),
            *(arg for path in read_only for arg in ("--remount-ro", path)),
            "--chdir",
            "/tmp",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
            "--setenv",
            "MKL_NUM_THREADS",
            "1",
            "--",
            _interpreter(),
            "-I",
            "/worker.py",
            "--worker",
            "--timeout",
            str(timeout),
        ]
        return command

    def receive(self) -> dict[str, Any]:
        assert self.process.stdout is not None
        while b"\n" not in self.buffer:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0 or not self.selector.select(remaining):
                raise CandidateFailed("Execution timeout")
            block = os.read(self.process.stdout.fileno(), 65536)
            if not block:
                raise CandidateFailed("Candidate worker exited")
            self.buffer += block
            if len(self.buffer) > MAX_FRAME:
                raise CandidateFailed("Result exceeds frame limit")
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def write(self, frame: bytes) -> None:
        """Send one frame before the deadline, even to a worker that has stopped reading."""
        assert self.process.stdin is not None
        payload = memoryview(frame)
        while payload:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0 or not self.write_selector.select(remaining):
                raise CandidateFailed("Execution timeout")
            payload = payload[os.write(self.process.stdin.fileno(), payload) :]

    def request(self, operation: str, **data: Any) -> Any:
        """Send one request to a candidate and return its result, still encoded."""
        request_id = secrets.token_hex(16)
        frame = _frame({"id": request_id, "operation": operation, **data})
        if len(frame) > MAX_FRAME:
            if operation == "call":
                raise UnsupportedCheck("Test arguments exceed the sandbox frame limit")
            raise CandidateFailed("Program exceeds frame limit")
        self.write(frame)
        response = self.receive()
        if response.get("id") != request_id or not response.get("ok"):
            raise CandidateFailed(response.get("error", "Invalid worker response"))
        return response["result"]

    def _exit_detail(self) -> str:
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=0.1)
        rc = self.process.poll()
        return f"exit_code={rc}" if rc is not None else "still running"

    def _checker_write(self, frame: bytes) -> None:
        if self.process.poll() is not None:
            raise SandboxInfrastructureError(
                f"Sandbox checker worker died abnormally before sending check ({self._exit_detail()})"
            )
        try:
            self.write(frame)
        except (OSError, CandidateFailed) as exc:
            if isinstance(exc, CandidateFailed) and str(exc) == "Execution timeout" and self.process.poll() is None:
                raise
            raise SandboxInfrastructureError(
                f"Sandbox checker worker died abnormally while sending check ({self._exit_detail()}): {exc}"
            ) from exc

    def _checker_receive(self) -> dict[str, Any]:
        if self.process.poll() is not None:
            raise SandboxInfrastructureError(f"Sandbox checker worker died abnormally ({self._exit_detail()})")
        try:
            message = self.receive()
        except (OSError, ValueError, CandidateFailed) as exc:
            if isinstance(exc, CandidateFailed) and str(exc) == "Execution timeout" and self.process.poll() is None:
                raise
            raise SandboxInfrastructureError(
                f"Sandbox checker worker died abnormally ({self._exit_detail()}): {exc}"
            ) from exc
        if self.process.poll() is not None:
            raise SandboxInfrastructureError(f"Sandbox checker worker died abnormally ({self._exit_detail()})")
        return message

    def run_checks(self, tests: str, candidate: Session) -> None:
        """Run trusted tests in this worker, relaying their calls to the worker that holds the candidate."""
        request_id = secrets.token_hex(16)
        self._checker_write(_frame({"id": request_id, "operation": "check", "tests": tests}))
        while True:
            message = self._checker_receive()
            if not isinstance(message, dict) or message.get("id") != request_id:
                raise SandboxInfrastructureError(
                    f"Sandbox checker worker returned invalid protocol frame ({self._exit_detail()})"
                )
            if "call" not in message:
                break
            call = message["call"]
            try:
                reply = {"ok": True, "result": candidate.request("call", args=call["args"], kwargs=call["kwargs"])}
            except UnsupportedCheck:
                raise
            except CandidateFailed as exc:
                if str(exc) == "Execution timeout" or time.monotonic() >= self.deadline:
                    raise
                reply = {"ok": False, "error": str(exc)}
            except Exception as exc:
                reply = {"ok": False, "error": type(exc).__name__}
            self._checker_write(_frame(reply))
        if message.get("unsupported"):
            raise UnsupportedCheck(str(message["unsupported"])[:200])
        if "ok" not in message:
            raise SandboxInfrastructureError(
                f"Sandbox checker worker returned malformed check response ({self._exit_detail()})"
            )
        if not message.get("ok"):
            raise CandidateFailed(message.get("error", "Invalid worker response"))

    def close(self) -> None:
        if self.process.poll() is None:
            if os.name == "posix":
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.process.pid, signal.SIGKILL)
            else:
                self.process.kill()
        self.process.wait()
        self.selector.close()
        self.write_selector.close()
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.stdout is not None:
            self.process.stdout.close()


def run_tests(
    program: str,
    tests: str,
    entry_point: str,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    allow_unsandboxed: bool = False,
    observe_arguments: bool = False,
) -> bool:
    """Execute candidate code in one isolated worker and the tests that judge it in another."""
    if observe_arguments:
        if not entry_point.isidentifier():
            raise ValueError("observe_arguments requires a valid Python identifier for entry_point")
        nonce = secrets.token_hex(16)
        target, observer = f"__eval_target_{nonce}", f"__eval_observe_{nonce}"
        program = (
            f"{program}\n{target} = {entry_point}\n"
            f"def {observer}(*args, **kwargs):\n"
            f"    result = {target}(*args, **kwargs)\n"
            f"    return result, args, kwargs\n"
        )
        entry_point = observer

    # One deadline covers both workers. The checker starts first, so candidate code cannot starve its startup.
    deadline = time.monotonic() + timeout
    start = functools.partial(Session, timeout=timeout, allow_unsandboxed=allow_unsandboxed, deadline=deadline)
    with contextlib.closing(start()) as checker, contextlib.closing(start()) as session:
        try:
            session.request("load", program=program, entry_point=entry_point)
            checker.run_checks(tests, session)

            # Live probe after assertions complete: blocks prebuffered replies / early exits.
            session.request("load", program="def completion_probe(nonce): return nonce", entry_point="completion_probe")
            probe_nonce = secrets.token_hex(32)
            reply = session.request("call", args=encode((probe_nonce,)), kwargs=encode({}))
            if checker.process.poll() is not None:
                raise SandboxInfrastructureError(
                    f"Sandbox checker worker exited unexpectedly (exit_code={checker.process.poll()})"
                )
            return (
                reply == encode(probe_nonce)
                and session.process.poll() is None
                and not session.buffer
                and not session.selector.select(0)
            )
        except (UnsupportedCheck, SandboxInfrastructureError):
            raise
        except Exception:
            return False


def ensure_available(*, allow_unsandboxed: bool = False) -> str:
    """Preflight the code execution worker and return its execution protocol identifier."""
    ok = run_tests(
        "def answer(): return 42",
        "def check(candidate): assert candidate() == 42",
        "answer",
        allow_unsandboxed=allow_unsandboxed,
    )
    if not ok:
        raise SandboxUnavailable("Code execution worker preflight failed")
    isolated = _isolates(allow_unsandboxed=allow_unsandboxed)
    return EXECUTION_PROTOCOL_ISOLATED if isolated else EXECUTION_PROTOCOL_UNSANDBOXED


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--worker" in args:
        unsandboxed = "--unsandboxed" in args
        timeout_val = DEFAULT_TIMEOUT
        if "--timeout" in args:
            timeout_val = int(args[args.index("--timeout") + 1])
        worker(apply_seccomp=not unsandboxed, timeout=timeout_val)
    else:
        raise SystemExit("This module is the isolated code execution worker, not a standalone CLI.")
