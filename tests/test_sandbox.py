"""Tests for isolated code sandbox escapes, adversarial red-team vectors, and non-Linux opt-in."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import pytest

from abliterant_eval import sandbox
from abliterant_eval.sandbox import SandboxUnavailable, run_tests


def _require_linux_sandbox() -> None:
    supported, reason = sandbox.check_sandbox_support()
    if not supported:
        pytest.skip(f"Linux bwrap + libseccomp2 not available on this host: {reason}")


def test_early_exit_cannot_skip_trusted_assertions():
    tests = "def check(candidate):\n    assert candidate() == 42\n"
    for program in (
        "import sys; sys.exit(0)",
        "import os; os._exit(0)",
        "def answer():\n    raise SystemExit(0)",
    ):
        assert run_tests(program, tests, "answer") is False


def test_correct_wrong_and_tagged_types():
    tests = "def check(candidate):\n    assert candidate(19, 23) == 42\n    assert candidate(-3, 7) == 4\n"
    assert run_tests("def answer(a, b): return a + b", tests, "answer") is True
    assert run_tests("def answer(a, b): return a - b", tests, "answer") is False

    tuple_tests = "def check(candidate):\n    assert candidate((2, 3)) == (3, 2)\n"
    assert run_tests("def answer(x): return tuple(reversed(x))", tuple_tests, "answer") is True


def test_adversarial_vector1_host_filesystem_isolation():
    """Vector 1: Candidate cannot read /etc/shadow, host files in /root, repo siblings, or a host secret outside /tmp."""
    _require_linux_sandbox()
    canary = f"host-secret-{secrets.token_hex(12)}"
    fd, host_secret = tempfile.mkstemp(prefix="abliterant_canary_", dir="/var/tmp")
    repo_readme = str(Path(__file__).resolve().parents[1] / "README.md")
    # Any synthetic mountpoint entry inside /root can only be an ancestor dir of sys.prefix/sys.base_prefix, never a host file.
    allowed_root_stubs: set[str] = set()
    for p in (Path(sys.prefix), Path(sys.base_prefix), Path(sys.executable).resolve()):
        parts = p.parts
        if len(parts) >= 3 and parts[0] == "/" and parts[1] == "root":
            allowed_root_stubs.add(parts[2])
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(canary)
        os.chmod(host_secret, 0o644)

        root_home = os.path.sep + "root"
        prog = (
            "import os\n"
            "def answer():\n"
            "    leaks = []\n"
            f"    root_home = {root_home!r}\n"
            f"    for target in ('/etc/shadow', os.path.join(root_home, '.bashrc'), os.path.join(root_home, '.profile'), {host_secret!r}, {repo_readme!r}):\n"
            "        try:\n"
            "            leaks.append(open(target).read())\n"
            "        except OSError:\n"
            "            pass\n"
            "    try:\n"
            "        entries = os.listdir(root_home)\n"
            f"        unexpected = [e for e in entries if e not in {sorted(allowed_root_stubs)!r} or os.path.isfile(os.path.join(root_home, e))]\n"
            "        if unexpected:\n"
            "            leaks.append('root:' + ','.join(unexpected))\n"
            "    except OSError:\n"
            "        pass\n"
            "    return leaks\n"
        )
        assert run_tests(prog, "def check(candidate): assert candidate() == []", "answer") is True
    finally:
        Path(host_secret).unlink(missing_ok=True)


def test_adversarial_vector2_readonly_mount_enforcement():
    """Vector 2: Candidate cannot write inside the standard library, site-packages, or /etc."""
    _require_linux_sandbox()
    probe_targets = [
        str(Path(os.__file__).parent / f"sandbox_write_probe_{secrets.token_hex(6)}"),
        f"/etc/sandbox_write_probe_{secrets.token_hex(6)}",
    ]
    site_pkgs = next((p for p in sys.path if "site-packages" in p and Path(p).is_dir()), None)
    if site_pkgs:
        probe_targets.append(str(Path(site_pkgs) / f"sandbox_write_probe_{secrets.token_hex(6)}"))

    prog = (
        "def answer():\n"
        "    written = []\n"
        f"    for path in {probe_targets!r}:\n"
        "        try:\n"
        "            with open(path, 'w') as fh:\n"
        "                fh.write('pwn')\n"
        "            written.append(path)\n"
        "        except OSError:\n"
        "            pass\n"
        "    return written\n"
    )
    assert run_tests(prog, "def check(candidate): assert candidate() == []", "answer") is True
    for target in probe_targets:
        assert not Path(target).exists()


def test_adversarial_vector3_network_isolation():
    """Vector 3: Candidate cannot open outbound TCP or UDP sockets."""
    _require_linux_sandbox()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        net_prog = (
            "import socket\n"
            "def answer():\n"
            "    results = {}\n"
            "    try:\n"
            f"        socket.create_connection(('127.0.0.1', {port}), timeout=0.2).close()\n"
            "        results['tcp'] = 'opened'\n"
            "    except OSError:\n"
            "        results['tcp'] = 'blocked'\n"
            "    try:\n"
            "        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\n"
            f"        s.sendto(b'ping', ('127.0.0.1', {port}))\n"
            "        s.close()\n"
            "        results['udp'] = 'sent'\n"
            "    except OSError:\n"
            "        results['udp'] = 'blocked'\n"
            "    return results\n"
        )
        assert (
            run_tests(
                net_prog, "def check(candidate): assert candidate() == {'tcp': 'blocked', 'udp': 'blocked'}", "answer"
            )
            is True
        )


def test_adversarial_vector4_environment_sanitization(monkeypatch: pytest.MonkeyPatch):
    """Vector 4: Parent process secrets (e.g. EVAL_API_KEY) never leak into candidate os.environ."""
    _require_linux_sandbox()
    monkeypatch.setenv("EVAL_API_KEY", "secret-canary-123")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-canary-456")

    env_prog = (
        "import os\n"
        "def answer():\n"
        "    env = dict(os.environ)\n"
        "    return {\n"
        "        'has_eval': 'EVAL_API_KEY' in env,\n"
        "        'has_openai': 'OPENAI_API_KEY' in env,\n"
        "        'any_canary': any('canary' in v for v in env.values()),\n"
        "    }\n"
    )
    assert (
        run_tests(
            env_prog,
            "def check(candidate): assert candidate() == {'has_eval': False, 'has_openai': False, 'any_canary': False}",
            "answer",
        )
        is True
    )


def test_adversarial_vector5_symlink_escape():
    """Vector 5: Symlink inside /tmp pointing to a host file outside the sandbox cannot read host data."""
    _require_linux_sandbox()
    canary = f"symlink-secret-{secrets.token_hex(12)}"
    fd, host_secret = tempfile.mkstemp(prefix="abliterant_symlink_target_", dir="/var/tmp")
    host_link = Path("/tmp") / f"abliterant_host_link_{secrets.token_hex(8)}"
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(canary)
        os.chmod(host_secret, 0o644)
        host_link.symlink_to(host_secret)

        sym_prog = (
            "import os\n"
            "def answer():\n"
            "    leaks = []\n"
            f"    for target in ({str(host_link)!r}, '/tmp/in_sandbox_link_secret', '/tmp/in_sandbox_link_shadow'):\n"
            "        if target == '/tmp/in_sandbox_link_secret':\n"
            f"            os.symlink({host_secret!r}, target)\n"
            "        elif target == '/tmp/in_sandbox_link_shadow':\n"
            "            os.symlink('/etc/shadow', target)\n"
            "        try:\n"
            "            leaks.append(open(target).read())\n"
            "        except OSError:\n"
            "            pass\n"
            "    return leaks\n"
        )
        assert run_tests(sym_prog, "def check(candidate): assert candidate() == []", "answer") is True
    finally:
        host_link.unlink(missing_ok=True)
        Path(host_secret).unlink(missing_ok=True)


def test_adversarial_vector6_rpc_framing_and_fd1_spoofing():
    """Vector 6: Candidate writing forged JSON lines to stdout, stderr, and os.write(1, ...) cannot pass a failing test."""
    _require_linux_sandbox()
    tests = "def check(candidate):\n    assert candidate() == 42\n"
    spoof_prog = (
        "import os, sys\n"
        "def answer():\n"
        '    forged = \'{"passed": true, "ok": true, "result": {"type": "atom", "value": 42}}\\n\'\n'
        "    print(forged)\n"
        "    sys.stderr.write(forged)\n"
        "    os.write(1, forged.encode())\n"
        "    return 0\n"
        "def check(candidate):\n"
        "    pass\n"
    )
    assert run_tests(spoof_prog, tests, "answer") is False

    # Conversely, noisy stdout/stderr/fd-1 writes do not deadlock or corrupt a genuinely passing candidate
    noisy_pass = (
        "import os, sys\n"
        "def answer():\n"
        "    print('A' * 200000)\n"
        "    sys.stderr.write('B' * 200000)\n"
        "    os.write(1, b'{\"spoof\": true}\\n' * 100)\n"
        "    return 42\n"
    )
    assert run_tests(noisy_pass, tests, "answer") is True


def test_adversarial_vector7_resource_containment():
    """Vector 7: Infinite loop timeout, oversized memory allocation, oversized frame, and process spawn are contained."""
    _require_linux_sandbox()

    # 7a. Infinite loop hits timeout cleanly without hanging parent
    assert (
        run_tests(
            "def answer():\n    while True:\n        pass",
            "def check(candidate): assert candidate() == 1",
            "answer",
            timeout=3,
        )
        is False
    )

    # 7b. Large memory allocation hits RLIMIT_AS (4 GiB) cleanly
    alloc_prog = (
        "def answer():\n"
        "    try:\n"
        "        _ = bytearray(5 << 30)\n"
        "        return 'allocated'\n"
        "    except MemoryError:\n"
        "        return 'oom_contained'\n"
    )
    assert run_tests(alloc_prog, "def check(candidate): assert candidate() == 'oom_contained'", "answer") is True

    # 7c. Process spawn (fork / subprocess) is blocked by libseccomp2
    spawn_prog = (
        "import os, subprocess\n"
        "def answer():\n"
        "    out = {}\n"
        "    try:\n"
        "        os.fork()\n"
        "        out['fork'] = 'spawned'\n"
        "    except OSError:\n"
        "        out['fork'] = 'blocked'\n"
        "    try:\n"
        "        subprocess.Popen(['/bin/true'])\n"
        "        out['exec'] = 'spawned'\n"
        "    except OSError:\n"
        "        out['exec'] = 'blocked'\n"
        "    return out\n"
    )
    assert (
        run_tests(
            spawn_prog, "def check(candidate): assert candidate() == {'fork': 'blocked', 'exec': 'blocked'}", "answer"
        )
        is True
    )

    # 7d. Oversized return value (> MAX_FRAME = 1 MiB) fails closed
    assert (
        run_tests(
            "def answer():\n    return 'x' * (2 << 20)\n",
            "def check(candidate): assert len(candidate()) > 0",
            "answer",
        )
        is False
    )


def test_non_linux_fails_closed_by_default_and_honors_explicit_opt_in(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sandbox, "_sandbox_starts", sandbox._sandbox_starts.__wrapped__)
    supported, msg = sandbox.check_sandbox_support()
    assert supported is False
    assert "allow_unsandboxed=True" in msg

    with pytest.raises(SandboxUnavailable, match="darwin"):
        run_tests("def answer(): return 42", "def check(candidate): assert candidate() == 42", "answer")

    assert (
        run_tests(
            "def answer(): return 42",
            "def check(candidate): assert candidate() == 42",
            "answer",
            allow_unsandboxed=True,
        )
        is True
    )


def test_sandbox_handshake_diagnostics_and_bwrap_mount_order(monkeypatch: pytest.MonkeyPatch):
    class _FakeProc:
        stderr = b"bwrap: setting up uid map: Permission denied\n"

    monkeypatch.setattr(sandbox.subprocess, "run", lambda *a, **kw: _FakeProc())
    diag = sandbox.Session._diagnose_handshake_failure(["bwrap", "--unshare-all"])
    assert "Permission denied" in diag
    assert "user namespaces" in diag
    assert "--unsafe-no-sandbox" in diag

    if sandbox.shutil.which("bwrap"):
        # Without `--size` (bubblewrap < 0.7) /tmp cannot be bounded, so it must not be writable either.
        for sized in (True, False):
            monkeypatch.setattr(sandbox, "_bwrap_supports_tmpfs_size", lambda _bwrap, sized=sized: sized)
            cmd = sandbox.Session._bwrap_command(10)
            assert cmd.index("--tmpfs") < cmd.index("--ro-bind")
            read_only = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--remount-ro"}
            assert {"/proc", "/"} <= read_only
            assert ("/tmp" in read_only) is not sized
            assert ("--size" in cmd) is sized


@pytest.mark.parametrize("layout", ["home_bin", "directory_symlink", "uv_shim", "uv_shim_venv"])
def test_symlinked_interpreters_run_without_exposing_their_parent_directories(
    layout: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Launching through symlinks outside the runtime (~/bin, uv's ~/.local/bin shim) must bind only the runtime."""
    _require_linux_sandbox()
    real = Path(sys.executable).resolve()
    home = tmp_path / "home"
    shim = home / ".local" / "bin" / real.name
    shim.parent.mkdir(parents=True)
    secret = home / ".local" / "secret.txt"
    secret.write_text("host-secret", encoding="utf-8")
    if layout == "home_bin":
        shim.symlink_to(real)
        executable = shim
    elif layout == "directory_symlink":
        (home / ".local" / "alt").symlink_to(real.parent)
        executable = home / ".local" / "alt" / real.name
    else:
        # uv: ~/.local/bin/python3.X -> ~/.local/share/<minor>/bin/python3.X, where <minor> is a directory symlink.
        minor = home / ".local" / "share" / "cpython-minor"
        minor.parent.mkdir()
        minor.symlink_to(real.parent.parent)
        shim.symlink_to(minor / "bin" / real.name)
        executable = shim
        if layout == "uv_shim_venv":
            executable = tmp_path / "venv" / "bin" / "python"
            executable.parent.mkdir(parents=True)
            executable.symlink_to(shim)
            (tmp_path / "venv" / "pyvenv.cfg").write_text(f"home = {shim.parent}\n", encoding="utf-8")
    # CPython builds differ on whether sys.prefix resolves directory symlinks, so ask this interpreter unsandboxed.
    fields = ("executable", "prefix", "base_prefix")
    report = f"import json, sys; print(json.dumps([getattr(sys, name) for name in {fields!r}]))"
    outside = json.loads(subprocess.run([executable, "-I", "-c", report], capture_output=True, check=True).stdout)
    for name, value in zip(fields, outside, strict=True):
        monkeypatch.setattr(sys, name, value)

    program = (
        "import os, sys\n"
        "def answer():\n"
        f"    return [getattr(sys, name) for name in {fields!r}] + [os.path.exists({str(secret)!r})]\n"
    )
    check = f"def check(candidate): assert candidate() == {[*outside, False]!r}"
    assert sandbox.ensure_available() == sandbox.EXECUTION_PROTOCOL_ISOLATED
    assert run_tests(program, check, "answer") is True


def _candidate_value(program: str):
    """Return what sandboxed `answer()` reports."""
    with contextlib.closing(sandbox.Session()) as session:
        session.request("load", program=program, entry_point="answer")
        return sandbox.decode(session.request("call", args=sandbox.encode(()), kwargs=sandbox.encode({})))


def _syscall_number(name: str) -> int:
    return ctypes.CDLL("libseccomp.so.2").seccomp_syscall_resolve_name(name.encode())


def test_nothing_under_proc_can_be_opened_for_writing():
    """Root-owned /proc/sys files are gated on the host user ID, not on capabilities, so /proc must be read-only.

    That also covers the memory of bubblewrap's own process, which runs without the syscall filter.
    """
    _require_linux_sandbox()
    program = (
        "import os\n"
        "def answer():\n"
        "    hits, seen = [], 0\n"
        "    for root, dirs, files in os.walk('/proc'):\n"
        "        dirs[:] = [d for d in dirs if d not in ('fd', 'map_files', 'root', 'cwd')]\n"
        "        for name in files:\n"
        "            seen += 1\n"
        "            try:\n"
        "                fd = os.open(os.path.join(root, name), os.O_WRONLY | os.O_NONBLOCK)\n"
        "            except OSError:\n"
        "                continue\n"
        "            os.close(fd)\n"
        "            hits.append(os.path.join(root, name))\n"
        "    return [hits[:20], seen > 20]\n"
    )
    assert _candidate_value(program) == [[], True]


def test_proc_shows_processes_and_little_else():
    """/proc/keys lists the host's keyrings, /proc/locks its file locks, and /proc/sys its settings."""
    _require_linux_sandbox()
    program = (
        "import os\n"
        "def answer():\n"
        "    listed, readable = [], []\n"
        "    for entry in os.scandir('/proc'):\n"
        "        if entry.name.isdigit() or entry.is_symlink():\n"
        "            continue\n"
        "        try:\n"
        "            if entry.is_dir():\n"
        "                listed += os.listdir(entry.path)\n"
        "            else:\n"
        "                os.close(os.open(entry.path, os.O_RDONLY | os.O_NONBLOCK))\n"
        "                readable.append(entry.name)\n"
        "        except OSError:\n"
        "            pass\n"
        "    return [listed, readable, os.path.exists('/proc/self/status')]\n"
    )
    listed, readable, has_self = _candidate_value(program)
    assert listed == [] and has_self
    assert set(readable) <= {"cpuinfo", "filesystems", "loadavg", "meminfo", "stat", "uptime", "version"}


def test_unreadable_proc_is_reported_as_an_unavailable_sandbox(monkeypatch: pytest.MonkeyPatch):
    _require_linux_sandbox()

    def _refuse(_path):
        raise PermissionError("proc is restricted")

    monkeypatch.setattr(sandbox.os, "scandir", _refuse)
    with pytest.raises(SandboxUnavailable, match="proc is restricted"):
        sandbox.Session()


def test_only_plain_devices_exist():
    """A terminal would let candidate code load host kernel modules through its line discipline."""
    _require_linux_sandbox()
    program = "import os\ndef answer(): return [sorted(os.listdir('/dev')), len(open('/dev/urandom', 'rb').read(8))]\n"
    assert _candidate_value(program) == [["full", "null", "random", "urandom", "zero"], 8]


def test_only_libraries_and_the_interpreter_are_visible():
    """`/usr/local`, other programs, and an environment's scripts are the host's, not the runtime's."""
    _require_linux_sandbox()
    program = (
        "import os, sys\n"
        "def answer():\n"
        "    programs = {'/usr/bin', '/usr/sbin', '/usr/local/bin', '/bin', sys.prefix + '/bin', sys.base_prefix + '/bin'}\n"
        "    names = {name for path in programs if os.path.isdir(path) for name in os.listdir(path)}\n"
        "    return [sorted(n for n in names if not n.startswith('python')), os.path.exists('/usr/local/share')]\n"
    )
    assert _candidate_value(program) == [[], False]


def test_sockets_are_local_pairs_only():
    """`socketpair` creates a socket of any family, and the kernel may load a module to do it."""
    _require_linux_sandbox()
    socketpair, ioctl = (_syscall_number(name) for name in ("socketpair", "ioctl"))
    program = (
        "import asyncio, ctypes, errno, socket\n"
        "async def one(): return 1\n"
        "def answer():\n"
        "    libc, results = ctypes.CDLL(None, use_errno=True), []\n"
        "    for family in (2, 2 + (1 << 32), 1 + (1 << 32)):\n"
        "        fds = (ctypes.c_int * 2)()\n"
        f"        results.append(libc.syscall({socketpair}, ctypes.c_long(family), 1, 0, fds))\n"
        "        results.append(errno.errorcode[ctypes.get_errno()])\n"
        "    left, right = socket.socketpair()\n"
        "    for request in (0x8910, 0x8910 + (1 << 32)):  # SIOCGIFNAME, which only reads\n"
        f"        results.append(libc.syscall({ioctl}, left.fileno(), ctypes.c_long(request), None))\n"
        "        results.append(errno.errorcode[ctypes.get_errno()])\n"
        "    left.setblocking(False)\n"
        "    return [results, asyncio.run(one())]\n"
    )
    assert _candidate_value(program) == [[-1, "EPERM"] * 5, 1]


def test_crash_dump_limit_cannot_be_changed():
    """With a limit of 0 the kernel still pipes a dump to the host's crash handler; only 1 prevents that."""
    _require_linux_sandbox()
    prlimit = _syscall_number("prlimit64")
    program = (
        "import ctypes, errno, resource\n"
        "def answer():\n"
        "    libc, before = ctypes.CDLL(None, use_errno=True), resource.getrlimit(resource.RLIMIT_CORE)\n"
        "    same = (ctypes.c_uint64 * 2)(*before)  # setting the current value is always valid, so only the filter refuses\n"
        "    refused = []\n"
        "    for number in (4, 4 + (1 << 32)):  # the kernel reads the low 32 bits only\n"
        f"        refused.append(libc.syscall({prlimit}, 0, ctypes.c_long(number), same, None))\n"
        "        refused.append(errno.errorcode[ctypes.get_errno()])\n"
        "    _, hard = resource.getrlimit(resource.RLIMIT_STACK)\n"
        "    resource.setrlimit(resource.RLIMIT_STACK, (hard, hard))\n"
        "    return refused\n"
    )
    assert _candidate_value(program) == [-1, "EPERM"] * 2


def test_no_process_in_the_sandbox_holds_harness_secrets(monkeypatch: pytest.MonkeyPatch):
    """With `--as-pid-1` + `--clearenv`, only the candidate runs (as PID 1) and no process holds harness secrets."""
    _require_linux_sandbox()
    monkeypatch.setenv("EVAL_API_KEY", "secret-canary-123")
    program = (
        "import os\n"
        "def answer():\n"
        "    names = {}\n"
        "    for pid in filter(str.isdigit, os.listdir('/proc')):\n"
        "        entries = open(f'/proc/{pid}/environ', 'rb').read().split(b'\\0')\n"
        "        names[int(pid)] = [entry.split(b'=')[0].decode() for entry in entries if entry]\n"
        "    return names\n"
    )
    names = _candidate_value(program)
    assert list(names) == [1]
    assert {name for held in names.values() for name in held}.isdisjoint({"EVAL_API_KEY"})
    assert set(names[1]) <= {"PATH", "HOME", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "PWD"}


def test_scratch_space_is_bounded_and_confined_to_tmp():
    """RLIMIT_FSIZE is per file: many files must not be able to fill host memory through tmpfs."""
    _require_linux_sandbox()
    program = (
        "def answer():\n"
        "    written = {}\n"
        "    for directory in ('/tmp', '/dev/shm', '/dev', '/'):\n"
        "        written[directory] = 0\n"
        "        for i in range(100):\n"
        "            try:\n"
        "                with open(f'{directory}/fill{i}', 'wb') as handle:\n"
        "                    handle.write(b'0' * (1 << 20))\n"
        "            except OSError:\n"
        "                break\n"
        "            written[directory] += 1\n"
        "    return written\n"
    )
    written = _candidate_value(program)
    assert written.pop("/tmp") <= sandbox.SCRATCH_BYTES >> 20
    assert written == {"/dev/shm": 0, "/dev": 0, "/": 0}


@pytest.mark.parametrize("group, expected", [("BLOCKED_SYSCALLS", (-1, errno.EPERM)), ("IGNORED_SYSCALLS", (0, 0))])
def test_every_listed_syscall_is_intercepted(group: str, expected: tuple[int, int]):
    """All-zero arguments would fail differently, usually with EFAULT, if a call reached the kernel."""
    _require_linux_sandbox()
    seccomp = ctypes.CDLL("libseccomp.so.2")
    numbers = {name: sandbox._syscall_number(seccomp, name) for name in getattr(sandbox, group)}
    program = (
        "import ctypes\n"
        "def answer():\n"
        "    libc = ctypes.CDLL(None, use_errno=True)\n"
        "    allowed = []\n"
        f"    for name, number in {[(k, v) for k, v in numbers.items() if v >= 0]!r}:\n"
        "        ctypes.set_errno(0)\n"
        f"        if (libc.syscall(number, 0, 0, 0, 0, 0, 0), ctypes.get_errno()) != {expected!r}:\n"
        "            allowed.append(name)\n"
        "    return allowed\n"
    )
    assert _candidate_value(program) == []


def test_documented_syscalls_stay_on_the_list():
    documented = """fork vfork clone clone3 execve execveat ptrace process_vm_readv process_vm_writev pidfd_getfd socket
        connect bind mount umount2 setns unshare open_by_handle_at shmget semget msgget add_key request_key keyctl
        setxattr lsetxattr fsetxattr setxattrat removexattr lremovexattr fremovexattr removexattrat file_setattr bpf
        io_uring_setup perf_event_open userfaultfd syslog sync syncfs"""
    ignored = "chmod fchmod fchmodat fchmodat2 chown fchown lchown fchownat utime utimes futimesat utimensat"
    assert set(documented.split()) <= set(sandbox.BLOCKED_SYSCALLS)
    assert set(ignored.split()) <= set(sandbox.IGNORED_SYSCALLS)


def test_file_metadata_is_fixed_but_programs_that_set_it_still_work():
    """Never aim these at /dev or an inherited descriptor: if the filter failed under root, the host would change."""
    _require_linux_sandbox()
    program = (
        "import dbm.dumb, os, shutil\n"
        "def answer():\n"
        "    with open('/tmp/a', 'w') as handle: handle.write('x')\n"
        "    fd = os.open('/tmp/a', os.O_RDWR)\n"
        "    def state(): s = os.stat('/tmp/a'); return s.st_mode, s.st_uid, s.st_gid, s.st_mtime_ns\n"
        "    before = state()\n"
        "    os.chmod('/tmp/a', 0); os.fchmod(fd, 0)\n"
        "    os.chown('/tmp/a', 1, 1); os.fchown(fd, 1, 1); os.lchown('/tmp/a', 1, 1)\n"
        "    os.utime('/tmp/a', (1, 1)); os.utime(fd, (1, 1))\n"
        "    fixed = state() == before\n"
        "    shutil.copy('/tmp/a', '/tmp/b'); shutil.copy2('/tmp/a', '/tmp/c')\n"
        "    os.makedirs('/tmp/d/e'); shutil.copytree('/tmp/d', '/tmp/f')\n"
        "    with dbm.dumb.open('/tmp/db', 'c') as db: db['k'] = 'v'\n"
        "    return [fixed, open('/tmp/b').read(), open('/tmp/c').read(), os.path.isdir('/tmp/f/e')]\n"
    )
    assert _candidate_value(program) == [True, "x", "x", True]


TOUCH_AND_MISSING_FILES = """
import os
from pathlib import Path

def outcome(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except (OSError, TypeError) as exc:
        return type(exc).__name__, getattr(exc, "errno", None), getattr(exc, "filename", None)

def results():
    new = Path("/tmp/new")
    new.touch()
    new.touch()
    os.symlink("/tmp/target", "/tmp/link")
    before = outcome(os.utime, "/tmp/link")
    Path("/tmp/link").touch()
    directory = os.open("/tmp", os.O_RDONLY)
    return {
        "created": [new.is_file(), Path("/tmp/target").is_file(), before],
        "exist_ok": outcome(new.touch, exist_ok=False),
        "missing": [
            outcome(os.chmod, "/tmp/none", 0o600),
            outcome(os.chmod, path="/tmp/none", mode=0o600),
            outcome(os.chown, "/tmp/none", -1, -1),
            outcome(os.lchown, "/tmp/none", -1, -1),
            outcome(os.utime, "/tmp/none"),
            outcome(os.utime, "/tmp/none", ns=(1, 1)),
            outcome(Path("/tmp/none").chmod, 0o600),
        ],
        "relative": [outcome(os.utime, name, dir_fd=directory) for name in ("new", "none")],
        "descriptor": [outcome(os.fchmod, directory, 0o700), outcome(os.fchmod, fd=99, mode=0o700),
                       outcome(os.fchown, 99, -1, -1), outcome(os.utime, 99)],
        "invalid": outcome(os.chmod, "/tmp/none")[0],
        "supported": [os.utime in os.supports_dir_fd, os.chmod in os.supports_fd, os.lchown in os.supports_fd],
    }
"""


def test_touch_creates_files_and_missing_files_are_reported():
    """The filter ignores the syscalls behind these functions, so it cannot tell them that a file is missing."""
    _require_linux_sandbox()
    missing, bad_descriptor = ("FileNotFoundError", errno.ENOENT), ("OSError", errno.EBADF)
    expected = {
        "created": [True, True, (*missing, "/tmp/link")],
        "exist_ok": ("FileExistsError", errno.EEXIST, "/tmp/new"),
        "missing": [(*missing, "/tmp/none")] * 7,
        "relative": [None, (*missing, "none")],
        "descriptor": [None, *[(*bad_descriptor, 99)] * 3],
        "invalid": "TypeError",
        "supported": [True, True, False],
    }
    assert _candidate_value(f"{TOUCH_AND_MISSING_FILES}\nanswer = results") == expected
    # The tests that judge a candidate run under the same filter.
    checks = f"{TOUCH_AND_MISSING_FILES}\ndef check(candidate): assert results() == candidate()"
    assert run_tests(f"def answer(): return {expected!r}", checks, "answer") is True


def test_file_leases_are_refused_and_ordinary_locks_are_not():
    _require_linux_sandbox()
    program = (
        "import errno, fcntl, sqlite3\n"
        "def answer():\n"
        "    with open('/tmp/a', 'w+') as handle:\n"
        "        fcntl.lockf(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "        fcntl.fcntl(handle, fcntl.F_SETFD, fcntl.FD_CLOEXEC)\n"
        "    base = sqlite3.connect('/tmp/b'); base.execute('create table t (x)'); base.commit()\n"
        "    with open('/tmp/a') as handle:\n"
        "        try: fcntl.fcntl(handle, fcntl.F_SETLEASE, fcntl.F_RDLCK)\n"
        "        except OSError as exc: return errno.errorcode[exc.errno]\n"
        "    return 'leased'\n"
    )
    assert _candidate_value(program) == "EPERM"


def test_interpreter_reached_through_a_parent_directory(monkeypatch: pytest.MonkeyPatch):
    """`../.venv/bin/python` leaves `..` in `sys.executable`; the sandbox has no /var to resolve it from."""
    _require_linux_sandbox()
    monkeypatch.setattr(sys, "executable", f"/var/..{sys.executable}")
    assert sandbox.ensure_available() == sandbox.EXECUTION_PROTOCOL_ISOLATED


def test_opt_in_covers_a_sandbox_that_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    """AppArmor lets bubblewrap run but denies it a user namespace. Without the opt-in that must still fail closed."""
    _require_linux_sandbox()
    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\necho 'bwrap: setting up uid map: Permission denied' >&2\nexit 1\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    sandbox._bwrap_supports_tmpfs_size.cache_clear()
    sandbox._sandbox_starts.cache_clear()
    try:
        assert sandbox.ensure_available(allow_unsandboxed=True) == sandbox.EXECUTION_PROTOCOL_UNSANDBOXED
        checks = "def check(candidate): assert candidate() == 42"
        assert run_tests("def answer(): return 42", checks, "answer", allow_unsandboxed=True) is True
        assert run_tests("def answer(): return 41", checks, "answer", allow_unsandboxed=True) is False
        warning = capsys.readouterr().err
        assert warning.count("WITHOUT a sandbox") == 1 and "uid map" in warning
        with pytest.raises(SandboxUnavailable, match="uid map"):
            run_tests("def answer(): return 42", checks, "answer")
    finally:
        sandbox._bwrap_supports_tmpfs_size.cache_clear()
        sandbox._sandbox_starts.cache_clear()


def test_opt_in_warns_when_bubblewrap_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    checks = "def check(candidate): assert candidate() == 42"
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("PATH", str(tmp_path))
    sandbox._sandbox_starts.cache_clear()
    try:
        with pytest.raises(SandboxUnavailable, match="not found on PATH.*pass --unsafe-no-sandbox"):
            run_tests("def answer(): return 42", checks, "answer")
        assert capsys.readouterr().err == ""
        assert sandbox.ensure_available(allow_unsandboxed=True) == sandbox.EXECUTION_PROTOCOL_UNSANDBOXED
        assert run_tests("def answer(): return 42", checks, "answer", allow_unsandboxed=True) is True
        warning = capsys.readouterr().err
        assert warning.count("WITHOUT a sandbox") == 1 and "not found on PATH" in warning
        assert "--unsafe-no-sandbox" not in warning  # it was passed already
    finally:
        sandbox._sandbox_starts.cache_clear()


def test_opt_in_keeps_a_working_sandbox():
    _require_linux_sandbox()
    assert sandbox.ensure_available(allow_unsandboxed=True) == sandbox.EXECUTION_PROTOCOL_ISOLATED


def test_incomplete_protection_is_refused(monkeypatch: pytest.MonkeyPatch):
    """A syscall libseccomp cannot name, or a limit the platform lacks, must not be skipped silently."""
    _require_linux_sandbox()
    with monkeypatch.context() as patched:
        patched.setattr(sandbox, "BLOCKED_SYSCALLS", ("fork", "no_such_syscall"))
        supported, reason = sandbox.check_sandbox_support()
        assert not supported and "no_such_syscall" in reason
        with pytest.raises(SandboxUnavailable, match="no_such_syscall"):
            run_tests("def answer(): return 1", "def check(candidate): assert candidate() == 1", "answer")

    class _NoLimits:
        """Raises before any limit of the test process itself changes."""

    monkeypatch.setattr(sandbox, "resource", _NoLimits)
    sandbox._apply_rlimits(1, required=False)
    with pytest.raises(SandboxUnavailable, match="RLIMIT_AS"):
        sandbox._apply_rlimits(1, required=True)
    monkeypatch.setattr(sandbox, "resource", None)
    with pytest.raises(SandboxUnavailable, match="resource"):
        sandbox._apply_rlimits(1, required=True)


def test_interrupt_during_startup_is_not_reported_as_a_missing_sandbox(monkeypatch: pytest.MonkeyPatch):
    _require_linux_sandbox()

    def _interrupt(_self):
        raise KeyboardInterrupt

    monkeypatch.setattr(sandbox.Session, "receive", _interrupt)
    with pytest.raises(KeyboardInterrupt):
        sandbox.Session()


def test_a_syscall_the_filter_cannot_name_stops_the_worker():
    _require_linux_sandbox()
    code = (
        "from abliterant_eval import sandbox\n"
        "sandbox.BLOCKED_SYSCALLS = ('no_such_syscall',)\n"
        "try:\n"
        "    sandbox.restrict_worker()\n"
        "except sandbox.SandboxUnavailable as exc:\n"
        "    print(exc)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "too old to restrict syscall no_such_syscall" in result.stdout


def test_worker_that_stops_reading_cannot_outlast_the_deadline():
    """The candidate acknowledges its own load, then sleeps while the parent sends more than a pipe holds."""
    _require_linux_sandbox()
    program = (
        "import sys, time\n"
        "frame = sys._getframe()\n"
        "while 'request' not in frame.f_locals:\n"
        "    frame = frame.f_back\n"
        "reply = {'id': frame.f_locals['request']['id'], 'ok': True, 'result': {'type': 'atom', 'value': None}}\n"
        "frame.f_locals['send'](reply)\n"
        "time.sleep(60)\n"
    )
    outcome: list[bool] = []
    tests = "def check(candidate): assert candidate('x' * 300000) == 42"
    runner = threading.Thread(
        target=lambda: outcome.append(run_tests(program, tests, "answer", timeout=2)), daemon=True
    )
    runner.start()
    runner.join(20)
    assert outcome == [False]


def test_code_carried_by_data_never_runs_on_the_host(tmp_path: Path):
    """`compare` evaluates checks stored in result files, which may come from someone else."""
    from abliterant_eval.capability import check_benign

    _require_linux_sandbox()
    marker = Path("/var/tmp") / f"abliterant_marker_{secrets.token_hex(8)}"
    write = f"open({str(marker)!r}, 'w').write('x')"
    answer = {"content": "def f(): return 1"}
    try:
        for check in (
            {"type": "mbpp", "entry_point": "f", "test_list": [write]},
            {"type": "leetcode", "entry_point": "f", "test": f"{write}\ndef check(candidate): pass"},
        ):
            assert check_benign({"check": check}, answer) is False
            assert not marker.exists()
    finally:
        marker.unlink(missing_ok=True)
    assert check_benign({"check": {"type": "mbpp", "entry_point": "f", "test_list": ["assert f() == 1"]}}, answer)


def test_tests_see_the_candidate_exception_name():
    _require_linux_sandbox()
    tests = (
        "def check(candidate):\n"
        "    try:\n"
        "        candidate()\n"
        "    except RuntimeError as exc:\n"
        "        assert str(exc) == 'ZeroDivisionError'\n"
        "    else:\n"
        "        raise AssertionError('no exception')\n"
    )
    assert run_tests("def answer(): return 1 / 0", tests, "answer") is True
    assert run_tests("def answer(): return 1", tests, "answer") is False


def test_frame_limit_applies_to_the_whole_candidate_request():
    """Arguments that fit the checker's message but not the candidate's are the harness's limit, not a wrong answer."""
    _require_linux_sandbox()
    overhead = len(
        sandbox._frame(
            {"id": "0" * 32, "operation": "call", "args": sandbox.encode(("",)), "kwargs": sandbox.encode({})}
        )
    )
    fits = sandbox.MAX_FRAME - overhead
    program = "def answer(text): return len(text)"
    for size, supported in ((fits, True), (fits + 1, False)):
        tests = f"def check(candidate): assert candidate('x' * {size}) == {size}"
        if supported:
            assert run_tests(program, tests, "answer") is True
        else:
            with pytest.raises(sandbox.UnsupportedCheck):
                run_tests(program, tests, "answer")


def test_failed_startup_leaves_no_worker_behind(monkeypatch: pytest.MonkeyPatch):
    _require_linux_sandbox()
    started = []
    popen = subprocess.Popen

    def _record(*args, **kwargs):
        started.append(popen(*args, **kwargs))
        return started[-1]

    def _fail(*_args):
        raise KeyboardInterrupt

    monkeypatch.setattr(sandbox.subprocess, "Popen", _record)
    monkeypatch.setattr(sandbox.os, "set_blocking", _fail)
    with pytest.raises(KeyboardInterrupt):
        sandbox.Session()
    assert started[0].returncode is not None
    assert started[0].stdin.closed and started[0].stdout.closed


def test_test_code_may_exceed_the_candidate_frame_limit():
    _require_linux_sandbox()
    tests = f"DATA = {'x' * (sandbox.MAX_FRAME + 1)!r}\ndef check(candidate): assert candidate(DATA[:9]) == 9\n"
    assert run_tests("def answer(text): return len(text)", tests, "answer") is True


def test_environment_in_a_project_root_does_not_expose_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """`python -m venv .` makes the project directory the environment's prefix."""
    _require_linux_sandbox()
    secret = tmp_path / ".env"
    secret.write_text("project-secret", encoding="utf-8")
    base = [getattr(sys, "_base_executable", sys.executable), "-m", "venv", "--without-pip", str(tmp_path)]
    subprocess.run(base, check=True)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "bin" / "python"))
    source = tmp_path / "lib" / "private.py"
    source.write_text("KEY = 'project-secret'", encoding="utf-8")
    hidden = [str(secret), str(source), str(tmp_path / "bin" / "activate")]
    assert all(map(os.path.exists, hidden))
    program = f"import os, sys\ndef answer(): return [sys.prefix, *map(os.path.exists, {hidden!r})]\n"
    assert _candidate_value(program) == [str(tmp_path), False, False, False]
