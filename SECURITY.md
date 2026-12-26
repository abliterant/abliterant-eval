# Security Policy

## Reporting a Vulnerability

Please do not open a public issue. Report vulnerabilities through a [private GitHub security advisory](https://github.com/abliterant/abliterant-eval/security/advisories/new).

Include a minimal reproduction, the version (`abliterant-eval --version`), what you expected, and what happened. For sandbox problems, add the Linux distribution, kernel, and `bubblewrap` version.

## In Scope

- **Sandbox escapes.** On Linux, generated code and the tests that judge it run in separate `bubblewrap` sandboxes with a `libseccomp2` system-call filter and resource limits. Leaving the sandbox, or changing anything on the host from inside it, is a vulnerability.
- **Leaked credentials.** API keys are read from environment variables (`--api-key-env`) and never written to manifests, caches, or telemetry. Endpoint URLs that contain credentials are rejected. Sandboxed code receives nothing from the harness's environment but `PATH` and the library search path. Any path that puts a secret into a log or file is a vulnerability.
- **Integrity checks.** A changed row, report, or cache entry that passes its digest check is a vulnerability. The digests are unsigned, so a consistent rewrite of all files of a run is not detected by design.

## Out of Scope

- Runs with `--unsafe-no-sandbox` on a host where the sandbox is unavailable or cannot start. That flag accepts running generated code without isolation.
- Two known limits: files created in the sandbox's `/tmp` use kernel memory that per-process limits do not cover, and sandboxed code can hold advisory locks on files it can read. Both end once the sandbox has closed.

[METHODOLOGY.md](METHODOLOGY.md#9-sandboxed-code-execution) has the full threat model.

## Running Generated Code Safely

Run `humaneval` and `compare` as an ordinary user; neither needs root. `abliterant-eval doctor` warns if you are root. On a shared host, limit the memory of the whole run:

```bash
systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 abliterant-eval humaneval ...
```

Reaching the limit ends the run without scores, but spares the host.
