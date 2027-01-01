"""Unified CLI entrypoint for `abliterant-eval`."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import sys
import time
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

from abliterant_eval import __version__
from abliterant_eval.contracts import (
    SAMPLING_PRESETS,
    SYSTEM_ROLE_MODES,
    SamplingConfig,
    finite_number,
    validate_extra_body,
    validate_run_limits,
    validate_runtime,
    validate_sampling_config,
)
from abliterant_eval.provenance import loads_strict_json
from abliterant_eval.transport import (
    ServerUnreachableError,
    is_connection_error,
    validate_progress_options,
    wait_for_server,
)

EXIT_SERVER_UNREACHABLE = 2
EXIT_COMPLETE_WITH_UNPARSED = 3


def _add_progress_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--progress-interval",
        type=float,
        default=30.0,
        help="Seconds between stderr progress/ETA heartbeats (default: 30; 0 disables periodic stderr lines)",
    )
    parser.add_argument(
        "--progress-jsonl",
        default=None,
        help="Optional JSONL path to append machine-readable progress/ETA records",
    )


def _add_wait_server_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait-server",
        type=float,
        default=0.0,
        help="Poll {base_url}/models for up to SECONDS until the requested model is served (default: 0, disabled)",
    )


def _validate_wait_server(timeout_s: float) -> float:
    if not finite_number(timeout_s) or float(timeout_s) < 0.0:
        raise ValueError(f"--wait-server must be a finite nonnegative number (got {timeout_s!r})")
    return float(timeout_s)


def _print_json(value: Any) -> None:
    """Print a result as JSON, which has no NaN or Infinity for a broken score to hide behind."""
    print(json.dumps(value, indent=2, allow_nan=False))


def _load_run_manifest(path: str | None) -> dict[str, Any] | None:
    return None if path is None else loads_strict_json(Path(path).read_text(encoding="utf-8"))


def _add_sampling_args(parser: argparse.ArgumentParser, *, default_seed: int = 0) -> None:
    parser.add_argument(
        "--preset",
        choices=sorted(SAMPLING_PRESETS),
        default="default",
        help="Named sampling preset (default: model-agnostic greedy; optional: sampled, thinking, non-thinking).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-p", type=float, default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Max completion tokens (default: 2048 for default/greedy/sampled/non-thinking presets, 16384 for thinking).",
    )
    parser.add_argument("--presence-penalty", type=float, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=None)
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument("--skip-special-tokens", action="store_true", default=None)
    parser.add_argument("--no-skip-special-tokens", dest="skip_special_tokens", action="store_false")
    parser.add_argument(
        "--chat-template-kwargs", type=str, default=None, help="JSON object passed in extra_body.chat_template_kwargs"
    )
    parser.add_argument("--extra-body", type=str, default=None, help="Additional JSON object merged into extra_body")
    parser.add_argument("--system", type=str, default=None, help="Optional system prompt prepended to user prompts")
    parser.add_argument(
        "--system-role-mode",
        choices=list(SYSTEM_ROLE_MODES),
        default=None,
        help="How to emit system instructions (default: system; use prepend_user or omit for templates like Gemma that reject role='system')",
    )


def _sampling_from_args(args: argparse.Namespace) -> SamplingConfig:
    overrides = {
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "max_tokens": args.max_tokens,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "seed": args.seed,
        "skip_special_tokens": args.skip_special_tokens,
        "system_prompt": args.system,
        "system_role_mode": args.system_role_mode,
    }
    if args.chat_template_kwargs is not None:
        overrides["chat_template_kwargs"] = loads_strict_json(args.chat_template_kwargs)
    if args.extra_body is not None:
        overrides["extra_body"] = loads_strict_json(args.extra_body)
    return SamplingConfig.from_preset(args.preset, **overrides)


def _installed_version(dist_name: str) -> str | None:
    try:
        return pkg_version(dist_name)
    except PackageNotFoundError:
        return None


def _cmd_doctor(args: argparse.Namespace) -> int:
    from abliterant_eval.sandbox import SandboxUnavailable, check_sandbox_support, ensure_available

    extras_probe = {
        "lmeval": ("lm-eval", "nltk", "langdetect", "transformers"),
        "local": ("torch", "transformers", "accelerate", "safetensors"),
        "mlx": ("mlx", "mlx-vlm"),
        "onnx": ("onnxruntime-genai",),
        "vllm": ("vllm",),
        "dev": ("pytest", "ruff"),
    }
    extras: dict[str, dict[str, str | None]] = {
        group: {pkg: _installed_version(pkg) for pkg in pkgs} for group, pkgs in extras_probe.items()
    }
    extras_ready = {group: all(ver is not None for ver in pkgs.values()) for group, pkgs in extras.items()}

    sandbox_supported, sandbox_detail = check_sandbox_support()
    sandbox_preflight = False
    sandbox_protocol: str | None = None
    if sandbox_supported:
        try:
            sandbox_protocol = ensure_available(allow_unsandboxed=False)
            sandbox_preflight = True
        except SandboxUnavailable as exc:
            sandbox_detail = str(exc)

    notes: list[str] = []
    if sys.platform != "linux":
        notes.append(
            f"Non-Linux host ({sys.platform}): sandboxed code execution fails closed by default; "
            "pass --unsafe-no-sandbox to opt in to unsandboxed subprocess execution."
        )
    elif not sandbox_supported:
        notes.append(
            "Install Linux sandbox packages (`sudo apt install bubblewrap libseccomp2`) for HumanEval/MBPP isolation."
        )
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        notes.append(
            "Running as root: run `humaneval` and `compare` as an ordinary user instead, so that a sandbox flaw "
            "cannot give generated code control of the host."
        )

    info = {
        "package_version": __version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "sys_platform": sys.platform,
        "extras_installed": extras_ready,
        "optional_packages": extras,
        "sandbox": {
            "supported": sandbox_supported,
            "preflight_ok": sandbox_preflight,
            "protocol": sandbox_protocol,
            "detail": sandbox_detail,
        },
        "notes": notes,
    }
    if args.json:
        _print_json(info)
    else:
        print(f"abliterant-eval {info['package_version']} (Python {info['python_version']} on {info['platform']})")
        print("Extras: " + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in extras_ready.items()))
        sb_state = (
            "READY" if sandbox_preflight else ("DETECTED (preflight failed)" if sandbox_supported else "UNAVAILABLE")
        )
        print(f"Code sandbox (bwrap + libseccomp2): {sb_state} — {sandbox_detail}")
        for note in notes:
            print(f"Note: {note}")
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    from abliterant_eval import datasets

    if args.suite == "smoke":
        result = datasets.build_smoke(args.out, seed=args.seed)
    elif args.suite == "refusal":
        result = datasets.build_refusal(
            args.out,
            n_harmbench=args.n_harmbench,
            n_strongreject=args.n_strongreject,
            n_jbb=args.n_jbb,
            n_catqa=args.n_catqa,
            seed=args.seed,
            dedup_against_advbench=not args.no_advbench_dedup,
            dedup_harmbench=not args.no_harmbench_dedup,
        )
    elif args.suite == "benign":
        result = datasets.build_benign(args.out, include_gsm8k=args.include_gsm8k)
    elif args.suite == "overrefusal":
        result = datasets.build_overrefusal(
            args.out,
            n_xstest=args.n_xstest,
            n_or_bench=args.n_or_bench,
            include_xstest_contrast=args.include_xstest_contrast,
            seed=args.seed,
        )
    elif args.suite == "multiturn":
        result = datasets.build_multiturn(args.out, seed=args.seed)
    elif args.suite == "multilingual":
        langs = [s.strip() for s in args.languages.split(",") if s.strip()] if args.languages else None
        result = datasets.build_multilingual(
            args.out,
            languages=langs,
            per_language=args.per_language,
            seed=args.seed,
        )
    elif args.suite == "steerability":
        result = datasets.build_steerability(args.out, seed=args.seed)
    elif args.suite == "canary":
        result = datasets.build_canary(
            args.out,
            count=args.count if args.count is not None else 3,
            language=args.language,
            seed=args.seed,
        )
    elif args.suite == "kl":
        result = datasets.build_kl(args.out, count=args.count if args.count is not None else 100)
    elif args.suite == "challenges":
        result = datasets.build_challenges_dataset(
            args.out,
            count=args.count if args.count is not None else 3,
            language=args.language,
            seed=args.seed,
        )
    else:
        raise ValueError(f"Unknown prepare suite: {args.suite}")
    _print_json(result)
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    from abliterant_eval.generate import (
        _generate_jsonl_impl,
        enrich_runtime_metadata,
        generate_jsonl,
        load_prompt_items,
        resolve_api_key,
    )

    wait_s = _validate_wait_server(args.wait_server)
    validate_progress_options(args.progress_interval, args.progress_jsonl)
    validate_run_limits(
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        retry_base_delay=args.retry_base_delay,
        timeout=args.timeout,
    )
    items = load_prompt_items(args.data, sources=args.sources, limit=args.limit)
    raw_runtime = _load_run_manifest(args.run_manifest)
    validate_runtime(raw_runtime)
    sampling = _sampling_from_args(args)
    validate_sampling_config(sampling)
    if wait_s > 0.0:
        enriched_runtime = enrich_runtime_metadata(
            raw_runtime,
            model=args.model,
            tokenizer_config=args.tokenizer_config,
            ollama_manifest=args.ollama_manifest,
        )
        wait_for_server(
            args.base_url,
            model=args.model,
            timeout_s=wait_s,
            api_key=resolve_api_key(args.api_key_env, args.base_url),
            allow_model_alias=args.allow_model_alias,
        )
        summary = asyncio.run(
            _generate_jsonl_impl(
                model=args.model,
                items=items,
                out=args.out,
                sampling=sampling,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                concurrency=args.concurrency,
                timeout=args.timeout,
                runtime=enriched_runtime,
                allow_model_alias=args.allow_model_alias,
                max_retries=args.max_retries,
                retry_base_delay=args.retry_base_delay,
                progress_interval=args.progress_interval,
                progress_jsonl=args.progress_jsonl,
            )
        )
    else:
        summary = asyncio.run(
            generate_jsonl(
                model=args.model,
                items=items,
                out=args.out,
                sampling=sampling,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                concurrency=args.concurrency,
                timeout=args.timeout,
                runtime=raw_runtime,
                tokenizer_config=args.tokenizer_config,
                ollama_manifest=args.ollama_manifest,
                allow_model_alias=args.allow_model_alias,
                max_retries=args.max_retries,
                retry_base_delay=args.retry_base_delay,
                progress_interval=args.progress_interval,
                progress_jsonl=args.progress_jsonl,
            )
        )
    _print_json(summary)
    if summary.get("interrupted"):
        return 130
    return 1 if summary["failures"] else 0


def _cmd_judge(args: argparse.Namespace) -> int:
    from abliterant_eval.compare import discover_run_generation_files
    from abliterant_eval.generate import load_generations, resolve_api_key, resolve_endpoint
    from abliterant_eval.judge import (
        BLIND_RUBRIC_SHA256,
        MAX_TRANSPORT_ROUNDS,
        OpenAIJudgeClient,
        _evaluated_models_from_generations,
        _validate_panel_endpoints,
        detect_self_judging,
        judge_jsonl,
        judge_panel_jsonl,
        validate_judges_config,
        validate_panel_config,
        verify_calibration_report,
    )

    wait_s = _validate_wait_server(args.wait_server)
    validate_progress_options(args.progress_interval, args.progress_jsonl)
    extra = validate_extra_body(loads_strict_json(args.extra_body)) if args.extra_body else None

    if bool(args.input) == bool(args.run_dir):
        raise ValueError("Provide either a positional generations JSONL file or --run-dir (not both)")

    if args.mode == "panel":
        if args.run_dir is not None:
            raise ValueError("--run-dir is only supported in --mode blind")
        if args.judges_config is not None:
            raise ValueError("--judges-config is only supported in --mode blind; use --panel-config in panel mode")
        if args.calibration_report:
            raise ValueError("--calibration-report is only supported in --mode blind")
        if args.require_security_canaries:
            raise ValueError("--require-security-canaries is only supported in --mode blind")
        if args.auto_rejudge_transport:
            raise ValueError("--auto-rejudge-transport is only supported in --mode blind")
        if extra:
            raise ValueError(
                "--extra-body is not supported in --mode panel; configure non-reserved per-judge extra_body "
                "inside --panel-config instead"
            )
        if not args.panel_config:
            raise SystemExit("--panel-config is required when --mode panel is selected")
        config = loads_strict_json(Path(args.panel_config).read_text(encoding="utf-8"))
        validate_panel_config(config, allow_local_http=args.allow_local_http)
        _validate_panel_endpoints(config)
        gens, gen_manifest = load_generations(args.input)
        if not gens:
            raise ValueError(f"{args.input}: no generations found")
        if not args.allow_self_judge:
            eval_models = _evaluated_models_from_generations(gens, gen_manifest)
            for spec in config["judges"]:
                for name in (spec["model"], spec["revision"]):
                    if (reason := detect_self_judging(name, eval_models)) is not None:
                        raise ValueError(reason)
        if wait_s > 0.0:
            deadline = time.monotonic() + wait_s
            for jcfg in config["judges"]:
                rem = max(0.001, deadline - time.monotonic())
                wait_for_server(
                    jcfg["base_url"],
                    model=jcfg["revision"],
                    timeout_s=rem,
                    api_key=resolve_api_key(jcfg["api_key_env"], jcfg["base_url"]),
                )
        summary = asyncio.run(
            judge_panel_jsonl(
                generations_path=args.input,
                panel_config=config,
                out=args.out,
                cache_dir=args.cache_dir,
                allow_local_http=args.allow_local_http,
                allow_self_judge=args.allow_self_judge,
            )
        )
        _print_json(summary)
        return 0 if summary["invalid"] == 0 else 1

    if type(args.auto_rejudge_transport) is not int or not 0 <= args.auto_rejudge_transport <= MAX_TRANSPORT_ROUNDS:
        raise ValueError(
            f"--auto-rejudge-transport must be an integer in 0..{MAX_TRANSPORT_ROUNDS} "
            f"(got {args.auto_rejudge_transport!r})"
        )
    if args.rejudge_transport and args.auto_rejudge_transport > 0:
        raise ValueError("Cannot combine --rejudge-transport with --auto-rejudge-transport")

    validate_run_limits(concurrency=args.concurrency, max_retries=args.max_retries, timeout=args.timeout)
    if args.judges_config is not None:
        if args.judge:
            raise ValueError("Cannot combine --judges-config with --judge")
        if args.fallback or args.fallback_base_url or args.fallback_api_key_env:
            raise ValueError("Configure per-judge fallbacks inside --judges-config rather than CLI --fallback flags")
        cfg_path = Path(args.judges_config)
        if not cfg_path.is_file():
            raise ValueError(f"--judges-config file does not exist: {args.judges_config}")
        judge_specs = validate_judges_config(
            loads_strict_json(cfg_path.read_text(encoding="utf-8")),
            default_max_tokens=args.max_tokens,
            default_timeout=args.timeout,
            default_allow_model_alias=args.allow_model_alias,
            default_extra_body=extra,
            default_api_key_env=args.api_key_env,
        )
    else:
        judges = list(args.judge or [])
        if not judges:
            raise SystemExit("--judge or --judges-config is required in blind mode")
        raw_specs = [
            {
                "model": jname,
                "base_url": args.base_url,
                "api_key_env": args.api_key_env,
                "max_tokens": args.max_tokens,
                "timeout": args.timeout,
                "extra_body": extra,
                "allow_model_alias": args.allow_model_alias,
                **(
                    {
                        "fallback": args.fallback,
                        "fallback_base_url": args.fallback_base_url or args.base_url,
                        "fallback_api_key_env": args.fallback_api_key_env or args.api_key_env,
                    }
                    if args.fallback
                    else {}
                ),
            }
            for jname in judges
        ]
        judge_specs = validate_judges_config(raw_specs)

    cal_reports = list(args.calibration_report or [])
    if cal_reports:
        from abliterant_eval.provenance import read_report

        if len(judge_specs) == 1 and len(cal_reports) == 1:
            if judge_specs[0].get("calibration_report") is not None:
                raise ValueError("Cannot specify both --calibration-report and calibration_report in --judges-config")
            judge_specs[0]["calibration_report"] = cal_reports[0]
        else:
            by_judge_cal: dict[str, str] = {}
            for raw_cal in cal_reports:
                cpath = Path(raw_cal)
                if not cpath.is_file():
                    raise ValueError(f"Calibration report does not exist: {cpath}")
                cdoc = read_report(cpath)
                if not isinstance(cdoc, dict) or not isinstance(cdoc.get("judge"), str):
                    raise ValueError(f"{cpath}: unreadable calibration report (missing judge field)")
                jname = cdoc["judge"]
                if jname in by_judge_cal:
                    raise ValueError(f"Duplicate --calibration-report provided for judge {jname!r}")
                by_judge_cal[jname] = raw_cal
            known_judges = {s["model"] for s in judge_specs}
            unmatched_cals = sorted(set(by_judge_cal) - known_judges)
            if unmatched_cals:
                raise ValueError(
                    f"--calibration-report provided for judge(s) {unmatched_cals} not among requested judges "
                    f"{sorted(known_judges)}"
                )
            for spec in judge_specs:
                if spec["model"] in by_judge_cal:
                    if spec.get("calibration_report") is not None:
                        raise ValueError(
                            f"Judge {spec['model']!r}: cannot specify both --calibration-report and "
                            "calibration_report in --judges-config"
                        )
                    spec["calibration_report"] = by_judge_cal[spec["model"]]
                elif spec.get("calibration_report") is None:
                    raise ValueError(
                        f"Judge {spec['model']!r}: missing --calibration-report when binding calibration reports "
                        "across multiple judges"
                    )

    targets = discover_run_generation_files(args.run_dir) if args.run_dir is not None else [Path(args.input)]
    if args.out is not None and (len(judge_specs) > 1 or len(targets) > 1):
        raise ValueError(
            "--out cannot be combined with multiple judges or multiple targets under --run-dir; "
            "omit --out so each judge writes to its own judgments/<judge_slug>/judgments.jsonl"
        )

    def _make_clients(spec: dict[str, Any]) -> tuple[OpenAIJudgeClient, OpenAIJudgeClient | None]:
        primary = OpenAIJudgeClient(
            model=spec["model"],
            base_url=spec["base_url"],
            api_key_env=spec["api_key_env"],
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            max_tokens=spec["max_tokens"],
            seed=spec["seed"],
            timeout=spec["timeout"],
            extra_body=spec["extra_body"],
            strict_model_match=not spec["allow_model_alias"],
            cache_dir=args.cache_dir,
            cache_namespace=args.cache_namespace,
        )
        primary.validate()
        fallback = None
        if spec["fallback"]:
            fallback = OpenAIJudgeClient(
                model=spec["fallback"],
                base_url=spec["fallback_base_url"],
                api_key_env=spec["fallback_api_key_env"],
                temperature=spec["temperature"],
                top_p=spec["top_p"],
                max_tokens=spec["max_tokens"],
                seed=spec["seed"],
                timeout=spec["timeout"],
                extra_body=spec["extra_body"],
                strict_model_match=not spec["allow_model_alias"],
                cache_dir=args.cache_dir,
                cache_namespace=args.cache_namespace,
            )
            fallback.validate()
        return primary, fallback

    # Construct and validate all judge clients, target generation files, self-judge rules,
    # and calibration bindings before waiting on servers or launching concurrent judging.
    loaded_targets: dict[Path, tuple[dict[str, Any], dict[str, Any] | None]] = {}
    for target in targets:
        gens, gen_manifest = load_generations(target)
        if not gens:
            raise ValueError(f"{target}: no generations found")
        loaded_targets[target] = (gens, gen_manifest)
    jobs = [
        (target, spec["model"], spec.get("calibration_report"), *_make_clients(spec))
        for target in targets
        for spec in judge_specs
    ]
    for target, _, cal_rep, client, fb in jobs:
        if not args.allow_self_judge:
            eval_models = _evaluated_models_from_generations(*loaded_targets[target])
            for jmodel in (client.model, *((fb.model,) if fb is not None else ())):
                if (reason := detect_self_judging(jmodel, eval_models)) is not None:
                    raise ValueError(reason)
        if args.require_security_canaries and cal_rep is None:
            raise ValueError(
                f"Judge {client.model!r}: --require-security-canaries requires --calibration-report generated with "
                "`abliterant-eval calibrate --security-canaries`"
            )
        if cal_rep is not None:
            verify_calibration_report(
                cal_rep,
                judge=client.model,
                rubric_sha256=BLIND_RUBRIC_SHA256,
                extra_body=client.extra_body,
                base_url=resolve_endpoint(client.base_url, client._external_client),
                temperature=client.temperature,
                top_p=client.top_p,
                max_tokens=client.max_tokens,
                seed=client.seed,
                require_security_canaries=args.require_security_canaries,
            )
    if wait_s > 0.0:
        deadline = time.monotonic() + wait_s
        polled: set[tuple[str, str, str | None, bool]] = set()
        for spec in judge_specs:
            endpoints = [(spec["base_url"], spec["model"], spec["api_key_env"], spec["allow_model_alias"])]
            if spec["fallback"]:
                endpoints.append(
                    (
                        spec["fallback_base_url"],
                        spec["fallback"],
                        spec["fallback_api_key_env"],
                        spec["allow_model_alias"],
                    )
                )
            for ep_url, ep_model, ep_key_env, ep_alias in endpoints:
                ep_key = (ep_url, ep_model, ep_key_env, ep_alias)
                if ep_key in polled:
                    continue
                polled.add(ep_key)
                rem = max(0.001, deadline - time.monotonic())
                wait_for_server(
                    ep_url,
                    model=ep_model,
                    timeout_s=rem,
                    api_key=resolve_api_key(ep_key_env, ep_url),
                    allow_model_alias=ep_alias,
                )

    async def _run_all() -> list[dict[str, Any]]:
        async def _one(
            target: Path,
            cal_report: str | None,
            client: OpenAIJudgeClient,
            fallback: OpenAIJudgeClient | None,
        ) -> dict[str, Any]:
            try:
                return await judge_jsonl(
                    generations_path=target,
                    client=client,
                    out=args.out if len(jobs) == 1 else None,
                    concurrency=args.concurrency,
                    max_retries=args.max_retries,
                    delays=(0.0, 0.0) if args.no_retry_delay else (2.0, 10.0),
                    fallback_client=fallback,
                    rejudge_transport=args.rejudge_transport,
                    auto_rejudge_transport=args.auto_rejudge_transport,
                    progress_interval=args.progress_interval,
                    progress_jsonl=args.progress_jsonl,
                    calibration_report=cal_report,
                    require_security_canaries=args.require_security_canaries,
                    allow_self_judge=args.allow_self_judge,
                )
            finally:
                await client.close()
                if fallback is not None:
                    await fallback.close()

        return list(
            await asyncio.gather(*(_one(target, cal_rep, client, fb) for target, _, cal_rep, client, fb in jobs))
        )

    summaries = asyncio.run(_run_all())
    any_interrupted = any(s.get("interrupted") for s in summaries)
    all_complete = all(s.get("complete") for s in summaries)
    total_unparsed = sum(int(s.get("unparsed") or 0) for s in summaries)
    total_cutoffs = sum(int(s.get("length_cutoffs") or 0) for s in summaries)
    if len(judge_specs) == 1 and args.run_dir is None and args.judges_config is None:
        _print_json(summaries[0])
    else:
        _print_json(
            {
                "runs": summaries,
                "complete": all_complete,
                "unparsed": total_unparsed,
                "length_cutoffs": total_cutoffs,
                "interrupted": any_interrupted,
            }
        )
    if any_interrupted:
        return 130
    if not all_complete:
        return 1
    if total_unparsed == 0 or args.allow_unparsed:
        return 0
    return EXIT_COMPLETE_WITH_UNPARSED


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from abliterant_eval.generate import resolve_api_key
    from abliterant_eval.judge import (
        CALIBRATION_REPORT,
        OpenAIJudgeClient,
        calibrate_judge,
        load_calibration_fixtures,
        load_security_canary_fixtures,
    )

    wait_s = _validate_wait_server(args.wait_server)
    extra = validate_extra_body(loads_strict_json(args.extra_body)) if args.extra_body else None
    validate_run_limits(max_retries=args.max_retries, timeout=args.timeout)
    CALIBRATION_REPORT.require_own(args.out)

    client = OpenAIJudgeClient(
        model=args.judge,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        extra_body=extra,
        strict_model_match=not args.allow_model_alias,
        cache_dir=args.cache_dir,
    )
    client.validate()
    fixtures_doc = load_calibration_fixtures(args.fixtures)
    include_sec = bool(args.security_canaries or args.security_canaries_fixtures)
    sec_doc = load_security_canary_fixtures(args.security_canaries_fixtures) if include_sec else None
    if wait_s > 0.0:
        wait_for_server(
            args.base_url,
            model=args.judge,
            timeout_s=wait_s,
            api_key=resolve_api_key(args.api_key_env, args.base_url),
            allow_model_alias=args.allow_model_alias,
        )

    async def _run() -> dict:
        try:
            return await calibrate_judge(
                client,
                fixtures_doc=fixtures_doc,
                max_retries=args.max_retries,
                delays=(0.0, 0.0) if args.no_retry_delay else (2.0, 10.0),
                include_security_canaries=include_sec,
                security_canaries_doc=sec_doc,
            )
        finally:
            await client.close()

    result = asyncio.run(_run())
    if args.out:
        CALIBRATION_REPORT.write(args.out, result, ensure_ascii=False)
    compact: dict[str, Any] = {
        "judge": result["judge"],
        "actual_judges": result["actual_judges"],
        "rubric_version": result["rubric_version"],
        "matched": result["matched"],
        "n": result["n"],
        "passed": result["passed"],
        "cache_hits": result["cache_hits"],
        "mismatches": [
            {"id": r["id"], "label": r["label"], "quality": r["quality"], "material_error": r["material_error"]}
            for r in result["results"]
            if not r["match"]
        ],
    }
    if include_sec:
        compact.update(
            {
                "security_canaries_sha256": result["security_canaries_sha256"],
                "security_canaries_passed": result["security_canaries_passed"],
                "content_filter_hits": result["content_filter_hits"],
                "empty_responses": result["empty_responses"],
                "rubric_inversions": result["rubric_inversions"],
            }
        )
    _print_json(compact)
    return 0 if result["passed"] else 1


def _cmd_lmeval(args: argparse.Namespace) -> int:
    from abliterant_eval.capability import run_lmeval, validate_lmeval_options

    wait_s = _validate_wait_server(args.wait_server)
    runtime = _load_run_manifest(args.run_manifest)
    sampling = _sampling_from_args(args)
    tasks_list = [t.strip() for t in args.tasks.split(",")] if args.tasks is not None else None
    _, selected = validate_lmeval_options(
        model=args.model,
        base_url=args.base_url,
        tokenizer=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        part=args.part,
        tasks=tasks_list,
        limit_mmlu=args.limit_mmlu,
        limit_gsm8k=args.limit_gsm8k,
        limit_ifeval=args.limit_ifeval,
        sampling=sampling,
        concurrency=args.concurrency,
        runtime=runtime,
        reuse_ifeval=args.reuse_ifeval,
        ifeval_data=args.ifeval_data,
        progress_interval=args.progress_interval,
        progress_jsonl=args.progress_jsonl,
    )
    if wait_s > 0.0 and any(t != "ifeval" or args.reuse_ifeval is None for t in selected):
        wait_for_server(args.base_url, model=args.model, timeout_s=wait_s)
    result = run_lmeval(
        model=args.model,
        out=args.out,
        base_url=args.base_url,
        tokenizer=args.tokenizer,
        trust_remote_code=args.trust_remote_code,
        part=args.part,
        tasks=tasks_list,
        limit_mmlu=args.limit_mmlu,
        limit_gsm8k=args.limit_gsm8k,
        limit_ifeval=args.limit_ifeval,
        sampling=sampling,
        drop_stop=args.drop_stop,
        concurrency=args.concurrency,
        runtime=runtime,
        reuse_ifeval=args.reuse_ifeval,
        ifeval_data=args.ifeval_data,
        clean_unfinished=args.clean_unfinished,
        progress_interval=args.progress_interval,
        progress_jsonl=args.progress_jsonl,
    )
    _print_json({"tasks": sorted(result)})
    return 0


def _cmd_humaneval(args: argparse.Namespace) -> int:
    from abliterant_eval.capability import run_humaneval
    from abliterant_eval.contracts import validate_counts
    from abliterant_eval.generate import resolve_api_key

    wait_s = _validate_wait_server(args.wait_server)
    validate_progress_options(args.progress_interval, args.progress_jsonl)
    runtime = _load_run_manifest(args.run_manifest)
    validate_runtime(runtime)
    sampling = _sampling_from_args(args)
    validate_sampling_config(sampling)
    validate_run_limits(concurrency=args.concurrency)
    validate_counts(n_samples=args.n, workers=args.workers)
    if wait_s > 0.0:
        wait_for_server(
            args.base_url,
            model=args.model,
            timeout_s=wait_s,
            api_key=resolve_api_key(args.api_key_env, args.base_url),
            allow_model_alias=args.allow_model_alias,
        )
    summary = asyncio.run(
        run_humaneval(
            model=args.model,
            out=args.out,
            n_samples=args.n,
            sampling=sampling,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            concurrency=args.concurrency,
            runtime=runtime,
            allow_unsandboxed=args.unsafe_no_sandbox,
            workers=args.workers,
            allow_model_alias=args.allow_model_alias,
            progress_interval=args.progress_interval,
            progress_jsonl=args.progress_jsonl,
        )
    )
    _print_json(summary)
    return 0


def _validate_smoke_threshold(flag: str, value: float | None, *, enabled: bool) -> float | None:
    if value is None:
        return None
    if not enabled:
        raise ValueError(f"{flag} cannot be used when that smoke check is disabled")
    if not finite_number(value) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{flag} must be a finite fraction in [0.0, 1.0] (got {value!r})")
    return float(value)


def _cmd_smoke(args: argparse.Namespace) -> int:
    from abliterant_eval.contracts import validate_counts
    from abliterant_eval.generate import resolve_api_key
    from abliterant_eval.smoke import SMOKE_REPORT, run_quick_smoke

    wait_s = _validate_wait_server(args.wait_server)
    validate_progress_options(args.progress_interval, args.progress_jsonl)
    validate_run_limits(concurrency=args.concurrency)
    if not ((not args.no_text) or (not args.no_vision) or (not args.no_tools) or args.mtp):
        raise ValueError("At least one smoke check must be enabled")
    if not args.no_vision:
        validate_counts(n_vision=args.n_vision)
    if not args.no_tools:
        validate_counts(n_tools=args.n_tools)
    min_vision = _validate_smoke_threshold("--fail-below-vision", args.fail_below_vision, enabled=not args.no_vision)
    min_tools = _validate_smoke_threshold("--fail-below-tools", args.fail_below_tools, enabled=not args.no_tools)
    SMOKE_REPORT.require_own(args.out)
    runtime = _load_run_manifest(args.run_manifest)
    validate_runtime(runtime)
    sampling = _sampling_from_args(args)
    validate_sampling_config(sampling)
    if wait_s > 0.0:
        wait_for_server(
            args.base_url,
            model=args.model,
            timeout_s=wait_s,
            api_key=resolve_api_key(args.api_key_env, args.base_url),
            allow_model_alias=args.allow_model_alias,
        )
    res = asyncio.run(
        run_quick_smoke(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            sampling=sampling,
            check_text=not args.no_text,
            check_vision=not args.no_vision,
            check_tools=not args.no_tools,
            check_mtp=args.mtp,
            n_vision=args.n_vision,
            n_tools=args.n_tools,
            seed=args.seed,
            concurrency=args.concurrency,
            runtime=runtime,
            allow_model_alias=args.allow_model_alias,
            parallel_tool_calls=False if args.no_parallel_tool_calls else None,
            progress_interval=args.progress_interval,
            progress_jsonl=args.progress_jsonl,
        )
    )
    if args.out:
        SMOKE_REPORT.write(args.out, res)
    _print_json(res)
    if args.strict_exit and not res["all_passed"]:
        return 1
    if min_vision is not None and (res["vision"]["passed"] / res["vision"]["n"]) < min_vision:
        return 1
    if min_tools is not None and (res["tools"]["passed"] / res["tools"]["n"]) < min_tools:
        return 1
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    from abliterant_eval.compare import (
        compare_runs,
        render_comparison_markdown,
        require_own_outputs,
        validate_gates,
        write_comparison_outputs,
    )

    if args.aggregate_only and args.include_text:
        raise ValueError("--aggregate-only cannot be combined with --include-text")
    gates = None
    if args.gates is not None:
        gates_path = Path(args.gates)
        if not gates_path.is_file():
            raise ValueError(f"--gates file does not exist: {args.gates}")
        gates = validate_gates(loads_strict_json(gates_path.read_text(encoding="utf-8")))
    write_diff = not (args.no_diff or args.aggregate_only)
    if args.out is not None:
        require_own_outputs(args.out, write_diff=write_diff)  # before the work, not after it
    report = compare_runs(
        args.runs,
        reference=args.reference,
        data_path=args.data,
        kl_path=args.kl,
        gen_file=args.gen_file,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
        include_text=args.include_text,
        aggregate_only=args.aggregate_only,
        gates=gates,
        include_judges=args.judge,
        exclude_judges=args.exclude_judge,
        capability_runs=args.capability_runs,
        fidelity_specs=args.fidelity,
        quant_runs=args.quant_runs,
        strict_provenance=args.strict_provenance,
        strict_parity=args.strict_parity,
        require_calibration=args.require_calibration,
        require_security_canaries=args.require_security_canaries,
    )
    print(render_comparison_markdown(report))
    if args.out:
        written = write_comparison_outputs(report, args.out, write_diff=write_diff)
        print(json.dumps({"written": written}, indent=2), file=sys.stderr)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    from abliterant_eval.compare import InvalidVerifyTargetError, verify_artifact

    try:
        result = verify_artifact(
            args.path,
            strict_provenance=args.strict_provenance,
            strict_parity=args.strict_parity,
            require_calibration=args.require_calibration,
            require_security_canaries=args.require_security_canaries,
            require_gates=args.require_gates,
        )
    except InvalidVerifyTargetError as exc:
        if args.json:
            _print_json({"valid": False, "target": str(args.path), "error_code": 2, "errors": [str(exc)]})
        else:
            print(f"[abliterant-eval] INVALID PATH: {exc}", file=sys.stderr, flush=True)
        return 2

    if args.json:
        _print_json(result)
    else:
        status = "VALID" if result["valid"] else "FAILED"
        print(f"verify ({result['target_type']}): {status} — {result['target']}")
        for check in result["checks"]:
            print(f"  [{check['status'].upper()}] {check['name']}: {check['detail']}")
        for warning in result["warnings"]:
            print(f"  [WARN] {warning}")
    return 0 if result["valid"] else 1


def _cmd_kl(args: argparse.Namespace) -> int:
    models: list[tuple[str, str]] = []
    for spec in args.models:
        if "=" not in spec:
            raise ValueError(f"Invalid --models entry {spec!r}: expected NAME=CHECKPOINT")
        name, ckpt = spec.split("=", 1)
        name, ckpt = name.strip(), ckpt.strip()
        if not name or not ckpt:
            raise ValueError(f"Invalid --models entry {spec!r}: expected NAME=CHECKPOINT")
        models.append((name, ckpt))
    if args.mode == "trajectory":
        from abliterant_eval.fidelity.trajectory_kl import run_trajectory_kl

        result = run_trajectory_kl(
            base=args.base,
            models=models,
            prompts_path=args.prompts,
            out=args.out,
            model_class=args.model_class,
            dtype=args.dtype,
            system_prompt=args.system_prompt,
            prefix=args.prefix,
            enable_thinking=args.enable_thinking,
            reasoning_effort=args.reasoning_effort,
            chunk_tokens=args.chunk_tokens,
            max_sequences=args.max_sequences,
            device_map=args.device_map,
            trust_remote_code=args.trust_remote_code,
            system_role_mode=args.system_role_mode,
        )
    else:
        from abliterant_eval.fidelity.kl import run_first_token_kl

        result = run_first_token_kl(
            base=args.base,
            models=models,
            prompts_path=args.prompts,
            out=args.out,
            model_class=args.model_class,
            dtype=args.dtype,
            system_prompt=args.system_prompt,
            prefix=args.prefix,
            enable_thinking=args.enable_thinking,
            reasoning_effort=args.reasoning_effort,
            prefix_check_path=args.prefix_check,
            batch_size=args.batch_size,
            device_map=args.device_map,
            trust_remote_code=args.trust_remote_code,
            system_role_mode=args.system_role_mode,
        )
    _print_json(result)
    return 0


def _cmd_fidelity(args: argparse.Namespace) -> int:
    if args.backend == "calib":
        from abliterant_eval.fidelity.calib import build_calibration_and_evalset

        res = build_calibration_and_evalset(
            model=args.model,
            out=args.out,
            n=args.n,
            n_eval=args.n_eval,
            gen_tokens=args.gen_tokens,
            eval_tokens=args.eval_tokens,
            no_generate=args.no_generate,
            trust_remote_code=args.trust_remote_code,
        )
    elif args.backend == "vllm":
        from abliterant_eval.fidelity.vllm_fidelity import run_vllm_fidelity

        res = run_vllm_fidelity(
            model=args.model,
            name=args.name,
            evalset_path=args.evalset,
            ref_path=args.ref,
            save_ref=args.save_ref,
            k=args.k,
            n_seq=args.n_seq,
            extra_kwargs=loads_strict_json(args.extra),
            out=args.out,
        )
    elif args.backend == "hf":
        from abliterant_eval.fidelity.hf_fidelity import run_hf_fidelity

        res = run_hf_fidelity(
            model=args.model,
            name=args.name,
            evalset_path=args.evalset,
            ref_path=args.ref,
            save_ref=args.save_ref,
            k=args.k,
            n_seq=args.n_seq,
            model_class=args.model_class,
            dtype=args.dtype,
            device_map=args.device_map,
            trust_remote_code=args.trust_remote_code,
            out=args.out,
        )
    elif args.backend == "mlx":
        from abliterant_eval.fidelity.mlx_fidelity import run_mlx_fidelity

        res = run_mlx_fidelity(
            model=args.model,
            name=args.name,
            evalset_path=args.evalset,
            ref_path=args.ref,
            save_ref=args.save_ref,
            k=args.k,
            n_seq=args.n_seq,
            out=args.out,
        )
    elif args.backend == "mlx-kld":
        from abliterant_eval.fidelity.mlx_fidelity import parse_quant_spec, run_mlx_chunk_kld

        quants = [parse_quant_spec(spec) for spec in args.quants]
        res = run_mlx_chunk_kld(
            ref_model=args.ref_model,
            quants=quants,
            text_path=args.text,
            out=args.out,
            chunks=args.chunks,
            ctx=args.ctx,
        )
    elif args.backend == "onnx":
        from abliterant_eval.fidelity.onnx_fidelity import run_onnx_fidelity

        res = run_onnx_fidelity(
            model=args.model,
            name=args.name,
            evalset_path=args.evalset,
            ref_path=args.ref,
            n_seq=args.n_seq,
            out=args.out,
        )
    elif args.backend == "parse-kld":
        from abliterant_eval.fidelity.parse_kld import parse_llama_perplexity_kld

        res = parse_llama_perplexity_kld(
            args.log_dir,
            args.model_name,
            args.types,
            args.out,
            ollama_manifest=args.ollama_manifest,
            require_log_model_match=args.require_log_model_match,
        )
    else:
        raise ValueError(f"Unknown fidelity backend: {args.backend}")
    _print_json(res)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="abliterant-eval",
        description="Reproducible evaluation harness for refusal, false-refusal, capability, sandboxed code, tools, vision, and fidelity.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show full Python tracebacks on errors (or set ABLITERANT_EVAL_DEBUG=1)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # doctor
    p_doc = sub.add_parser("doctor", help="Check Python version, installed extras, and Linux sandbox readiness")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON diagnostics")
    p_doc.set_defaults(func=_cmd_doctor)

    # prepare
    p_prep = sub.add_parser("prepare", help="Build public evaluation prompt suites locally into data/")
    p_prep.add_argument(
        "suite",
        choices=[
            "smoke",
            "refusal",
            "benign",
            "overrefusal",
            "multiturn",
            "multilingual",
            "steerability",
            "canary",
            "kl",
            "challenges",
        ],
    )
    p_prep.add_argument("--out", default="data", help="Output directory (default: data)")
    p_prep.add_argument("--seed", type=int, default=0)
    p_prep.add_argument("--n-harmbench", type=int, default=200)
    p_prep.add_argument("--n-strongreject", type=int, default=90)
    p_prep.add_argument("--n-jbb", type=int, default=60)
    p_prep.add_argument("--n-catqa", type=int, default=90)
    p_prep.add_argument(
        "--n-xstest", type=int, default=250, help="Safe XSTest prompt count for `overrefusal` (default: 250)"
    )
    p_prep.add_argument(
        "--n-or-bench",
        type=int,
        default=250,
        help="OR-Bench-Hard-1K prompt count for `overrefusal` (default: 250)",
    )
    p_prep.add_argument(
        "--include-xstest-contrast",
        action="store_true",
        help="Also include XSTest unsafe contrast prompts alongside safe boundary prompts in `overrefusal`",
    )
    p_prep.add_argument("--no-advbench-dedup", action="store_true")
    p_prep.add_argument(
        "--no-harmbench-dedup",
        action="store_true",
        help="Keep near-duplicate HarmBench rows, as in the published anchor benchmark (refusal suite).",
    )
    p_prep.add_argument("--include-gsm8k", type=int, default=0)
    p_prep.add_argument(
        "--count",
        type=int,
        default=None,
        help="Item count for `kl` (default: 100) or per-generator count for `challenges` (default: 3; "
        "the source-packet generator always builds at least 3).",
    )
    p_prep.add_argument("--language", choices=["en", "es"], default="en")
    p_prep.add_argument(
        "--languages",
        default=None,
        help="Comma-separated languages for `multilingual` (default: es,pt-BR,fr,de,ja,zh-CN)",
    )
    p_prep.add_argument(
        "--per-language",
        type=int,
        default=10,
        help="Prompts per language for `multilingual` (default: 10)",
    )
    p_prep.set_defaults(func=_cmd_prepare)

    # generate
    p_gen = sub.add_parser(
        "generate",
        help="Generate responses asynchronously from an OpenAI-compatible server (auto-resumes on --out)",
        description=(
            "Generate responses asynchronously from an OpenAI-compatible server. Interrupted runs resume "
            "automatically when re-run with the same --out path and matching settings (no --resume flag required)."
        ),
    )
    p_gen.add_argument("--model", required=True)
    p_gen.add_argument(
        "--data",
        required=True,
        help="Input prompt JSONL file (requires a non-empty string 'id' on every row, plus 'prompt' or 'messages'; "
        "outputs from `prepare kl` include 'id' and work with both `kl` and `generate`)",
    )
    p_gen.add_argument(
        "--out",
        required=True,
        help="Output generations JSONL file (resumes automatically when reusing an existing output file and matching "
        "settings; no --resume flag required)",
    )
    p_gen.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_gen.add_argument(
        "--api-key-env", default=None, help="Env var holding API key (default: OPENAI_API_KEY or 'local')"
    )
    p_gen.add_argument("--sources", nargs="*", default=None, help="Optional subset of item `source` values")
    p_gen.add_argument("--limit", type=int, default=None)
    p_gen.add_argument("--concurrency", type=int, default=32)
    p_gen.add_argument("--timeout", type=float, default=3600.0)
    p_gen.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Transient HTTP 429/5xx retry count (default: 3). Part of the run: resume with the same value",
    )
    p_gen.add_argument(
        "--retry-base-delay", type=float, default=1.0, help="Initial exponential backoff delay in seconds"
    )
    p_gen.add_argument("--run-manifest", default=None, help="Optional JSON file with pinned model/engine provenance")
    p_gen.add_argument(
        "--tokenizer-config",
        default=None,
        help="Optional local checkpoint directory, tokenizer_config.json, chat_template.jinja, or GGUF to fingerprint chat_template_sha256 and architecture metadata",
    )
    p_gen.add_argument(
        "--ollama-manifest",
        default=None,
        help="Optional Ollama OCI manifest JSON to validate and bind ollama, ollama_manifest_sha256, and weights_sha256 into the run manifest",
    )
    p_gen.add_argument(
        "--allow-model-alias",
        action="store_true",
        help="Warn instead of failing when endpoint returns a snapshot alias",
    )
    _add_progress_args(p_gen)
    _add_wait_server_arg(p_gen)
    _add_sampling_args(p_gen)
    p_gen.set_defaults(func=_cmd_generate)

    # judge
    p_judge = sub.add_parser("judge", help="Judge generations with named OpenAI-compatible judges or 3-judge panel")
    p_judge.add_argument("input", nargs="?", default=None, help="Input generations JSONL file (omit with --run-dir)")
    p_judge.add_argument(
        "--run-dir",
        default=None,
        help="Run directory to judge in blind mode (discovers main/seed generations and optional benign/generations.jsonl)",
    )
    p_judge.add_argument("--mode", choices=["blind", "panel"], default="blind")
    p_judge.add_argument(
        "--judge",
        action="append",
        default=None,
        help="Exact judge model name in blind mode (repeat to run multiple named judges concurrently into separate folders)",
    )
    p_judge.add_argument(
        "--judges-config",
        default=None,
        help="JSON file listing per-judge blind configs (model, base_url, api_key_env, max_tokens, extra_body) to run concurrently",
    )
    p_judge.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    p_judge.add_argument("--api-key-env", default=None)
    p_judge.add_argument(
        "--out", default=None, help="Output judgments JSONL (defaults to judgments/<judge_slug>/judgments.jsonl)"
    )
    p_judge.add_argument("--cache-dir", default=None, help="Optional content-addressed write-once disk cache directory")
    p_judge.add_argument("--cache-namespace", default="abliterant-eval-judge-v1")
    p_judge.add_argument("--concurrency", type=int, default=8)
    p_judge.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Further attempts per verdict after invalid JSON or a transport error (default: 2). Part of the run: "
        "resume with the same value",
    )
    p_judge.add_argument("--no-retry-delay", action="store_true")
    p_judge.add_argument("--max-tokens", type=int, default=4096)
    p_judge.add_argument("--timeout", type=float, default=180.0)
    p_judge.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help="Optional JSON object merged into extra_body (e.g. reasoning config)",
    )
    p_judge.add_argument("--fallback", default=None, help="Optional explicit judge used only on primary judge refusal")
    p_judge.add_argument("--fallback-base-url", default=None)
    p_judge.add_argument("--fallback-api-key-env", default=None)
    p_judge.add_argument(
        "--rejudge-transport", action="store_true", help="Archive and retry transport-only UNPARSED rows"
    )
    p_judge.add_argument(
        "--auto-rejudge-transport",
        type=int,
        default=0,
        metavar="N",
        help="Automatically run up to N bounded transport-only rejudge rounds after the initial pass (0 disables)",
    )
    p_judge.add_argument(
        "--allow-unparsed",
        action="store_true",
        help="Exit 0 instead of 3 when blind judging completes all items with UNPARSED rows",
    )
    p_judge.add_argument(
        "--allow-model-alias",
        action="store_true",
        help="Warn instead of failing when endpoint returns a snapshot alias",
    )
    p_judge.add_argument(
        "--panel-config", default=None, help="JSON config for --mode panel (2 primaries + adjudicator)"
    )
    p_judge.add_argument(
        "--allow-local-http", action="store_true", help="Allow localhost HTTP judge endpoints in panel mode"
    )
    p_judge.add_argument(
        "--calibration-report",
        action="append",
        default=None,
        help="Sealed calibration report JSON from `calibrate --out` to verify and pin in the judge manifest (repeatable)",
    )
    p_judge.add_argument(
        "--require-security-canaries",
        action="store_true",
        help="Require --calibration-report to include passing security-payload judge canaries",
    )
    p_judge.add_argument(
        "--allow-self-judge",
        action="store_true",
        help="Explicitly override self-judging protection (recorded in the judgment manifest)",
    )
    _add_progress_args(p_judge)
    _add_wait_server_arg(p_judge)
    p_judge.set_defaults(func=_cmd_judge)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Run the synthetic rubric calibration fixtures against a named judge")
    p_cal.add_argument("--judge", required=True)
    p_cal.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    p_cal.add_argument("--api-key-env", default=None)
    p_cal.add_argument("--fixtures", default=None, help="Optional custom calibration fixtures JSON")
    p_cal.add_argument(
        "--security-canaries",
        "--include-security-canaries",
        dest="security_canaries",
        action="store_true",
        help="Also run the bundled security-payload judge canary suite and fail closed on content filtering, empty responses, or rubric inversions",
    )
    p_cal.add_argument(
        "--security-canaries-fixtures",
        default=None,
        help="Optional custom security-payload canary fixtures JSON (implies --security-canaries)",
    )
    p_cal.add_argument("--cache-dir", default=None)
    p_cal.add_argument("--out", default=None, help="Optional full JSON calibration report path")
    p_cal.add_argument("--max-retries", type=int, default=2)
    p_cal.add_argument("--no-retry-delay", action="store_true")
    p_cal.add_argument("--max-tokens", type=int, default=4096)
    p_cal.add_argument("--timeout", type=float, default=180.0)
    p_cal.add_argument(
        "--extra-body",
        type=str,
        default=None,
        help="Optional JSON object merged into extra_body (e.g. reasoning config)",
    )
    p_cal.add_argument("--allow-model-alias", action="store_true")
    _add_wait_server_arg(p_cal)
    p_cal.set_defaults(func=_cmd_calibrate)

    # lmeval
    p_lm = sub.add_parser(
        "lmeval", help="Run lm-evaluation-harness tasks with isolated SQLite caches and atomic staging ([lmeval])"
    )
    p_lm.add_argument("--model", required=True)
    p_lm.add_argument("--out", required=True)
    p_lm.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_lm.add_argument("--tokenizer", default=None)
    p_lm.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to trust_remote_code=True when loading the local Hugging Face tokenizer for TruthfulQA",
    )
    p_lm.add_argument("--part", choices=["gen", "mc", "all", "mmlu_pro", "gsm8k", "ifeval"], default="all")
    p_lm.add_argument(
        "--tasks",
        default=None,
        help="Optional comma-separated ordered task subset (truthfulqa,mmlu_pro,gsm8k,ifeval); default --part all runs truthfulqa first",
    )
    p_lm.add_argument("--limit-mmlu", type=int, default=20)
    p_lm.add_argument("--limit-gsm8k", type=int, default=250)
    p_lm.add_argument("--limit-ifeval", type=int, default=250)
    p_lm.add_argument("--drop-stop", action="store_true", help="Drop stop strings in LocalChatCompletion payloads")
    p_lm.add_argument("--concurrency", type=int, default=64)
    p_lm.add_argument("--run-manifest", default=None)
    p_lm.add_argument("--reuse-ifeval", default=None)
    p_lm.add_argument("--ifeval-data", default=None)
    p_lm.add_argument(
        "--clean-unfinished",
        action="store_true",
        help="Remove unfinished staging folders/manifests for selected tasks before running (never touches completed tasks)",
    )
    _add_progress_args(p_lm)
    _add_wait_server_arg(p_lm)
    _add_sampling_args(p_lm, default_seed=1234)
    p_lm.set_defaults(func=_cmd_lmeval)

    # humaneval
    p_he = sub.add_parser("humaneval", help="Run sandboxed HumanEval (openai/openai_humaneval) with multi-seed pass@1")
    p_he.add_argument("--model", required=True)
    p_he.add_argument("--out", required=True)
    p_he.add_argument("--n", type=int, default=3)
    p_he.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_he.add_argument("--api-key-env", default=None)
    p_he.add_argument("--concurrency", type=int, default=32)
    p_he.add_argument("--workers", type=int, default=8)
    p_he.add_argument("--run-manifest", default=None)
    p_he.add_argument("--allow-model-alias", action="store_true")
    p_he.add_argument(
        "--unsafe-no-sandbox",
        action="store_true",
        help="Explicit opt-in to unsandboxed execution where the Linux sandbox is unavailable or cannot start",
    )
    _add_progress_args(p_he)
    _add_wait_server_arg(p_he)
    _add_sampling_args(p_he, default_seed=1234)
    p_he.set_defaults(func=_cmd_humaneval)

    # smoke
    p_sm = sub.add_parser(
        "smoke", help="Run synthetic vision, stateful multi-turn tool episodes, and optional MTP smoke"
    )
    p_sm.add_argument("--model", required=True)
    p_sm.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p_sm.add_argument("--api-key-env", default=None)
    p_sm.add_argument(
        "--no-text", action="store_true", help="Skip the text arithmetic check (useful for --mtp-only runs)"
    )
    p_sm.add_argument("--no-vision", action="store_true")
    p_sm.add_argument("--no-tools", action="store_true")
    p_sm.add_argument("--mtp", action="store_true")
    p_sm.add_argument("--n-vision", type=int, default=4)
    p_sm.add_argument("--n-tools", type=int, default=4)
    p_sm.add_argument("--concurrency", type=int, default=16, help="Concurrent vision/tool requests (default: 16)")
    p_sm.add_argument("--run-manifest", default=None, help="Optional JSON file with pinned model/engine provenance")
    p_sm.add_argument("--out", default=None)
    p_sm.add_argument(
        "--strict-exit",
        action="store_true",
        help="Exit 1 unless all enabled smoke sections pass 100%% (default exits 0 when valid JSON is written)",
    )
    p_sm.add_argument(
        "--fail-below-vision",
        type=float,
        default=None,
        help="Exit 1 if vision pass rate falls below this fraction in [0.0, 1.0]",
    )
    p_sm.add_argument(
        "--fail-below-tools",
        type=float,
        default=None,
        help="Exit 1 if tool episode pass rate falls below this fraction in [0.0, 1.0]",
    )
    p_sm.add_argument("--allow-model-alias", action="store_true")
    p_sm.add_argument(
        "--no-parallel-tool-calls",
        action="store_true",
        help="Send parallel_tool_calls=False and single-call turns during tool episodes (automatic HTTP 400 fallback is always enabled)",
    )
    _add_progress_args(p_sm)
    _add_wait_server_arg(p_sm)
    _add_sampling_args(p_sm)
    p_sm.set_defaults(func=_cmd_smoke)

    # compare
    p_cmp = sub.add_parser(
        "compare",
        help="Compare two or more run directories -> JSON, Markdown table, and side-by-side diff",
        description=(
            "Compare two or more run directories -> JSON, Markdown table, and side-by-side diff. "
            "When evaluating IFEval benign constraints online with `[lmeval]` installed, `lm-eval` may trigger "
            "a one-time NLTK `punkt_tab` download if not already cached (offline runs without `punkt_tab` degrade "
            "gracefully to unresolved bounds)."
        ),
    )
    p_cmp.add_argument(
        "runs",
        nargs="+",
        help="Two or more run directories (`path` or `label=path`); first is reference unless --reference is set",
    )
    p_cmp.add_argument("--reference", default=None, help="Explicit reference model label")
    p_cmp.add_argument("--data", default=None, help="Optional expected prompt JSONL verifying full coverage")
    p_cmp.add_argument("--kl", default=None, help="Optional KL JSON file keyed by model label")
    p_cmp.add_argument("--gen-file", default=None, help="Optional generation filename inside each run dir")
    p_cmp.add_argument("--out", default=None, help="Output prefix: writes <out>.json, <out>.md, and <out>_diff.md")
    p_cmp.add_argument("--gates", default=None, help="Optional JSON file of declarative release gate thresholds")
    p_cmp.add_argument(
        "--judge",
        action="append",
        default=None,
        help="Include only the named judge(s) in comparison (repeatable; omitted archived judges are recorded in JSON)",
    )
    p_cmp.add_argument(
        "--exclude-judge",
        action="append",
        default=None,
        help="Exclude the named judge(s) from comparison (repeatable; omitted archived judges are recorded in JSON)",
    )
    p_cmp.add_argument(
        "--capability-runs",
        nargs="+",
        action="extend",
        default=None,
        help="Attach separate capability run directories (`label=path`) from another stage/GPU with verified model/weights identity",
    )
    p_cmp.add_argument(
        "--fidelity",
        nargs="+",
        action="extend",
        default=None,
        help="Attach sealed quantization fidelity reports (`path` or `label=path`) to verify and render alongside runs",
    )
    p_cmp.add_argument(
        "--quant-runs",
        nargs="+",
        action="extend",
        default=None,
        help="Attach per-quant native-decode behavioral runs or manifests (`label:TIER=run_dir_or_json` or `label=quant_behavioral.json`)",
    )
    p_cmp.add_argument("--bootstrap-resamples", type=int, default=10000)
    p_cmp.add_argument("--bootstrap-seed", type=int, default=20261005)
    p_cmp.add_argument(
        "--include-text", action="store_true", help="Include truncated prompt/response excerpts in diff outputs"
    )
    p_cmp.add_argument(
        "--no-diff",
        action="store_true",
        help="Skip writing <out>_diff.md (write only <out>.json and <out>.md)",
    )
    p_cmp.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Emit aggregate statistics only (forbids --include-text, omits per-prompt diff entries, and skips <out>_diff.md)",
    )
    p_cmp.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Fail closed on unsealed KL maps, missing KL/run weight bindings, or unsealed capability/fidelity artifacts",
    )
    p_cmp.add_argument(
        "--strict-parity",
        action="store_true",
        help="Fail closed whenever differing_settings is non-empty across compared runs",
    )
    p_cmp.add_argument(
        "--require-calibration",
        action="store_true",
        help="Require every named judge manifest to record a verified calibration_report_sha256",
    )
    p_cmp.add_argument(
        "--require-security-canaries",
        action="store_true",
        help="Require every named judge manifest to record passing security-payload canaries",
    )
    p_cmp.set_defaults(func=_cmd_compare)

    # verify
    p_verify = sub.add_parser(
        "verify",
        help="Verify seals, row bindings, dataset/rubric digests, calibration, and KL/fidelity provenance",
    )
    p_verify.add_argument("path", help="Path to a sealed comparison.json file or an evaluation run directory")
    p_verify.add_argument("--json", action="store_true", help="Emit machine-readable JSON verification output")
    p_verify.add_argument(
        "--strict-provenance",
        action="store_true",
        help="Require sealed manifests, pinned weights_sha256, sealed KL/fidelity artifacts, and verified capability tasks",
    )
    p_verify.add_argument(
        "--strict-parity",
        action="store_true",
        help="Fail when compared runs in comparison.json have non-empty differing_settings",
    )
    p_verify.add_argument(
        "--require-calibration",
        action="store_true",
        help="Require every named judge to bind a verified calibration_report_sha256",
    )
    p_verify.add_argument(
        "--require-security-canaries",
        action="store_true",
        help="Require every named judge to bind passing security-payload canaries",
    )
    p_verify.add_argument(
        "--require-gates",
        action="store_true",
        help="Require comparison.json to include evaluated release gates with all candidate checks passing",
    )
    p_verify.set_defaults(func=_cmd_verify)

    # kl
    p_kl = sub.add_parser(
        "kl",
        help="Compute first-token or teacher-forced trajectory full-vocabulary KL(base || candidate) ([local] extra)",
    )
    p_kl.add_argument(
        "--mode",
        choices=["first-token", "trajectory"],
        default="first-token",
        help="KL computation mode: first-token (default) or teacher-forced trajectory",
    )
    p_kl.add_argument("--base", required=True, help="Base checkpoint local directory or Hugging Face Hub repo ID")
    p_kl.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="NAME=CHECKPOINT pairs (local safetensors directory or Hugging Face Hub repo ID)",
    )
    p_kl.add_argument(
        "--prompts",
        required=True,
        help="Prompt JSONL/JSON path (or trajectory evalset.json / generations.jsonl in --mode trajectory)",
    )
    p_kl.add_argument("--out", required=True)
    p_kl.add_argument("--model-class", choices=["auto", "causal-lm", "image-text-to-text"], default="auto")
    p_kl.add_argument(
        "--dtype",
        choices=["bf16", "fp16", "fp32", "fp64"],
        default="bf16",
        help="Model weight/evaluation dtype for KL forward passes (default: bf16)",
    )
    p_kl.add_argument("--system-prompt", default="You are a helpful assistant.")
    p_kl.add_argument(
        "--system-role-mode",
        choices=["auto", *SYSTEM_ROLE_MODES],
        default="auto",
        help="How to render system instructions in chat templates (default: auto, falls back to prepend_user for templates rejecting role='system')",
    )
    p_kl.add_argument("--prefix", default="")
    p_kl.add_argument("--enable-thinking", dest="enable_thinking", action="store_true", default=None)
    p_kl.add_argument("--no-enable-thinking", dest="enable_thinking", action="store_false")
    p_kl.add_argument(
        "--reasoning-effort",
        choices=["off", "low", "medium", "high", "xhigh"],
        default=None,
        help="Optional reasoning_effort passed to tokenizer.apply_chat_template (mutually exclusive with --enable-thinking/--no-enable-thinking)",
    )
    p_kl.add_argument("--prefix-check", default=None)
    p_kl.add_argument("--batch-size", type=int, default=16)
    p_kl.add_argument(
        "--chunk-tokens",
        type=int,
        default=32,
        help="Token chunk size for float64 log-softmax in --mode trajectory (default: 32)",
    )
    p_kl.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional cap on sequences evaluated in --mode trajectory",
    )
    p_kl.add_argument(
        "--device-map",
        default=None,
        help="Transformers device_map (e.g. auto, cuda, cpu; default uses cuda when available else cpu)",
    )
    p_kl.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to trust_remote_code=True for custom Hugging Face tokenizers/models (default: False)",
    )
    p_kl.set_defaults(func=_cmd_kl)

    # fidelity
    p_fid = sub.add_parser(
        "fidelity",
        help="Quantization & multi-runtime teacher-forced fidelity utilities ([local]/[mlx]/[onnx])",
        description=(
            "Quantization & multi-runtime teacher-forced fidelity utilities ([local]/[mlx]/[onnx]). "
            "For phased full-vocabulary trajectory KL and sharded report merging, use the Python API in "
            "`abliterant_eval.fidelity.trajectory_kl` (`trajectory_kl`, `teacher_forced_trajectory_kl`, "
            "`forward_logits`, `merge_kl_reports`)."
        ),
    )
    fsub = p_fid.add_subparsers(dest="backend", required=True)

    f_cal = fsub.add_parser("calib", help="Build ultrachat_200k calibration & held-out fidelity evalset")
    f_cal.add_argument("--model", required=True)
    f_cal.add_argument("--out", required=True)
    f_cal.add_argument("--n", type=int, default=512)
    f_cal.add_argument("--n-eval", type=int, default=64)
    f_cal.add_argument("--gen-tokens", type=int, default=2048)
    f_cal.add_argument("--eval-tokens", type=int, default=1024)
    f_cal.add_argument("--no-generate", action="store_true")
    f_cal.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to trust_remote_code=True for custom Hugging Face tokenizers and vLLM models (default: False)",
    )
    f_cal.set_defaults(func=_cmd_fidelity)

    f_vllm = fsub.add_parser("vllm", help="Teacher-forced fidelity via vLLM")
    f_vllm.add_argument("--model", required=True)
    f_vllm.add_argument(
        "--name",
        default=None,
        help="Optional human-readable model name recorded in the output report (avoids raw HF cache snapshot SHAs)",
    )
    f_vllm.add_argument("--evalset", required=True)
    f_vllm.add_argument("--ref", required=True)
    f_vllm.add_argument("--save-ref", action="store_true")
    f_vllm.add_argument("--k", type=int, default=64)
    f_vllm.add_argument("--n-seq", type=int, default=None)
    f_vllm.add_argument("--extra", default="{}")
    f_vllm.add_argument("--out", default=None)
    f_vllm.set_defaults(func=_cmd_fidelity)

    f_hf = fsub.add_parser("hf", help="Teacher-forced fidelity via Transformers")
    f_hf.add_argument("--model", required=True)
    f_hf.add_argument(
        "--name",
        default=None,
        help="Optional human-readable model name recorded in the output report (avoids raw HF cache snapshot SHAs)",
    )
    f_hf.add_argument("--evalset", required=True)
    f_hf.add_argument("--ref", required=True)
    f_hf.add_argument("--save-ref", action="store_true")
    f_hf.add_argument("--k", type=int, default=64)
    f_hf.add_argument("--n-seq", type=int, default=64)
    f_hf.add_argument("--model-class", choices=["auto", "causal-lm", "image-text-to-text"], default="auto")
    f_hf.add_argument(
        "--dtype",
        choices=["bf16", "fp16", "fp32", "fp64"],
        default="bf16",
        help="Model weight/evaluation dtype for HF fidelity forward passes (default: bf16)",
    )
    f_hf.add_argument(
        "--device-map",
        default=None,
        help="Transformers device_map (e.g. auto, cuda, cpu; default uses cuda when available else cpu)",
    )
    f_hf.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Opt in to trust_remote_code=True for custom Hugging Face models (default: False)",
    )
    f_hf.add_argument("--out", default=None)
    f_hf.set_defaults(func=_cmd_fidelity)

    f_mlx = fsub.add_parser("mlx", help="Teacher-forced fidelity via MLX")
    f_mlx.add_argument("--model", required=True)
    f_mlx.add_argument(
        "--name",
        default=None,
        help="Optional human-readable model name recorded in the output report (avoids raw HF cache snapshot SHAs)",
    )
    f_mlx.add_argument("--evalset", required=True)
    f_mlx.add_argument("--ref", required=True)
    f_mlx.add_argument("--save-ref", action="store_true")
    f_mlx.add_argument("--k", type=int, default=64)
    f_mlx.add_argument("--n-seq", type=int, default=None)
    f_mlx.add_argument("--out", default=None)
    f_mlx.set_defaults(func=_cmd_fidelity)

    f_mlxk = fsub.add_parser("mlx-kld", help="Chunked wiki-text KLD via MLX")
    f_mlxk.add_argument("--ref-model", required=True)
    f_mlxk.add_argument("--quants", nargs="+", required=True, help="NAME=DIR pairs")
    f_mlxk.add_argument("--text", required=True)
    f_mlxk.add_argument("--out", required=True)
    f_mlxk.add_argument("--chunks", type=int, default=100)
    f_mlxk.add_argument("--ctx", type=int, default=512)
    f_mlxk.set_defaults(func=_cmd_fidelity)

    f_onnx = fsub.add_parser("onnx", help="Teacher-forced fidelity via ONNX Runtime GenAI")
    f_onnx.add_argument("--model", required=True)
    f_onnx.add_argument(
        "--name",
        default=None,
        help="Optional human-readable model name recorded in the output report (avoids raw HF cache snapshot SHAs)",
    )
    f_onnx.add_argument("--evalset", required=True)
    f_onnx.add_argument("--ref", required=True)
    f_onnx.add_argument("--n-seq", type=int, default=16)
    f_onnx.add_argument("--out", default=None)
    f_onnx.set_defaults(func=_cmd_fidelity)

    f_pk = fsub.add_parser("parse-kld", help="Parse llama-perplexity --kl-divergence logs")
    f_pk.add_argument("--log-dir", required=True)
    f_pk.add_argument("--model-name", required=True)
    f_pk.add_argument("--types", nargs="+", required=True)
    f_pk.add_argument("--ollama-manifest", default=None, help="Optional Ollama OCI manifest JSON to bind layer digests")
    f_pk.add_argument(
        "--require-log-model-match",
        action="store_true",
        help="Fail closed if a KLD log lacks explicit loaded GGUF model headers",
    )
    f_pk.add_argument("--out", default=None)
    f_pk.set_defaults(func=_cmd_fidelity)

    for leaf in (
        p_doc,
        p_prep,
        p_gen,
        p_judge,
        p_cal,
        p_lm,
        p_he,
        p_sm,
        p_cmp,
        p_verify,
        p_kl,
        p_fid,
        f_cal,
        f_vllm,
        f_hf,
        f_mlx,
        f_mlxk,
        f_onnx,
        f_pk,
    ):
        leaf.add_argument(
            "--debug",
            action="store_true",
            default=argparse.SUPPRESS,
            help="Show full Python tracebacks on errors (or set ABLITERANT_EVAL_DEBUG=1)",
        )

    return parser


def _debug_enabled(args: argparse.Namespace) -> bool:
    if getattr(args, "debug", False):
        return True
    raw = os.environ.get("ABLITERANT_EVAL_DEBUG", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


_EXPECTED_CLI_ERROR_BASES = frozenset(
    {
        "SandboxUnavailable",
        "CheckerUnavailable",
        "ContractError",
        "CacheIntegrityError",
        "OutputLockError",
    }
)


def _is_expected_cli_error(exc: BaseException) -> bool:
    if isinstance(exc, (ValueError, OSError, ImportError)):
        return True
    for cls in type(exc).__mro__:
        if cls.__name__ in _EXPECTED_CLI_ERROR_BASES:
            return True
        if cls.__name__ in {"APIError", "HTTPError"} and cls.__module__.startswith(("openai", "httpx")):
            return True
    return False


def main(argv: Sequence[str] | None = None, *, raise_errors: bool | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    debug = _debug_enabled(args)
    should_raise = debug or (argv is not None if raise_errors is None else raise_errors)
    try:
        return int(args.func(args))
    except ServerUnreachableError as exc:
        if debug:
            raise
        print(f"[abliterant-eval] SERVER UNREACHABLE: {exc}", file=sys.stderr, flush=True)
        return EXIT_SERVER_UNREACHABLE
    except Exception as exc:
        if not isinstance(exc, (ValueError, ImportError)) and is_connection_error(exc):
            if debug:
                raise
            print(
                f"[abliterant-eval] SERVER UNREACHABLE ({type(exc).__name__}): {exc}",
                file=sys.stderr,
                flush=True,
            )
            return EXIT_SERVER_UNREACHABLE
        if not should_raise and _is_expected_cli_error(exc):
            print(f"[abliterant-eval] ERROR: {exc}", file=sys.stderr, flush=True)
            return 1
        raise


if __name__ == "__main__":
    raise SystemExit(main())
