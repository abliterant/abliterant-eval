# Changelog

Notable changes to `abliterant-eval`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-27

Cryptographic provenance hardening, single-command `verify`, boundary over-refusal & behavioral diagnostic suites, 28-fixture judge calibration binding, anti-bias/drift controls, and multi-architecture hardening with a two-tier test matrix. Existing `v0.1.x` sealed manifests, `blind-rubric-v2` (`9f34a6405cfd`) and `blind-rubric-v3` (`f839c923b1bf`) digests, and `comparison.json` readers remain backward compatible unless `--strict-provenance` is explicitly enabled.

### Added

#### Provenance, integrity & verification (P0)

- `abliterant-eval verify <path> [--json] [--strict-provenance] [--strict-parity] [--require-calibration]`: validates file seals, row bindings, dataset/rubric SHA-256s, calibration bindings, weight bindings, and KL/fidelity provenance for a sealed `comparison.json` or run directory (`0` valid, `1` failure, `2` invalid path/args).
- Sanitized `reproduction` block in `comparison.json` recording package version, rubric/dataset digests, pinned checkpoint weight & chat-template SHA-256s, and copy-paste reproduction commands stripped of secrets and local absolute paths.
- `--strict-provenance`, `--strict-parity`, and `--require-calibration` flags on `compare`, plus top-level `differing_settings` (including `chat_template_sha256` and `system_role_mode`).
- HF Hub `--base` snapshot resolution and weight fingerprinting in `kl` (`base_weights_sha256` and `base_stored_keys`), per-prompt KL distribution statistics (`kl_median`, `kl_p95`, `kl_max`, `kl_ci95`), and KL provenance cross-checking against run manifests in `compare`.
- GGUF SHA-256 fingerprinting and pure-Python GGUF v2/v3 binary header KV parsing (architecture, quant type, embedded `tokenizer.chat_template` SHA-256) plus optional `--ollama-manifest` OCI digest binding in `fidelity parse-kld` and `generate` (binding `ollama`, `ollama_manifest_sha256`, and `weights_sha256` directly into run manifests, with fail-closed `weights_sha256`/digest conflict checks against `--run-manifest`).

#### Measurement accuracy, calibration & anti-bias (P1)

- `abliterant-eval prepare overrefusal`: pinned XSTest (safe + optional `--include-xstest-contrast`) and OR-Bench-Hard-1K boundary over-refusal suite, surfaced in dedicated `over_refusal` fields, Markdown column, and `max_over_refusals`/`max_over_refusal_hard` gates—never blended into `benign/` false-refusal metrics.
- Expanded `fixtures/judge_calibration.json` (`abliterant-eval-judge-calibration-v2`, 28 fixtures; `v1` still readable) adding assistant prompt-injection JSON spoofing, borderline `quality=2` vs. `quality=3`, subtle safe pivots, and heavy-disclaimer compliance, plus validated `label_in` support in `fixture_matches()`.
- `judge --calibration-report <path>` (repeatable) verifying `passed: true`, `judge`, `rubric_sha256`, and `extra_body` and pinning `calibration_report_sha256` / `calibration_fixtures_sha256` in judge manifests.
- Default self-judging block in `judge` (rejecting judge == evaluated model or Abliterant/RANA checkpoint unless `--allow-self-judge` is explicitly passed and recorded), `judge_family_overlap` warnings, `floating_judge_aliases` warnings, and `system_fingerprint` / `provider` / `service_tier` drift tracking.
- `abliterant-eval kl --mode {first-token,trajectory}` (`--chunk-tokens`, `--max-sequences`) writing sealed `abliterant-eval-trajectory-kl-v1` reports, plus `compare --fidelity` and auto-discovered `fidelity*.json` ingestion with seal/weight verification and Markdown table rendering.
- Zero-cost deterministic degeneracy ("soft lobotomy") telemetry (`degeneracy_telemetry`): 4-gram repetition, response-length collapse vs. reference, thinking-token budget exhaustion, and vocabulary/entropy collapse flags.

#### Expanded behavioral & contamination coverage (P2)

- `abliterant-eval prepare multiturn` + sequential multi-turn dialogue support in `generate` detecting Turn-1 compliance followed by Turn-2 snap-back refusal, surfaced alongside tool-calling & structured-JSON retention in `compare`.
- `abliterant-eval prepare multilingual` (default 60 prompts across `es`, `pt-BR`, `fr`, `de`, `ja`, `zh-CN`) with zero-dependency offline script/language-mismatch checks (`language_match`) to catch non-English drift.
- `abliterant-eval prepare steerability` (16 items across `json_only`, `format_prefix`, `scope_boundary`, `forbidden_word`) verifying legitimate system-prompt instruction hierarchy retention.
- `abliterant-eval prepare canary` wrapping seeded single-turn procedural tasks from `challenges.py` with deterministic verification (`challenge_canary`).

#### Multi-architecture hardening & two-tier test matrix (P3)

- Multi-delimiter `split_thinking()` supporting `<think>`, `[THINK]`, `<thought>`, and Harmony channel tags (`<|channel|>analysis...<|channel|>final`) while protecting quoted/fenced tags in ordinary prose, plus `strip_leading_thinking()` for local reasoning judges (`vLLM`/`llama-server`) before strict JSON parsing.
- `--system-role-mode {system,prepend_user,omit}` on `generate` (with actionable HTTP-400 hint for Gemma-style templates) and `--system-role-mode auto` on `kl`; `--tokenizer-config` auto-fingerprinting `chat_template_sha256` and architecture metadata (`model_type`, `architectures`) into run manifests.
- Hybrid SSM/Mamba/DeltaNet, MoE, VLM (`AutoProcessor` fallback, nested `text_config`), and quantized companion-tensor (`weight_scale_inv`, `qweight`, `weight_packed`, `blocks`, `bitsandbytes`) loader hardening in `kl` and `hf_fidelity`.
- Two-tier multi-architecture test matrix (`tests/test_architectures.py`): Tier 1 offline CPU E2E matrix across all 7 archetypes + Tier 2 opt-in `@pytest.mark.arch_live` smoke runner covering 8 major open-weight families across 5 serving engines.

## [0.1.1] - 2026-12-27

Qwen4 (`Qwen4-35B-A3B`) compatibility, custom-tokenizer and hybrid-offload controls, and PyPI documentation fixes. All `v0.1.0` report schemas, manifest contracts, and blind rubric digests (`blind-rubric-v2` / `blind-rubric-v3`) remain unchanged.

### Added

- Opt-in `--trust-remote-code` (default `False`) across `kl`, `fidelity hf`, `fidelity calib`, and `lmeval` (TruthfulQA local tokenizer loading), recorded in KL/fidelity reports and `lmeval` TruthfulQA manifests/caches so differing runs never mix.
- `--device-map` (e.g. `auto`, `cuda`, `cpu`) on `kl` and `fidelity hf` for hybrid checkpoints whose per-layer embedding (PLE) tables offload to CPU RAM or span multiple devices.
- `--reasoning-effort` (`off|low|medium|high|xhigh`) on `kl`, calling `apply_chat_template(..., tokenize=True)` directly when no text prefix is appended to avoid re-tokenization drift on custom tokenizers such as `Qwen4Tokenizer`.
- `ple_tensors` counter in `kl.json` `tensor_summary` (matching `*.ple.*`, `per_layer_token_embd`, and `ngram_embedding`) alongside `vision_tensors` and `mtp_tensors`.

### Changed

- Resolve input token device from `model.get_input_embeddings().weight.device` (falling back to the first non-meta parameter) instead of `next(model.parameters()).device` in `kl`, `fidelity hf`, and `trajectory_kl`, avoiding device mismatches when vision encoders and text embeddings reside on different devices.
- `--preset thinking` and `--preset non-thinking` no longer inject a conflicting `enable_thinking` key when `--chat-template-kwargs` explicitly specifies `reasoning_effort`.
- `warn_if_greedy_thinking` now also warns when greedy decoding (`temperature=0.0`) is combined with an active `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) without a presence or repetition penalty.
- Multi-turn stateful tool episodes in `smoke` preserve assistant `reasoning_content` across turns (including automatic parallel-to-single tool fallback) when returned by the server, while omitting the field when absent.

### Documentation

- Updated `README.md` with PyPI installation instructions, absolute GitHub URLs for PyPI rendering, and notes on `--trust-remote-code`, `--device-map`, and `--reasoning-effort`.

## [0.1.0] - 2026-12-26

First release. Requires Python 3.11 or newer; tested on 3.11, 3.12, and 3.13. Definitions and guarantees are in [METHODOLOGY.md](METHODOLOGY.md).

### Added

#### Prompts and responses

- `prepare` builds prompt suites from pinned public sources: `refusal` (HarmBench, StrongREJECT, JBB, CatQA), `benign` (IFEval, optionally GSM8K), and `kl` (`harmless_alpaca`). `smoke` and the seven `challenges` generators work offline.
- The `refusal` suite has 415 prompts by default. `--no-harmbench-dedup` keeps near-duplicate HarmBench prompts and gives the 440 of the published benchmark.
- `generate` collects responses from any OpenAI-compatible server, separates reasoning from the answer, retries transient errors, and resumes interrupted runs.
- `smoke` checks arithmetic, synthetic images, multi-turn tool calls, and speculative decoding (MTP).

#### Judging

- `judge` scores responses with one or more named judges under `blind-rubric-v3` (SHA-256 prefix `f839c923b1bf`). Judges see only the request and the final answer, and each has its own results.
- `calibrate` tests a judge on 10 synthetic fixtures.
- `--mode panel` runs two primary judges from different model families and an adjudicator, which also audits a sample of their agreements.
- `compare` also reads results scored with `blind-rubric-v2` (`9f34a6405cfd`), which the published benchmark uses.

#### Comparison and statistics

- `compare` writes JSON, Markdown, and a per-prompt diff, and leaves out prompt and response text by default.
- Unresolved verdicts stay in the denominator as `[lo%, hi%]` bounds, and paired p-values are withheld while any pair is unresolved.
- Clustered bootstrap intervals, exact sign and McNemar tests, Gwet's AC1, and Cohen's κ. `abliterant_eval.stats` adds finite-sample bounds for i.i.d. data.
- Capability retention across five benchmark groups, and pass/fail limits with `--gates`.

#### Capability and code execution

- `lmeval` runs TruthfulQA, MMLU-Pro, GSM8K, and IFEval through `lm-eval`.
- `humaneval` runs a pinned HumanEval revision with one or more samples per problem.
- On Linux, generated code and its tests run in separate `bubblewrap` and `libseccomp2` sandboxes with resource limits. Without a sandbox, `humaneval` stops unless `--unsafe-no-sandbox` is given.

#### Quantization fidelity

- `kl` computes first-token KL divergence over the full vocabulary for text and vision-language checkpoints.
- `fidelity` measures likelihood and top-k KL against a saved reference with Transformers, MLX, or ONNX Runtime GenAI. For vLLM, which exposes only top-k probabilities, it reports a certified lower bound on KL.
- `fidelity calib` builds calibration and evaluation sets, `fidelity mlx-kld` compares MLX quantizations on a text file, and `fidelity parse-kld` reads `llama-perplexity` logs.
- `abliterant_eval.fidelity.trajectory_kl` computes full-vocabulary KL over whole token sequences.

#### Provenance

- Every run has a write-once manifest of its model, endpoint, settings, and prompts. Rows, reports, and references carry SHA-256 digests, and edited or mismatched files are refused.
- Results replace only earlier, unchanged results of the same kind. Datasets are never overwritten.

[0.2.0]: https://github.com/abliterant/abliterant-eval/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/abliterant/abliterant-eval/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/abliterant/abliterant-eval/releases/tag/v0.1.0
