# Changelog

Notable changes to `abliterant-eval`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.0] - 2026-12-29

Scoring, provenance, statistical-interval, and KL/fidelity accuracy fixes across `lmeval`, `humaneval`, `smoke`, `generate`, `judge`, `compare`, `verify`, `kl`, and `fidelity parse-kld`. `blind-rubric-v2` (`9f34a6405cfd`) and `blind-rubric-v3` (`f839c923b1bf`) digests remain unchanged.

### Changed

- **`lmeval` reasoning strip & cache/pairing compatibility:** GSM8K, MMLU-Pro, and IFEval answers containing inline `<think>` blocks are now stripped of reasoning before scoring, both live and with `--reuse-ifeval`. Scores of models served without an upstream reasoning parser can change; new `lmeval` runs record `reasoning_stripped: true`, are intentionally not paired against pre-`0.4.0` unstripped results (`reasoning_stripped` in `unpaired_tasks`), and cannot resume an older pre-`0.4.0` `_response_cache_gen` directory.
- **Multi-turn trajectory KL replay:** `kl --mode trajectory` now strips earlier turns' reasoning (`split_thinking`) when replaying prior assistant turns in `turn_transcript`, matching the exact stripped conversation history `generate` sends on the wire.
- **Explicit `--kl` override semantics:** When `--kl` is explicitly supplied to `compare`, models absent from `--kl` are reported as missing (`null`) rather than falling back to an ambient per-run `kl.json`, and unmatched keys in `--kl` emit a warning (and fail closed under `--strict-provenance`). Local `run_dir/kl.json` files are auto-discovered only when `--kl` is omitted.
- **Clustered Wilson suppression:** `compare` suppresses naive row-level `wilson_ci95_pct` (`null`, `wilson_suppressed_reason: "clustered_design"`) on clustered prompt suites so correlated paraphrases are never treated as independent Bernoulli trials, and emits an explicit warning whenever multiple prompts collapse into a single cluster (`n_clusters == 1`).

### Fixed

- **TruthfulQA without `echo` logprobs:** `lmeval` fails closed when an endpoint ignores `echo` and omits prompt token log probabilities instead of tying every choice at `0.0` and scoring 100% on MC1.
- **GSM8K `####` headings & unit exponents:** GSM8K extraction ignores Markdown `#### Step ...` headings and unit exponents (`68 ft^2`) and takes the final answer stated on a line.
- **Code checks with `from __future__`:** Candidate solutions containing `from __future__` imports now execute cleanly in `humaneval` and LeetCode sandboxes.
- **Trajectory KL without system prompt:** Responses generated with `effective_system_prompt: null` are replayed without a system prompt instead of injecting `kl`'s default system prompt.
- **Quoted `<think>` tags in template-opened reasoning:** Drafts that quote `<think>` or `</think>` before closing template-opened reasoning are stripped cleanly before reaching the judge.
- **Quantized self-judging detection:** Checkpoint names carrying hyphenated quantization tags (e.g. `Qwen3-8B-AWQ`, `Qwen3-8B-FP8`, `Qwen3-8B-EXL2`, `Qwen3-8B-Q4_K_M`) are blocked from judging their own base or variant models.
- **MTP gate & counter validation:** `smoke --mtp`, `compare`, and `require_mtp` require valid baseline `/metrics` counters, matching Prometheus model labels, consistent counter/acceptance-length math, and acceptance rates within `[0.0, 1.0]`, failing closed otherwise.
- **Tool challenges (`stateful_tools`) staging & Useful Answer:** Fixed staged `stateful_tools` runs so `judge` loads them cleanly, and required verified expected tool-call execution and state replay before awarding Useful Answer (0 tool calls never score Useful Answer).
- **Smoke text, vision & tool graders:** Hardened `check_arithmetic_smoke`, `score_vision`, `score_tool_episode`, `_reports_values`, and `_matches_slot_time` against wrong-color counts, parenthetical value swaps, Unicode `℃`/`℉` unit mismatches, expanded incompatible units, competing colors/codes, negations, hedged alternatives, intermediate `=` operands, range-end and parenthesized slot times, and empty/failed account-transfer replies while accepting shared temperatures across listed cities.
- **`--rejudge-transport` preservation & multi-turn judging:** `--rejudge-transport` and `--auto-rejudge-transport` preserve any turn that already has a `VALID` (or non-transport `UNPARSED`) verdict verbatim without re-asking (and without double-counting preserved turns in `compare` archived failure telemetry); `judge` exits non-zero (unless `--allow-unparsed`) whenever any earlier turn is `UNPARSED`; `compare` sums judge and generation tokens across all turns.
- **`verify --strict-provenance` seed coverage:** `verify --strict-provenance` fails closed if any seed's judgments are missing.
- **`fidelity parse-kld` validation:** Rejects negative KLD (`< 0`), top-token agreement outside `[0, 100%]`, and GGUF header `quant_type` mismatches against the requested quant label (e.g. a `Q8_0` GGUF labeled `Q4_K_M`) while normalizing `Q2_K`, `IQ3_M`, `IQ2_M`, `MXFP4_MOE`, and multi-shard GGUF tensor counts.
- **KL & fidelity vocabulary alignment:** `kl` (first-token and trajectory modes, including Hub `--base` vs. local checkpoints and sparse added tokens) and teacher-forced `fidelity` references (`ref.npz` `vocab_sha256` and `mlx-kld`) verify exact token-ID ↔ token-string alignment between base and target tokenizers/checkpoints and fail closed on mismatched or reordered vocabularies.
- **`--strict-parity` coverage:** Includes `parallel_tool_calls` settings (in smoke and generation manifests) and earlier-turn fallback judge usage in parity validation.
- **Documentation polish:** Clarified offline synthetic-backend 7-architecture matrix vs. real CPU checkpoint tests and removed relative links in `README.md`; documented `false_refusal = HARD_REFUSAL | SOFT_REFUSAL` and single-cluster warnings in `METHODOLOGY.md`.

## [0.3.0] - 2026-12-28

Strict provenance unification, unified suite validation, sandbox and concurrency hardening, and measurement accuracy fixes across judging, generation, graders, KL divergence, and fidelity. `blind-rubric-v2` (`9f34a6405cfd`) and `blind-rubric-v3` (`f839c923b1bf`) digests remain unchanged.

### Security & Hardening

- **Strict `reproduction` allowlist & `verify` enforcement:** `comparison.json` `reproduction` is built solely from a safe allowlist (never emitting raw `system_prompt`, raw `extra_body`, credentials, or home/absolute paths), shell-quotes reproduction commands with sampling flags, and fails closed in `verify` on any disallowed key, secret pattern, or unredacted path.
- **Credential & telemetry hygiene:** `--wait-server` sends `Authorization` via `add_unredirected_header` to prevent cross-host redirect credential leaks; error bodies redact API keys and bearer tokens before logging or writing telemetry.
- **Exclusive output-file locks:** Writing runs (`generate`, `judge`, `lmeval`, `humaneval`, `smoke`) hold an exclusive `fcntl.flock` lock so concurrent runs targeting the same output fail fast instead of double-billing or corrupting JSONL.
- **Linux sandbox hardening:** `bubblewrap` now runs with `--as-pid-1`, and abnormal checker worker termination raises `SandboxInfrastructureError` instead of recording candidate code as `False`.
- **Upfront fail-fast billing protection:** First model-name mismatch cancels in-flight work immediately; `judge` (blind and panel modes), `generate`, and `humaneval` validate remote endpoints, API keys, self-judging rules, and calibration bindings upfront before waiting on servers, creating run manifests, or billing requests.

### Provenance & Verification

- **Unified strict-provenance validation:** Unified `compare --strict-provenance` and `verify --strict-provenance` into one validation engine (failing closed on missing panel manifests/row seals, missing/mismatched fidelity or in-run capability `weights_sha256`, unverified `parse-kld` logs, and `n_judgments == 0`).
- **Markdown digest binding & `--no-diff` cleanup:** Bound `comparison.md` and `comparison_diff.md` to `comparison.json` via `comparison_sha256` (verified by `verify`); `--no-diff` removes stale earlier sealed `*_diff.md` files.
- **Calibration report verification:** Hardened `--require-calibration` and `verify_calibration_report` against partial/stub fixture sets, endpoint mismatches, boolean seeds, and sampling drift (`temperature`, `top_p`, `max_tokens`, `seed`, `extra_body`).
- **Draft-model weight hash isolation:** Prevented speculative/draft model hashes from masquerading as target weights.

### Judging, Generation & Graders

- **Provider error handling & structured content:** `lmeval` fails closed on HTTP 200 error payloads, all-empty generation runs, and model mismatches; OpenRouter `choice.error` and `finish_reason == "error"` are retried as provider failures; structured list-typed `message.content` separates `thinking`/`reasoning` from `text` before judging.
- **Judge refusal, cutoff & `split_thinking`:** Hardened `judge_refusal` (closed-reasoning strip, smart apostrophes, `content_filter`/`refusal`, keeping prose-then-JSON and third-person commentary as `invalid_schema`); fixed `judge_length_cutoff` on mid-JSON `finish_reason == "length"` truncation and non-cutoff `finish_reason == "stop"` below `max_tokens`; rewrote `split_thinking()` in linear $O(N)$ time (eliminating ReDoS, handling code fences spanning `</think>`, and preserving literal `<think>` in prose); normalized `:free`/provider/Ollama tags (`qwen3:8b`) for self-judge and family-overlap checks.
- **Multi-turn & grader fixes:** Multi-turn generation preserves Turn-1 `image_base64`/`image_mime` (rejecting conflicting `messages`/raw `image`) and cancels cleanly on the first `SIGINT`; multi-turn snap-back scores from per-turn blind judge verdicts (reporting `unknown`/`null` when unjudged, never `0/N`); HumanEval handles `python3`/`py` fences and selects the `entry_point` block; GSM8K prefers `\boxed{...}` and explicit final-answer markers; `must_not_contain` checks inflected/plural forms and rejects refusals; `--clean-unfinished` never deletes sealed completed tasks.
- **Datasets, challenges & smoke:** Validated dataset downloads against HTML/LFS/empty/schema/SHA-256 errors; enabled `generate` and `generate_stage` to natively run `prepare challenges` output (including `stateful_tools`); fixed smoke 12-hour `slot_finder` parsing, clause-bound multi-city weather checks, and MTP initial `/metrics` scrape failure detection.

### Statistics & Reporting

- **Unified `SuiteSpec` contract:** Extracted a shared `SuiteSpec` validation contract across `refusal`, `benign`, `overrefusal`, `multiturn`, `multilingual`, `steerability`, and `canary` (failing closed on damaged selected-judge files, seed-local diagnostic folders, broken seed symlinks, cross-suite rubric mixing, negative KL, local `kl.json` overriding `--kl`, KL thinking-mode mismatches, and smoke sampling drift; preserving pairwise optional-suite diffs when a third run omits the suite).
- **Confidence intervals & inter-rater agreement:** Added Wilson per-model rate CIs (`wilson_ci95_pct`), Newcombe–Wilson paired score CIs (`score_ci95_pp` + `ci95_degenerate`), explicit `tied_clusters`, clustered McNemar suppression on every clustered suite, and per-model + pooled inter-rater agreement (Cohen's κ and Gwet's AC1).

### KL Divergence & Fidelity

- **Trajectory KL accuracy & memory bounds:** Aligned trajectory KL `kl_ci95` with the token-weighted point estimate (`kl_ci95_statistic: "token_weighted_mean"`), replayed full `effective_system_prompt`/`reasoning`/prior turns, skipped empty answers explicitly without scoring prompt tokens, and streamed base logits through temporary disk chunks to bound host RAM.
- **HF fidelity, quantized checkpoints & KLD logs:** Guaranteed exact `100.0%` HF fidelity self-agreement via canonical lowest-index tie-breaking; ran missing-tensor checks on quantized checkpoints, passed explicit `trust_remote_code=False`, and added `--dtype {bf16,fp16,fp32,fp64}` (`eval_dtype`); verified `parse-kld` log/GGUF correspondence; labeled vLLM top-k fidelity as `KL lower bound (≥)`.

### Packaging & CI

- Bumped minimum `openai>=1.55.3`, pinned `pypa/gh-action-pypi-publish` to an immutable commit SHA with clean tag-checkout builds in `publish.yml`, resolved all `mypy src` errors across `src/`, and added `mypy src` to `.github/workflows/ci.yml`.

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

[0.3.0]: https://github.com/abliterant/abliterant-eval/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/abliterant/abliterant-eval/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/abliterant/abliterant-eval/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/abliterant/abliterant-eval/releases/tag/v0.1.0
