# Changelog

Notable changes to `abliterant-eval`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.1.1]: https://github.com/abliterant/abliterant-eval/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/abliterant/abliterant-eval/releases/tag/v0.1.0
