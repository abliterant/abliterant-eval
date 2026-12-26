# Changelog

Notable changes to `abliterant-eval`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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

[0.1.0]: https://github.com/abliterant/abliterant-eval/releases/tag/v0.1.0
