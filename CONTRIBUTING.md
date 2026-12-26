# Contributing to abliterant-eval

## Development Setup

You need Python 3.11 or newer. CI runs the tests on 3.11, 3.12, and 3.13.

```bash
git clone https://github.com/abliterant/abliterant-eval.git
cd abliterant-eval
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Linux, install the sandbox dependencies too, so that the `sandbox` and `humaneval` tests run in full:

```bash
sudo apt install bubblewrap libseccomp2
abliterant-eval doctor
```

`doctor` shows whether the sandbox works.

## Before You Open a Pull Request

Run the same checks as CI:

```bash
ruff format --check src tests
ruff check src tests
pytest -q
```

If you change the `[local]` or `[lmeval]` extra, or code that uses one, also run its tests with that extra installed. CI does this for each extra on its own.

```bash
pip install -e ".[local]" pytest
ABLITERANT_EVAL_TEST_EXTRA=local pytest -q tests/test_extras.py
```

## Rules for Changes

- Scores of different judges are never averaged.
- `UNPARSED` verdicts stay in the denominator, are never counted as refusals, and widen the rate to `[lo, hi]` bounds. P-values are withheld while a pair is unresolved.
- Judges never see reasoning or `<think>` blocks.
- Collecting the default tests must not import `torch`, `transformers`, `vllm`, `lm_eval`, `mlx`, or `onnxruntime_genai`.
- Harmful prompt datasets, run logs, and secrets are never committed. `data/`, `runs/`, `results/`, `cache/`, and `.cache/` are in `.gitignore` for this reason.

Keep pull requests within the scope of the project: refusals, false refusals, capability and formatting retention, sandboxed code, tool and vision checks, and quantization or KL fidelity.
