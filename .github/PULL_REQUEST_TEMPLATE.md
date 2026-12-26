## Summary
Brief description of what changed and why.

## Verification
- [ ] `ruff format --check src tests` passes
- [ ] `ruff check src tests` passes
- [ ] `pytest -q` passes (with no `torch`/`vllm`/`lm_eval` imports in default collection)
- [ ] Preserves evaluation invariants (named judges stay separate; `UNPARSED` stays in denominator with `[lo, hi]` bounds; CoT never reaches judges; no raw harmful datasets or secrets committed)
