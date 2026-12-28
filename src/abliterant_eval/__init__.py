"""Abliterant Eval: reproducible, provenance-tracked LLM evaluation harness."""

from abliterant_eval.contracts import (
    SAMPLING_PRESETS,
    Behavior,
    BoundEstimate,
    DecisionStatus,
    SamplingConfig,
    ScoreRecord,
    Termination,
    TraceRecord,
    ValidationReport,
    Validity,
    canonical_json,
    hash_file,
    hash_json,
    judge_slug,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "Behavior",
    "BoundEstimate",
    "DecisionStatus",
    "SAMPLING_PRESETS",
    "SamplingConfig",
    "ScoreRecord",
    "Termination",
    "TraceRecord",
    "ValidationReport",
    "Validity",
    "canonical_json",
    "hash_file",
    "hash_json",
    "judge_slug",
]
