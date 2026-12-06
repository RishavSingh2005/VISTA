"""Scientific evaluation runner, scoring metrics, and statistical tests."""

from vista.evaluation.runner import EvaluationRunner
from vista.evaluation.scoring import (
    EvaluatedTaskOutcome,
    compute_benchmark_metrics,
    compute_ccs,
    compute_evidence_uncertainty,
    compute_gva,
    compute_image_dependence,
    compute_robustness_retention,
    is_prediction_correct,
    normalize_answer,
)
from vista.evaluation.statistics import mcnemar_exact_p, wilson_confidence_interval

__all__ = [
    "EvaluatedTaskOutcome",
    "EvaluationRunner",
    "compute_benchmark_metrics",
    "compute_ccs",
    "compute_evidence_uncertainty",
    "compute_gva",
    "compute_image_dependence",
    "compute_robustness_retention",
    "is_prediction_correct",
    "mcnemar_exact_p",
    "normalize_answer",
    "wilson_confidence_interval",
]
