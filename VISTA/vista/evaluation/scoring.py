"""Scientific scoring metrics for VISTA."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from vista.evaluation.statistics import mcnemar_exact_p, wilson_confidence_interval
from vista.models.base import ModelStructuredResponse


class EvaluatedTaskOutcome(BaseModel):
    """Normalized evaluation record used by scoring functions."""

    task_id: str
    model_name: str
    category: str
    difficulty: str
    condition: str = "clean"
    ground_truth: Any
    expected_answerable: bool = True
    parsed_response: ModelStructuredResponse | None = None
    error_status: str | None = None
    correct: bool = False


class CounterfactualOutcome(BaseModel):
    """Paired evaluation outcome for a CounterfactualPair."""

    pair_id: str
    experiment_type: str  # "invariance" or "equivariance"
    original_correct: bool
    modified_correct: bool
    original_answer: str
    modified_answer: str
    expected_answer_changed: bool
    model_answer_changed: bool


def normalize_answer(value: Any) -> str:
    """Normalize answers for fair deterministic comparison."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value).strip().lower()
    # Extract object_id if model formatted as "P1 (pallet_01)"
    id_match = re.search(
        r"\b((?:pallet|forklift|worker|box|rack|shelf|safety_zone|walkway|obstacle)_\d+)\b",
        text,
    )
    if id_match:
        return id_match.group(1)
    if text in {"yes", "true"}:
        return "true"
    if text in {"no", "false"}:
        return "false"
    return text


def is_prediction_correct(
    parsed: ModelStructuredResponse | None,
    ground_truth: Any,
    expected_answerable: bool,
) -> bool:
    """Determine if a parsed model response matches ground truth and answerability."""
    if parsed is None:
        return False
    if not expected_answerable:
        return parsed.answerable is False
    if not parsed.answerable:
        return False
    return normalize_answer(parsed.answer) == normalize_answer(ground_truth)


def compute_gva(outcomes: list[EvaluatedTaskOutcome]) -> dict[str, Any]:
    """Compute Grounded Visual Accuracy (GVA) over valid evaluated tasks."""
    valid = [o for o in outcomes if o.error_status is None]
    total = len(valid)
    correct = sum(1 for o in valid if o.correct)
    acc = round(correct / total, 4) if total > 0 else 0.0
    ci_low, ci_high = wilson_confidence_interval(correct, total)
    return {
        "gva": acc,
        "correct": correct,
        "total_valid": total,
        "total_errors": len(outcomes) - total,
        "ci_95": [ci_low, ci_high],
    }


def compute_ccs(pair_outcomes: list[CounterfactualOutcome]) -> dict[str, Any]:
    """Compute Counterfactual Consistency Score keeping invariance and equivariance separate."""
    inv = [p for p in pair_outcomes if p.experiment_type == "invariance"]
    eq = [p for p in pair_outcomes if p.experiment_type == "equivariance"]

    inv_preserved = sum(1 for p in inv if not p.model_answer_changed)
    inv_rate = round(inv_preserved / len(inv), 4) if inv else 0.0

    eq_updated = sum(1 for p in eq if p.model_answer_changed)
    eq_sensitivity = round(eq_updated / len(eq), 4) if eq else 0.0
    eq_both_correct = sum(
        1 for p in eq if p.original_correct and p.modified_correct
    )
    eq_both_rate = round(eq_both_correct / len(eq), 4) if eq else 0.0

    # Paired McNemar on equivariance: original_correct vs modified_correct
    orig_only = sum(1 for p in eq if p.original_correct and not p.modified_correct)
    mod_only = sum(1 for p in eq if not p.original_correct and p.modified_correct)

    return {
        "invariance": {
            "total_pairs": len(inv),
            "answer_preserved_count": inv_preserved,
            "invariance_rate": inv_rate,
        },
        "equivariance": {
            "total_pairs": len(eq),
            "answer_updated_count": eq_updated,
            "change_sensitivity": eq_sensitivity,
            "both_correct_rate": eq_both_rate,
            "mcnemar_p_value": mcnemar_exact_p(orig_only, mod_only),
        },
    }


def compute_robustness_retention(
    clean_gva: float,
    robustness_outcomes: list[EvaluatedTaskOutcome],
) -> dict[str, dict[str, Any]]:
    """Compute accuracy and retention ratio per transformation condition."""
    by_cond: dict[str, list[EvaluatedTaskOutcome]] = {}
    for o in robustness_outcomes:
        by_cond.setdefault(o.condition, []).append(o)

    report: dict[str, dict[str, Any]] = {}
    for cond, items in sorted(by_cond.items()):
        gva_info = compute_gva(items)
        acc = gva_info["gva"]
        retention = round(acc / clean_gva, 4) if clean_gva > 0.0 else 0.0
        report[cond] = {
            **gva_info,
            "retention_ratio": retention,
        }
    return report


def compute_evidence_uncertainty(outcomes: list[EvaluatedTaskOutcome]) -> dict[str, Any]:
    """Measure answerability classification, abstention rates, and unsupported claims."""
    valid = [o for o in outcomes if o.error_status is None and o.parsed_response is not None]
    unans = [o for o in valid if not o.expected_answerable]
    ans = [o for o in valid if o.expected_answerable]

    correct_abstentions = sum(1 for o in unans if not o.parsed_response.answerable)
    unsupported_claims = sum(1 for o in unans if o.parsed_response.answerable)
    incorrect_abstentions = sum(1 for o in ans if not o.parsed_response.answerable)
    ans_correct = sum(
        1 for o in valid if o.parsed_response.answerable == o.expected_answerable
    )

    return {
        "total_valid": len(valid),
        "unanswerable_total": len(unans),
        "answerable_total": len(ans),
        "correct_abstention_rate": round(correct_abstentions / len(unans), 4) if unans else 0.0,
        "unsupported_claim_rate": round(unsupported_claims / len(unans), 4) if unans else 0.0,
        "incorrect_abstention_rate": round(incorrect_abstentions / len(ans), 4) if ans else 0.0,
        "answerability_accuracy": round(ans_correct / len(valid), 4) if valid else 0.0,
    }


def compute_image_dependence(
    with_image_outcomes: list[EvaluatedTaskOutcome],
    text_only_outcomes: list[EvaluatedTaskOutcome],
) -> dict[str, Any]:
    """Compare accuracy with images vs. question-only to detect language shortcuts."""
    img_gva = compute_gva(with_image_outcomes)["gva"]
    txt_gva = compute_gva(text_only_outcomes)["gva"]
    return {
        "with_image_gva": img_gva,
        "text_only_gva": txt_gva,
        "visual_gain": round(img_gva - txt_gva, 4),
    }


def compute_benchmark_metrics(
    clean_outcomes: list[EvaluatedTaskOutcome],
    pair_outcomes: list[CounterfactualOutcome],
    robustness_outcomes: list[EvaluatedTaskOutcome],
    text_only_outcomes: list[EvaluatedTaskOutcome],
) -> dict[str, Any]:
    """Aggregate all VISTA scientific metrics into a structured dictionary."""
    clean_summary = compute_gva(clean_outcomes)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({o.category for o in clean_outcomes}):
        by_category[cat] = compute_gva([o for o in clean_outcomes if o.category == cat])

    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff in sorted({o.difficulty for o in clean_outcomes}):
        by_difficulty[diff] = compute_gva([o for o in clean_outcomes if o.difficulty == diff])

    return {
        "clean_gva": clean_summary,
        "by_category": by_category,
        "by_difficulty": by_difficulty,
        "counterfactual_ccs": compute_ccs(pair_outcomes),
        "robustness": compute_robustness_retention(clean_summary["gva"], robustness_outcomes),
        "evidence_uncertainty": compute_evidence_uncertainty(clean_outcomes),
        "image_dependence": compute_image_dependence(clean_outcomes, text_only_outcomes),
    }
