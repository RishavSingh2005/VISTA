"""Tests for model JSON parsing, scoring metrics, statistics, and evaluation runner."""

from __future__ import annotations

from pathlib import Path

from vista.evaluation.runner import EvaluationRunner
from vista.evaluation.scoring import (
    CounterfactualOutcome,
    EvaluatedTaskOutcome,
    compute_ccs,
    compute_evidence_uncertainty,
    compute_gva,
    compute_image_dependence,
    compute_robustness_retention,
    is_prediction_correct,
)
from vista.evaluation.statistics import mcnemar_exact_p, wilson_confidence_interval
from vista.models.base import ModelStructuredResponse, parse_model_json
from vista.models.local import MockVisionModel
from vista.scene.generator import WarehouseSceneGenerator
from vista.scene.objects import ComplexityLevel, WarehouseLayout
from vista.scene.renderer import WarehouseRenderer
from vista.storage.database import VistaDatabase
from vista.tasks.factory import VisualTaskFactory
from vista.validation.auditor import BenchmarkQualityAuditor


def test_parse_model_json_handles_valid_fenced_and_malformed() -> None:
    parsed, err = parse_model_json('```json\n{"answer": "pallet_01", "answerable": true, "evidence": ["pallet_01"]}\n```')
    assert err is None
    assert parsed is not None
    assert parsed.answer == "pallet_01"

    bad_parsed, bad_err = parse_model_json("{not valid json")
    assert bad_parsed is None
    assert bad_err == "invalid_json"

    empty_parsed, empty_err = parse_model_json("   ")
    assert empty_parsed is None
    assert empty_err == "empty_response"


def test_scoring_metrics_and_zero_denominators() -> None:
    assert compute_gva([])["gva"] == 0.0
    assert wilson_confidence_interval(0, 0) == (0.0, 0.0)
    assert mcnemar_exact_p(0, 0) is None

    outcomes = [
        EvaluatedTaskOutcome(
            task_id="t1",
            model_name="m",
            category="object_and_attribute",
            difficulty="easy",
            ground_truth=3,
            expected_answerable=True,
            parsed_response=ModelStructuredResponse(answer=3, answerable=True),
            correct=True,
        ),
        EvaluatedTaskOutcome(
            task_id="t2",
            model_name="m",
            category="visibility_and_uncertainty",
            difficulty="hard",
            ground_truth="insufficient_evidence",
            expected_answerable=False,
            parsed_response=ModelStructuredResponse(answer="4", answerable=True),
            correct=False,
        ),
    ]
    gva = compute_gva(outcomes)
    assert gva["gva"] == 0.5

    ev = compute_evidence_uncertainty(outcomes)
    assert ev["unsupported_claim_rate"] == 1.0
    assert ev["correct_abstention_rate"] == 0.0

    ccs = compute_ccs(
        [
            CounterfactualOutcome(
                pair_id="p1",
                experiment_type="invariance",
                original_correct=True,
                modified_correct=True,
                original_answer="pallet_01",
                modified_answer="pallet_01",
                expected_answer_changed=False,
                model_answer_changed=False,
            ),
            CounterfactualOutcome(
                pair_id="p2",
                experiment_type="equivariance",
                original_correct=True,
                modified_correct=False,
                original_answer="left",
                modified_answer="left",
                expected_answer_changed=True,
                model_answer_changed=False,
            ),
        ]
    )
    assert ccs["invariance"]["invariance_rate"] == 1.0
    assert ccs["equivariance"]["change_sensitivity"] == 0.0

    rob = compute_robustness_retention(0.5, [outcomes[0].model_copy(update={"condition": "rob_gaussian_blur"})])
    assert rob["rob_gaussian_blur"]["retention_ratio"] == 2.0

    dep = compute_image_dependence(outcomes, [outcomes[1]])
    assert dep["visual_gain"] == 0.5


def test_prediction_normalization_and_end_to_end_mock_runner(tmp_path: Path) -> None:
    resp = ModelStructuredResponse(answer="P1 (pallet_01)", answerable=True)
    assert is_prediction_correct(resp, "pallet_01", True) is True

    scene = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.LOW
    )
    img = WarehouseRenderer().render(scene)
    tasks = VisualTaskFactory().generate_tasks(scene)
    valid = BenchmarkQualityAuditor().audit_batch(tasks, {scene.scene_id: scene}).valid_tasks

    db = VistaDatabase(tmp_path / "test_vista.db")
    runner = EvaluationRunner(MockVisionModel(), db=db)
    summary = runner.run_suite(
        tasks=valid[:3],
        images_by_scene_id={scene.scene_id: img},
        pairs=[],
        robustness_items=[],
        run_text_only_diagnostic=True,
    )
    assert summary["metrics"]["clean_gva"]["total_valid"] == 3
