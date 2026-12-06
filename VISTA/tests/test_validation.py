"""Tests for VisualTaskFactory and BenchmarkQualityAuditor."""

from __future__ import annotations

from vista.scene.generator import WarehouseSceneGenerator
from vista.scene.objects import ComplexityLevel, WarehouseLayout
from vista.tasks.factory import VisualTaskFactory
from vista.tasks.templates import TaskCategory
from vista.validation.auditor import BenchmarkQualityAuditor
from vista.validation.leakage import find_near_duplicate_scenes


def test_task_factory_covers_all_six_categories() -> None:
    """Task factory should produce tasks spanning all 6 reasoning categories."""
    scene = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.MEDIUM
    )
    tasks = VisualTaskFactory().generate_tasks(scene)
    categories = {t.category for t in tasks}
    assert categories == set(TaskCategory)


def test_auditor_accepts_valid_and_rejects_corrupted_ground_truth() -> None:
    """Auditor must pass valid tasks and reject tasks with tampered ground truth."""
    scene = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.MEDIUM
    )
    tasks = VisualTaskFactory().generate_tasks(scene)
    auditor = BenchmarkQualityAuditor()

    report = auditor.audit_batch(tasks, {scene.scene_id: scene})
    assert report.total_passed > 0

    # Corrupt first valid task's ground truth and verify rejection
    bad_task = report.valid_tasks[0].model_copy(deep=True)
    bad_task.ground_truth = "wrong_answer_999"
    bad_res = auditor.audit_task(bad_task, scene)
    assert bad_res.passed is False
    assert any(r.startswith("ground_truth_mismatch") for r in bad_res.rejection_reasons)


def test_auditor_rejects_duplicate_and_invalid_reference() -> None:
    """Auditor must reject duplicate tasks and invalid object references."""
    scene = WarehouseSceneGenerator().generate(
        seed=11, layout=WarehouseLayout.OPEN_STAGING, complexity=ComplexityLevel.LOW
    )
    tasks = VisualTaskFactory().generate_tasks(scene)
    auditor = BenchmarkQualityAuditor()

    valid = auditor.audit_batch(tasks, {scene.scene_id: scene}).valid_tasks
    assert len(valid) >= 1

    t1 = valid[0].model_copy(deep=True)
    t_dup = valid[0].model_copy(deep=True)
    t_bad_ref = valid[0].model_copy(deep=True)
    t_bad_ref.task_id = "bad_ref_task"
    t_bad_ref.evidence_ids = ["nonexistent_obj_99"]

    report = auditor.audit_batch([t1, t_dup, t_bad_ref], {scene.scene_id: scene})
    assert report.total_passed == 1
    assert report.total_rejected == 2


def test_near_duplicate_scene_detection() -> None:
    """Near-duplicate scenes with identical layouts must be detected."""
    s1 = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.LOW
    )
    s2 = s1.model_copy(deep=True)
    s2.scene_id = "scene_copy"
    dups = find_near_duplicate_scenes([s1, s2])
    assert dups == [(s1.scene_id, s2.scene_id)]
