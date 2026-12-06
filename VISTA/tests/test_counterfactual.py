"""Tests for CounterfactualPairGenerator and Visual Robustness transforms."""

from __future__ import annotations

from io import BytesIO

from vista.counterfactual.pair_generator import CounterfactualPairGenerator
from vista.counterfactual.transformations import (
    CounterfactualType,
    apply_irrelevant_rotation,
    apply_object_move,
)
from vista.robustness.transforms import (
    RobustnessTransformType,
    apply_robustness_transform,
    create_robustness_record,
)
from vista.scene.generator import WarehouseSceneGenerator
from vista.scene.objects import ComplexityLevel, WarehouseLayout
from vista.scene.renderer import WarehouseRenderer
from vista.tasks.factory import VisualTaskFactory
from vista.validation.auditor import BenchmarkQualityAuditor


def test_invariance_and_equivariance_pairs_are_separated_and_verified() -> None:
    """Counterfactual engine must generate valid invariance and equivariance pairs."""
    scene = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.MEDIUM
    )
    tasks = VisualTaskFactory().generate_tasks(scene)
    valid_tasks = BenchmarkQualityAuditor().audit_batch(tasks, {scene.scene_id: scene}).valid_tasks

    pairs, mod_scenes = CounterfactualPairGenerator().generate_pairs(scene, valid_tasks)
    assert len(pairs) > 0
    assert len(mod_scenes) > 0

    inv_pairs = [p for p in pairs if p.experiment_type == "invariance"]
    eq_pairs = [p for p in pairs if p.experiment_type == "equivariance"]
    assert len(inv_pairs) >= 1
    assert len(eq_pairs) >= 1

    for p in inv_pairs:
        assert p.expected_answer_changed is False
        assert p.actual_answer_changed is False
        assert p.modified_task.ground_truth == p.original_task.ground_truth

    for p in eq_pairs:
        assert p.expected_answer_changed is True
        assert p.actual_answer_changed is True
        assert p.modified_task.ground_truth != p.original_task.ground_truth


def test_all_robustness_transforms_are_deterministic_and_preserve_size() -> None:
    """All 6 robustness transforms must preserve image dimensions and determinism."""
    scene = WarehouseSceneGenerator().generate(
        seed=7, layout=WarehouseLayout.OPEN_STAGING, complexity=ComplexityLevel.LOW
    )
    img = WarehouseRenderer().render(scene)
    tasks = VisualTaskFactory().generate_tasks(scene)
    task = tasks[0]

    for ttype in RobustnessTransformType:
        img1, _ = apply_robustness_transform(img, ttype, seed=99)
        img2, _ = apply_robustness_transform(img, ttype, seed=99)
        assert img1.size == img.size

        b1, b2 = BytesIO(), BytesIO()
        img1.save(b1, format="PNG")
        img2.save(b2, format="PNG")
        assert b1.getvalue() == b2.getvalue()

        rec, _ = create_robustness_record(task, img, ttype, seed=99)
        assert rec.original_task_id == task.task_id
        assert rec.original_ground_truth == task.ground_truth


def test_move_and_irrelevant_rotation_transforms() -> None:
    """Object move and irrelevant rotation must update only their intended fields."""
    scene = WarehouseSceneGenerator().generate(
        seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.LOW
    )
    pallet = next(o for o in scene.objects if o.object_id.startswith("pallet_"))
    moved = apply_object_move(scene, pallet.object_id, 400.0, 400.0)
    moved_p = moved.get_object(pallet.object_id)
    assert moved_p is not None and (moved_p.x, moved_p.y) == (400.0, 400.0)

    rotated = apply_irrelevant_rotation(scene, pallet.object_id, angle_delta=90.0)
    rot_p = rotated.get_object(pallet.object_id)
    assert rot_p is not None and (rot_p.x, rot_p.y) == (pallet.x, pallet.y)
    assert rotated.metadata["counterfactual_type"] == CounterfactualType.INVARIANCE_IRRELEVANT_ROTATION.value
