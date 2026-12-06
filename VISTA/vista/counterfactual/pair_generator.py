"""Paired counterfactual generator separating invariance from equivariance."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from vista.counterfactual.transformations import (
    CounterfactualType,
    apply_brightness_invariance,
    apply_irrelevant_rotation,
    apply_object_removal,
    apply_occlusion_change,
    apply_position_swap,
    apply_safety_zone_resize,
)
from vista.ground_truth.geometry import calculate_distance
from vista.ground_truth.scene_graph import SceneGraph
from vista.scene.objects import ObjectCategory, WarehouseScene
from vista.tasks.factory import recompute_ground_truth
from vista.tasks.templates import VisualTask


class CounterfactualPair(BaseModel):
    """Verified original/modified scene & task pair."""

    pair_id: str
    experiment_type: Literal["invariance", "equivariance"]
    transformation: CounterfactualType
    original_scene_id: str
    modified_scene_id: str
    original_task: VisualTask
    modified_task: VisualTask
    expected_answer_changed: bool
    actual_answer_changed: bool
    verified_valid: bool
    transformation_metadata: dict[str, Any] = Field(default_factory=dict)


class CounterfactualPairGenerator:
    """Generates and verifies invariance and equivariance counterfactual pairs."""

    def generate_pairs(
        self,
        scene: WarehouseScene,
        valid_tasks: list[VisualTask],
    ) -> tuple[list[CounterfactualPair], dict[str, WarehouseScene]]:
        """Generate verified counterfactual pairs and return modified scenes keyed by scene_id."""
        pairs: list[CounterfactualPair] = []
        modified_scenes: dict[str, WarehouseScene] = {}
        sg = SceneGraph(scene)

        for task in valid_tasks:
            qtype = task.query_spec.get("type")

            # 1. Invariance pair: brightness shift on nearest/spatial/count tasks
            if qtype in {"nearest_object", "relative_position", "count_category"}:
                mod_scene = apply_brightness_invariance(
                    scene, brightness_factor=0.68, suffix="cf_bright"
                )
                modified_scenes[mod_scene.scene_id] = mod_scene
                pair = self._verify_pair(
                    pair_id=f"{task.task_id}__inv_bright",
                    experiment_type="invariance",
                    transformation=CounterfactualType.INVARIANCE_BRIGHTNESS,
                    original_task=task,
                    modified_scene=mod_scene,
                    expected_answer_changed=False,
                    meta={"brightness_factor": 0.68},
                )
                if pair.verified_valid:
                    pairs.append(pair)

            # 2. Equivariance pair: swap worker and forklift on left/right task
            if qtype == "relative_position":
                t_id = task.query_spec["target_id"]
                r_id = task.query_spec["reference_id"]
                mod_scene = apply_position_swap(
                    scene, t_id, r_id, suffix=f"cf_swap_{t_id}_{r_id}"
                )
                pair = self._verify_pair(
                    pair_id=f"{task.task_id}__eq_swap",
                    experiment_type="equivariance",
                    transformation=CounterfactualType.EQUIVARIANCE_POSITION_SWAP,
                    original_task=task,
                    modified_scene=mod_scene,
                    expected_answer_changed=True,
                    meta={"swapped": [t_id, r_id]},
                )
                if pair.verified_valid:
                    modified_scenes[mod_scene.scene_id] = mod_scene
                    pairs.append(pair)

            # 3. Equivariance pair: swap nearest pallet with farthest pallet
            if qtype == "nearest_object":
                ref_id = task.query_spec["reference_id"]
                cand_cat = ObjectCategory(task.query_spec["candidate_category"])
                ref_obj = sg.get(ref_id)
                cands = sg.list_objects(category=cand_cat, visible_only=True)
                if ref_obj is not None and len(cands) >= 2:
                    ordered = sorted(
                        cands, key=lambda c: calculate_distance(ref_obj, c)
                    )
                    nearest_obj, farthest_obj = ordered[0], ordered[-1]
                    if nearest_obj.object_id != farthest_obj.object_id:
                        mod_scene = apply_position_swap(
                            scene,
                            nearest_obj.object_id,
                            farthest_obj.object_id,
                            suffix=f"cf_swap_{nearest_obj.object_id}_{farthest_obj.object_id}",
                        )
                        pair = self._verify_pair(
                            pair_id=f"{task.task_id}__eq_nearest_swap",
                            experiment_type="equivariance",
                            transformation=CounterfactualType.EQUIVARIANCE_POSITION_SWAP,
                            original_task=task,
                            modified_scene=mod_scene,
                            expected_answer_changed=True,
                            meta={
                                "swapped": [
                                    nearest_obj.object_id,
                                    farthest_obj.object_id,
                                ]
                            },
                        )
                        if pair.verified_valid:
                            modified_scenes[mod_scene.scene_id] = mod_scene
                            pairs.append(pair)

            # 4. Equivariance pair: remove one counted object
            if qtype == "count_category":
                cat = ObjectCategory(task.query_spec["category"])
                objs = sg.list_objects(category=cat, visible_only=True)
                if objs:
                    target = objs[0]
                    mod_scene = apply_object_removal(
                        scene, target.object_id, suffix=f"cf_rm_{target.object_id}"
                    )
                    pair = self._verify_pair(
                        pair_id=f"{task.task_id}__eq_remove",
                        experiment_type="equivariance",
                        transformation=CounterfactualType.EQUIVARIANCE_OBJECT_REMOVAL,
                        original_task=task,
                        modified_scene=mod_scene,
                        expected_answer_changed=True,
                        meta={"removed_object": target.object_id},
                    )
                    if pair.verified_valid:
                        modified_scenes[mod_scene.scene_id] = mod_scene
                        pairs.append(pair)

            # 5. Invariance pair: rotate a non-directional pallet in place
            if qtype == "nearest_object":
                cands = sg.list_objects(
                    category=ObjectCategory(task.query_spec["candidate_category"]),
                    visible_only=True,
                )
                if cands:
                    target = cands[0]
                    mod_scene = apply_irrelevant_rotation(
                        scene, target.object_id, angle_delta=90.0, suffix=f"cf_rot_{target.object_id}"
                    )
                    pair = self._verify_pair(
                        pair_id=f"{task.task_id}__inv_rot",
                        experiment_type="invariance",
                        transformation=CounterfactualType.INVARIANCE_IRRELEVANT_ROTATION,
                        original_task=task,
                        modified_scene=mod_scene,
                        expected_answer_changed=False,
                        meta={"rotated_object": target.object_id, "angle_delta": 90.0},
                    )
                    if pair.verified_valid:
                        modified_scenes[mod_scene.scene_id] = mod_scene
                        pairs.append(pair)

            # 6. Equivariance pair: occlude a counted object
            if qtype == "count_category":
                cat = ObjectCategory(task.query_spec["category"])
                objs = sg.list_objects(category=cat, visible_only=True)
                if len(objs) >= 2:
                    target = objs[-1]
                    mod_scene = apply_occlusion_change(
                        scene, target.object_id, suffix=f"cf_occ_{target.object_id}"
                    )
                    pair = self._verify_pair(
                        pair_id=f"{task.task_id}__eq_occlude",
                        experiment_type="equivariance",
                        transformation=CounterfactualType.EQUIVARIANCE_OCCLUSION_CHANGE,
                        original_task=task,
                        modified_scene=mod_scene,
                        expected_answer_changed=True,
                        meta={"occluded_object": target.object_id},
                    )
                    if pair.verified_valid:
                        modified_scenes[mod_scene.scene_id] = mod_scene
                        pairs.append(pair)

            # 7. Equivariance pair: resize safety zone to alter overlap count
            if qtype == "zone_overlap_count":
                zone_id = task.query_spec["zone_id"]
                mod_scene = apply_safety_zone_resize(
                    scene, zone_id, scale=2.4, suffix=f"cf_zone_{zone_id}"
                )
                pair = self._verify_pair(
                    pair_id=f"{task.task_id}__eq_zone_resize",
                    experiment_type="equivariance",
                    transformation=CounterfactualType.EQUIVARIANCE_SAFETY_ZONE_CHANGE,
                    original_task=task,
                    modified_scene=mod_scene,
                    expected_answer_changed=True,
                    meta={"resized_zone": zone_id, "scale": 2.4},
                )
                if pair.verified_valid:
                    modified_scenes[mod_scene.scene_id] = mod_scene
                    pairs.append(pair)

        return pairs, modified_scenes

    def _verify_pair(
        self,
        pair_id: str,
        experiment_type: Literal["invariance", "equivariance"],
        transformation: CounterfactualType,
        original_task: VisualTask,
        modified_scene: WarehouseScene,
        expected_answer_changed: bool,
        meta: dict[str, Any],
    ) -> CounterfactualPair:
        new_gt, new_ans, new_ev, new_extra = recompute_ground_truth(
            original_task.query_spec, modified_scene
        )
        modified_task = original_task.model_copy(deep=True)
        modified_task.task_id = f"{pair_id}__mod"
        modified_task.scene_id = modified_scene.scene_id
        modified_task.ground_truth = new_gt
        modified_task.answerable = new_ans
        modified_task.evidence_ids = new_ev
        modified_task.metadata = {**original_task.metadata, **new_extra}

        actual_changed = (new_gt != original_task.ground_truth) or (
            new_ans != original_task.answerable
        )
        # Ensure modified task is still answerable if original was answerable
        still_valid_ans = new_ans == original_task.answerable
        verified = (actual_changed == expected_answer_changed) and still_valid_ans

        return CounterfactualPair(
            pair_id=pair_id,
            experiment_type=experiment_type,
            transformation=transformation,
            original_scene_id=original_task.scene_id,
            modified_scene_id=modified_scene.scene_id,
            original_task=original_task,
            modified_task=modified_task,
            expected_answer_changed=expected_answer_changed,
            actual_answer_changed=actual_changed,
            verified_valid=verified,
            transformation_metadata=meta,
        )
