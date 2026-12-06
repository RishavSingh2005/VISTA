"""Deterministic Visual Task Factory across six reasoning categories."""

from __future__ import annotations

from typing import Any

from vista.ground_truth.geometry import calculate_distance
from vista.ground_truth.scene_graph import SceneGraph
from vista.scene.objects import ObjectCategory, SceneObject, WarehouseScene
from vista.tasks.templates import DifficultyLevel, TaskCategory, VisualTask


def assign_split(seed: int) -> str:
    """Assign dev/eval/held_out split deterministically by scene seed."""
    bucket = seed % 10
    if bucket < 6:
        return "dev"
    if bucket < 8:
        return "eval"
    return "held_out"


def _fmt_obj(obj: SceneObject) -> str:
    return f"{obj.label} ({obj.object_id})" if obj.label else obj.object_id


def recompute_ground_truth(
    query_spec: dict[str, Any],
    scene: WarehouseScene,
) -> tuple[str | int | bool | list[str], bool, list[str], dict[str, Any]]:
    """Independently compute (ground_truth, answerable, evidence_ids, extra_meta)
    from a structured query_spec and WarehouseScene.
    """
    sg = SceneGraph(scene)
    qtype = query_spec.get("type", "")
    extra: dict[str, Any] = {}

    if qtype == "count_category":
        cat = ObjectCategory(query_spec["category"])
        matches = sg.list_objects(category=cat, visible_only=True)
        return len(matches), True, [m.object_id for m in matches], extra

    if qtype == "object_attribute":
        obj_id = query_spec["object_id"]
        attr = query_spec["attribute"]
        val, determinable = sg.get_visible_attribute(obj_id, attr)
        if not determinable:
            return "insufficient_evidence", False, [obj_id], extra
        return str(val), True, [obj_id], extra

    if qtype == "relative_position":
        target_id = query_spec["target_id"]
        ref_id = query_spec["reference_id"]
        axis = query_spec.get("axis", "horizontal")
        margin = float(query_spec.get("margin", 16.0))
        t_obj, r_obj = sg.get(target_id), sg.get(ref_id)
        if t_obj is None or r_obj is None or not t_obj.exists or not r_obj.exists:
            return "insufficient_evidence", False, [], extra
        pos = sg.get_relative_position(target_id, ref_id, axis=axis, margin=margin)
        if pos is None or pos == "aligned":
            extra["ambiguous_alignment"] = True
            return "aligned", False, [target_id, ref_id], extra
        return pos, True, [target_id, ref_id], extra

    if qtype == "nearest_object":
        ref_id = query_spec["reference_id"]
        cand_cat = ObjectCategory(query_spec["candidate_category"])
        min_tie_gap = float(query_spec.get("min_tie_gap", 10.0))
        nearest_id, dist, is_tie = sg.find_nearest_object(
            ref_id, candidate_category=cand_cat, visible_only=True, min_tie_gap=min_tie_gap
        )
        if nearest_id is None:
            return "insufficient_evidence", False, [ref_id], extra
        extra["distance_px"] = dist
        extra["is_ambiguous_tie"] = is_tie
        return nearest_id, not is_tie, [ref_id, nearest_id], extra

    if qtype == "zone_overlap_count":
        zone_id = query_spec["zone_id"]
        members = sg.check_zone_membership(zone_id, visible_only=True)
        return len(members), True, [zone_id, *members], extra

    if qtype == "path_clear":
        start_id = query_spec["start_id"]
        end_id = query_spec["end_id"]
        blockers = sg.find_objects_in_path(start_id, end_id, visible_only=True)
        is_blocked = len(blockers) > 0
        return is_blocked, True, [start_id, end_id, *blockers], extra

    if qtype == "multi_condition_count":
        cat = ObjectCategory(query_spec["category"])
        attr_name = query_spec["attribute"]
        attr_val = query_spec["attribute_value"]
        ref_id = query_spec["reference_id"]
        expected_rel = query_spec["relative_position"]
        axis = query_spec.get("axis", "horizontal")
        ref_obj = sg.get(ref_id)
        if ref_obj is None or not ref_obj.exists:
            return 0, False, [], extra
        matched_ids: list[str] = []
        for obj in sg.list_objects(category=cat, visible_only=True):
            val, det = sg.get_visible_attribute(obj.object_id, attr_name)
            if not det or val != attr_val:
                continue
            rel = sg.get_relative_position(obj.object_id, ref_id, axis=axis, margin=16.0)
            if rel == expected_rel:
                matched_ids.append(obj.object_id)
        return len(matched_ids), True, [ref_id, *matched_ids], extra

    if qtype == "visibility_check":
        obj_id = query_spec["object_id"]
        attr = query_spec["attribute"]
        _, determinable = sg.get_visible_attribute(obj_id, attr)
        return determinable, True, [obj_id], extra

    raise ValueError(f"Unknown query_spec type: {qtype}")


class VisualTaskFactory:
    """Generates candidate VisualTask items across all 6 reasoning categories."""

    def generate_tasks(self, scene: WarehouseScene) -> list[VisualTask]:
        """Generate deterministic candidate tasks for a given WarehouseScene."""
        sg = SceneGraph(scene)
        split = assign_split(scene.seed)
        tasks: list[VisualTask] = []

        # 1. Object and attribute reasoning (easy)
        pallets = sg.list_objects(category=ObjectCategory.PALLET, visible_only=True)
        tasks.append(
            self._build_task(
                scene=scene,
                split=split,
                suffix="obj_count_pallet",
                category=TaskCategory.OBJECT_ATTRIBUTE,
                difficulty=DifficultyLevel.EASY,
                question="How many visible pallets are present in the warehouse scene?",
                query_spec={"type": "count_category", "category": ObjectCategory.PALLET.value},
            )
        )

        forklifts = sg.list_objects(category=ObjectCategory.FORKLIFT, visible_only=True)
        if forklifts:
            f1 = forklifts[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="obj_attr_forklift_color",
                    category=TaskCategory.OBJECT_ATTRIBUTE,
                    difficulty=DifficultyLevel.EASY,
                    question=f"What color is forklift {_fmt_obj(f1)}?",
                    query_spec={
                        "type": "object_attribute",
                        "object_id": f1.object_id,
                        "attribute": "color",
                    },
                )
            )

        # 2. Spatial relationships (easy/medium)
        workers = sg.list_objects(category=ObjectCategory.WORKER, visible_only=True)
        if forklifts and workers:
            w1, f1 = workers[0], forklifts[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="spatial_worker_forklift_lr",
                    category=TaskCategory.SPATIAL_RELATIONSHIP,
                    difficulty=DifficultyLevel.MEDIUM,
                    question=(
                        f"Is worker {_fmt_obj(w1)} to the left or right of "
                        f"forklift {_fmt_obj(f1)}?"
                    ),
                    query_spec={
                        "type": "relative_position",
                        "target_id": w1.object_id,
                        "reference_id": f1.object_id,
                        "axis": "horizontal",
                        "margin": 16.0,
                    },
                )
            )

        # 3. Distance and geometric reasoning (medium)
        if forklifts and len(pallets) >= 2:
            f1 = forklifts[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="dist_nearest_pallet",
                    category=TaskCategory.DISTANCE_GEOMETRIC,
                    difficulty=DifficultyLevel.MEDIUM,
                    question=(
                        f"Which pallet ID is closest to forklift {_fmt_obj(f1)}? "
                        "Reply with its exact pallet object ID."
                    ),
                    query_spec={
                        "type": "nearest_object",
                        "reference_id": f1.object_id,
                        "candidate_category": ObjectCategory.PALLET.value,
                        "min_tie_gap": 10.0,
                    },
                )
            )

        # 4. Zone and path reasoning (medium/hard)
        zones = sg.list_objects(category=ObjectCategory.SAFETY_ZONE, visible_only=True)
        if zones:
            z1 = zones[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="zone_overlap_count",
                    category=TaskCategory.ZONE_PATH,
                    difficulty=DifficultyLevel.MEDIUM,
                    question=(
                        f"How many non-zone objects overlap safety zone {_fmt_obj(z1)}?"
                    ),
                    query_spec={
                        "type": "zone_overlap_count",
                        "zone_id": z1.object_id,
                    },
                )
            )

        if len(pallets) >= 2:
            # Pick the two farthest pallets so path queries are meaningful
            best_pair = (pallets[0], pallets[1])
            best_d = -1.0
            for i in range(len(pallets)):
                for j in range(i + 1, len(pallets)):
                    d = calculate_distance(pallets[i], pallets[j])
                    if d > best_d:
                        best_d = d
                        best_pair = (pallets[i], pallets[j])
            p_a, p_b = best_pair
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="path_blocked_pallets",
                    category=TaskCategory.ZONE_PATH,
                    difficulty=DifficultyLevel.HARD,
                    question=(
                        f"Is the straight-line path between pallet {_fmt_obj(p_a)} and "
                        f"pallet {_fmt_obj(p_b)} blocked by any solid object? "
                        "Answer true or false."
                    ),
                    query_spec={
                        "type": "path_clear",
                        "start_id": p_a.object_id,
                        "end_id": p_b.object_id,
                    },
                )
            )

        # 5. Multi-condition reasoning (hard)
        boxes = sg.list_objects(category=ObjectCategory.BOX, visible_only=True)
        if forklifts and boxes:
            f1 = forklifts[0]
            target_color = str(boxes[0].attributes.get("color", "cardboard"))
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="multi_box_color_right",
                    category=TaskCategory.MULTI_CONDITION,
                    difficulty=DifficultyLevel.HARD,
                    question=(
                        f"How many visible boxes with color '{target_color}' are "
                        f"located to the right of forklift {_fmt_obj(f1)}?"
                    ),
                    query_spec={
                        "type": "multi_condition_count",
                        "category": ObjectCategory.BOX.value,
                        "attribute": "color",
                        "attribute_value": target_color,
                        "reference_id": f1.object_id,
                        "relative_position": "right",
                        "axis": "horizontal",
                    },
                )
            )

        # 6. Visibility and uncertainty reasoning (hard)
        racks = sg.list_objects(category=ObjectCategory.STORAGE_RACK, visible_only=True)
        if racks:
            r1 = racks[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="vis_rack_levels_unanswerable",
                    category=TaskCategory.VISIBILITY_UNCERTAINTY,
                    difficulty=DifficultyLevel.HARD,
                    question=(
                        f"How many vertical shelf levels does storage rack {_fmt_obj(r1)} have? "
                        "If this cannot be determined from the 2D top-down image, mark answerable=false."
                    ),
                    query_spec={
                        "type": "object_attribute",
                        "object_id": r1.object_id,
                        "attribute": "levels",
                    },
                )
            )

        if workers:
            w1 = workers[0]
            tasks.append(
                self._build_task(
                    scene=scene,
                    split=split,
                    suffix="vis_worker_helmet_check",
                    category=TaskCategory.VISIBILITY_UNCERTAINTY,
                    difficulty=DifficultyLevel.MEDIUM,
                    question=(
                        f"Is a safety helmet color visibly identifiable on worker {_fmt_obj(w1)}? "
                        "Answer true or false."
                    ),
                    query_spec={
                        "type": "visibility_check",
                        "object_id": w1.object_id,
                        "attribute": "helmet_color",
                    },
                )
            )

        return tasks

    def _build_task(
        self,
        scene: WarehouseScene,
        split: str,
        suffix: str,
        category: TaskCategory,
        difficulty: DifficultyLevel,
        question: str,
        query_spec: dict[str, Any],
    ) -> VisualTask:
        gt, answerable, evidence_ids, extra = recompute_ground_truth(query_spec, scene)
        return VisualTask(
            task_id=f"{scene.scene_id}__{suffix}",
            scene_id=scene.scene_id,
            seed=scene.seed,
            split=split,
            category=category,
            difficulty=difficulty,
            question=question,
            ground_truth=gt,
            answerable=answerable,
            evidence_ids=evidence_ids,
            query_spec=query_spec,
            metadata=extra,
        )
