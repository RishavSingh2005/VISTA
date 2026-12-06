"""Answerability, object existence, and ambiguity validation checks."""

from __future__ import annotations

from vista.ground_truth.scene_graph import SceneGraph
from vista.scene.objects import WarehouseScene
from vista.tasks.templates import TaskCategory, VisualTask


def validate_answerability_and_refs(
    task: VisualTask,
    scene: WarehouseScene,
) -> list[str]:
    """Return a list of rejection reasons related to references or ambiguity."""
    reasons: list[str] = []
    sg = SceneGraph(scene)

    # 1. Verify all evidence_ids exist in the scene
    for oid in task.evidence_ids:
        if sg.get(oid) is None:
            reasons.append(f"invalid_object_reference:{oid}")

    # 2. Verify query_spec referenced IDs exist
    for key in ("object_id", "target_id", "reference_id", "zone_id", "start_id", "end_id"):
        if key in task.query_spec:
            ref_id = str(task.query_spec[key])
            if sg.get(ref_id) is None:
                reasons.append(f"missing_query_spec_object:{ref_id}")

    # 3. Reject ambiguous ties or near-aligned spatial questions
    if task.metadata.get("is_ambiguous_tie"):
        reasons.append("ambiguous_nearest_tie")
    if task.metadata.get("ambiguous_alignment"):
        reasons.append("ambiguous_spatial_alignment")

    # 4. Non-uncertainty tasks must be answerable
    if (
        task.category != TaskCategory.VISIBILITY_UNCERTAINTY
        and not task.answerable
    ):
        reasons.append("unanswerable_standard_task")

    return reasons
