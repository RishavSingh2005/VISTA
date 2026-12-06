"""Leakage, shortcut, and duplicate-task detection."""

from __future__ import annotations

import re

from vista.tasks.templates import VisualTask


def check_answer_leakage(task: VisualTask) -> list[str]:
    """Detect if the ground-truth answer leaks directly into the question text."""
    reasons: list[str] = []
    if not task.answerable:
        return reasons

    gt = task.ground_truth
    if isinstance(gt, (bool, int)):
        return reasons

    gt_str = str(gt).strip().lower()
    if len(gt_str) < 3 or gt_str in {"true", "false", "left", "right", "above", "below"}:
        return reasons

    q_lower = task.question.lower()
    # Check whole-word / token match to avoid false positives on substrings
    if re.search(rf"\b{re.escape(gt_str)}\b", q_lower):
        reasons.append(f"ground_truth_leakage_in_question:{gt_str}")
    return reasons


def find_duplicate_tasks(tasks: list[VisualTask]) -> dict[int, list[str]]:
    """Identify duplicate task_ids or duplicate (scene_id, question) pairs by index.

    The first occurrence is kept; subsequent duplicates are flagged for rejection.
    """
    seen_ids: set[str] = set()
    seen_scene_q: set[tuple[str, str]] = set()
    dup_reasons: dict[int, list[str]] = {}

    for idx, t in enumerate(tasks):
        reasons: list[str] = []
        if t.task_id in seen_ids:
            reasons.append("duplicate_task_id")
        else:
            seen_ids.add(t.task_id)

        key = (t.scene_id, t.question.strip().lower())
        if key in seen_scene_q:
            reasons.append("duplicate_scene_question")
        else:
            seen_scene_q.add(key)

        if reasons:
            dup_reasons[idx] = reasons
    return dup_reasons


def find_near_duplicate_scenes(
    scenes: list["WarehouseScene"],
    tolerance_px: float = 2.0,
) -> list[tuple[str, str]]:
    """Detect pairs of distinct scene_ids whose object layouts are near-identical."""
    from vista.scene.objects import WarehouseScene  # local import avoids circularity

    signatures: list[tuple[str, list[tuple[str, int, int]]]] = []
    for s in scenes:
        if not isinstance(s, WarehouseScene):
            continue
        sig = sorted(
            (
                o.category.value,
                round(o.x / max(1.0, tolerance_px)),
                round(o.y / max(1.0, tolerance_px)),
            )
            for o in s.objects
        )
        signatures.append((s.scene_id, sig))

    near_dups: list[tuple[str, str]] = []
    for i in range(len(signatures)):
        for j in range(i + 1, len(signatures)):
            if signatures[i][1] == signatures[j][1]:
                near_dups.append((signatures[i][0], signatures[j][0]))
    return near_dups
