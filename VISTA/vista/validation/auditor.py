"""Benchmark Quality Auditor: validates candidate tasks and logs rejections."""

from __future__ import annotations

from pydantic import BaseModel, Field

from vista.scene.objects import WarehouseScene
from vista.tasks.factory import recompute_ground_truth
from vista.tasks.templates import VisualTask
from vista.validation.answerability import validate_answerability_and_refs
from vista.validation.leakage import check_answer_leakage, find_duplicate_tasks


class AuditResult(BaseModel):
    """Audit outcome for a single candidate VisualTask."""

    task_id: str
    passed: bool
    rejection_reasons: list[str] = Field(default_factory=list)


class AuditReport(BaseModel):
    """Summary of a batch audit over candidate tasks."""

    total_candidates: int
    total_passed: int
    total_rejected: int
    valid_tasks: list[VisualTask] = Field(default_factory=list)
    rejected_results: list[AuditResult] = Field(default_factory=list)
    rejection_counts: dict[str, int] = Field(default_factory=dict)


class BenchmarkQualityAuditor:
    """Deterministic quality gate that rejects invalid, ambiguous, or leaky tasks."""

    def audit_task(
        self,
        task: VisualTask,
        scene: WarehouseScene,
    ) -> AuditResult:
        """Audit a single VisualTask against its WarehouseScene."""
        reasons: list[str] = []

        if task.scene_id != scene.scene_id:
            reasons.append("scene_id_mismatch")

        if len(task.question.strip()) < 10:
            reasons.append("question_too_short")

        # 1. References, existence, and ambiguity
        reasons.extend(validate_answerability_and_refs(task, scene))

        # 2. Independent ground-truth recomputation
        try:
            expected_gt, expected_ans, _, _ = recompute_ground_truth(task.query_spec, scene)
            if task.ground_truth != expected_gt:
                reasons.append(
                    f"ground_truth_mismatch:expected={expected_gt},got={task.ground_truth}"
                )
            if task.answerable != expected_ans:
                reasons.append(
                    f"answerable_mismatch:expected={expected_ans},got={task.answerable}"
                )
        except Exception as exc:
            reasons.append(f"recompute_error:{exc}")

        # 3. Leakage check
        reasons.extend(check_answer_leakage(task))

        return AuditResult(
            task_id=task.task_id,
            passed=len(reasons) == 0,
            rejection_reasons=reasons,
        )

    def audit_batch(
        self,
        tasks: list[VisualTask],
        scenes_by_id: dict[str, WarehouseScene],
    ) -> AuditReport:
        """Audit a list of candidate tasks, preserving rejection reasons."""
        dup_map = find_duplicate_tasks(tasks)
        valid_tasks: list[VisualTask] = []
        rejected_results: list[AuditResult] = []
        rejection_counts: dict[str, int] = {}

        for idx, task in enumerate(tasks):
            scene = scenes_by_id.get(task.scene_id)
            if scene is None:
                res = AuditResult(
                    task_id=task.task_id,
                    passed=False,
                    rejection_reasons=["missing_scene_metadata"],
                )
            else:
                res = self.audit_task(task, scene)

            if idx in dup_map:
                res.rejection_reasons.extend(dup_map[idx])
                res.passed = False

            if res.passed:
                valid_tasks.append(task)
            else:
                rejected_results.append(res)
                for r in res.rejection_reasons:
                    key = r.split(":", 1)[0]
                    rejection_counts[key] = rejection_counts.get(key, 0) + 1

        return AuditReport(
            total_candidates=len(tasks),
            total_passed=len(valid_tasks),
            total_rejected=len(rejected_results),
            valid_tasks=valid_tasks,
            rejected_results=rejected_results,
            rejection_counts=rejection_counts,
        )
