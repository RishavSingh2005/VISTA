"""Resumable evaluation runner orchestrating clean, counterfactual, robustness, and text-only runs."""

from __future__ import annotations

import json
from typing import Any

from PIL import Image

from vista.counterfactual.pair_generator import CounterfactualPair
from vista.evaluation.scoring import (
    CounterfactualOutcome,
    EvaluatedTaskOutcome,
    compute_benchmark_metrics,
    is_prediction_correct,
    normalize_answer,
)
from vista.models.base import BaseVisionModel, ModelStructuredResponse
from vista.robustness.transforms import RobustnessRecord
from vista.storage.database import VistaDatabase
from vista.tasks.templates import VisualTask


class EvaluationRunner:
    """Runs a BaseVisionModel across VISTA evaluation suites with SQLite caching."""

    def __init__(self, model: BaseVisionModel, db: VistaDatabase | None = None) -> None:
        self.model = model
        self.db = db

    def evaluate_task(
        self,
        task: VisualTask,
        image: Image.Image | None,
        condition: str = "clean",
    ) -> EvaluatedTaskOutcome:
        """Evaluate a single task, using SQLite cache when available."""
        if self.db is not None:
            cached = self.db.get_cached_evaluation(
                self.model.model_name, task.task_id, condition
            )
            if cached is not None:
                parsed = (
                    ModelStructuredResponse.model_validate_json(cached["parsed_response_json"])
                    if cached["parsed_response_json"]
                    else None
                )
                return EvaluatedTaskOutcome(
                    task_id=task.task_id,
                    model_name=self.model.model_name,
                    category=task.category.value,
                    difficulty=task.difficulty.value,
                    condition=condition,
                    ground_truth=task.ground_truth,
                    expected_answerable=task.answerable,
                    parsed_response=parsed,
                    error_status=cached["error_status"],
                    correct=bool(cached["correct"]),
                )

        res = self.model.evaluate(
            task_id=task.task_id,
            question=task.question,
            image=image,
            condition=condition,
        )
        correct = is_prediction_correct(
            res.parsed_response, task.ground_truth, task.answerable
        )
        outcome = EvaluatedTaskOutcome(
            task_id=task.task_id,
            model_name=self.model.model_name,
            category=task.category.value,
            difficulty=task.difficulty.value,
            condition=condition,
            ground_truth=task.ground_truth,
            expected_answerable=task.answerable,
            parsed_response=res.parsed_response,
            error_status=res.error_status,
            correct=correct,
        )

        if self.db is not None:
            self.db.upsert_evaluation(
                {
                    "model_name": self.model.model_name,
                    "task_id": task.task_id,
                    "condition": condition,
                    "category": task.category.value,
                    "difficulty": task.difficulty.value,
                    "ground_truth": task.ground_truth,
                    "expected_answerable": task.answerable,
                    "raw_response": res.raw_response,
                    "parsed_response": res.parsed_response.model_dump()
                    if res.parsed_response
                    else None,
                    "error_status": res.error_status,
                    "correct": correct,
                    "latency_ms": res.latency_ms,
                    "timestamp": res.timestamp,
                }
            )
        return outcome

    def run_suite(
        self,
        tasks: list[VisualTask],
        images_by_scene_id: dict[str, Image.Image],
        pairs: list[CounterfactualPair],
        robustness_items: list[tuple[VisualTask, RobustnessRecord, Image.Image]],
        run_text_only_diagnostic: bool = True,
    ) -> dict[str, Any]:
        """Run clean, counterfactual, robustness, and text-only evaluations."""
        clean_outcomes: list[EvaluatedTaskOutcome] = []
        clean_by_task_id: dict[str, EvaluatedTaskOutcome] = {}

        for task in tasks:
            img = images_by_scene_id.get(task.scene_id)
            out = self.evaluate_task(task, img, condition="clean")
            clean_outcomes.append(out)
            clean_by_task_id[task.task_id] = out

        pair_outcomes: list[CounterfactualOutcome] = []
        for pair in pairs:
            orig_out = clean_by_task_id.get(pair.original_task.task_id)
            if orig_out is None:
                orig_img = images_by_scene_id.get(pair.original_scene_id)
                orig_out = self.evaluate_task(pair.original_task, orig_img, condition="clean")

            mod_img = images_by_scene_id.get(pair.modified_scene_id)
            mod_out = self.evaluate_task(
                pair.modified_task, mod_img, condition=f"cf_{pair.experiment_type}"
            )

            orig_ans = normalize_answer(
                orig_out.parsed_response.answer if orig_out.parsed_response else ""
            )
            mod_ans = normalize_answer(
                mod_out.parsed_response.answer if mod_out.parsed_response else ""
            )
            p_out = CounterfactualOutcome(
                pair_id=pair.pair_id,
                experiment_type=pair.experiment_type,
                original_correct=orig_out.correct,
                modified_correct=mod_out.correct,
                original_answer=orig_ans,
                modified_answer=mod_ans,
                expected_answer_changed=pair.expected_answer_changed,
                model_answer_changed=(orig_ans != mod_ans),
            )
            pair_outcomes.append(p_out)

            if self.db is not None:
                self.db.upsert_counterfactual(
                    {
                        "model_name": self.model.model_name,
                        "pair_id": pair.pair_id,
                        "experiment_type": pair.experiment_type,
                        "transformation": pair.transformation.value,
                        "original_correct": p_out.original_correct,
                        "modified_correct": p_out.modified_correct,
                        "original_answer": p_out.original_answer,
                        "modified_answer": p_out.modified_answer,
                        "expected_answer_changed": p_out.expected_answer_changed,
                        "model_answer_changed": p_out.model_answer_changed,
                    }
                )

        robustness_outcomes: list[EvaluatedTaskOutcome] = []
        for orig_task, rec, deg_img in robustness_items:
            rob_task = orig_task.model_copy(deep=True)
            rob_task.task_id = rec.transformed_task_id
            out = self.evaluate_task(
                rob_task, deg_img, condition=f"rob_{rec.transform_type.value}"
            )
            robustness_outcomes.append(out)

        text_only_outcomes: list[EvaluatedTaskOutcome] = []
        if run_text_only_diagnostic:
            for task in tasks:
                out = self.evaluate_task(task, None, condition="text_only")
                text_only_outcomes.append(out)

        metrics = compute_benchmark_metrics(
            clean_outcomes=clean_outcomes,
            pair_outcomes=pair_outcomes,
            robustness_outcomes=robustness_outcomes,
            text_only_outcomes=text_only_outcomes,
        )
        return {
            "model_name": self.model.model_name,
            "metrics": metrics,
            "clean_outcomes": clean_outcomes,
            "pair_outcomes": pair_outcomes,
            "robustness_outcomes": robustness_outcomes,
            "text_only_outcomes": text_only_outcomes,
        }
