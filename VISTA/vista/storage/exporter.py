"""Export benchmark metrics, evaluation rows, and failure cases to JSON and CSV."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from vista.evaluation.scoring import EvaluatedTaskOutcome


def export_results_bundle(
    output_dir: Path,
    model_name: str,
    metrics: dict[str, Any],
    outcomes: list[EvaluatedTaskOutcome],
) -> dict[str, Path]:
    """Write metrics JSON, full outcomes CSV, and failure cases CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("/", "_").replace(":", "_")

    metrics_path = output_dir / f"{safe_name}_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    rows = [
        {
            "task_id": o.task_id,
            "model_name": o.model_name,
            "category": o.category,
            "difficulty": o.difficulty,
            "condition": o.condition,
            "ground_truth": json.dumps(o.ground_truth),
            "expected_answerable": o.expected_answerable,
            "predicted_answer": o.parsed_response.answer if o.parsed_response else None,
            "predicted_answerable": o.parsed_response.answerable if o.parsed_response else None,
            "error_status": o.error_status,
            "correct": o.correct,
        }
        for o in outcomes
    ]
    df = pd.DataFrame(rows)
    all_csv = output_dir / f"{safe_name}_outcomes.csv"
    df.to_csv(all_csv, index=False)

    failures_df = df[~df["correct"]] if not df.empty else df
    fail_csv = output_dir / f"{safe_name}_failures.csv"
    failures_df.to_csv(fail_csv, index=False)

    return {
        "metrics_json": metrics_path,
        "outcomes_csv": all_csv,
        "failures_csv": fail_csv,
    }
