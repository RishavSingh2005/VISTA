"""Offline mock/baseline model for deterministic unit and integration testing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable

from PIL import Image

from vista.models.base import (
    BaseVisionModel,
    ModelCallResult,
    build_task_prompt,
    parse_model_json,
)


class MockVisionModel(BaseVisionModel):
    """Deterministic mock model used in unit tests and offline dry runs."""

    def __init__(
        self,
        model_name: str = "mock-baseline-v1",
        responder: Callable[[str, str, Image.Image | None, str], str] | None = None,
    ) -> None:
        self.model_name = model_name
        self._responder = responder

    def evaluate(
        self,
        task_id: str,
        question: str,
        image: Image.Image | None,
        condition: str = "clean",
    ) -> ModelCallResult:
        prompt = build_task_prompt(question, image_present=(image is not None))
        if self._responder is not None:
            raw = self._responder(task_id, question, image, condition)
        elif image is None:
            raw = '{"answer": "insufficient_evidence", "answerable": false, "evidence": []}'
        else:
            raw = '{"answer": "unknown", "answerable": true, "evidence": []}'

        parsed, err = parse_model_json(raw)
        return ModelCallResult(
            model_name=self.model_name,
            task_id=task_id,
            condition=condition,
            prompt=prompt,
            raw_response=raw,
            parsed_response=parsed,
            error_status=err,
            latency_ms=1.0,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
