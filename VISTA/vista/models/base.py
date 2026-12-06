"""Abstract model interface, standardized prompting, and safe JSON parsing."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from typing import Any

from PIL import Image
from pydantic import BaseModel, Field, ValidationError


class ModelStructuredResponse(BaseModel):
    """Expected structured JSON output from evaluated multimodal models."""

    answer: str | int | float | bool | list[str] | None = None
    answerable: bool = True
    evidence: list[str] = Field(default_factory=list)


class ModelCallResult(BaseModel):
    """Full audit record of a single model evaluation call."""

    model_name: str
    task_id: str
    condition: str = "clean"
    prompt: str
    raw_response: str | None = None
    parsed_response: ModelStructuredResponse | None = None
    error_status: str | None = None
    latency_ms: float = 0.0
    timestamp: str


def build_task_prompt(question: str, image_present: bool = True) -> str:
    """Construct identical, neutral task instructions without leaking ground truth."""
    context_note = (
        "Examine the attached 2D top-down industrial warehouse image carefully."
        if image_present
        else "No image is provided for this diagnostic check. Answer only if logically certain, otherwise set answerable=false."
    )
    return (
        f"{context_note}\n"
        "Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{"answer": <string, number, or boolean>, "answerable": <true or false>, '
        '"evidence": [<list of referenced object IDs visible in the scene>]}\n'
        "Rules:\n"
        "- If the image lacks sufficient visual evidence to determine the answer, "
        'set "answerable": false and "answer": "insufficient_evidence".\n'
        "- Use exact object IDs shown in the scene (category_NN format) when asked for an object ID.\n"
        "- Do not include markdown fences or extra commentary outside the JSON.\n\n"
        f"Question: {question}"
    )


def parse_model_json(raw_text: str | None) -> tuple[ModelStructuredResponse | None, str | None]:
    """Safely parse raw model text into ModelStructuredResponse.

    Returns (parsed_response, error_status).
    """
    if raw_text is None or not raw_text.strip():
        return None, "empty_response"

    cleaned = raw_text.strip()
    # Strip optional ```json ... ``` markdown wrappers
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError:
        return None, "invalid_json"

    if not isinstance(data, dict):
        return None, "invalid_json_type"

    try:
        parsed = ModelStructuredResponse.model_validate(data)
        return parsed, None
    except ValidationError:
        return None, "schema_validation_error"


class BaseVisionModel(ABC):
    """Modular provider interface for multimodal models."""

    model_name: str

    @abstractmethod
    def evaluate(
        self,
        task_id: str,
        question: str,
        image: Image.Image | None,
        condition: str = "clean",
    ) -> ModelCallResult:
        """Evaluate a single visual (or text-only) task and return a ModelCallResult."""
