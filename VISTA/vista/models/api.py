"""Official Google Gemini multimodal API provider using google-genai."""

from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

from vista.models.base import (
    BaseVisionModel,
    ModelCallResult,
    build_task_prompt,
    parse_model_json,
)

logger = logging.getLogger(__name__)


class GeminiVisionModel(BaseVisionModel):
    """Multimodal evaluator backed by the official google-genai SDK."""

    def __init__(
        self,
        model_name: str | None = None,
        timeout_sec: float = 30.0,
        max_retries: int = 2,
    ) -> None:
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise RuntimeError(
                "GEMINI_API_KEY is missing or unset. Add it to your .env file."
            )
        # "gemini-2.5-flash" is access-limited per Google's current model
        # list (restricted to accounts that already used 2.5 models) --
        # verified live against https://ai.google.dev/gemini-api/docs/models
        # on 2026-12-03. "gemini-3.5-flash-lite" is the current
        # recommended-for-new-projects model, so it is the default here.
        self.model_name = model_name or os.getenv("VISTA_DEFAULT_MODEL", "gemini-3.5-flash-lite")
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._client = genai.Client(api_key=api_key)

    def evaluate(
        self,
        task_id: str,
        question: str,
        image: Image.Image | None,
        condition: str = "clean",
    ) -> ModelCallResult:
        prompt = build_task_prompt(question, image_present=(image is not None))
        contents: list[object] = [prompt]
        if image is not None:
            contents.append(image)

        last_error: str | None = None
        start_time = time.perf_counter()

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                raw_text = response.text if hasattr(response, "text") else str(response)
                parsed, parse_err = parse_model_json(raw_text)
                return ModelCallResult(
                    model_name=self.model_name,
                    task_id=task_id,
                    condition=condition,
                    prompt=prompt,
                    raw_response=raw_text,
                    parsed_response=parsed,
                    error_status=parse_err,
                    latency_ms=latency_ms,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                )
            except TimeoutError:
                last_error = "timeout"
            except Exception as exc:
                err_str = str(exc).lower()
                if "timeout" in err_str or "deadline" in err_str:
                    last_error = "timeout"
                elif "429" in err_str or "rate" in err_str or "quota" in err_str:
                    last_error = "rate_limit"
                    if attempt < self.max_retries:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                else:
                    last_error = f"api_error:{type(exc).__name__}"
                    logger.warning("Gemini API error on %s: %s", task_id, type(exc).__name__)
                if attempt < self.max_retries:
                    time.sleep(1.0 * (attempt + 1))

        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        return ModelCallResult(
            model_name=self.model_name,
            task_id=task_id,
            condition=condition,
            prompt=prompt,
            raw_response=None,
            parsed_response=None,
            error_status=last_error or "api_error",
            latency_ms=latency_ms,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
