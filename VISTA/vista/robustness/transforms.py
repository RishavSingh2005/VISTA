"""Controlled visual degradation transforms preserving provenance and answerability."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from pydantic import BaseModel, Field

from vista.tasks.templates import VisualTask


class RobustnessTransformType(str, Enum):
    """Six controlled visual degradation modes."""

    GAUSSIAN_BLUR = "gaussian_blur"
    BRIGHTNESS_VARIATION = "brightness_variation"
    PARTIAL_OCCLUSION = "partial_occlusion"
    VISUAL_CLUTTER = "visual_clutter"
    RESOLUTION_REDUCTION = "resolution_reduction"
    GAUSSIAN_NOISE = "gaussian_noise"


class RobustnessRecord(BaseModel):
    """Metadata linking a degraded image back to its clean task and ground truth."""

    transformed_task_id: str
    original_task_id: str
    transform_type: RobustnessTransformType
    params: dict[str, Any] = Field(default_factory=dict)
    original_ground_truth: str | int | bool | list[str]
    expected_answerable: bool
    seed: int
    image_path: str | None = None


def apply_robustness_transform(
    image: Image.Image,
    transform_type: RobustnessTransformType | str,
    seed: int = 42,
    **params: Any,
) -> tuple[Image.Image, dict[str, Any]]:
    """Apply a deterministic visual degradation to an RGB Pillow image.

    Returns (transformed_image, resolved_params).
    """
    t_enum = RobustnessTransformType(transform_type)
    rng = np.random.default_rng(seed)
    img = image.convert("RGB")
    w, h = img.size

    if t_enum == RobustnessTransformType.GAUSSIAN_BLUR:
        radius = float(params.get("radius", 2.0))
        return img.filter(ImageFilter.GaussianBlur(radius=radius)), {"radius": radius}

    if t_enum == RobustnessTransformType.BRIGHTNESS_VARIATION:
        factor = float(params.get("factor", 0.55))
        return ImageEnhance.Brightness(img).enhance(factor), {"factor": factor}

    if t_enum == RobustnessTransformType.PARTIAL_OCCLUSION:
        num_patches = int(params.get("num_patches", 2))
        patch_size = int(params.get("patch_size", 70))
        out = img.copy()
        draw = ImageDraw.Draw(out)
        for _ in range(num_patches):
            px = int(rng.integers(40, max(41, w - patch_size - 40)))
            py = int(rng.integers(40, max(41, h - patch_size - 40)))
            draw.rectangle([px, py, px + patch_size, py + patch_size], fill="#1F2937")
        return out, {"num_patches": num_patches, "patch_size": patch_size}

    if t_enum == RobustnessTransformType.VISUAL_CLUTTER:
        num_marks = int(params.get("num_marks", 18))
        out = img.copy()
        draw = ImageDraw.Draw(out)
        for _ in range(num_marks):
            x1 = int(rng.integers(40, w - 40))
            y1 = int(rng.integers(40, h - 40))
            x2 = int(np.clip(x1 + rng.integers(-45, 45), 40, w - 40))
            y2 = int(np.clip(y1 + rng.integers(-45, 45), 40, h - 40))
            draw.line([(x1, y1), (x2, y2)], fill="#9CA3AF", width=2)
        return out, {"num_marks": num_marks}

    if t_enum == RobustnessTransformType.RESOLUTION_REDUCTION:
        scale = float(params.get("scale", 0.35))
        small_w = max(32, int(w * scale))
        small_h = max(32, int(h * scale))
        down = img.resize((small_w, small_h), resample=Image.Resampling.BILINEAR)
        up = down.resize((w, h), resample=Image.Resampling.NEAREST)
        return up, {"scale": scale}

    if t_enum == RobustnessTransformType.GAUSSIAN_NOISE:
        sigma = float(params.get("sigma", 18.0))
        arr = np.asarray(img, dtype=np.float32)
        noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
        noisy = np.clip(arr + noise, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB"), {"sigma": sigma}

    raise ValueError(f"Unsupported transform type: {t_enum}")


def create_robustness_record(
    task: VisualTask,
    image: Image.Image,
    transform_type: RobustnessTransformType,
    seed: int,
    output_path: Path | None = None,
    **params: Any,
) -> tuple[RobustnessRecord, Image.Image]:
    """Apply transform and construct a provenance-complete RobustnessRecord."""
    transformed_img, resolved_params = apply_robustness_transform(
        image, transform_type, seed=seed, **params
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        transformed_img.save(output_path, format="PNG")

    record = RobustnessRecord(
        transformed_task_id=f"{task.task_id}__rob_{transform_type.value}",
        original_task_id=task.task_id,
        transform_type=transform_type,
        params=resolved_params,
        original_ground_truth=task.ground_truth,
        expected_answerable=task.answerable,
        seed=seed,
        image_path=str(output_path) if output_path is not None else None,
    )
    return record, transformed_img
