"""Pydantic schemas and enums for VISTA visual reasoning tasks."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class TaskCategory(str, Enum):
    """Six core visual reasoning categories in VISTA."""

    OBJECT_ATTRIBUTE = "object_and_attribute"
    SPATIAL_RELATIONSHIP = "spatial_relationships"
    DISTANCE_GEOMETRIC = "distance_and_geometric"
    ZONE_PATH = "zone_and_path"
    MULTI_CONDITION = "multi_condition"
    VISIBILITY_UNCERTAINTY = "visibility_and_uncertainty"


class DifficultyLevel(str, Enum):
    """Task reasoning difficulty tiers."""

    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class VisualTask(BaseModel):
    """Single verifiable visual reasoning task grounded in a WarehouseScene."""

    task_id: str = Field(..., min_length=1)
    scene_id: str = Field(..., min_length=1)
    seed: int = Field(..., ge=0)
    split: str = Field(default="dev", pattern="^(dev|eval|held_out)$")
    category: TaskCategory
    difficulty: DifficultyLevel
    question: str = Field(..., min_length=5)
    ground_truth: str | int | bool | list[str]
    answerable: bool = Field(default=True)
    evidence_ids: list[str] = Field(default_factory=list)
    query_spec: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
