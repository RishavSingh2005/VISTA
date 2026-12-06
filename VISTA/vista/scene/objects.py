"""Structured data models for 2D industrial warehouse scenes."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class ObjectCategory(str, Enum):
    """Supported object and zone categories in a VISTA warehouse scene."""

    STORAGE_RACK = "storage_rack"
    SHELF = "shelf"
    WORKER = "worker"
    FORKLIFT = "forklift"
    PALLET = "pallet"
    BOX = "box"
    SAFETY_ZONE = "safety_zone"
    WALKWAY = "walkway"
    OBSTACLE = "obstacle"


class WarehouseLayout(str, Enum):
    """Supported procedural warehouse layout patterns."""

    AISLE_GRID = "aisle_grid"
    CROSS_DOCK = "cross_dock"
    OPEN_STAGING = "open_staging"


class ComplexityLevel(str, Enum):
    """Scene density / complexity tiers."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class VisibilityState(str, Enum):
    """Visual visibility status of an object in the rendered image."""

    VISIBLE = "visible"
    PARTIAL = "partial"
    OCCLUDED = "occluded"


def get_oriented_corners(
    x: float,
    y: float,
    width: float,
    height: float,
    rotation_deg: float = 0.0,
) -> list[tuple[float, float]]:
    """Compute the 4 corner coordinates (top-left, top-right, bottom-right, bottom-left)
    of an oriented rectangle centered at (x, y).

    Both the Pillow renderer and the Shapely ground-truth engine use this
    function so rendered pixels and geometric polygons stay synchronized.
    """
    hw = width / 2.0
    hh = height / 2.0
    local_corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    rad = math.radians(rotation_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    return [
        (
            round(x + lx * cos_a - ly * sin_a, 3),
            round(y + lx * sin_a + ly * cos_a, 3),
        )
        for lx, ly in local_corners
    ]


class SceneObject(BaseModel):
    """Single object or floor zone in a warehouse scene."""

    object_id: str = Field(..., min_length=1)
    category: ObjectCategory
    x: float = Field(..., description="Center X coordinate in pixels")
    y: float = Field(..., description="Center Y coordinate in pixels")
    width: float = Field(..., gt=0.0)
    height: float = Field(..., gt=0.0)
    rotation_deg: float = Field(default=0.0, ge=0.0, lt=360.0)
    z_index: int = Field(default=1, ge=0)
    label: str | None = Field(default=None)
    attributes: dict[str, Any] = Field(default_factory=dict)

    # Research distinction: existence vs. object visibility vs. property visibility
    exists: bool = Field(default=True)
    visibility: VisibilityState = Field(default=VisibilityState.VISIBLE)
    property_visibility: dict[str, bool] = Field(default_factory=dict)
    occluded_by: str | None = Field(default=None)

    def corners(self) -> list[tuple[float, float]]:
        """Return the 4 rotated corner points of this object."""
        return get_oriented_corners(
            self.x, self.y, self.width, self.height, self.rotation_deg
        )

    def is_floor_zone(self) -> bool:
        """Return True if this object represents a floor marking/zone."""
        return self.category in {ObjectCategory.SAFETY_ZONE, ObjectCategory.WALKWAY}


class WarehouseCanvas(BaseModel):
    """Warehouse boundary and rendering canvas configuration."""

    width: int = Field(default=1024, gt=0)
    height: int = Field(default=768, gt=0)
    margin: int = Field(default=36, ge=0)
    background_color: str = Field(default="#E5E7EB")
    wall_color: str = Field(default="#374151")
    brightness_factor: float = Field(default=1.0, gt=0.0, le=2.5)


class WarehouseScene(BaseModel):
    """Complete, self-contained metadata for a generated warehouse scene."""

    scene_id: str = Field(..., min_length=1)
    seed: int = Field(..., ge=0)
    generator_version: str = Field(default="0.1.0")
    layout: WarehouseLayout
    complexity: ComplexityLevel
    canvas: WarehouseCanvas = Field(default_factory=WarehouseCanvas)
    objects: list[SceneObject] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_unique_object_ids(self) -> WarehouseScene:
        seen: set[str] = set()
        for obj in self.objects:
            if obj.object_id in seen:
                raise ValueError(f"Duplicate object_id in scene: {obj.object_id}")
            seen.add(obj.object_id)
        return self

    def get_object(self, object_id: str) -> SceneObject | None:
        """Look up an object by its unique ID."""
        for obj in self.objects:
            if obj.object_id == object_id:
                return obj
        return None
