"""Deterministic 2D geometric calculations using Shapely."""

from __future__ import annotations

import math
from typing import Literal

from shapely.geometry import LineString, Polygon

from vista.scene.objects import SceneObject


def object_polygon(obj: SceneObject) -> Polygon:
    """Build a Shapely Polygon from a SceneObject's oriented corners."""
    return Polygon(obj.corners())


def calculate_distance(
    obj_a: SceneObject,
    obj_b: SceneObject,
    mode: Literal["center", "edge"] = "center",
) -> float:
    """Compute Euclidean distance in pixels between two objects.

    Args:
        obj_a: First scene object.
        obj_b: Second scene object.
        mode: 'center' for center-to-center distance, 'edge' for polygon boundary distance.
    """
    if mode == "center":
        return round(math.hypot(obj_a.x - obj_b.x, obj_a.y - obj_b.y), 3)
    if mode == "edge":
        return round(object_polygon(obj_a).distance(object_polygon(obj_b)), 3)
    raise ValueError(f"Unsupported distance mode: {mode}")


def check_overlap(obj_a: SceneObject, obj_b: SceneObject) -> bool:
    """Return True if two objects have positive geometric intersection area."""
    return object_polygon(obj_a).intersection(object_polygon(obj_b)).area > 1e-6


def overlap_area(obj_a: SceneObject, obj_b: SceneObject) -> float:
    """Return intersection area in square pixels between two objects."""
    return round(object_polygon(obj_a).intersection(object_polygon(obj_b)).area, 3)


def overlap_ratio(inner: SceneObject, container: SceneObject) -> float:
    """Return fraction of `inner`'s area that lies inside `container`."""
    poly_inner = object_polygon(inner)
    if poly_inner.area <= 1e-6:
        return 0.0
    inter = poly_inner.intersection(object_polygon(container)).area
    return round(inter / poly_inner.area, 4)


def calculate_relative_position(
    target: SceneObject,
    reference: SceneObject,
    axis: Literal["horizontal", "vertical"] = "horizontal",
    margin: float = 16.0,
) -> str:
    """Determine the relative position of `target` with respect to `reference`.

    Returns 'left'/'right' (horizontal) or 'above'/'below' (vertical),
    or 'aligned' if the separation is within `margin` pixels.
    """
    if axis == "horizontal":
        dx = target.x - reference.x
        if abs(dx) < margin:
            return "aligned"
        return "right" if dx > 0 else "left"
    if axis == "vertical":
        dy = target.y - reference.y
        if abs(dy) < margin:
            return "aligned"
        return "below" if dy > 0 else "above"
    raise ValueError(f"Unsupported axis: {axis}")


def corridor_polygon(
    obj_a: SceneObject,
    obj_b: SceneObject,
    corridor_width: float = 28.0,
) -> Polygon:
    """Create a buffered corridor polygon connecting the centers of two objects."""
    line = LineString([(obj_a.x, obj_a.y), (obj_b.x, obj_b.y)])
    return line.buffer(corridor_width / 2.0, cap_style="flat")
