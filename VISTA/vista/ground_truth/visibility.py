"""Visibility, occlusion, and property-determinability logic."""

from __future__ import annotations

from vista.ground_truth.geometry import object_polygon
from vista.scene.objects import SceneObject, VisibilityState


def check_visibility(obj: SceneObject) -> VisibilityState:
    """Return effective visibility state for an object."""
    if not obj.exists:
        return VisibilityState.OCCLUDED
    return obj.visibility


def is_property_visible(obj: SceneObject, prop_name: str) -> bool:
    """Return True only if the object exists, is not fully occluded,
    and the requested attribute is visibly determinable.
    """
    if not obj.exists or obj.visibility == VisibilityState.OCCLUDED:
        return False
    if prop_name not in obj.attributes:
        return False
    return bool(obj.property_visibility.get(prop_name, True))


def compute_occlusion_ratio(
    target: SceneObject,
    potential_occluders: list[SceneObject],
) -> float:
    """Compute fraction of `target`'s area covered by higher-z-index solid objects."""
    target_poly = object_polygon(target)
    if target_poly.area <= 1e-6:
        return 0.0

    covered_area = 0.0
    union_poly = None
    for other in potential_occluders:
        if other.object_id == target.object_id:
            continue
        if not other.exists or other.visibility == VisibilityState.OCCLUDED:
            continue
        if other.is_floor_zone() or other.z_index <= target.z_index:
            continue
        inter = target_poly.intersection(object_polygon(other))
        if not inter.is_empty:
            union_poly = inter if union_poly is None else union_poly.union(inter)

    if union_poly is not None:
        covered_area = union_poly.area
    return round(min(1.0, covered_area / target_poly.area), 4)
