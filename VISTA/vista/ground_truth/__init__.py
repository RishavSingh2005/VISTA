"""Independent geometric and scene-graph ground-truth engine."""

from vista.ground_truth.geometry import (
    calculate_distance,
    calculate_relative_position,
    check_overlap,
    object_polygon,
    overlap_area,
)
from vista.ground_truth.scene_graph import SceneGraph
from vista.ground_truth.visibility import (
    check_visibility,
    compute_occlusion_ratio,
    is_property_visible,
)

__all__ = [
    "SceneGraph",
    "calculate_distance",
    "calculate_relative_position",
    "check_overlap",
    "check_visibility",
    "compute_occlusion_ratio",
    "is_property_visible",
    "object_polygon",
    "overlap_area",
]
