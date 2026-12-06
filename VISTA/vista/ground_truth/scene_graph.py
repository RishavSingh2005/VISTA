"""Structured Scene Graph and deterministic ground-truth query engine."""

from __future__ import annotations

from typing import Any, Literal

from vista.ground_truth.geometry import (
    calculate_distance,
    calculate_relative_position,
    check_overlap,
    corridor_polygon,
    object_polygon,
    overlap_ratio,
)
from vista.ground_truth.visibility import check_visibility, is_property_visible
from vista.scene.objects import (
    ObjectCategory,
    SceneObject,
    VisibilityState,
    WarehouseScene,
)


class SceneGraph:
    """Independent programmatic ground-truth engine derived from WarehouseScene."""

    def __init__(self, scene: WarehouseScene) -> None:
        self.scene = scene
        self._objects_by_id: dict[str, SceneObject] = {
            obj.object_id: obj for obj in scene.objects
        }

    def get(self, object_id: str) -> SceneObject | None:
        """Retrieve an object by ID, or None if absent."""
        return self._objects_by_id.get(object_id)

    def list_objects(
        self,
        category: ObjectCategory | str | None = None,
        visible_only: bool = True,
        existing_only: bool = True,
        **attr_filters: Any,
    ) -> list[SceneObject]:
        """Filter scene objects by category, existence, visibility, and attributes."""
        cat_enum = ObjectCategory(category) if category is not None else None
        results: list[SceneObject] = []
        for obj in self.scene.objects:
            if existing_only and not obj.exists:
                continue
            if visible_only and check_visibility(obj) == VisibilityState.OCCLUDED:
                continue
            if cat_enum is not None and obj.category != cat_enum:
                continue
            if any(obj.attributes.get(k) != v for k, v in attr_filters.items()):
                continue
            results.append(obj)
        return sorted(results, key=lambda o: o.object_id)

    def count_objects(
        self,
        category: ObjectCategory | str | None = None,
        visible_only: bool = True,
        **attr_filters: Any,
    ) -> int:
        """Count objects matching the given criteria."""
        return len(
            self.list_objects(
                category=category,
                visible_only=visible_only,
                **attr_filters,
            )
        )

    def find_nearest_object(
        self,
        reference_id: str,
        candidate_category: ObjectCategory | str | None = None,
        visible_only: bool = True,
        mode: Literal["center", "edge"] = "center",
        min_tie_gap: float = 8.0,
    ) -> tuple[str | None, float | None, bool]:
        """Find the nearest object to `reference_id`.

        Returns:
            (nearest_object_id, distance_px, is_ambiguous_tie)
        """
        ref = self.get(reference_id)
        if ref is None or not ref.exists:
            return None, None, False

        candidates = [
            obj
            for obj in self.list_objects(
                category=candidate_category, visible_only=visible_only
            )
            if obj.object_id != reference_id
        ]
        if not candidates:
            return None, None, False

        scored = sorted(
            ((calculate_distance(ref, c, mode=mode), c.object_id) for c in candidates),
            key=lambda item: (item[0], item[1]),
        )
        best_dist, best_id = scored[0]
        is_tie = len(scored) > 1 and (scored[1][0] - best_dist) < min_tie_gap
        return best_id, best_dist, is_tie

    def check_zone_membership(
        self,
        zone_id: str,
        candidate_category: ObjectCategory | str | None = None,
        visible_only: bool = True,
        min_overlap_ratio: float = 0.25,
    ) -> list[str]:
        """Return sorted object IDs whose area overlaps `zone_id` by at least `min_overlap_ratio`."""
        zone = self.get(zone_id)
        if zone is None or not zone.exists:
            return []

        members: list[str] = []
        for obj in self.list_objects(
            category=candidate_category, visible_only=visible_only
        ):
            if obj.object_id == zone_id or obj.is_floor_zone():
                continue
            if overlap_ratio(obj, zone) >= min_overlap_ratio:
                members.append(obj.object_id)
        return sorted(members)

    def find_objects_in_path(
        self,
        start_id: str,
        end_id: str,
        corridor_width: float = 28.0,
        visible_only: bool = True,
    ) -> list[str]:
        """Find solid objects intersecting the straight-line corridor between two objects."""
        start_obj = self.get(start_id)
        end_obj = self.get(end_id)
        if start_obj is None or end_obj is None:
            return []

        corridor = corridor_polygon(start_obj, end_obj, corridor_width=corridor_width)
        blockers: list[str] = []
        for obj in self.list_objects(visible_only=visible_only):
            if obj.object_id in {start_id, end_id} or obj.is_floor_zone():
                continue
            if corridor.intersection(object_polygon(obj)).area > 1e-6:
                blockers.append(obj.object_id)
        return sorted(blockers)

    def get_relative_position(
        self,
        target_id: str,
        reference_id: str,
        axis: Literal["horizontal", "vertical"] = "horizontal",
        margin: float = 16.0,
    ) -> str | None:
        """Compute relative position ('left'/'right' or 'above'/'below'/'aligned')."""
        target = self.get(target_id)
        ref = self.get(reference_id)
        if target is None or ref is None:
            return None
        return calculate_relative_position(target, ref, axis=axis, margin=margin)

    def get_visible_attribute(
        self, object_id: str, attr_name: str
    ) -> tuple[Any, bool]:
        """Return (attribute_value_or_None, is_determinable_from_image)."""
        obj = self.get(object_id)
        if obj is None:
            return None, False
        if not is_property_visible(obj, attr_name):
            return None, False
        return obj.attributes.get(attr_name), True

    def find_overlapping_pairs(
        self,
        category_a: ObjectCategory | str | None = None,
        category_b: ObjectCategory | str | None = None,
    ) -> list[tuple[str, str]]:
        """Return sorted pairs of overlapping objects."""
        objs_a = self.list_objects(category=category_a, visible_only=True)
        objs_b = self.list_objects(category=category_b, visible_only=True)
        pairs: set[tuple[str, str]] = set()
        for a in objs_a:
            for b in objs_b:
                if a.object_id >= b.object_id:
                    continue
                if check_overlap(a, b):
                    pairs.add((a.object_id, b.object_id))
        return sorted(pairs)

    def to_dict(self) -> dict[str, Any]:
        """Export structured scene graph summary."""
        return {
            "scene_id": self.scene.scene_id,
            "seed": self.scene.seed,
            "nodes": [
                {
                    "object_id": obj.object_id,
                    "category": obj.category.value,
                    "center": [obj.x, obj.y],
                    "size": [obj.width, obj.height],
                    "rotation_deg": obj.rotation_deg,
                    "exists": obj.exists,
                    "visibility": obj.visibility.value,
                    "attributes": obj.attributes,
                    "property_visibility": obj.property_visibility,
                }
                for obj in self.scene.objects
            ],
        }
