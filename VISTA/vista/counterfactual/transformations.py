"""Controlled counterfactual scene transformations (invariance vs. equivariance)."""

from __future__ import annotations

from enum import Enum

from vista.scene.objects import VisibilityState, WarehouseScene


class CounterfactualType(str, Enum):
    """Supported counterfactual transformation types."""

    # Invariance: irrelevant visual modification (answer must stay the same)
    INVARIANCE_BRIGHTNESS = "invariance_brightness"
    INVARIANCE_IRRELEVANT_ROTATION = "invariance_irrelevant_rotation"

    # Equivariance: relevant spatial/structural modification (answer must change)
    EQUIVARIANCE_POSITION_SWAP = "equivariance_position_swap"
    EQUIVARIANCE_OBJECT_MOVE = "equivariance_object_move"
    EQUIVARIANCE_OBJECT_REMOVAL = "equivariance_object_removal"
    EQUIVARIANCE_OCCLUSION_CHANGE = "equivariance_occlusion_change"
    EQUIVARIANCE_SAFETY_ZONE_CHANGE = "equivariance_safety_zone_change"


def apply_brightness_invariance(
    scene: WarehouseScene,
    brightness_factor: float = 0.65,
    suffix: str = "cf_bright",
) -> WarehouseScene:
    """Create an invariant scene copy with altered canvas brightness."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    mod.canvas.brightness_factor = brightness_factor
    mod.metadata["counterfactual_type"] = CounterfactualType.INVARIANCE_BRIGHTNESS.value
    return mod


def apply_irrelevant_rotation(
    scene: WarehouseScene,
    target_id: str,
    angle_delta: float = 90.0,
    suffix: str = "cf_rot_inv",
) -> WarehouseScene:
    """Rotate a single object in place without changing its center (x, y)."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    obj = mod.get_object(target_id)
    if obj is None:
        raise ValueError(f"Cannot rotate missing object: {target_id}")
    obj.rotation_deg = (obj.rotation_deg + angle_delta) % 360.0
    mod.metadata["counterfactual_type"] = CounterfactualType.INVARIANCE_IRRELEVANT_ROTATION.value
    return mod


def apply_object_move(
    scene: WarehouseScene,
    target_id: str,
    new_x: float,
    new_y: float,
    suffix: str = "cf_move",
) -> WarehouseScene:
    """Move an object to a new (x, y) coordinate inside the warehouse."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    obj = mod.get_object(target_id)
    if obj is None:
        raise ValueError(f"Cannot move missing object: {target_id}")
    obj.x = round(new_x, 2)
    obj.y = round(new_y, 2)
    mod.metadata["counterfactual_type"] = CounterfactualType.EQUIVARIANCE_OBJECT_MOVE.value
    return mod


def apply_position_swap(
    scene: WarehouseScene,
    obj_a_id: str,
    obj_b_id: str,
    suffix: str = "cf_swap",
) -> WarehouseScene:
    """Swap the (x, y) positions of two objects in a deep-copied scene."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    obj_a = mod.get_object(obj_a_id)
    obj_b = mod.get_object(obj_b_id)
    if obj_a is None or obj_b is None:
        raise ValueError(f"Cannot swap missing objects: {obj_a_id}, {obj_b_id}")
    obj_a.x, obj_b.x = obj_b.x, obj_a.x
    obj_a.y, obj_b.y = obj_b.y, obj_a.y
    mod.metadata["counterfactual_type"] = CounterfactualType.EQUIVARIANCE_POSITION_SWAP.value
    return mod


def apply_object_removal(
    scene: WarehouseScene,
    target_id: str,
    suffix: str = "cf_remove",
) -> WarehouseScene:
    """Mark a target object as non-existent (`exists=False`)."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    obj = mod.get_object(target_id)
    if obj is None:
        raise ValueError(f"Cannot remove missing object: {target_id}")
    obj.exists = False
    mod.metadata["counterfactual_type"] = CounterfactualType.EQUIVARIANCE_OBJECT_REMOVAL.value
    return mod


def apply_occlusion_change(
    scene: WarehouseScene,
    target_id: str,
    visibility: VisibilityState = VisibilityState.OCCLUDED,
    suffix: str = "cf_occlude",
) -> WarehouseScene:
    """Change an object's visibility state (e.g., to OCCLUDED)."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    obj = mod.get_object(target_id)
    if obj is None:
        raise ValueError(f"Cannot occlude missing object: {target_id}")
    obj.visibility = visibility
    mod.metadata["counterfactual_type"] = CounterfactualType.EQUIVARIANCE_OCCLUSION_CHANGE.value
    return mod


def apply_safety_zone_resize(
    scene: WarehouseScene,
    zone_id: str,
    scale: float = 2.2,
    suffix: str = "cf_zone",
) -> WarehouseScene:
    """Resize a safety zone to alter zone membership."""
    mod = scene.model_copy(deep=True)
    mod.scene_id = f"{scene.scene_id}__{suffix}"
    zone = mod.get_object(zone_id)
    if zone is None:
        raise ValueError(f"Cannot resize missing zone: {zone_id}")
    zone.width = round(min(mod.canvas.width - 2 * mod.canvas.margin, zone.width * scale), 2)
    zone.height = round(min(mod.canvas.height - 2 * mod.canvas.margin, zone.height * scale), 2)
    mod.metadata["counterfactual_type"] = CounterfactualType.EQUIVARIANCE_SAFETY_ZONE_CHANGE.value
    return mod
