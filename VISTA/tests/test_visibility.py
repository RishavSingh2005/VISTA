"""Tests for existence, visibility, occlusion, and property determinability."""

from __future__ import annotations

from vista.ground_truth.scene_graph import SceneGraph
from vista.ground_truth.visibility import (
    check_visibility,
    compute_occlusion_ratio,
    is_property_visible,
)
from vista.scene.objects import (
    ComplexityLevel,
    ObjectCategory,
    SceneObject,
    VisibilityState,
    WarehouseLayout,
    WarehouseScene,
)


def test_property_visibility_distinction() -> None:
    """Visible worker with hidden helmet property must report property as not determinable."""
    worker = SceneObject(
        object_id="worker_01",
        category=ObjectCategory.WORKER,
        x=300.0,
        y=300.0,
        width=28.0,
        height=28.0,
        attributes={"has_helmet": True, "helmet_color": "yellow"},
        property_visibility={"has_helmet": True, "helmet_color": False},
    )
    scene = WarehouseScene(
        scene_id="vis_test",
        seed=1,
        layout=WarehouseLayout.OPEN_STAGING,
        complexity=ComplexityLevel.LOW,
        objects=[worker],
    )
    sg = SceneGraph(scene)

    val, determinable = sg.get_visible_attribute("worker_01", "helmet_color")
    assert val is None
    assert determinable is False

    val2, det2 = sg.get_visible_attribute("worker_01", "has_helmet")
    assert val2 is True
    assert det2 is True


def test_full_occlusion_and_non_existence() -> None:
    """Occluded or non-existent objects cannot expose visible properties."""
    hidden = SceneObject(
        object_id="box_01",
        category=ObjectCategory.BOX,
        x=150.0,
        y=150.0,
        width=25.0,
        height=25.0,
        z_index=1,
        attributes={"color": "red_hazard"},
        visibility=VisibilityState.OCCLUDED,
    )
    missing = SceneObject(
        object_id="box_02",
        category=ObjectCategory.BOX,
        x=250.0,
        y=250.0,
        width=25.0,
        height=25.0,
        exists=False,
        attributes={"color": "cardboard"},
    )
    assert check_visibility(hidden) == VisibilityState.OCCLUDED
    assert check_visibility(missing) == VisibilityState.OCCLUDED
    assert is_property_visible(hidden, "color") is False
    assert is_property_visible(missing, "color") is False


def test_geometric_occlusion_ratio() -> None:
    """Higher-z-index object covering lower-z-index object yields accurate occlusion ratio."""
    box = SceneObject(
        object_id="box_01",
        category=ObjectCategory.BOX,
        x=200.0,
        y=200.0,
        width=30.0,
        height=30.0,
        z_index=1,
    )
    rack = SceneObject(
        object_id="rack_01",
        category=ObjectCategory.STORAGE_RACK,
        x=200.0,
        y=200.0,
        width=60.0,
        height=40.0,
        z_index=3,
    )
    ratio = compute_occlusion_ratio(box, [rack])
    assert ratio == 1.0
