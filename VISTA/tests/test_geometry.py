"""Tests for geometric calculations and SceneGraph ground-truth queries."""

from __future__ import annotations

from vista.ground_truth.geometry import (
    calculate_distance,
    calculate_relative_position,
    check_overlap,
)
from vista.ground_truth.scene_graph import SceneGraph
from vista.scene.objects import (
    ComplexityLevel,
    ObjectCategory,
    SceneObject,
    VisibilityState,
    WarehouseLayout,
    WarehouseScene,
)


def _sample_scene() -> WarehouseScene:
    return WarehouseScene(
        scene_id="geom_test",
        seed=1,
        layout=WarehouseLayout.OPEN_STAGING,
        complexity=ComplexityLevel.LOW,
        objects=[
            SceneObject(
                object_id="safety_zone_01",
                category=ObjectCategory.SAFETY_ZONE,
                x=200.0,
                y=200.0,
                width=140.0,
                height=140.0,
                z_index=0,
            ),
            SceneObject(
                object_id="forklift_01",
                category=ObjectCategory.FORKLIFT,
                x=200.0,
                y=200.0,
                width=50.0,
                height=30.0,
                z_index=3,
            ),
            SceneObject(
                object_id="pallet_01",
                category=ObjectCategory.PALLET,
                x=290.0,
                y=200.0,
                width=40.0,
                height=40.0,
                z_index=1,
            ),
            SceneObject(
                object_id="pallet_02",
                category=ObjectCategory.PALLET,
                x=500.0,
                y=200.0,
                width=40.0,
                height=40.0,
                z_index=1,
            ),
            SceneObject(
                object_id="obstacle_01",
                category=ObjectCategory.OBSTACLE,
                x=395.0,
                y=200.0,
                width=36.0,
                height=36.0,
                z_index=2,
            ),
            SceneObject(
                object_id="box_hidden",
                category=ObjectCategory.BOX,
                x=210.0,
                y=210.0,
                width=24.0,
                height=24.0,
                z_index=1,
                visibility=VisibilityState.OCCLUDED,
            ),
        ],
    )


def test_distance_and_relative_position() -> None:
    sg = SceneGraph(_sample_scene())
    f1 = sg.get("forklift_01")
    p1 = sg.get("pallet_01")
    assert f1 is not None and p1 is not None

    assert calculate_distance(f1, p1, mode="center") == 90.0
    assert calculate_distance(f1, p1, mode="edge") == 45.0
    assert calculate_relative_position(p1, f1, axis="horizontal") == "right"
    assert calculate_relative_position(f1, p1, axis="horizontal") == "left"


def test_nearest_object_and_zone_membership() -> None:
    sg = SceneGraph(_sample_scene())
    nearest_id, dist, is_tie = sg.find_nearest_object("forklift_01", candidate_category=ObjectCategory.PALLET)
    assert nearest_id == "pallet_01"
    assert dist == 90.0
    assert is_tie is False

    members = sg.check_zone_membership("safety_zone_01", visible_only=True)
    assert members == ["forklift_01"]


def test_path_obstruction_and_occluded_exclusion() -> None:
    sg = SceneGraph(_sample_scene())
    blockers = sg.find_objects_in_path("pallet_01", "pallet_02")
    assert blockers == ["obstacle_01"]

    # Occluded box_hidden must be excluded when visible_only=True
    assert sg.count_objects(category=ObjectCategory.BOX, visible_only=True) == 0
    assert sg.count_objects(category=ObjectCategory.BOX, visible_only=False) == 1


def test_overlap_detection() -> None:
    sg = SceneGraph(_sample_scene())
    f1 = sg.get("forklift_01")
    z1 = sg.get("safety_zone_01")
    p2 = sg.get("pallet_02")
    assert f1 is not None and z1 is not None and p2 is not None

    assert check_overlap(f1, z1) is True
    assert check_overlap(f1, p2) is False
