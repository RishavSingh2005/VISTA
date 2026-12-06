"""Tests for procedural warehouse scene generation and deterministic rendering."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest

from vista.scene.generator import WarehouseSceneGenerator, load_scene, save_scene
from vista.scene.objects import (
    ComplexityLevel,
    ObjectCategory,
    SceneObject,
    WarehouseLayout,
    WarehouseScene,
)
from vista.scene.renderer import WarehouseRenderer


def _image_bytes(scene: WarehouseScene) -> bytes:
    renderer = WarehouseRenderer()
    img = renderer.render(scene)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_deterministic_reproducibility() -> None:
    """Same seed, layout, and complexity must produce identical metadata and PNG bytes."""
    gen = WarehouseSceneGenerator()
    scene_a = gen.generate(seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.MEDIUM)
    scene_b = gen.generate(seed=42, layout=WarehouseLayout.AISLE_GRID, complexity=ComplexityLevel.MEDIUM)

    assert scene_a.model_dump() == scene_b.model_dump()
    assert _image_bytes(scene_a) == _image_bytes(scene_b)


def test_different_seeds_produce_different_scenes() -> None:
    """Different seeds must produce distinct object placements."""
    gen = WarehouseSceneGenerator()
    scene_a = gen.generate(seed=101, layout=WarehouseLayout.OPEN_STAGING, complexity=ComplexityLevel.LOW)
    scene_b = gen.generate(seed=202, layout=WarehouseLayout.OPEN_STAGING, complexity=ComplexityLevel.LOW)

    assert scene_a.model_dump() != scene_b.model_dump()


@pytest.mark.parametrize("layout", list(WarehouseLayout))
@pytest.mark.parametrize("complexity", list(ComplexityLevel))
def test_all_layouts_and_complexities_fit_within_bounds(
    layout: WarehouseLayout,
    complexity: ComplexityLevel,
) -> None:
    """All generated objects must lie within the warehouse canvas boundaries."""
    gen = WarehouseSceneGenerator()
    scene = gen.generate(seed=7, layout=layout, complexity=complexity)

    c = scene.canvas
    for obj in scene.objects:
        for px, py in obj.corners():
            assert c.margin <= px <= c.width - c.margin
            assert c.margin <= py <= c.height - c.margin


def test_scene_json_roundtrip(tmp_path: Path) -> None:
    """Saving and loading a scene preserves exact model equality."""
    gen = WarehouseSceneGenerator()
    scene = gen.generate(seed=15, layout=WarehouseLayout.CROSS_DOCK, complexity=ComplexityLevel.LOW)

    out_file = tmp_path / "scene_15.json"
    save_scene(scene, out_file)
    loaded = load_scene(out_file)
    assert loaded.model_dump() == scene.model_dump()


def test_duplicate_object_id_rejected() -> None:
    """WarehouseScene must reject duplicate object IDs."""
    obj = SceneObject(
        object_id="box_01",
        category=ObjectCategory.BOX,
        x=200.0,
        y=200.0,
        width=30.0,
        height=30.0,
    )
    with pytest.raises(ValueError, match="Duplicate object_id"):
        WarehouseScene(
            scene_id="bad_scene",
            seed=1,
            layout=WarehouseLayout.AISLE_GRID,
            complexity=ComplexityLevel.LOW,
            objects=[obj, obj],
        )


def test_empty_scene_renders_cleanly() -> None:
    """Edge case: an empty scene with zero objects must still render without error."""
    scene = WarehouseScene(
        scene_id="empty_scene",
        seed=0,
        layout=WarehouseLayout.OPEN_STAGING,
        complexity=ComplexityLevel.LOW,
        objects=[],
    )
    img = WarehouseRenderer().render(scene)
    assert img.size == (scene.canvas.width, scene.canvas.height)
