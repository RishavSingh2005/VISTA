"""Deterministic procedural 2D warehouse scene generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from vista.scene.objects import (
    ComplexityLevel,
    ObjectCategory,
    SceneObject,
    VisibilityState,
    WarehouseCanvas,
    WarehouseLayout,
    WarehouseScene,
    get_oriented_corners,
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.json"

SOLID_CATEGORIES = {
    ObjectCategory.STORAGE_RACK,
    ObjectCategory.SHELF,
    ObjectCategory.FORKLIFT,
    ObjectCategory.PALLET,
    ObjectCategory.BOX,
    ObjectCategory.WORKER,
    ObjectCategory.OBSTACLE,
}


def load_generator_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load generator configuration from JSON."""
    path = config_path or DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _object_polygon(
    x: float, y: float, width: float, height: float, rotation_deg: float
) -> Polygon:
    return Polygon(get_oriented_corners(x, y, width, height, rotation_deg))


def _fits_inside_bounds(
    poly: Polygon, canvas: WarehouseCanvas, padding: float = 6.0
) -> bool:
    min_x = canvas.margin + padding
    min_y = canvas.margin + padding
    max_x = canvas.width - canvas.margin - padding
    max_y = canvas.height - canvas.margin - padding
    px1, py1, px2, py2 = poly.bounds
    return px1 >= min_x and py1 >= min_y and px2 <= max_x and py2 <= max_y


class WarehouseSceneGenerator:
    """Generates reproducible 2D warehouse scenes from integer seeds."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config if config is not None else load_generator_config()
        self.generator_version: str = self.config.get("generator_version", "0.1.0")

    def generate(
        self,
        seed: int,
        layout: WarehouseLayout | str = WarehouseLayout.AISLE_GRID,
        complexity: ComplexityLevel | str = ComplexityLevel.MEDIUM,
        scene_id: str | None = None,
    ) -> WarehouseScene:
        """Generate a deterministic WarehouseScene for the given seed, layout, and complexity."""
        layout_enum = WarehouseLayout(layout)
        complexity_enum = ComplexityLevel(complexity)
        rng = np.random.default_rng(seed)

        canvas_cfg = self.config.get("canvas", {})
        canvas = WarehouseCanvas(
            width=int(canvas_cfg.get("width", 1024)),
            height=int(canvas_cfg.get("height", 768)),
            margin=int(canvas_cfg.get("margin", 36)),
            background_color=str(canvas_cfg.get("background_color", "#E5E7EB")),
            wall_color=str(canvas_cfg.get("wall_color", "#374151")),
        )

        profile = self.config["complexity_profiles"][complexity_enum.value]
        resolved_scene_id = scene_id or f"scene_{layout_enum.value}_{complexity_enum.value}_{seed}"

        objects: list[SceneObject] = []
        solid_polygons: list[Polygon] = []

        # 1. Floor zones (walkways & safety zones)
        self._place_floor_zones(rng, canvas, layout_enum, profile, objects)

        # 2. Structural racks & attached shelves
        self._place_racks_and_shelves(
            rng, canvas, layout_enum, profile, objects, solid_polygons
        )

        # 3. Dynamic / movable objects (obstacles, forklifts, pallets, boxes, workers)
        self._place_obstacles(rng, canvas, profile["num_obstacles"], objects, solid_polygons)
        self._place_forklifts(rng, canvas, profile["num_forklifts"], objects, solid_polygons)
        self._place_pallets(rng, canvas, profile["num_pallets"], objects, solid_polygons)
        self._place_boxes(rng, canvas, profile["num_boxes"], objects, solid_polygons)
        self._place_workers(rng, canvas, profile["num_workers"], objects, solid_polygons)

        return WarehouseScene(
            scene_id=resolved_scene_id,
            seed=seed,
            generator_version=self.generator_version,
            layout=layout_enum,
            complexity=complexity_enum,
            canvas=canvas,
            objects=objects,
            metadata={
                "num_objects": len(objects),
                "layout": layout_enum.value,
                "complexity": complexity_enum.value,
            },
        )

    def _place_floor_zones(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        layout: WarehouseLayout,
        profile: dict[str, int],
        objects: list[SceneObject],
    ) -> None:
        inner_w = canvas.width - 2 * canvas.margin
        inner_h = canvas.height - 2 * canvas.margin
        cx = canvas.width / 2.0
        cy = canvas.height / 2.0

        num_walkways = profile["num_walkways"]
        for i in range(num_walkways):
            if layout == WarehouseLayout.CROSS_DOCK and i == 0:
                w, h = inner_w * 0.88, 68.0
                wx, wy = cx, cy
                rot = 0.0
            elif i % 2 == 0:
                w, h = inner_w * 0.85, 62.0
                wx = cx
                wy = canvas.margin + inner_h * (0.28 if i == 0 else 0.72)
                rot = 0.0
            else:
                w, h = 62.0, inner_h * 0.82
                wx = canvas.margin + inner_w * 0.5
                wy = cy
                rot = 0.0

            objects.append(
                SceneObject(
                    object_id=f"walkway_{i + 1:02d}",
                    category=ObjectCategory.WALKWAY,
                    x=round(float(wx), 2),
                    y=round(float(wy), 2),
                    width=round(float(w), 2),
                    height=round(float(h), 2),
                    rotation_deg=rot,
                    z_index=0,
                    label=f"W{i + 1}",
                    attributes={"lane_id": f"W{i + 1}"},
                    property_visibility={"lane_id": True},
                )
            )

        zone_types = ["restricted", "loading", "hazard"]
        num_zones = profile["num_safety_zones"]
        for i in range(num_zones):
            zw = float(rng.integers(140, 210))
            zh = float(rng.integers(110, 165))
            zx = float(
                rng.uniform(
                    canvas.margin + zw / 2 + 20,
                    canvas.width - canvas.margin - zw / 2 - 20,
                )
            )
            zy = float(
                rng.uniform(
                    canvas.margin + zh / 2 + 20,
                    canvas.height - canvas.margin - zh / 2 - 20,
                )
            )
            ztype = str(zone_types[int(rng.integers(0, len(zone_types)))])
            objects.append(
                SceneObject(
                    object_id=f"safety_zone_{i + 1:02d}",
                    category=ObjectCategory.SAFETY_ZONE,
                    x=round(zx, 2),
                    y=round(zy, 2),
                    width=round(zw, 2),
                    height=round(zh, 2),
                    rotation_deg=0.0,
                    z_index=0,
                    label=f"Z{i + 1}",
                    attributes={"zone_type": ztype},
                    property_visibility={"zone_type": True},
                )
            )

    def _place_racks_and_shelves(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        layout: WarehouseLayout,
        profile: dict[str, int],
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        num_racks = profile["num_racks"]
        inner_w = canvas.width - 2 * canvas.margin
        inner_h = canvas.height - 2 * canvas.margin

        rack_candidates: list[tuple[float, float, float, float, float]] = []
        if layout == WarehouseLayout.AISLE_GRID:
            cols = 2
            rows = max(1, (num_racks + 1) // 2)
            for r in range(rows):
                for c in range(cols):
                    rx = canvas.margin + inner_w * (0.22 + 0.56 * c)
                    ry = canvas.margin + inner_h * ((r + 0.8) / (rows + 0.6))
                    rack_candidates.append((rx, ry, 190.0, 54.0, 0.0))
        elif layout == WarehouseLayout.CROSS_DOCK:
            for i in range(num_racks):
                side = -1 if i % 2 == 0 else 1
                rx = canvas.margin + inner_w * (0.2 + 0.25 * (i // 2))
                ry = canvas.height / 2.0 + side * (inner_h * 0.34)
                rack_candidates.append((rx, ry, 160.0, 52.0, 0.0))
        else:  # OPEN_STAGING
            positions = [
                (canvas.margin + 90, canvas.margin + 120, 54.0, 170.0, 0.0),
                (canvas.width - canvas.margin - 90, canvas.margin + 120, 54.0, 170.0, 0.0),
                (canvas.margin + 90, canvas.height - canvas.margin - 120, 54.0, 170.0, 0.0),
                (canvas.width - canvas.margin - 90, canvas.height - canvas.margin - 120, 54.0, 170.0, 0.0),
                (canvas.width / 2 - 140, canvas.margin + 68, 170.0, 52.0, 0.0),
                (canvas.width / 2 + 140, canvas.height - canvas.margin - 68, 170.0, 52.0, 0.0),
            ]
            rack_candidates.extend(positions)

        placed_racks = 0
        shelf_idx = 0
        for idx, (rx, ry, rw, rh, rot) in enumerate(rack_candidates):
            if placed_racks >= num_racks:
                break
            jitter_x = float(rng.uniform(-12.0, 12.0))
            jitter_y = float(rng.uniform(-8.0, 8.0))
            cx, cy = rx + jitter_x, ry + jitter_y
            poly = _object_polygon(cx, cy, rw, rh, rot)
            if not _fits_inside_bounds(poly, canvas):
                continue
            if any(poly.buffer(10.0).intersects(existing) for existing in solid_polygons):
                continue

            placed_racks += 1
            rack_id = f"rack_{placed_racks:02d}"
            objects.append(
                SceneObject(
                    object_id=rack_id,
                    category=ObjectCategory.STORAGE_RACK,
                    x=round(cx, 2),
                    y=round(cy, 2),
                    width=rw,
                    height=rh,
                    rotation_deg=rot,
                    z_index=2,
                    label=f"R{placed_racks}",
                    attributes={"levels": int(rng.integers(2, 5))},
                    property_visibility={"levels": False},
                )
            )
            solid_polygons.append(poly)

            # Attach one visible shelf unit along the rack edge
            shelf_idx += 1
            sw, sh = (rw * 0.42, 20.0) if rw >= rh else (20.0, rh * 0.42)
            sx = cx - (rw * 0.22 if rw >= rh else 0.0)
            sy = cy + (rh / 2.0 + sh / 2.0 + 2.0 if rw >= rh else 0.0)
            if rw < rh:
                sx = cx + rw / 2.0 + sw / 2.0 + 2.0
            spoly = _object_polygon(sx, sy, sw, sh, rot)
            if _fits_inside_bounds(spoly, canvas) and not any(
                spoly.buffer(4.0).intersects(existing) for existing in solid_polygons
            ):
                objects.append(
                    SceneObject(
                        object_id=f"shelf_{shelf_idx:02d}",
                        category=ObjectCategory.SHELF,
                        x=round(sx, 2),
                        y=round(sy, 2),
                        width=round(sw, 2),
                        height=round(sh, 2),
                        rotation_deg=rot,
                        z_index=2,
                        label=f"S{shelf_idx}",
                        attributes={"parent_rack": rack_id},
                        property_visibility={"parent_rack": True},
                    )
                )
                solid_polygons.append(spoly)

    def _try_place_random(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        width: float,
        height: float,
        solid_polygons: list[Polygon],
        allowed_rotations: list[float],
        min_gap: float = 10.0,
        max_attempts: int = 80,
    ) -> tuple[float, float, float, Polygon] | None:
        for _ in range(max_attempts):
            rot = float(allowed_rotations[int(rng.integers(0, len(allowed_rotations)))])
            cx = float(rng.uniform(canvas.margin + 36, canvas.width - canvas.margin - 36))
            cy = float(rng.uniform(canvas.margin + 36, canvas.height - canvas.margin - 36))
            poly = _object_polygon(cx, cy, width, height, rot)
            if not _fits_inside_bounds(poly, canvas):
                continue
            if any(poly.buffer(min_gap).intersects(existing) for existing in solid_polygons):
                continue
            return round(cx, 2), round(cy, 2), rot, poly
        return None

    def _place_obstacles(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        count: int,
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        for i in range(count):
            w = float(rng.integers(32, 48))
            h = float(rng.integers(32, 48))
            placed = self._try_place_random(rng, canvas, w, h, solid_polygons, [0.0])
            if placed is None:
                continue
            cx, cy, rot, poly = placed
            objects.append(
                SceneObject(
                    object_id=f"obstacle_{i + 1:02d}",
                    category=ObjectCategory.OBSTACLE,
                    x=cx,
                    y=cy,
                    width=w,
                    height=h,
                    rotation_deg=rot,
                    z_index=2,
                    label=f"O{i + 1}",
                    attributes={"obstacle_type": "pillar"},
                    property_visibility={"obstacle_type": True},
                )
            )
            solid_polygons.append(poly)

    def _place_forklifts(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        count: int,
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        colors = ["amber", "red", "teal"]
        for i in range(count):
            placed = self._try_place_random(
                rng, canvas, 54.0, 34.0, solid_polygons, [0.0, 90.0, 180.0, 270.0]
            )
            if placed is None:
                continue
            cx, cy, rot, poly = placed
            color = str(colors[int(rng.integers(0, len(colors)))])
            carrying = bool(rng.integers(0, 2))
            objects.append(
                SceneObject(
                    object_id=f"forklift_{i + 1:02d}",
                    category=ObjectCategory.FORKLIFT,
                    x=cx,
                    y=cy,
                    width=54.0,
                    height=34.0,
                    rotation_deg=rot,
                    z_index=3,
                    label=f"F{i + 1}",
                    attributes={"color": color, "carrying_load": carrying},
                    property_visibility={"color": True, "carrying_load": True},
                )
            )
            solid_polygons.append(poly)

    def _place_pallets(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        count: int,
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        materials = ["wood", "blue_plastic", "red_plastic"]
        for i in range(count):
            placed = self._try_place_random(
                rng, canvas, 44.0, 44.0, solid_polygons, [0.0, 90.0]
            )
            if placed is None:
                continue
            cx, cy, rot, poly = placed
            mat = str(materials[int(rng.integers(0, len(materials)))])
            objects.append(
                SceneObject(
                    object_id=f"pallet_{i + 1:02d}",
                    category=ObjectCategory.PALLET,
                    x=cx,
                    y=cy,
                    width=44.0,
                    height=44.0,
                    rotation_deg=rot,
                    z_index=1,
                    label=f"P{i + 1}",
                    attributes={"material": mat},
                    property_visibility={"material": True},
                )
            )
            solid_polygons.append(poly)

    def _place_boxes(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        count: int,
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        colors = ["cardboard", "red_hazard", "blue_fragile"]
        for i in range(count):
            size = float(rng.integers(24, 34))
            placed = self._try_place_random(
                rng, canvas, size, size, solid_polygons, [0.0, 90.0]
            )
            if placed is None:
                continue
            cx, cy, rot, poly = placed
            color = str(colors[int(rng.integers(0, len(colors)))])
            objects.append(
                SceneObject(
                    object_id=f"box_{i + 1:02d}",
                    category=ObjectCategory.BOX,
                    x=cx,
                    y=cy,
                    width=size,
                    height=size,
                    rotation_deg=rot,
                    z_index=2,
                    label=f"B{i + 1}",
                    attributes={"color": color},
                    property_visibility={"color": True},
                )
            )
            solid_polygons.append(poly)

    def _place_workers(
        self,
        rng: np.random.Generator,
        canvas: WarehouseCanvas,
        count: int,
        objects: list[SceneObject],
        solid_polygons: list[Polygon],
    ) -> None:
        helmet_colors = ["yellow", "white", "orange"]
        for i in range(count):
            placed = self._try_place_random(
                rng, canvas, 28.0, 28.0, solid_polygons, [0.0, 90.0, 180.0, 270.0]
            )
            if placed is None:
                continue
            cx, cy, rot, poly = placed
            has_helmet = bool(rng.integers(0, 2))
            helmet_color = (
                str(helmet_colors[int(rng.integers(0, len(helmet_colors)))])
                if has_helmet
                else "none"
            )
            objects.append(
                SceneObject(
                    object_id=f"worker_{i + 1:02d}",
                    category=ObjectCategory.WORKER,
                    x=cx,
                    y=cy,
                    width=28.0,
                    height=28.0,
                    rotation_deg=rot,
                    z_index=3,
                    label=f"K{i + 1}",
                    attributes={
                        "has_helmet": has_helmet,
                        "helmet_color": helmet_color,
                    },
                    property_visibility={
                        "has_helmet": True,
                        "helmet_color": has_helmet,
                    },
                )
            )
            solid_polygons.append(poly)


def save_scene(scene: WarehouseScene, output_path: Path) -> Path:
    """Persist a WarehouseScene to a JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(scene.model_dump_json(indent=2), encoding="utf-8")
    return output_path


def load_scene(input_path: Path) -> WarehouseScene:
    """Load a WarehouseScene from a JSON file."""
    return WarehouseScene.model_validate_json(input_path.read_text(encoding="utf-8"))
