"""Deterministic Pillow 2D renderer for VISTA warehouse scenes."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from vista.scene.objects import (
    ObjectCategory,
    SceneObject,
    VisibilityState,
    WarehouseScene,
)

PALETTE = {
    "floor_grid": "#D1D5DB",
    "walkway_fill": "#D1FAE5",
    "walkway_border": "#059669",
    "safety_restricted": "#FEE2E2",
    "safety_restricted_border": "#DC2626",
    "safety_loading": "#FEF3C7",
    "safety_loading_border": "#D97706",
    "safety_hazard": "#FFEDD5",
    "safety_hazard_border": "#EA580C",
    "rack_fill": "#4B5563",
    "rack_border": "#1F2937",
    "shelf_fill": "#6B7280",
    "obstacle_fill": "#111827",
    "pallet_wood": "#B45309",
    "pallet_blue_plastic": "#2563EB",
    "pallet_red_plastic": "#DC2626",
    "box_cardboard": "#D97706",
    "box_red_hazard": "#EF4444",
    "box_blue_fragile": "#3B82F6",
    "forklift_amber": "#F59E0B",
    "forklift_red": "#E11D48",
    "forklift_teal": "#0D9488",
    "helmet_yellow": "#FACC15",
    "helmet_white": "#F9FAFB",
    "helmet_orange": "#FB923C",
    "worker_vest": "#F97316",
    "text_dark": "#111827",
    "text_light": "#F9FAFB",
}


class WarehouseRenderer:
    """Renders a WarehouseScene into a deterministic 2D RGB Pillow image."""

    def __init__(self) -> None:
        self._font = ImageFont.load_default()

    def render(
        self,
        scene: WarehouseScene,
        output_path: Path | None = None,
    ) -> Image.Image:
        """Render the scene to a PIL Image and optionally save as PNG."""
        canvas = scene.canvas
        img = Image.new("RGB", (canvas.width, canvas.height), canvas.background_color)
        draw = ImageDraw.Draw(img)

        self._draw_floor_and_walls(draw, scene)

        # Draw in deterministic z-order
        ordered = sorted(
            scene.objects,
            key=lambda obj: (obj.z_index, obj.object_id),
        )
        for obj in ordered:
            if not obj.exists or obj.visibility == VisibilityState.OCCLUDED:
                continue
            self._draw_object(draw, obj)

        if abs(canvas.brightness_factor - 1.0) > 1e-6:
            enhancer = ImageEnhance.Brightness(img)
            img = enhancer.enhance(canvas.brightness_factor)

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(output_path, format="PNG")

        return img

    def _draw_floor_and_walls(
        self, draw: ImageDraw.ImageDraw, scene: WarehouseScene
    ) -> None:
        c = scene.canvas
        # Subtle 48px floor grid inside warehouse bounds
        for x in range(c.margin, c.width - c.margin + 1, 48):
            draw.line([(x, c.margin), (x, c.height - c.margin)], fill=PALETTE["floor_grid"], width=1)
        for y in range(c.margin, c.height - c.margin + 1, 48):
            draw.line([(c.margin, y), (c.width - c.margin, y)], fill=PALETTE["floor_grid"], width=1)

        # Outer warehouse boundary walls
        draw.rectangle(
            [c.margin, c.margin, c.width - c.margin, c.height - c.margin],
            outline=c.wall_color,
            width=4,
        )

    def _draw_object(self, draw: ImageDraw.ImageDraw, obj: SceneObject) -> None:
        corners = obj.corners()
        cat = obj.category

        if cat == ObjectCategory.WALKWAY:
            draw.polygon(corners, fill=PALETTE["walkway_fill"], outline=PALETTE["walkway_border"])
            self._draw_label(draw, obj, PALETTE["walkway_border"])
        elif cat == ObjectCategory.SAFETY_ZONE:
            ztype = obj.attributes.get("zone_type", "restricted")
            fill_key = f"safety_{ztype}"
            border_key = f"safety_{ztype}_border"
            fill = PALETTE.get(fill_key, PALETTE["safety_restricted"])
            border = PALETTE.get(border_key, PALETTE["safety_restricted_border"])
            draw.polygon(corners, fill=fill, outline=border)
            # Thick inner border for clear visibility
            x1, y1 = corners[0]
            x2, y2 = corners[2]
            draw.rectangle([x1, y1, x2, y2], outline=border, width=3)
            self._draw_label(draw, obj, border)
        elif cat == ObjectCategory.STORAGE_RACK:
            draw.polygon(corners, fill=PALETTE["rack_fill"], outline=PALETTE["rack_border"])
            self._draw_label(draw, obj, PALETTE["text_light"])
        elif cat == ObjectCategory.SHELF:
            draw.polygon(corners, fill=PALETTE["shelf_fill"], outline=PALETTE["rack_border"])
            self._draw_label(draw, obj, PALETTE["text_light"])
        elif cat == ObjectCategory.OBSTACLE:
            draw.polygon(corners, fill=PALETTE["obstacle_fill"], outline="#000000")
            draw.line([corners[0], corners[2]], fill="#6B7280", width=2)
            draw.line([corners[1], corners[3]], fill="#6B7280", width=2)
            self._draw_label(draw, obj, PALETTE["text_light"])
        elif cat == ObjectCategory.PALLET:
            mat = obj.attributes.get("material", "wood")
            fill = PALETTE.get(f"pallet_{mat}", PALETTE["pallet_wood"])
            draw.polygon(corners, fill=fill, outline="#1F2937")
            self._draw_label(draw, obj, PALETTE["text_light"])
        elif cat == ObjectCategory.BOX:
            color = obj.attributes.get("color", "cardboard")
            fill = PALETTE.get(f"box_{color}", PALETTE["box_cardboard"])
            draw.polygon(corners, fill=fill, outline="#1F2937")
            self._draw_label(draw, obj, PALETTE["text_light"])
        elif cat == ObjectCategory.FORKLIFT:
            color = obj.attributes.get("color", "amber")
            fill = PALETTE.get(f"forklift_{color}", PALETTE["forklift_amber"])
            draw.polygon(corners, fill=fill, outline="#111827")
            # Directional indicator (forks pointing along rotation_deg)
            rad = math.radians(obj.rotation_deg)
            fx = obj.x + math.cos(rad) * (obj.width * 0.48)
            fy = obj.y + math.sin(rad) * (obj.width * 0.48)
            draw.line([(obj.x, obj.y), (fx, fy)], fill="#111827", width=3)
            self._draw_label(draw, obj, PALETTE["text_dark"])
        elif cat == ObjectCategory.WORKER:
            r = min(obj.width, obj.height) / 2.0
            draw.ellipse(
                [obj.x - r, obj.y - r, obj.x + r, obj.y + r],
                fill=PALETTE["worker_vest"],
                outline="#111827",
                width=2,
            )
            has_helmet = bool(obj.attributes.get("has_helmet", False))
            helmet_visible = obj.property_visibility.get("helmet_color", True)
            if has_helmet and helmet_visible:
                hcolor = obj.attributes.get("helmet_color", "yellow")
                hfill = PALETTE.get(f"helmet_{hcolor}", PALETTE["helmet_yellow"])
                hr = r * 0.52
                draw.ellipse(
                    [obj.x - hr, obj.y - hr, obj.x + hr, obj.y + hr],
                    fill=hfill,
                    outline="#111827",
                    width=1,
                )
            self._draw_label(draw, obj, PALETTE["text_dark"], y_offset=r + 6)

    def _draw_label(
        self,
        draw: ImageDraw.ImageDraw,
        obj: SceneObject,
        color: str,
        y_offset: float = 0.0,
    ) -> None:
        if not obj.label:
            return
        draw.text((obj.x - 8, obj.y - 6 + y_offset), obj.label, fill=color, font=self._font)
