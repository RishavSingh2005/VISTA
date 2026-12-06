"""VISTA Visual Robustness page: 6-transform gallery + interactive degradation studio."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image
import streamlit as st

from vista.robustness.transforms import RobustnessTransformType, apply_robustness_transform
from vista.storage.dashboard_data import IMAGES_DIR, TASKS_DIR, load_json_file

st.caption(
    "Inspect controlled visual degradations applied while preserving task IDs, seeds, "
    "and underlying ground truth."
)

rob_records = load_json_file(str(TASKS_DIR / "robustness_records.json")) or []
valid_tasks = load_json_file(str(TASKS_DIR / "valid_tasks.json")) or []

mode = st.segmented_control(
    "View mode",
    ["Dataset gallery", "Interactive degradation studio"],
    default="Dataset gallery",
    required=True,
    key="rob_view_mode",
)

if mode == "Dataset gallery":
    if not rob_records:
        st.info("No robustness variants generated yet. Build the dataset from the Overview page first.")
    else:
        rob_df = pd.DataFrame(rob_records)
        sel_task_id = st.selectbox(
            "Select base task",
            sorted(rob_df["original_task_id"].unique()),
            key="rob_task_select",
        )
        task_meta = next((t for t in valid_tasks if t["task_id"] == sel_task_id), None)
        if task_meta:
            with st.container(border=True):
                st.markdown(
                    f"**Question:** {task_meta['question']}  \n"
                    f"**Ground truth:** `{task_meta['ground_truth']}` | "
                    f"**Expected answerable:** `{task_meta['answerable']}`"
                )
            clean_path = IMAGES_DIR / f"{task_meta['scene_id']}.png"
            if clean_path.exists():
                with st.expander("View clean reference image", icon=":material/image:"):
                    st.image(
                        str(clean_path),
                        caption=f"Clean reference ({task_meta['scene_id']})",
                        width="stretch",
                        alt=f"Clean reference image for {sel_task_id}",
                    )

        subset = rob_df[rob_df["original_task_id"] == sel_task_id]
        cols = st.columns(3)
        for idx, (_, row) in enumerate(subset.iterrows()):
            p = Path(row["image_path"]) if row["image_path"] else None
            with cols[idx % 3]:
                with st.container(border=True):
                    if p and p.exists():
                        st.image(
                            str(p),
                            caption=f"{row['transform_type']} ({row['params']})",
                            width="stretch",
                            alt=f"Warehouse image degraded with {row['transform_type']}",
                        )
else:
    scene_imgs = sorted(IMAGES_DIR.glob("scene_*.png")) if IMAGES_DIR.exists() else []
    base_imgs = [p for p in scene_imgs if "__cf_" not in p.name]
    if not base_imgs:
        st.info("Generate scenes from the Overview page to test live degradations.")
    else:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            sel_img_path = st.selectbox(
                "Base scene image",
                base_imgs,
                format_func=lambda p: p.stem,
                key="studio_scene_img",
            )
            sel_transform = st.selectbox(
                "Degradation transform",
                [t.value for t in RobustnessTransformType],
                key="studio_transform",
            )
            severity = st.slider(
                "Intensity multiplier",
                min_value=0.5,
                max_value=2.0,
                value=1.0,
                step=0.25,
                key="studio_severity",
            )

        clean_img = Image.open(sel_img_path).convert("RGB")
        t_enum = RobustnessTransformType(sel_transform)
        kwargs: dict[str, float | int] = {}
        if t_enum == RobustnessTransformType.GAUSSIAN_BLUR:
            kwargs["radius"] = round(2.0 * severity, 2)
        elif t_enum == RobustnessTransformType.BRIGHTNESS_VARIATION:
            kwargs["factor"] = round(max(0.2, 1.0 - 0.45 * severity), 2)
        elif t_enum == RobustnessTransformType.PARTIAL_OCCLUSION:
            kwargs["num_patches"] = max(1, int(round(2 * severity)))
        elif t_enum == RobustnessTransformType.VISUAL_CLUTTER:
            kwargs["num_marks"] = int(round(18 * severity))
        elif t_enum == RobustnessTransformType.RESOLUTION_REDUCTION:
            kwargs["scale"] = round(max(0.15, 0.45 / severity), 2)
        elif t_enum == RobustnessTransformType.GAUSSIAN_NOISE:
            kwargs["sigma"] = round(18.0 * severity, 1)

        deg_img, resolved_params = apply_robustness_transform(clean_img, t_enum, seed=42, **kwargs)

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.image(
                    clean_img,
                    caption="Clean original",
                    width="stretch",
                    alt=f"Clean image {sel_img_path.stem}",
                )
        with c2:
            with st.container(border=True):
                st.image(
                    deg_img,
                    caption=f"{sel_transform} {resolved_params}",
                    width="stretch",
                    alt=f"Live {sel_transform} preview of {sel_img_path.stem}",
                )
