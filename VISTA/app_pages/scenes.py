"""VISTA Scene & Scene-Graph Inspector page + Live Procedural Sandbox."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from vista.ground_truth.scene_graph import SceneGraph
from vista.scene.generator import WarehouseSceneGenerator, load_scene
from vista.scene.objects import ComplexityLevel, WarehouseLayout
from vista.scene.renderer import WarehouseRenderer
from vista.storage.dashboard_data import IMAGES_DIR, SCENES_DIR, TASKS_DIR, load_json_file

st.caption("Inspect generated warehouse scenes, independent scene-graph nodes, and audited ground-truth tasks.")

valid_tasks = load_json_file(str(TASKS_DIR / "valid_tasks.json")) or []

mode = st.segmented_control(
    "Inspector mode",
    ["Dataset scenes", "Live procedural sandbox"],
    default="Dataset scenes",
    required=True,
    key="scene_inspector_mode",
)

if mode == "Dataset scenes":
    if not valid_tasks:
        st.info("No dataset found. Build the dataset from the Overview page first.")
    else:
        split_filter = st.pills(
            "Filter by split",
            ["dev", "eval", "held_out"],
            selection_mode="multi",
            key="scene_split_filter",
        )
        filtered_tasks = (
            valid_tasks
            if not split_filter
            else [t for t in valid_tasks if t["split"] in split_filter]
        )
        scene_ids = sorted({t["scene_id"] for t in filtered_tasks})
        if not scene_ids:
            st.warning("No scenes match the selected split filter.")
        else:
            selected_scene = st.selectbox("Select base scene", scene_ids, key="scene_select")
            img_path = IMAGES_DIR / f"{selected_scene}.png"
            scene_path = SCENES_DIR / f"{selected_scene}.json"

            left, right = st.columns([3, 2])
            with left:
                with st.container(border=True):
                    if img_path.exists():
                        st.image(
                            str(img_path),
                            caption=selected_scene,
                            width="stretch",
                            alt=f"Top-down procedural warehouse scene {selected_scene}",
                        )
                    else:
                        st.warning("Rendered image not found on disk.")
            with right:
                with st.container(border=True):
                    scene_tasks = [t for t in filtered_tasks if t["scene_id"] == selected_scene]
                    st.markdown(f"**Audited tasks ({len(scene_tasks)})**")
                    for t in scene_tasks:
                        ans_badge = ":green-badge[answerable]" if t["answerable"] else ":orange-badge[unanswerable]"
                        st.markdown(
                            f"**[{t['category']}]** ({t['difficulty']}) {ans_badge}  \n"
                            f"{t['question']}  \n"
                            f"`GT: {t['ground_truth']}` | `Evidence: {t['evidence_ids']}`"
                        )

            if scene_path.exists():
                scene_obj = load_scene(scene_path)
                sg = SceneGraph(scene_obj)
                nodes_df = pd.DataFrame(sg.to_dict()["nodes"])
                with st.container(border=True):
                    st.subheader("Structured scene graph nodes", icon=":material/hub:")
                    st.dataframe(
                        nodes_df,
                        hide_index=True,
                        column_config={
                            "object_id": st.column_config.TextColumn("Object ID", pinned=True),
                            "exists": st.column_config.CheckboxColumn("Exists"),
                        },
                        alt=f"Scene graph objects and visibility attributes for {selected_scene}",
                    )
                with st.expander("Raw scene JSON metadata", icon=":material/data_object:"):
                    st.json(scene_obj.model_dump())
else:
    st.subheader("Generate & inspect any warehouse seed live", icon=":material/casino:")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        seed = st.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="sandbox_seed")
        layout = st.selectbox(
            "Layout",
            [l.value for l in WarehouseLayout],
            key="sandbox_layout",
        )
        complexity = st.selectbox(
            "Complexity",
            [c.value for c in ComplexityLevel],
            index=1,
            key="sandbox_complexity",
        )
    live_scene = WarehouseSceneGenerator().generate(
        seed=int(seed),
        layout=layout,
        complexity=complexity,
    )
    live_img = WarehouseRenderer().render(live_scene)
    live_sg = SceneGraph(live_scene)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.image(
            live_img,
            caption=f"Seed {seed} | {layout} | {complexity}",
            width="stretch",
            alt=f"Live procedural warehouse preview for seed {seed}",
        )
    with c2:
        st.dataframe(
            pd.DataFrame(live_sg.to_dict()["nodes"]),
            hide_index=True,
            alt="Live scene graph node coordinates and visibility states",
        )
