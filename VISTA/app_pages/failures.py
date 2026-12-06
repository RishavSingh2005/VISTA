"""VISTA Failure Case Explorer & Export page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from vista.storage.dashboard_data import (
    IMAGES_DIR,
    RESULTS_DIR,
    TASKS_DIR,
    list_evaluated_models,
    load_csv_file,
    load_json_file,
)

st.caption("Filter evaluated outcomes, inspect individual failure cases with images, and export benchmark logs.")

eval_models = list_evaluated_models()
valid_tasks = load_json_file(str(TASKS_DIR / "valid_tasks.json")) or []
task_lookup = {t["task_id"]: t for t in valid_tasks}

if not eval_models:
    st.info("No evaluation outcomes found yet. Run an evaluation on the Model evaluation page first.")
else:
    selected_model = st.selectbox("Select model run", eval_models, key="fail_model_select")
    outcomes_path = RESULTS_DIR / f"{selected_model}_outcomes.csv"
    metrics_path = RESULTS_DIR / f"{selected_model}_metrics.json"
    df = load_csv_file(str(outcomes_path))

    if df.empty:
        st.warning("Outcomes CSV is empty.")
    else:
        with st.container(horizontal=True, vertical_alignment="center"):
            status_filter = st.segmented_control(
                "Outcome filter",
                ["Failures only", "All outcomes", "Correct only"],
                default="Failures only",
                required=True,
                key="fail_status_filter",
            )
            cond_options = sorted(df["condition"].dropna().unique().tolist())
            selected_conds = st.pills(
                "Condition",
                cond_options,
                selection_mode="multi",
                key="fail_cond_filter",
            )

        view_df = df.copy()
        if status_filter == "Failures only":
            view_df = view_df[~view_df["correct"].astype(bool)]
        elif status_filter == "Correct only":
            view_df = view_df[view_df["correct"].astype(bool)]
        if selected_conds:
            view_df = view_df[view_df["condition"].isin(selected_conds)]

        st.dataframe(
            view_df,
            hide_index=True,
            column_config={
                "task_id": st.column_config.TextColumn("Task ID", pinned=True),
                "correct": st.column_config.CheckboxColumn("Correct"),
                "expected_answerable": st.column_config.CheckboxColumn("Expected answerable"),
            },
            alt=f"Filtered evaluation outcomes for {selected_model}",
        )

        if not view_df.empty:
            st.subheader("Single-case inspector", icon=":material/search:")
            case_ids = view_df["task_id"].tolist()
            sel_case_id = st.selectbox("Inspect task ID", case_ids, key="fail_case_select")
            row = view_df[view_df["task_id"] == sel_case_id].iloc[0]

            base_tid = sel_case_id.split("__rob_")[0]
            task_meta = task_lookup.get(base_tid)

            col_img, col_det = st.columns([3, 2])
            with col_img:
                cond_str = str(row["condition"])
                img_path: Path | None = None
                if cond_str.startswith("rob_"):
                    tname = cond_str.replace("rob_", "", 1)
                    cand = IMAGES_DIR / "robustness" / f"{base_tid}__{tname}.png"
                    if cand.exists():
                        img_path = cand
                elif task_meta is not None:
                    cand = IMAGES_DIR / f"{task_meta['scene_id']}.png"
                    if cand.exists():
                        img_path = cand

                with st.container(border=True):
                    if img_path is not None:
                        st.image(
                            str(img_path),
                            caption=f"{sel_case_id} ({cond_str})",
                            width="stretch",
                            alt=f"Warehouse image for inspected task {sel_case_id}",
                        )
                    elif cond_str == "text_only":
                        st.info("Text-only diagnostic condition: no image was sent to the model.")
                    else:
                        st.caption("Image preview unavailable for this condition.")

            with col_det:
                with st.container(border=True):
                    if task_meta:
                        st.markdown(f"**Question:** {task_meta['question']}")
                    st.markdown(f"**Condition:** `{row['condition']}` | **Category:** `{row['category']}`")
                    st.markdown(f"**Ground truth:** `{row['ground_truth']}`")
                    st.markdown(f"**Predicted answer:** `{row['predicted_answer']}`")
                    st.markdown(f"**Predicted answerable:** `{row['predicted_answerable']}`")
                    st.markdown(f"**Error status:** `{row['error_status']}`")

        with st.container(horizontal=True):
            st.download_button(
                "Download filtered CSV",
                data=view_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_model}_filtered_outcomes.csv",
                mime="text/csv",
                icon=":material/download:",
                width="content",
            )
            if metrics_path.exists():
                st.download_button(
                    "Download metrics JSON",
                    data=metrics_path.read_text(encoding="utf-8").encode("utf-8"),
                    file_name=metrics_path.name,
                    mime="application/json",
                    icon=":material/data_object:",
                    width="content",
                )
