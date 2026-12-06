"""VISTA Counterfactual Lab: central demonstration of invariance vs. equivariance."""

from __future__ import annotations

import streamlit as st

from vista.storage.dashboard_data import (
    IMAGES_DIR,
    TASKS_DIR,
    list_evaluated_models,
    load_counterfactual_outcomes,
    load_json_file,
)

st.caption(
    "Compare original and counterfactual warehouse pairs alongside independent ground truth "
    "and actual model behavior."
)

cf_pairs = load_json_file(str(TASKS_DIR / "counterfactual_pairs.json")) or []
eval_models = list_evaluated_models()

if not cf_pairs:
    st.info("No counterfactual pairs generated yet. Build the dataset from the Overview page first.")
else:
    with st.container(horizontal=True, vertical_alignment="center"):
        exp_filter = st.segmented_control(
            "Experiment type",
            ["all", "invariance", "equivariance"],
            default="all",
            required=True,
            key="cf_exp_filter",
        )
        selected_model = st.selectbox(
            "Overlay model responses",
            ["None"] + eval_models,
            index=1 if eval_models else 0,
            key="cf_model_overlay",
        )

    filtered = (
        cf_pairs
        if exp_filter == "all"
        else [p for p in cf_pairs if p["experiment_type"] == exp_filter]
    )

    if not filtered:
        st.warning("No counterfactual pairs match the selected filter.")
    else:
        pair_ids = [p["pair_id"] for p in filtered]
        sel_pid = st.selectbox("Select counterfactual pair", pair_ids, key="cf_pair_select")
        pair = next(p for p in filtered if p["pair_id"] == sel_pid)

        is_inv = pair["experiment_type"] == "invariance"
        badge_text = (
            ":blue-badge[INVARIANCE — answer must stay unchanged]"
            if is_inv
            else ":violet-badge[EQUIVARIANCE — answer must update]"
        )
        st.markdown(
            f"{badge_text} &nbsp; **Transformation:** `{pair['transformation']}` "
            f"&nbsp; | &nbsp; **Metadata:** `{pair['transformation_metadata']}`"
        )

        with st.container(border=True):
            st.markdown(f"**Question:** {pair['original_task']['question']}")

        model_row = None
        if selected_model != "None":
            cf_df = load_counterfactual_outcomes(selected_model)
            if not cf_df.empty:
                matched = cf_df[cf_df["pair_id"] == sel_pid]
                if not matched.empty:
                    model_row = matched.iloc[0].to_dict()

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.subheader("Original scene", icon=":material/image:")
                orig_img = IMAGES_DIR / f"{pair['original_scene_id']}.png"
                if orig_img.exists():
                    st.image(
                        str(orig_img),
                        caption=pair["original_scene_id"],
                        width="stretch",
                        alt=f"Original warehouse scene {pair['original_scene_id']}",
                    )
                st.success(f"Ground truth: {pair['original_task']['ground_truth']}")
                if model_row is not None:
                    status_lbl = "Correct" if model_row["original_correct"] else "Incorrect"
                    st.markdown(
                        f"**Model (`{selected_model}`):** `{model_row['original_answer']}` "
                        f"({status_lbl})"
                    )

        with col2:
            with st.container(border=True):
                st.subheader("Counterfactual scene", icon=":material/difference:")
                mod_img = IMAGES_DIR / f"{pair['modified_scene_id']}.png"
                if mod_img.exists():
                    st.image(
                        str(mod_img),
                        caption=pair["modified_scene_id"],
                        width="stretch",
                        alt=f"Counterfactual modified scene {pair['modified_scene_id']}",
                    )
                st.warning(f"Ground truth: {pair['modified_task']['ground_truth']}")
                if model_row is not None:
                    status_lbl = "Correct" if model_row["modified_correct"] else "Incorrect"
                    st.markdown(
                        f"**Model (`{selected_model}`):** `{model_row['modified_answer']}` "
                        f"({status_lbl}) — Answer changed: `{bool(model_row['model_answer_changed'])}`"
                    )
