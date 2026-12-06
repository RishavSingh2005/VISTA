"""VISTA Overview page: research mission, dataset KPIs, and quality auditor stats."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from main import build_dataset
from vista.storage.dashboard_data import (
    SCENES_DIR,
    TASKS_DIR,
    clear_dashboard_caches,
    is_gemini_key_configured,
    list_evaluated_models,
    load_json_file,
)

st.caption("Beyond visual recognition. Towards verifiable visual intelligence.")

valid_tasks = load_json_file(str(TASKS_DIR / "valid_tasks.json")) or []
rejected_data = load_json_file(str(TASKS_DIR / "rejected_tasks.json")) or {}
cf_pairs = load_json_file(str(TASKS_DIR / "counterfactual_pairs.json")) or []
rob_records = load_json_file(str(TASKS_DIR / "robustness_records.json")) or []
eval_models = list_evaluated_models()

with st.container(border=True):
    st.markdown("**Central research question**")
    st.markdown(
        "How reliably do multimodal AI models understand spatial relationships in controlled industrial "
        "environments, and how does their performance change under counterfactual scene modifications "
        "and visual degradation?"
    )
    with st.container(horizontal=True):
        st.badge(
            "Gemini API ready" if is_gemini_key_configured() else "Gemini key missing",
            icon=":material/key:" if is_gemini_key_configured() else ":material/warning:",
            color="green" if is_gemini_key_configured() else "orange",
        )
        st.badge(
            f"{len(eval_models)} evaluated run(s)",
            icon=":material/analytics:",
            color="blue",
        )
        st.badge("Research benchmark (non-safety)", icon=":material/science:", color="gray")

scene_count = len(list(SCENES_DIR.glob("*.json"))) if SCENES_DIR.exists() else 0
n_valid = len(valid_tasks)
n_rej = int(rejected_data.get("total_rejected", 0))
n_cand = n_valid + n_rej
pass_rate = f"{(n_valid / n_cand):.1%}" if n_cand > 0 else "0.0%"

with st.grid(4, gap="medium"):
    st.metric("Base & CF scenes", scene_count, border=True, height="stretch")
    st.metric(
        "Audited valid tasks",
        n_valid,
        delta=f"{pass_rate} pass rate" if n_cand else None,
        border=True,
        height="stretch",
    )
    st.metric("Counterfactual pairs", len(cf_pairs), border=True, height="stretch")
    st.metric("Robustness variants", len(rob_records), border=True, height="stretch")

if not valid_tasks:
    st.info("No dataset generated yet. Click **Build benchmark dataset** below to generate scenes and audited tasks.")
else:
    df_tasks = pd.DataFrame(valid_tasks)
    col_a, col_b = st.columns(2)
    with col_a:
        with st.container(border=True):
            st.subheader("Audited tasks by category", icon=":material/category:")
            cat_df = df_tasks["category"].value_counts().reset_index()
            cat_df.columns = ["category", "tasks"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": cat_df},
                    "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                    "yAxis": {"type": "value"},
                    "series": [{"type": "bar", "encode": {"x": "category", "y": "tasks"}}],
                },
                height=310,
                alt="Bar chart showing audited task counts across all six reasoning categories",
            )
    with col_b:
        with st.container(border=True):
            st.subheader("Scene-seeded dataset splits", icon=":material/pie_chart:")
            split_df = df_tasks["split"].value_counts().reset_index()
            split_df.columns = ["split", "tasks"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
                    "dataset": {"source": split_df},
                    "series": [
                        {
                            "type": "pie",
                            "radius": ["42%", "72%"],
                            "encode": {"itemName": "split", "value": "tasks"},
                        }
                    ],
                },
                height=310,
                alt="Donut chart of tasks split by warehouse scene seed into dev, eval, and held_out",
            )

    with st.container(border=True):
        st.subheader("Research hypotheses under test", icon=":material/science:")
        with st.grid(2, gap="small"):
            with st.container(border=True):
                st.markdown(":blue-badge[H1] **Counterfactual reasoning**")
                st.caption("Models may fail to update answers when spatial relationships change, or flip when irrelevant brightness changes.")
            with st.container(border=True):
                st.markdown(":orange-badge[H2] **Visual robustness**")
                st.caption("Blur, occlusion, clutter, noise, downscaling, and brightness shifts degrade spatial accuracy.")
            with st.container(border=True):
                st.markdown(":red-badge[H3] **Evidence awareness**")
                st.caption("Models may confidently report hidden or unobservable attributes instead of abstaining.")
            with st.container(border=True):
                st.markdown(":violet-badge[H4] **Reasoning complexity**")
                st.caption("Multi-condition spatial tasks produce more errors than single-object identification tasks.")

    if rejected_data.get("rejection_counts"):
        with st.container(border=True):
            st.subheader("Benchmark Quality Auditor rejections", icon=":material/verified_user:")
            rej_df = pd.DataFrame(
                list(rejected_data["rejection_counts"].items()),
                columns=["Rejection reason", "Count"],
            )
            st.dataframe(
                rej_df,
                hide_index=True,
                alt="Summary counts of candidate tasks rejected by the deterministic quality auditor",
            )

with st.container(border=True):
    st.subheader("Dataset factory controls", icon=":material/build:")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        num_scenes = st.number_input(
            "Base scenes to generate",
            min_value=6,
            max_value=60,
            value=20,
            step=2,
            key="overview_num_scenes",
        )
        if st.button(
            "Build / rebuild dataset",
            icon=":material/play_arrow:",
            type="primary",
            key="btn_build_dataset",
        ):
            with st.spinner("Generating warehouse scenes, tasks, counterfactuals, and robustness images..."):
                summary = build_dataset(num_scenes=int(num_scenes))
            clear_dashboard_caches()
            st.success(
                f"Generated {summary['base_scenes']} scenes, {summary['valid_tasks']} valid tasks "
                f"({summary['rejected_tasks']} rejected), {summary['counterfactual_pairs']} counterfactual pairs, "
                f"and {summary['robustness_items']} robustness variants."
            )
            st.rerun()
