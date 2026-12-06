"""VISTA Model Evaluation page: scientific metrics, ECharts plots, and bounded run controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from main import run_evaluation
from vista.storage.dashboard_data import (
    RESULTS_DIR,
    clear_dashboard_caches,
    is_gemini_key_configured,
    list_evaluated_models,
    load_json_file,
)

st.caption(
    "Evaluate multimodal models with Grounded Visual Accuracy (GVA), Counterfactual Consistency "
    "(Invariance vs. Equivariance), Robustness Retention, Evidence Quality, and Image Dependence."
)

eval_models = list_evaluated_models()

with st.expander("Run model evaluation", icon=":material/play_circle:"):
    st.caption(
        "Evaluations cache results in SQLite so interrupted runs resume without repeating API calls."
    )
    with st.container(horizontal=True, vertical_alignment="bottom"):
        provider = st.segmented_control(
            "Provider",
            ["mock", "gemini"],
            default="mock",
            required=True,
            key="eval_run_provider",
        )
        max_tasks = st.number_input("Max clean tasks", min_value=5, max_value=180, value=20, step=5, key="eval_max_tasks")
        max_pairs = st.number_input("Max CF pairs", min_value=2, max_value=180, value=12, step=2, key="eval_max_pairs")
        max_rob = st.number_input("Max robustness items", min_value=6, max_value=60, value=18, step=6, key="eval_max_rob")
        if st.button("Execute run", icon=":material/rocket_launch:", type="primary", key="btn_run_eval"):
            if provider == "gemini" and not is_gemini_key_configured():
                st.error("GEMINI_API_KEY is missing in .env. Add your key before running Gemini.")
            else:
                with st.spinner(f"Running {provider} evaluation suite..."):
                    run_evaluation(
                        provider=provider,
                        max_tasks=int(max_tasks),
                        max_pairs=int(max_pairs),
                        max_rob=int(max_rob),
                    )
                clear_dashboard_caches()
                st.success(f"Completed evaluation run for provider '{provider}'.")
                st.rerun()

eval_models = list_evaluated_models()
if not eval_models:
    st.info("No evaluated model runs found yet. Run the offline baseline or Gemini above.")
else:
    selected_model = st.selectbox("Select evaluated model run", eval_models, key="eval_model_select")
    metrics = load_json_file(str(RESULTS_DIR / f"{selected_model}_metrics.json")) or {}

    clean = metrics.get("clean_gva", {})
    ccs = metrics.get("counterfactual_ccs", {})
    inv = ccs.get("invariance", {})
    eq = ccs.get("equivariance", {})
    ev = metrics.get("evidence_uncertainty", {})
    dep = metrics.get("image_dependence", {})

    ci_lo, ci_hi = clean.get("ci_95", [0.0, 0.0])
    with st.grid(5, gap="small"):
        st.metric(
            "Clean GVA",
            f"{clean.get('gva', 0.0):.1%}",
            delta=f"95% CI [{ci_lo:.0%}, {ci_hi:.0%}]",
            border=True,
            height="stretch",
        )
        st.metric(
            "Invariance rate",
            f"{inv.get('invariance_rate', 0.0):.1%}",
            delta=f"{inv.get('total_pairs', 0)} pairs",
            border=True,
            height="stretch",
        )
        st.metric(
            "Change sensitivity",
            f"{eq.get('change_sensitivity', 0.0):.1%}",
            delta=f"Both right: {eq.get('both_correct_rate', 0.0):.1%}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Correct abstention",
            f"{ev.get('correct_abstention_rate', 0.0):.1%}",
            delta=f"Unsupported: {ev.get('unsupported_claim_rate', 0.0):.1%}",
            border=True,
            height="stretch",
        )
        st.metric(
            "Visual gain (Img - Text)",
            f"{dep.get('visual_gain', 0.0):+.1%}",
            delta=f"Text-only: {dep.get('text_only_gva', 0.0):.1%}",
            border=True,
            height="stretch",
        )

    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            st.subheader("GVA by reasoning category", icon=":material/category:")
            by_cat = metrics.get("by_category", {})
            if by_cat:
                cat_df = pd.DataFrame(
                    [
                        {"category": k, "gva_pct": round(v["gva"] * 100, 1), "n": v["total_valid"]}
                        for k, v in by_cat.items()
                    ]
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "formatter": "{b}: {c}%"},
                        "dataset": {"source": cat_df},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                        "yAxis": {"type": "value", "max": 100, "name": "GVA (%)"},
                        "series": [{"type": "bar", "encode": {"x": "category", "y": "gva_pct"}}],
                    },
                    height=300,
                    alt="Bar chart of Grounded Visual Accuracy percentage across six reasoning categories",
                )

    with col_r:
        with st.container(border=True):
            st.subheader("Robustness under degradations", icon=":material/blur_on:")
            rob_m = metrics.get("robustness", {})
            if rob_m:
                rob_df = pd.DataFrame(
                    [
                        {
                            "condition": k.replace("rob_", ""),
                            "gva_pct": round(v["gva"] * 100, 1),
                            "retention_pct": round(v["retention_ratio"] * 100, 1),
                        }
                        for k, v in rob_m.items()
                    ]
                )
                st.echarts_chart(
                    {
                        "legend": {},
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": rob_df},
                        "xAxis": {"type": "category", "axisLabel": {"rotate": 18}},
                        "yAxis": {"type": "value", "name": "%"},
                        "series": [
                            {"type": "bar", "name": "GVA (%)", "encode": {"x": "condition", "y": "gva_pct"}},
                            {"type": "bar", "name": "Retention (%)", "encode": {"x": "condition", "y": "retention_pct"}},
                        ],
                    },
                    height=300,
                    alt="Grouped bar chart comparing GVA and robustness retention across six visual degradations",
                )

    col_d, col_e = st.columns(2)
    with col_d:
        with st.container(border=True):
            st.subheader("GVA by difficulty tier", icon=":material/signal_cellular_alt:")
            by_diff = metrics.get("by_difficulty", {})
            if by_diff:
                diff_df = pd.DataFrame(
                    [
                        {"difficulty": k, "gva": v["gva"], "correct": v["correct"], "total": v["total_valid"]}
                        for k, v in by_diff.items()
                    ]
                )
                st.dataframe(
                    diff_df,
                    hide_index=True,
                    column_config={"gva": st.column_config.ProgressColumn("GVA", min_value=0.0, max_value=1.0)},
                    alt="Grounded Visual Accuracy across easy, medium, and hard tasks",
                )

    with col_e:
        with st.container(border=True):
            st.subheader("Evidence, uncertainty & paired stats", icon=":material/fact_check:")
            st.table(
                {
                    "Answerability accuracy": f"{ev.get('answerability_accuracy', 0.0):.1%}",
                    "Correct abstention rate": f"{ev.get('correct_abstention_rate', 0.0):.1%}",
                    "Unsupported claim rate": f"{ev.get('unsupported_claim_rate', 0.0):.1%}",
                    "Incorrect abstention rate": f"{ev.get('incorrect_abstention_rate', 0.0):.1%}",
                    "McNemar exact p (equivariance)": str(eq.get("mcnemar_p_value")),
                    "API / parse errors": str(clean.get("total_errors", 0)),
                },
                border="horizontal",
                width="content",
            )
