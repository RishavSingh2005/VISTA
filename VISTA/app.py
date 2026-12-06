"""VISTA Research Dashboard entrypoint with top-level multipage navigation."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="VISTA — Verifiable Visual Intelligence Benchmark",
    page_icon=":material/warehouse:",
    layout="wide",
)

page = st.navigation(
    [
        st.Page(
            "app_pages/overview.py",
            title="Overview",
            icon=":material/dashboard:",
            help=(
                "Benchmark summary, dataset splits, Quality Auditor rejections, "
                "and one-click dataset generation."
            ),
        ),
        st.Page(
            "app_pages/scenes.py",
            title="Scene inspector",
            icon=":material/warehouse:",
            help=(
                "Inspect warehouse images, independent scene-graph nodes, audited tasks, "
                "and test any seed in the live procedural sandbox."
            ),
        ),
        st.Page(
            "app_pages/counterfactuals.py",
            title="Counterfactual lab",
            icon=":material/compare:",
            help=(
                "Compare original vs. counterfactual pairs separating invariance from "
                "equivariance, overlaid with actual model responses."
            ),
        ),
        st.Page(
            "app_pages/robustness.py",
            title="Visual robustness",
            icon=":material/blur_on:",
            help=(
                "Browse six controlled image degradations per task and preview live "
                "degradation intensity in the interactive studio."
            ),
        ),
        st.Page(
            "app_pages/evaluation.py",
            title="Model evaluation",
            icon=":material/analytics:",
            help=(
                "Inspect Grounded Visual Accuracy, Counterfactual Consistency, Robustness "
                "Retention, Evidence Quality, and Image Dependence."
            ),
        ),
        st.Page(
            "app_pages/failures.py",
            title="Failure explorer",
            icon=":material/bug_report:",
            help=(
                "Filter failure cases, inspect the corresponding warehouse image alongside "
                "ground truth vs. prediction, and export CSV/JSON bundles."
            ),
        ),
    ],
    position="top",
)

st.title(f"VISTA — {page.title}", icon=page.icon, anchor=False)
page.run()
