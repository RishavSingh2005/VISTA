"""Generate interactive Plotly HTML research figures into reports/figures/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px


def export_research_figures(
    output_dir: Path,
    model_name: str,
    metrics: dict[str, Any],
) -> list[Path]:
    """Export clean, self-contained HTML figures for the research report & demo."""
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_name = model_name.replace("/", "_").replace(":", "_")
    created: list[Path] = []

    by_cat = metrics.get("by_category", {})
    if by_cat:
        cat_df = pd.DataFrame(
            [{"Category": k, "GVA": v["gva"], "N": v["total_valid"]} for k, v in by_cat.items()]
        )
        fig = px.bar(
            cat_df,
            x="Category",
            y="GVA",
            text="N",
            title=f"VISTA Grounded Visual Accuracy by Category ({model_name})",
            range_y=[0, 1.05],
        )
        p = output_dir / f"{safe_name}_gva_by_category.html"
        fig.write_html(str(p), include_plotlyjs="cdn")
        created.append(p)

    rob = metrics.get("robustness", {})
    if rob:
        rob_df = pd.DataFrame(
            [{"Condition": k, "GVA": v["gva"], "Retention": v["retention_ratio"]} for k, v in rob.items()]
        )
        fig = px.bar(
            rob_df,
            x="Condition",
            y="GVA",
            title=f"VISTA Visual Robustness Accuracy ({model_name})",
            range_y=[0, 1.05],
        )
        p = output_dir / f"{safe_name}_robustness.html"
        fig.write_html(str(p), include_plotlyjs="cdn")
        created.append(p)

    ccs = metrics.get("counterfactual_ccs", {})
    if ccs:
        ccs_df = pd.DataFrame(
            [
                {
                    "Metric": "Invariance Rate",
                    "Score": ccs.get("invariance", {}).get("invariance_rate", 0.0),
                },
                {
                    "Metric": "Change Sensitivity (Equivariance)",
                    "Score": ccs.get("equivariance", {}).get("change_sensitivity", 0.0),
                },
                {
                    "Metric": "Both-Correct (Equivariance)",
                    "Score": ccs.get("equivariance", {}).get("both_correct_rate", 0.0),
                },
            ]
        )
        fig = px.bar(
            ccs_df,
            x="Metric",
            y="Score",
            title=f"VISTA Counterfactual Consistency ({model_name})",
            range_y=[0, 1.05],
        )
        p = output_dir / f"{safe_name}_counterfactual_ccs.html"
        fig.write_html(str(p), include_plotlyjs="cdn")
        created.append(p)

    return created
