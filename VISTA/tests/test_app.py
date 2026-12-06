"""Headless UI verification tests across all six VISTA Streamlit pages via AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_all_dashboard_pages_render_and_interact_cleanly() -> None:
    """Every page in st.navigation must load and handle widget interactions without errors."""
    at = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not at.exception
    assert len(at.title) == 1
    assert "Overview" in at.title[0].value

    # 2. Scene inspector + Live procedural sandbox
    at.switch_page("app_pages/scenes.py").run()
    assert not at.exception
    at.segmented_control(key="scene_inspector_mode").set_value("Live procedural sandbox").run()
    assert not at.exception

    # 3. Counterfactual lab + filter toggle
    at.switch_page("app_pages/counterfactuals.py").run()
    assert not at.exception
    if at.segmented_control:
        at.segmented_control(key="cf_exp_filter").set_value("equivariance").run()
        assert not at.exception

    # 4. Visual robustness + Interactive degradation studio
    at.switch_page("app_pages/robustness.py").run()
    assert not at.exception
    at.segmented_control(key="rob_view_mode").set_value("Interactive degradation studio").run()
    assert not at.exception

    # 5. Model evaluation
    at.switch_page("app_pages/evaluation.py").run()
    assert not at.exception

    # 6. Failure explorer + filter toggle
    at.switch_page("app_pages/failures.py").run()
    assert not at.exception
    if at.segmented_control:
        at.segmented_control(key="fail_status_filter").set_value("All outcomes").run()
        assert not at.exception
