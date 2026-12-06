"""Cached data loading and SQLite lookup helpers for the VISTA Streamlit UI."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
SCENES_DIR = DATA_DIR / "scenes"
IMAGES_DIR = DATA_DIR / "images"
TASKS_DIR = DATA_DIR / "tasks"
RESULTS_DIR = DATA_DIR / "results"
DB_PATH = RESULTS_DIR / "vista_results.db"


@st.cache_data(ttl="2m")
def load_json_file(path_str: str) -> Any:
    """Read and parse JSON if the file exists."""
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(ttl="2m")
def load_csv_file(path_str: str) -> pd.DataFrame:
    """Read CSV into a DataFrame if the file exists."""
    path = Path(path_str)
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(ttl="2m")
def load_counterfactual_outcomes(model_name: str | None = None) -> pd.DataFrame:
    """Load paired counterfactual outcomes from SQLite."""
    if not DB_PATH.exists():
        return pd.DataFrame()
    with sqlite3.connect(DB_PATH) as conn:
        if model_name:
            return pd.read_sql_query(
                "SELECT * FROM counterfactual_results WHERE model_name = ?",
                conn,
                params=(model_name,),
            )
        return pd.read_sql_query("SELECT * FROM counterfactual_results", conn)


@st.cache_data(ttl="2m")
def list_evaluated_models() -> list[str]:
    """List model names with exported metrics JSON files."""
    if not RESULTS_DIR.exists():
        return []
    return sorted(p.name.replace("_metrics.json", "") for p in RESULTS_DIR.glob("*_metrics.json"))


def is_gemini_key_configured() -> bool:
    """Check safely whether GEMINI_API_KEY is configured in .env or environment."""
    load_dotenv(ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return bool(key and key != "your_gemini_api_key_here")


def clear_dashboard_caches() -> None:
    """Invalidate cached dataset/results reads after generating or evaluating."""
    load_json_file.clear()
    load_csv_file.clear()
    load_counterfactual_outcomes.clear()
    list_evaluated_models.clear()
