"""Data loading utilities for the Streamlit dashboard."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"


def _load(name: str) -> pd.DataFrame | None:
    path = DATA_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None


def load_smart_meter() -> pd.DataFrame | None:
    return _load("smart_meter_data.csv")


def load_final_risk() -> pd.DataFrame | None:
    return _load("final_meter_risk.csv")


def load_transformer_risk() -> pd.DataFrame | None:
    return _load("transformer_risk_summary.csv")


def load_behavioral() -> pd.DataFrame | None:
    return _load("behavioral_risk_scores.csv")


def load_gnn_scores() -> pd.DataFrame | None:
    return _load("gnn_meter_scores.csv")


def load_explainability() -> pd.DataFrame | None:
    return _load("explainability_results.csv")


def load_theft_clusters() -> pd.DataFrame | None:
    return _load("theft_clusters.csv")


def load_area_history() -> pd.DataFrame | None:
    return _load("area_history.csv")


def load_suspicious_meters() -> pd.DataFrame | None:
    return _load("suspicious_meters.csv")


def data_available() -> bool:
    return (DATA_DIR / "smart_meter_data.csv").exists()
