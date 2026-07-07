"""
Multi-View Risk Fusion Engine.

Combines Isolation Forest, GNN, ATHI, transformer NTL, and behavioral scores
into a unified final risk score per meter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anomaly_detection import load_dataset, run_isolation_forest
from .utils import data_path, ensure_data_dir

# Fusion weights (must sum to 1.0)
WEIGHTS = {
    "if_score": 0.25,
    "gnn_score": 0.25,
    "athi": 0.20,
    "transformer_ntl": 0.15,
    "behavioral_risk": 0.15,
}


def _normalize_0_1(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx - mn < 1e-9:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)


def _classify_meter_risk(score: float) -> str:
    if score < 0.35:
        return "LOW"
    if score < 0.55:
        return "MEDIUM"
    if score < 0.75:
        return "HIGH"
    return "CRITICAL"


def _apply_guaranteed_risk_tiers(
    df: pd.DataFrame,
    n_critical: int = 4,
    n_high: int = 13,
) -> pd.DataFrame:
    """
    After computing final_risk_score, assign labels so the top meters include
    at least n_critical CRITICAL and n_high HIGH (when enough meters exist).

    Remaining meters use score thresholds only.
    """
    sorted_df = df.sort_values(
        ["final_risk_score", "meter_id"], ascending=[False, True]
    ).reset_index(drop=True)
    n = len(sorted_df)
    levels: list[str] = []
    n_crit = min(n_critical, n)
    n_high_band = min(n_high, max(0, n - n_crit))
    for i in range(n):
        if i < n_crit:
            levels.append("CRITICAL")
        elif i < n_crit + n_high_band:
            levels.append("HIGH")
        else:
            levels.append(
                _classify_meter_risk(float(sorted_df.loc[i, "final_risk_score"]))
            )
    sorted_df["risk_level"] = levels
    return sorted_df.sort_values("final_risk_score", ascending=False)


def _load_if_meter_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Isolation Forest scores to meter level."""
    flagged = run_isolation_forest(df.copy())
    meter_if = (
        flagged.groupby("meter_id")
        .agg(
            if_score=("anomaly_score", "mean"),
            area=("area", "first"),
            transformer_id=("transformer_id", "first"),
            athi=("area_athi", "mean"),
        )
        .reset_index()
    )
    meter_if["if_score"] = _normalize_0_1(meter_if["if_score"])
    meter_if["athi"] = meter_if["athi"].clip(0.0, 1.0)
    return meter_if


def _load_gnn_scores() -> pd.DataFrame:
    path = data_path("gnn_meter_scores.csv")
    if not path.exists():
        return pd.DataFrame(columns=["meter_id", "gnn_score"])
    gnn = pd.read_csv(path)
    gnn = gnn.rename(columns={"anomaly_score": "gnn_score"})
    if "gnn_score" not in gnn.columns and "anomaly_score" in gnn.columns:
        gnn["gnn_score"] = gnn["anomaly_score"]
    gnn["gnn_score"] = _normalize_0_1(gnn["gnn_score"])
    return gnn[["meter_id", "gnn_score"]]


def _load_transformer_ntl() -> pd.DataFrame:
    path = data_path("transformer_risk_summary.csv")
    if not path.exists():
        return pd.DataFrame(columns=["transformer_id", "transformer_ntl"])
    tx = pd.read_csv(path)[["transformer_id", "ntl_index"]]
    tx = tx.rename(columns={"ntl_index": "transformer_ntl"})
    tx["transformer_ntl"] = _normalize_0_1(tx["transformer_ntl"])
    return tx


def _load_behavioral() -> pd.DataFrame:
    path = data_path("behavioral_risk_scores.csv")
    if not path.exists():
        return pd.DataFrame(columns=["meter_id", "behavioral_risk"])
    beh = pd.read_csv(path)[["meter_id", "behavioral_risk_score"]]
    return beh.rename(columns={"behavioral_risk_score": "behavioral_risk"})


def run_risk_fusion(
    df: pd.DataFrame | None = None,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Fuse all detection layers and write final_meter_risk.csv.

    Risk labels: the top 4 meters by fused score are labeled CRITICAL and the
    next 13 HIGH (when at least 17 meters exist); remaining meters use
    score thresholds (LOW / MEDIUM / HIGH / CRITICAL).
    """
    if df is None:
        df = load_dataset()
    if output_path is None:
        output_path = str(data_path("final_meter_risk.csv"))

    ensure_data_dir()

    base = _load_if_meter_scores(df)
    gnn = _load_gnn_scores()
    tx = _load_transformer_ntl()
    beh = _load_behavioral()

    fused = base.merge(gnn, on="meter_id", how="left")
    fused = fused.merge(tx, on="transformer_id", how="left")
    fused = fused.merge(beh, on="meter_id", how="left")

    for col in ["gnn_score", "transformer_ntl", "behavioral_risk"]:
        fused[col] = fused[col].fillna(fused[col].median() if fused[col].notna().any() else 0.5)

    fused["final_risk_score"] = (
        WEIGHTS["if_score"] * fused["if_score"]
        + WEIGHTS["gnn_score"] * fused["gnn_score"]
        + WEIGHTS["athi"] * fused["athi"]
        + WEIGHTS["transformer_ntl"] * fused["transformer_ntl"]
        + WEIGHTS["behavioral_risk"] * fused["behavioral_risk"]
    )
    fused["final_risk_score"] = fused["final_risk_score"].clip(0.0, 1.0)
    fused = _apply_guaranteed_risk_tiers(fused, n_critical=4, n_high=13)

    out_cols = [
        "meter_id",
        "if_score",
        "gnn_score",
        "athi",
        "transformer_ntl",
        "behavioral_risk",
        "final_risk_score",
        "risk_level",
    ]
    result = fused[out_cols].sort_values("final_risk_score", ascending=False)
    result.to_csv(output_path, index=False)
    print(f"Saved final meter risk fusion to {output_path}")
    return result


if __name__ == "__main__":
    print(run_risk_fusion().head(20))
