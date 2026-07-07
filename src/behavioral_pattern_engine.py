"""
Behavioral Pattern Intelligence Engine.

Detects stealthy theft patterns via stability analysis, night/day shifts,
neighborhood consistency, and long-term behavioral drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anomaly_detection import load_dataset
from .gnn_detection import aggregate_meter_features, build_power_grid_graph
from .utils import data_path, ensure_data_dir


def _normalize_series(s: pd.Series) -> pd.Series:
    mn, mx = s.min(), s.max()
    if mx - mn < 1e-9:
        return pd.Series(0.5, index=s.index)
    return (s - mn) / (mx - mn)


def _stability_score(daily: np.ndarray) -> float:
    """Lower variance relative to mean => higher stability score (0-1)."""
    mean = np.mean(daily)
    if mean < 1e-6:
        return 0.5
    cv = np.std(daily) / mean
    return float(np.clip(1.0 - cv, 0.0, 1.0))


def _behavioral_drift(daily: np.ndarray) -> float:
    """Compare first vs second half means; larger shift => higher drift (0-1)."""
    n = len(daily)
    if n < 4:
        return 0.0
    mid = n // 2
    first_mean = np.mean(daily[:mid])
    second_mean = np.mean(daily[mid:])
    denom = max(first_mean, 1e-6)
    shift = abs(second_mean - first_mean) / denom
    return float(np.clip(shift, 0.0, 1.0))


def _night_shift_score(daily: np.ndarray, night: np.ndarray) -> float:
    """Detect rising night share (hidden manipulation)."""
    ratio = night / (daily + 1e-6)
    early = np.mean(ratio[: max(1, len(ratio) // 3)])
    late = np.mean(ratio[-max(1, len(ratio) // 3) :])
    increase = max(0.0, late - early)
    spike = np.max(ratio) - np.median(ratio)
    return float(np.clip(0.6 * increase + 0.4 * min(spike, 1.0), 0.0, 1.0))


def _neighbor_consistency(
    meter_id: int,
    meter_df: pd.DataFrame,
    graph_neighbors: dict[int, set[int]],
) -> float:
    """
    Score how consistent a meter is with neighbors (1 = consistent, 0 = outlier).
    """
    row = meter_df[meter_df["meter_id"] == meter_id]
    if row.empty:
        return 0.5
    my_daily = float(row["mean_daily_consumption"].iloc[0])
    neighbors = graph_neighbors.get(meter_id, set())
    if not neighbors:
        return 0.7
    neigh_vals = meter_df[meter_df["meter_id"].isin(neighbors)][
        "mean_daily_consumption"
    ]
    if neigh_vals.empty:
        return 0.7
    neigh_mean = float(neigh_vals.mean())
    neigh_std = float(neigh_vals.std()) + 1e-6
    z = abs(my_daily - neigh_mean) / neigh_std
    return float(np.clip(1.0 - z / 3.0, 0.0, 1.0))


def _build_neighbor_map(meter_df: pd.DataFrame) -> dict[int, set[int]]:
    G = build_power_grid_graph(meter_df)
    return {int(n): {int(v) for v in G.neighbors(n)} for n in G.nodes()}


def run_behavioral_analysis(
    df: pd.DataFrame | None = None,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Compute behavioral risk scores per meter and persist CSV.
    """
    if df is None:
        df = load_dataset()
    if output_path is None:
        output_path = str(data_path("behavioral_risk_scores.csv"))

    ensure_data_dir()
    meter_df = aggregate_meter_features(df)
    neighbor_map = _build_neighbor_map(meter_df)

    records = []
    for meter_id, grp in df.groupby("meter_id"):
        daily = grp["daily_consumption"].to_numpy(dtype=float)
        night = grp["night_consumption"].to_numpy(dtype=float)

        stability = _stability_score(daily)
        drift = _behavioral_drift(daily)
        night_shift = _night_shift_score(daily, night)
        neighbor_cons = _neighbor_consistency(int(meter_id), meter_df, neighbor_map)

        # Composite: high drift, night shift, low stability, low neighbor consistency => risk
        behavioral_risk = (
            0.30 * drift
            + 0.25 * night_shift
            + 0.25 * (1.0 - stability)
            + 0.20 * (1.0 - neighbor_cons)
        )
        behavioral_risk = float(np.clip(behavioral_risk, 0.0, 1.0))

        records.append(
            {
                "meter_id": int(meter_id),
                "stability_score": round(stability, 6),
                "behavioral_drift": round(drift, 6),
                "night_shift_score": round(night_shift, 6),
                "neighbor_consistency_score": round(neighbor_cons, 6),
                "behavioral_risk_score": round(behavioral_risk, 6),
            }
        )

    result = pd.DataFrame(records).sort_values(
        "behavioral_risk_score", ascending=False
    )
    result.to_csv(output_path, index=False)
    print(f"Saved behavioral risk scores to {output_path}")
    return result


if __name__ == "__main__":
    scores = run_behavioral_analysis()
    print(scores.head(15))
