"""
Transformer-level energy balance and non-technical loss (NTL) analysis.

Simulates transformer input energy, compares against aggregated meter consumption,
and classifies transformer risk (LOW / MEDIUM / HIGH).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anomaly_detection import load_dataset
from .utils import data_path, ensure_data_dir


TECHNICAL_LOSS_RATE = 0.05  # 5% expected technical losses


def _classify_ntl_risk(ntl_index: float) -> str:
    if ntl_index < 0.06:
        return "LOW"
    if ntl_index < 0.12:
        return "MEDIUM"
    return "HIGH"


def simulate_transformer_input(
    meter_consumption: float,
    technical_loss: float,
    area_athi_mean: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """
    Simulate transformer input energy and observed losses.

    Higher area ATHI and stochastic factors inflate unaccounted losses (NTL proxy).
    """
    base_input = meter_consumption + technical_loss
    # Simulated theft / leakage inflates gap between input and meter totals
    ntl_inflation = rng.uniform(0.02, 0.08) * (0.5 + area_athi_mean)
    input_energy = base_input * (1.0 + ntl_inflation)
    observed_loss = input_energy - meter_consumption
    return float(input_energy), float(observed_loss)


def run_transformer_analysis(
    df: pd.DataFrame | None = None,
    output_path: str | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute per-transformer energy balance metrics and risk levels.

    Returns
    -------
    pd.DataFrame
        transformer_risk_summary with required columns.
    """
    if df is None:
        df = load_dataset()
    if output_path is None:
        output_path = str(data_path("transformer_risk_summary.csv"))

    rng = np.random.default_rng(random_state)
    ensure_data_dir()

    # Total consumption per meter over the observation window
    meter_totals = (
        df.groupby(["meter_id", "transformer_id", "area"])["daily_consumption"]
        .sum()
        .reset_index()
    )

    tx_groups = meter_totals.groupby("transformer_id")
    area_athi_by_tx = (
        df.groupby("transformer_id")["area_athi"].mean().rename("area_athi_mean")
    )

    records = []
    for transformer_id, grp in tx_groups:
        meter_consumption = float(grp["daily_consumption"].sum())
        area_athi_mean = float(area_athi_by_tx.get(transformer_id, 0.5))

        technical_loss = meter_consumption * TECHNICAL_LOSS_RATE / (1.0 - TECHNICAL_LOSS_RATE)
        input_energy, observed_loss = simulate_transformer_input(
            meter_consumption, technical_loss, area_athi_mean, rng
        )

        ntl_index = observed_loss / input_energy if input_energy > 0 else 0.0
        ntl_index = float(np.clip(ntl_index, 0.0, 0.35))

        records.append(
            {
                "transformer_id": transformer_id,
                "input_energy": round(input_energy, 4),
                "meter_consumption": round(meter_consumption, 4),
                "technical_loss": round(technical_loss, 4),
                "observed_loss": round(observed_loss, 4),
                "ntl_index": round(ntl_index, 6),
                "risk_level": _classify_ntl_risk(ntl_index),
            }
        )

    summary = pd.DataFrame(records).sort_values("ntl_index", ascending=False)
    summary.to_csv(output_path, index=False)
    print(f"Saved transformer risk summary to {output_path}")
    return summary


if __name__ == "__main__":
    result = run_transformer_analysis()
    print(result)
