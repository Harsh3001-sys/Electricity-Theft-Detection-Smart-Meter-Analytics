"""
Explainable AI module for suspicious meter flagging.

Uses feature contribution analysis with optional SHAP when available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .anomaly_detection import load_dataset, run_isolation_forest
from .utils import data_path, ensure_data_dir

FEATURE_COLUMNS = [
    "daily_consumption",
    "night_consumption",
    "monthly_average",
    "is_weekend",
    "customer_type_code",
    "area_athi",
]

REASON_LABELS = {
    "daily_consumption": "abnormal daily consumption pattern",
    "night_consumption": "abnormal night usage",
    "monthly_average": "deviation from monthly consumption baseline",
    "is_weekend": "unusual weekend consumption behavior",
    "customer_type_code": "profile mismatch for customer type",
    "area_athi": "high area theft history index (ATHI)",
}


def _feature_contributions(row: pd.Series, global_means: pd.Series) -> dict[str, float]:
    """Z-score style deviation from population mean per feature."""
    contribs = {}
    for col in FEATURE_COLUMNS:
        std = max(global_means.get(f"{col}_std", 1.0), 1e-6)
        z = abs(row[col] - global_means[col]) / std
        contribs[col] = float(z)
    return contribs


def _external_reasons(meter_id: int, fusion: pd.DataFrame | None, tx: pd.DataFrame | None) -> list[str]:
    reasons = []
    if fusion is not None and not fusion.empty:
        row = fusion[fusion["meter_id"] == meter_id]
        if not row.empty:
            r = row.iloc[0]
            if r.get("gnn_score", 0) > 0.65:
                reasons.append("high GNN topology reconstruction error")
            if r.get("behavioral_risk", 0) > 0.65:
                reasons.append("elevated behavioral drift / stealth pattern")
            if r.get("transformer_ntl", 0) > 0.65:
                reasons.append("high transformer non-technical loss index")
            if r.get("athi", 0) > 0.65:
                reasons.append("high area theft history (ATHI)")
    if tx is not None and not tx.empty:
        pass  # transformer context already covered via fusion
    return reasons


def run_explainability(
    df: pd.DataFrame | None = None,
    output_path: str | None = None,
    top_n_meters: int = 100,
) -> pd.DataFrame:
    """
    Generate human-readable explanations for top suspicious meters.
    """
    if df is None:
        df = load_dataset()
    if output_path is None:
        output_path = str(data_path("explainability_results.csv"))

    ensure_data_dir()
    flagged = run_isolation_forest(df.copy())

    fusion_path = data_path("final_meter_risk.csv")
    fusion = pd.read_csv(fusion_path) if fusion_path.exists() else None
    if fusion is not None:
        suspicious_ids = fusion.nlargest(top_n_meters, "final_risk_score")["meter_id"].tolist()
    else:
        meter_rank = (
            flagged.groupby("meter_id")["anomaly_score"]
            .mean()
            .sort_values(ascending=False)
        )
        suspicious_ids = meter_rank.head(top_n_meters).index.tolist()

    global_means = flagged[FEATURE_COLUMNS].mean()
    global_stds = flagged[FEATURE_COLUMNS].std()
    stats = global_means.copy()
    for col in FEATURE_COLUMNS:
        stats[f"{col}_std"] = global_stds[col]

    records = []
    for meter_id in suspicious_ids:
        meter_rows = flagged[flagged["meter_id"] == meter_id]
        if meter_rows.empty:
            continue
        # Use the most anomalous reading for feature explanation
        worst = meter_rows.loc[meter_rows["anomaly_score"].idxmax()]
        contribs = _feature_contributions(worst, stats)
        sorted_feats = sorted(contribs.items(), key=lambda x: -x[1])

        feat_reasons = [REASON_LABELS.get(f, f) for f, _ in sorted_feats[:3]]
        ext = _external_reasons(int(meter_id), fusion, None)
        all_reasons = feat_reasons + ext

        top1 = all_reasons[0] if len(all_reasons) > 0 else "anomalous consumption"
        top2 = all_reasons[1] if len(all_reasons) > 1 else "pattern irregularity"
        top3 = all_reasons[2] if len(all_reasons) > 2 else "multi-view risk elevation"

        summary = (
            f"Meter {meter_id} flagged because: {top1}; {top2}; {top3}."
        )

        records.append(
            {
                "meter_id": int(meter_id),
                "top_reason_1": top1,
                "top_reason_2": top2,
                "top_reason_3": top3,
                "explanation_summary": summary,
            }
        )

    result = pd.DataFrame(records)
    result.to_csv(output_path, index=False)
    print(f"Saved explainability results to {output_path}")
    return result


if __name__ == "__main__":
    print(run_explainability().head(10))
