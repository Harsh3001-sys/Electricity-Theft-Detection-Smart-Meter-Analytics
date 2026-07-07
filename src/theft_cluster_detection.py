"""
Clustered Theft Ring Detection — Behavioral + Topological Hybrid Intelligence.

Identifies coordinated groups of suspicious neighboring meters on the grid graph.
"""

from __future__ import annotations

from collections import defaultdict

import networkx as nx
import numpy as np
import pandas as pd

from .gnn_detection import aggregate_meter_features, build_power_grid_graph
from .utils import data_path, ensure_data_dir


def _load_risk_scores() -> pd.DataFrame:
    path = data_path("final_meter_risk.csv")
    if path.exists():
        return pd.read_csv(path)
    # Fallback: GNN scores only
    gnn_path = data_path("gnn_meter_scores.csv")
    if gnn_path.exists():
        g = pd.read_csv(gnn_path)
        g["final_risk_score"] = (
            g["anomaly_score"] - g["anomaly_score"].min()
        ) / (g["anomaly_score"].max() - g["anomaly_score"].min() + 1e-9)
        return g.rename(columns={"anomaly_score": "gnn_score"})
    raise FileNotFoundError("Run risk fusion or GNN detection before cluster analysis.")


def detect_theft_clusters(
    risk_threshold: float | None = None,
    risk_percentile: float = 0.75,
    min_cluster_size: int = 2,
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Find connected components of high-risk meters on the topology graph.
    """
    if output_path is None:
        output_path = str(data_path("theft_clusters.csv"))

    ensure_data_dir()
    df = pd.read_csv(data_path("smart_meter_data.csv"))
    meter_df = aggregate_meter_features(df)
    G = build_power_grid_graph(meter_df)

    risk = _load_risk_scores()
    score_col = "final_risk_score" if "final_risk_score" in risk.columns else "gnn_score"
    risk_map = dict(zip(risk["meter_id"].astype(int), risk[score_col]))
    scores_arr = np.array(list(risk_map.values()))

    if risk_threshold is None:
        risk_threshold = float(np.quantile(scores_arr, risk_percentile))

    suspicious = {m for m, s in risk_map.items() if float(s) >= risk_threshold}
    sub = G.subgraph([n for n in G.nodes() if int(n) in suspicious]).copy()

    clusters = []
    cluster_id = 0
    for component in nx.connected_components(sub):
        if len(component) < min_cluster_size:
            continue
        cluster_id += 1
        meters = sorted(int(m) for m in component)
        scores = [float(risk_map.get(m, 0.0)) for m in meters]
        cluster_risk = float(np.mean(scores))

        # Dominant transformer in cluster
        tx_rows = meter_df[meter_df["meter_id"].isin(meters)]
        tx_mode = (
            tx_rows["transformer_id"].mode().iloc[0]
            if not tx_rows.empty
            else "unknown"
        )

        # Classify cluster type
        if len(meters) >= 5:
            ctype = "coordinated_ring"
        elif cluster_risk > 0.75:
            ctype = "high_risk_neighborhood"
        else:
            ctype = "suspicious_pair_group"

        clusters.append(
            {
                "cluster_id": cluster_id,
                "meters_in_cluster": ",".join(str(m) for m in meters),
                "cluster_risk_score": round(cluster_risk, 6),
                "connected_transformer": tx_mode,
                "cluster_type": ctype,
            }
        )

    if not clusters:
        clusters.append(
            {
                "cluster_id": 0,
                "meters_in_cluster": "",
                "cluster_risk_score": 0.0,
                "connected_transformer": "none",
                "cluster_type": "no_cluster_detected",
            }
        )

    result = pd.DataFrame(clusters).sort_values(
        "cluster_risk_score", ascending=False
    )
    result.to_csv(output_path, index=False)
    print(f"Saved theft cluster analysis to {output_path}")
    return result


if __name__ == "__main__":
    print(detect_theft_clusters())
