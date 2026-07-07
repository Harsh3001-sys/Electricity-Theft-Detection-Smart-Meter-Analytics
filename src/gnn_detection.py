"""
GNN-based anomaly detection (novelty module)
===========================================

This script adds a *topology-aware* detection layer using a Graph Neural Network (GNN).
Unlike classic ML models that treat each meter independently, a GNN can learn from
neighborhood relationships (same transformer / same area).

Pipeline:
1) Load smart meter dataset (meter-day readings)
2) Aggregate to one row per meter -> node features
3) Build graph (NetworkX) with edges:
   - meters sharing transformer_id
   - meters sharing area
4) Convert to PyTorch Geometric Data (X, edge_index)
5) Train an unsupervised Graph Autoencoder to reconstruct node features
6) Use reconstruction error as anomaly score (higher = more suspicious)
7) Save CSV outputs + draw a simple graph visualization highlighting anomalies

Run:
    python src/gnn_detection.py
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx


def _require_torch_geometric():
    """
    Import torch + torch_geometric lazily and raise a friendly message if missing.
    """
    try:
        import torch  # noqa: F401
        from torch_geometric.data import Data  # noqa: F401
        from torch_geometric.nn import GCNConv  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Missing PyTorch Geometric dependencies.\n\n"
            "Install (example):\n"
            "  pip install torch\n"
            "  pip install torch-geometric\n\n"
            "Then re-run:\n"
            "  python src/gnn_detection.py\n"
        ) from e


def project_root() -> Path:
    # src/gnn_detection.py -> project root is parent of src
    return Path(__file__).resolve().parents[1]


def data_dir() -> Path:
    return project_root() / "data"


def load_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    if csv_path is None:
        csv_path = data_dir() / "smart_meter_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Generate it first using:\n"
            f"  python -m src.generate_dataset"
        )
    return pd.read_csv(csv_path)


def aggregate_meter_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert meter-day readings into one row per meter (node features).

    Features:
    - mean_daily_consumption
    - mean_night_consumption
    - mean_monthly_average
    - customer_type_code (mode / first, since it's constant per meter)
    - mean_area_athi
    - weekend_ratio (fraction of readings that are weekends)
    """
    required = {
        "meter_id",
        "daily_consumption",
        "night_consumption",
        "monthly_average",
        "customer_type_code",
        "area_athi",
        "is_weekend",
        "area",
        "transformer_id",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    agg = (
        df.groupby("meter_id")
        .agg(
            mean_daily_consumption=("daily_consumption", "mean"),
            mean_night_consumption=("night_consumption", "mean"),
            mean_monthly_average=("monthly_average", "mean"),
            customer_type_code=("customer_type_code", "first"),
            mean_area_athi=("area_athi", "mean"),
            weekend_ratio=("is_weekend", "mean"),
            area=("area", "first"),
            transformer_id=("transformer_id", "first"),
        )
        .reset_index()
    )

    return agg


def _add_chain_edges(G: nx.Graph, nodes: List[int]) -> None:
    """
    Add a simple chain across the nodes to keep edge count reasonable.
    This approximates "connected on same transformer/area" without creating a full clique.
    """
    if len(nodes) < 2:
        return
    nodes_sorted = sorted(nodes)
    for u, v in zip(nodes_sorted, nodes_sorted[1:]):
        G.add_edge(u, v)


def build_power_grid_graph(meter_df: pd.DataFrame) -> nx.Graph:
    """
    Build a topology graph of meters using shared transformer_id and shared area.

    Nodes: meter_id
    Edges:
      - connect meters within each transformer group (chain edges)
      - connect meters within each area group (chain edges)
    """
    G = nx.Graph()
    for meter_id in meter_df["meter_id"].tolist():
        G.add_node(int(meter_id))

    # Transformer-based edges
    for _, grp in meter_df.groupby("transformer_id"):
        meters = grp["meter_id"].astype(int).tolist()
        _add_chain_edges(G, meters)

    # Area-based edges
    for _, grp in meter_df.groupby("area"):
        meters = grp["meter_id"].astype(int).tolist()
        _add_chain_edges(G, meters)

    return G


def nx_to_pyg_data(G: nx.Graph, meter_df: pd.DataFrame):
    """
    Convert NetworkX graph + meter-level table into PyTorch Geometric Data.
    """
    _require_torch_geometric()
    import torch
    from torch_geometric.data import Data

    # Ensure consistent node ordering
    node_ids = meter_df["meter_id"].astype(int).tolist()
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}

    # Node feature matrix X
    feature_cols = [
        "mean_daily_consumption",
        "mean_night_consumption",
        "mean_monthly_average",
        "customer_type_code",
        "mean_area_athi",
        "weekend_ratio",
    ]
    X_np = meter_df[feature_cols].to_numpy(dtype=np.float32)

    # Optional scaling (helps training)
    X_mean = X_np.mean(axis=0, keepdims=True)
    X_std = X_np.std(axis=0, keepdims=True) + 1e-6
    X_np = (X_np - X_mean) / X_std

    # Edge index (undirected)
    edges: List[Tuple[int, int]] = []
    for u, v in G.edges():
        if u in node_to_idx and v in node_to_idx:
            ui = node_to_idx[u]
            vi = node_to_idx[v]
            edges.append((ui, vi))
            edges.append((vi, ui))

    if not edges:
        raise RuntimeError("Graph has no edges. Cannot train a GNN.")

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    x = torch.tensor(X_np, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index)
    return data, feature_cols, node_ids


@dataclass
class TrainConfig:
    hidden_dim: int = 32
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 300
    seed: int = 42


def build_gcn_autoencoder(input_dim: int, hidden_dim: int):
    _require_torch_geometric()
    import torch
    from torch import nn
    from torch_geometric.nn import GCNConv

    class GCNEncoder(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int):
            super().__init__()
            self.conv1 = GCNConv(in_dim, hid_dim)
            self.conv2 = GCNConv(hid_dim, hid_dim)

        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = torch.relu(x)
            x = self.conv2(x, edge_index)
            x = torch.relu(x)
            return x

    class FeatureDecoder(nn.Module):
        def __init__(self, hid_dim: int, out_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(hid_dim, hid_dim),
                nn.ReLU(),
                nn.Linear(hid_dim, out_dim),
            )

        def forward(self, z):
            return self.net(z)

    class GAE(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int):
            super().__init__()
            self.encoder = GCNEncoder(in_dim, hid_dim)
            self.decoder = FeatureDecoder(hid_dim, in_dim)

        def forward(self, x, edge_index):
            z = self.encoder(x, edge_index)
            x_hat = self.decoder(z)
            return x_hat

    return GAE(input_dim, hidden_dim)


def train_autoencoder(data, config: TrainConfig):
    _require_torch_geometric()
    import torch

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    model = build_gcn_autoencoder(input_dim=data.x.size(1), hidden_dim=config.hidden_dim)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    model.train()
    for epoch in range(1, config.epochs + 1):
        optimizer.zero_grad()
        x_hat = model(data.x, data.edge_index)
        loss = torch.mean((x_hat - data.x) ** 2)
        loss.backward()
        optimizer.step()

        if epoch % 50 == 0 or epoch == 1 or epoch == config.epochs:
            print(f"Epoch {epoch:>3}/{config.epochs} | MSE loss: {loss.item():.6f}")

    return model


def compute_anomaly_scores(model, data) -> np.ndarray:
    """
    Reconstruction error per node = mean squared error across reconstructed features.
    """
    _require_torch_geometric()
    import torch

    model.eval()
    with torch.no_grad():
        x_hat = model(data.x, data.edge_index)
        per_node_mse = torch.mean((x_hat - data.x) ** 2, dim=1)
    return per_node_mse.cpu().numpy()


def save_outputs(node_ids: List[int], scores: np.ndarray) -> None:
    out_dir = data_dir()
    os.makedirs(out_dir, exist_ok=True)

    scores_df = pd.DataFrame({"meter_id": node_ids, "anomaly_score": scores})
    scores_df = scores_df.sort_values("anomaly_score", ascending=False)

    scores_path = out_dir / "gnn_meter_scores.csv"
    top_path = out_dir / "gnn_top_suspicious_meters.csv"

    scores_df.to_csv(scores_path, index=False)
    scores_df.head(20).to_csv(top_path, index=False)

    print(f"\nSaved: {scores_path}")
    print(f"Saved: {top_path}")


def visualize_graph(G: nx.Graph, scores_by_meter: Dict[int, float]) -> None:
    """
    Simple NetworkX visualization highlighting anomalous nodes.
    Saves to data/gnn_graph.png
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = data_dir() / "gnn_graph.png"

    meters = list(G.nodes())
    scores = np.array([scores_by_meter.get(int(m), 0.0) for m in meters], dtype=float)
    if scores.size == 0:
        return

    # Highlight top 10% as "anomalous" for visualization
    threshold = np.quantile(scores, 0.90)
    node_colors = ["crimson" if s >= threshold else "steelblue" for s in scores]
    node_sizes = [140 if s >= threshold else 60 for s in scores]

    pos = nx.spring_layout(G, seed=42, k=0.6)
    plt.figure(figsize=(10, 7))
    nx.draw_networkx_edges(G, pos, alpha=0.20, width=0.8)
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.85)

    plt.title("GNN Topology Graph (red = top 10% anomaly scores)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    print(f"Saved graph visualization to: {out_path}")


def main() -> None:
    print("Loading dataset...")
    df = load_dataset()

    print("Aggregating meter-level features (one row per meter)...")
    meter_df = aggregate_meter_features(df)

    print("Building power grid graph (transformer + area links)...")
    G = build_power_grid_graph(meter_df)
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    print("Converting graph to PyTorch Geometric format...")
    data, feature_cols, node_ids = nx_to_pyg_data(G, meter_df)
    print(f"Node features: {feature_cols}")

    print("Training GNN autoencoder (unsupervised)...")
    config = TrainConfig()
    model = train_autoencoder(data, config)

    print("Computing reconstruction-error anomaly scores...")
    scores = compute_anomaly_scores(model, data)

    # Print top suspicious meters
    top_idx = np.argsort(-scores)[:20]
    print("\nTop suspicious meters (highest reconstruction error):")
    for rank, i in enumerate(top_idx, start=1):
        print(f"{rank:>2}. meter_id={node_ids[i]} | anomaly_score={scores[i]:.6f}")

    save_outputs(node_ids=node_ids, scores=scores)

    # Visualization: highlight anomalous nodes
    scores_by_meter = {int(mid): float(scores[i]) for i, mid in enumerate(node_ids)}
    visualize_graph(G, scores_by_meter)

    print(
        "\nIntegration idea:\n"
        "- This GNN module captures *spatial/neighborhood* relationships between meters.\n"
        "- It can help detect: neighborhood consumption inconsistencies, transformer-level anomalies,\n"
        "  and coordinated theft clusters that may not look anomalous at a single-meter level.\n"
        "- Use it as a second detection layer complementing Isolation Forest.\n"
    )


if __name__ == "__main__":
    main()

