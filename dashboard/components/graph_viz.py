"""Interactive network graph visualizations."""

from __future__ import annotations

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


def build_meter_graph(df: pd.DataFrame, risk_map: dict[int, float] | None = None) -> nx.Graph:
    """Build topology graph from smart meter data."""
    G = nx.Graph()
    meter_meta = df.groupby("meter_id").agg(
        area=("area", "first"),
        transformer_id=("transformer_id", "first"),
    )

    for mid in meter_meta.index:
        G.add_node(int(mid), **meter_meta.loc[mid].to_dict())

    for tx, grp in df.groupby("transformer_id"):
        meters = sorted(grp["meter_id"].unique())
        for u, v in zip(meters, meters[1:]):
            G.add_edge(int(u), int(v), kind="transformer", label=tx)

    if risk_map:
        for n in G.nodes():
            G.nodes[n]["risk"] = float(risk_map.get(int(n), 0.0))

    return G


def plotly_network(G: nx.Graph, risk_map: dict[int, float] | None = None) -> go.Figure:
    """Plotly network with risk-colored nodes."""
    pos = nx.spring_layout(G, seed=42, k=0.55)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=0.8, color="rgba(100,116,139,0.5)"),
        hoverinfo="none",
        mode="lines",
    )

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    node_ids = [int(n) for n in G.nodes()]
    risks = [float((risk_map or {}).get(n, 0.0)) for n in node_ids]
    colors = [
        "#ef4444" if r >= 0.7 else "#f97316" if r >= 0.55 else "#38bdf8"
        for r in risks
    ]

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hovertext=[
            f"Meter {m}<br>Risk: {r:.2f}<br>TX: {G.nodes[m].get('transformer_id','')}"
            for m, r in zip(node_ids, risks)
        ],
        hoverinfo="text",
        marker=dict(
            size=[14 + 20 * r for r in risks],
            color=colors,
            line=dict(width=1, color="#1e293b"),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.3)",
        height=520,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        title="Smart Grid Topology (red = high risk)",
        font=dict(color="#e2e8f0"),
    )
    return fig


def pyvis_network_html(
    G: nx.Graph,
    risk_map: dict[int, float] | None = None,
    cluster_meters: set[int] | None = None,
) -> str:
    """PyVis removed — use Plotly network only."""
    del G, risk_map, cluster_meters
    return "<!-- PyVis interactive graph removed; use Plotly network view -->"
