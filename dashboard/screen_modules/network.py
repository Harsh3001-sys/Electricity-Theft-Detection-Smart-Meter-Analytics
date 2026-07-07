"""Smart grid network page logic."""

import streamlit as st

from dashboard.components.graph_viz import build_meter_graph, plotly_network
from dashboard.utils.data_loader import load_final_risk, load_smart_meter, load_theft_clusters


def render() -> None:
    st.markdown('<p class="page-title">Smart Grid Network</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Transformer topology with fusion risk highlighting</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()
    clusters = load_theft_clusters()

    if df is None:
        st.error("Dataset missing. Run the pipeline first.")
        return

    risk_map = {}
    if risk is not None:
        risk_map = dict(zip(risk["meter_id"].astype(int), risk["final_risk_score"]))

    G = build_meter_graph(df, risk_map)

    st.markdown("##### Network Graph")
    fig = plotly_network(G, risk_map)
    st.plotly_chart(fig, use_container_width=True)

    if clusters is not None and not clusters.empty:
        st.subheader("Detected Theft Clusters")
        st.dataframe(clusters, use_container_width=True, hide_index=True)
