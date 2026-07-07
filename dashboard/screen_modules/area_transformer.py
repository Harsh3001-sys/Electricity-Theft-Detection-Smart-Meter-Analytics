"""Area and transformer analytics page logic."""

import plotly.express as px
import streamlit as st

from dashboard.utils.data_loader import (
    load_area_history,
    load_smart_meter,
    load_transformer_risk,
)


def render() -> None:
    st.markdown('<p class="page-title">Area and Transformer Analytics</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">ATHI heatmaps, NTL bar chart, anomaly density proxies</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    tx = load_transformer_risk()
    area_hist = load_area_history()

    if df is None:
        st.error("Dataset missing.")
        return

    athi_pivot = df.pivot_table(
        index="area", columns="day", values="area_athi", aggfunc="mean"
    )
    fig_hm = px.imshow(
        athi_pivot,
        labels=dict(x="Day", y="Area", color="ATHI"),
        color_continuous_scale="YlOrRd",
        title="Area Theft History Index (ATHI) Heatmap",
        aspect="auto",
    )
    fig_hm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font_color="#e2e8f0",
    )
    st.plotly_chart(fig_hm, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        if tx is not None:
            tx_sorted = tx.sort_values("ntl_index", ascending=True)
            orientation = "h" if len(tx_sorted) > 8 else "v"
            if orientation == "h":
                fig_tx = px.bar(
                    tx_sorted,
                    x="ntl_index",
                    y="transformer_id",
                    color="risk_level",
                    color_discrete_map={
                        "LOW": "#22c55e",
                        "MEDIUM": "#eab308",
                        "HIGH": "#ef4444",
                    },
                    title="Transformer NTL Index",
                )
                fig_tx.update_layout(height=520)
            else:
                fig_tx = px.bar(
                    tx.sort_values("ntl_index", ascending=False),
                    x="transformer_id",
                    y="ntl_index",
                    color="risk_level",
                    color_discrete_map={
                        "LOW": "#22c55e",
                        "MEDIUM": "#eab308",
                        "HIGH": "#ef4444",
                    },
                    title="Transformer NTL Index",
                )
            fig_tx.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font_color="#e2e8f0",
            )
            st.plotly_chart(fig_tx, use_container_width=True)

    with col2:
        area_risk = (
            df.groupby("area")
            .agg(
                mean_athi=("area_athi", "mean"),
                anomaly_density=(
                    "daily_consumption",
                    lambda x: (x < x.quantile(0.05)).mean(),
                ),
            )
            .reset_index()
        )
        fig_area = px.bar(
            area_risk,
            x="area",
            y="mean_athi",
            color="anomaly_density",
            title="Area Risk Distribution",
            color_continuous_scale="Reds",
        )
        fig_area.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.4)",
            font_color="#e2e8f0",
        )
        st.plotly_chart(fig_area, use_container_width=True)

    if area_hist is not None:
        st.subheader("Area Historical Theft Context")
        st.dataframe(area_hist, use_container_width=True, hide_index=True)

    if tx is not None:
        st.subheader("Transformer Energy Balance")
        st.dataframe(tx, use_container_width=True, hide_index=True)
