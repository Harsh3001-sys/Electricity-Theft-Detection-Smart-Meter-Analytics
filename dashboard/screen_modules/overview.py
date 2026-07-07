"""System Overview page logic."""

import plotly.express as px
import streamlit as st

from dashboard.utils.data_loader import (
    load_final_risk,
    load_smart_meter,
    load_suspicious_meters,
    load_transformer_risk,
)
from dashboard.utils.theme import metric_card


def render() -> None:
    st.markdown('<p class="page-title">System Overview</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">AI smart grid monitoring and multi-view theft detection</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()
    tx = load_transformer_risk()
    susp = load_suspicious_meters()

    if df is None:
        st.error("No data found. Run: `python -m src.run_pipeline`")
        return

    n_meters = df["meter_id"].nunique()
    n_suspicious = len(susp) if susp is not None else 0
    n_critical = (
        len(risk[risk["risk_level"] == "CRITICAL"]) if risk is not None else 0
    )
    n_high_meters = len(risk[risk["risk_level"] == "HIGH"]) if risk is not None else 0
    n_tx_high = len(tx[tx["risk_level"] == "HIGH"]) if tx is not None else 0
    avg_anomaly = risk["final_risk_score"].mean() if risk is not None else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total Meters", str(n_meters), "Monitored meters")
    with c2:
        metric_card(
            "Suspicious Meters", str(n_suspicious), "Isolation Forest screening"
        )
    with c3:
        metric_card("Critical Risk", str(n_critical), "Fusion label CRITICAL")
    with c4:
        metric_card("High-risk Meters", str(n_high_meters), "Fusion label HIGH")

    c5, c6 = st.columns(2)
    with c5:
        metric_card("Avg Fusion Risk", f"{avg_anomaly:.3f}", "Multi-view score")
    with c6:
        metric_card("High-Risk TX", str(n_tx_high), "Transformer NTL")

    if risk is not None and df is not None:
        col_a, col_b = st.columns(2)
        with col_a:
            meta = (
                df.groupby("meter_id")
                .agg(customer_type=("customer_type", "first"))
                .reset_index()
            )
            cust_risk = (
                risk.merge(meta, on="meter_id", how="left")
                .groupby("customer_type")["final_risk_score"]
                .mean()
                .reset_index()
                .sort_values("final_risk_score", ascending=False)
            )
            fig = px.bar(
                cust_risk,
                x="customer_type",
                y="final_risk_score",
                color="customer_type",
                color_discrete_sequence=["#38bdf8", "#a78bfa", "#f97316"],
                title="Avg Risk Score by Customer Type",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font_color="#e2e8f0",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            level_counts = risk["risk_level"].value_counts().reset_index()
            level_counts.columns = ["risk_level", "count"]
            fig2 = px.bar(
                level_counts,
                x="risk_level",
                y="count",
                color="risk_level",
                color_discrete_map={
                    "LOW": "#22c55e",
                    "MEDIUM": "#eab308",
                    "HIGH": "#f97316",
                    "CRITICAL": "#ef4444",
                },
                title="Risk Level Breakdown",
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(15,23,42,0.4)",
                font_color="#e2e8f0",
                showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)

    if risk is not None and len(risk) > 0:
        st.markdown(
            '<div class="alert-banner">Highest-risk meters warrant field investigation</div>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            risk.nlargest(10, "final_risk_score"),
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "➡️ Use Admin Panel to raise a complaint or Final Analysis for the comprehensive summary."
    )
