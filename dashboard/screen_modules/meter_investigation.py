"""Meter investigation page logic."""

import plotly.graph_objects as go
import streamlit as st

from dashboard.utils.data_loader import (
    load_explainability,
    load_final_risk,
    load_smart_meter,
)


def render() -> None:
    st.markdown('<p class="page-title">Meter Investigation</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Consumption timeline and fused risk components</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()
    expl = load_explainability()

    if df is None or risk is None:
        st.error("Run pipeline to generate fusion risk data.")
        return

    meter_ids = sorted(df["meter_id"].unique())
    default = int(risk.nlargest(1, "final_risk_score")["meter_id"].iloc[0])
    selected = st.selectbox(
        "Select Meter ID",
        meter_ids,
        index=meter_ids.index(default) if default in meter_ids else 0,
    )

    mdf = df[df["meter_id"] == selected].sort_values("day")
    rrow = risk[risk["meter_id"] == selected]
    if rrow.empty:
        st.warning("No fusion data for this meter.")
        return
    r = rrow.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final Risk", f"{r['final_risk_score']:.3f}", r["risk_level"])
    c2.metric("IF Score", f"{r['if_score']:.3f}")
    c3.metric("GNN Score", f"{r['gnn_score']:.3f}")
    c4.metric("Behavioral", f"{r['behavioral_risk']:.3f}")

    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=mdf["day"],
            y=mdf["daily_consumption"],
            name="Daily kWh",
            line=dict(color="#38bdf8"),
        )
    )
    fig_line.add_trace(
        go.Scatter(
            x=mdf["day"],
            y=mdf["night_consumption"],
            name="Night kWh",
            line=dict(color="#f97316"),
        )
    )
    fig_line.update_layout(
        title=f"Meter {selected} — Consumption Timeline",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.4)",
        font_color="#e2e8f0",
        height=380,
    )
    st.plotly_chart(fig_line, use_container_width=True)

    col_a, col_b = st.columns(2)

    with col_a:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=float(r["final_risk_score"]) * 100,
                title={"text": "Final Risk %"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {
                        "color": "#ef4444"
                        if r["final_risk_score"] > 0.7
                        else "#38bdf8"
                    },
                    "steps": [
                        {"range": [0, 35], "color": "rgba(34,197,94,0.3)"},
                        {"range": [35, 55], "color": "rgba(234,179,8,0.3)"},
                        {"range": [55, 75], "color": "rgba(249,115,22,0.3)"},
                        {"range": [75, 100], "color": "rgba(239,68,68,0.3)"},
                    ],
                },
            )
        )
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e2e8f0", height=320
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_b:
        categories = ["IF", "GNN", "ATHI", "TX NTL", "Behavioral"]
        values = [
            r["if_score"],
            r["gnn_score"],
            r["athi"],
            r["transformer_ntl"],
            r["behavioral_risk"],
        ]
        fig_radar = go.Figure(
            data=go.Scatterpolar(
                r=values + [values[0]],
                theta=categories + [categories[0]],
                fill="toself",
            )
        )
        fig_radar.update_layout(
            polar=dict(bgcolor="rgba(15,23,42,0.5)"),
            title="Multi-View Risk Radar",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            height=320,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    if expl is not None:
        erow = expl[expl["meter_id"] == selected]
        if not erow.empty:
            st.subheader("Explainability Summary")
            e = erow.iloc[0]
            st.info(e["explanation_summary"])
            st.write(f"1. {e['top_reason_1']}")
            st.write(f"2. {e['top_reason_2']}")
            st.write(f"3. {e['top_reason_3']}")

    meta = mdf.iloc[0]
    st.markdown(
        f"**Area:** {meta['area']} | **Transformer:** {meta['transformer_id']} | "
        f"**Customer:** {meta.get('customer_type', 'N/A')}"
    )
