"""Live grid simulation demo page logic."""

import time

import numpy as np
import streamlit as st

from dashboard.utils.data_loader import load_final_risk, load_smart_meter


def render() -> None:
    st.markdown('<p class="page-title">Live Simulation</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Demonstration stream sampled from CSV (not real AMI)</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()

    if df is None:
        st.error("Dataset missing.")
        return

    auto = st.toggle("Auto-refresh (3s)", value=False)
    placeholder = st.empty()

    rng = np.random.default_rng(int(time.time()) % 10000)

    with placeholder.container():
        sample = df.sample(min(12, len(df)), random_state=int(time.time()) % 1000)
        jitter = rng.normal(0, 0.5, size=len(sample))
        live = sample.copy()
        live["live_daily"] = live["daily_consumption"] + jitter
        live["alert"] = live["live_daily"] < live["daily_consumption"].quantile(0.1)

        n_alerts = int(live["alert"].sum())
        c1, c2, c3 = st.columns(3)
        c1.metric("Live Readings", len(live), "Sample size")
        c2.metric(
            "Active Alerts",
            n_alerts,
            "Synthetic" if n_alerts else "OK",
        )
        c3.metric(
            "Grid Load (kWh)",
            f"{live['live_daily'].sum():.1f}",
            delta=f"{rng.uniform(-2, 2):.1f}",
        )

        if n_alerts > 0:
            st.markdown(
                '<div class="alert-banner">LIVE ALERT: Low consumption flagged in sampled stream</div>',
                unsafe_allow_html=True,
            )

        st.dataframe(
            live[
                [
                    "meter_id",
                    "day",
                    "area",
                    "transformer_id",
                    "live_daily",
                    "night_consumption",
                    "alert",
                ]
            ].rename(columns={"live_daily": "consumption_kwh"}),
            use_container_width=True,
            hide_index=True,
        )

        if risk is not None:
            st.subheader("Top Meters by Fusion Risk")
            top = risk.nlargest(8, "final_risk_score").copy()
            top["rank_delta"] = rng.integers(-2, 3, size=len(top))
            st.caption("rank_delta is random noise per refresh for demo visuals only.")
            st.dataframe(top, use_container_width=True, hide_index=True)

    if auto:
        time.sleep(3)
        st.rerun()
