"""
Home — main Streamlit entry (multipage root).

Launch from project root:
    streamlit run dashboard/Home.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.utils.auth import require_login

if not require_login():
    st.stop()

st.set_page_config(
    page_title="Power Theft Detection | Electricity Department",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.utils.dashboard_shell import sidebar_data_footer
from dashboard.utils.data_loader import data_available, load_smart_meter
from dashboard.utils.theme import inject_custom_css

inject_custom_css()
sidebar_data_footer()


def main() -> None:
    st.markdown(
        """
        <div class="welcome-banner">
            <h2>Welcome to the Electricity Department Power Theft Detection System</h2>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="page-subtitle">Synthetic AMI fusion analytics: anomaly detection (Isolation Forest '
        "+ GCN autoencoder), area history (ATHI), transformer-level NTL, behavioral drift, fused risk scoring, "
        "and clustered theft hypotheses.</p>",
        unsafe_allow_html=True,
    )

    if not data_available():
        st.warning(
            "No **`data/smart_meter_data.csv`** found. Run **`python -m src.run_pipeline`** "
            "to generate the dataset and all model outputs before opening other pages."
        )
        return

    df = load_smart_meter()
    if df is None:
        return

    st.markdown("### Fleet composition (distinct meters)")
    per_meter = df.drop_duplicates("meter_id")[["meter_id", "customer_type"]]
    ctype = per_meter["customer_type"].value_counts()
    st.dataframe(
        ctype.rename_axis("customer_type").reset_index(name="meters"),
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("What each sidebar page shows", expanded=False):
        st.markdown(
            """
- **Overview** — KPIs, avg risk by customer type, risk-level counts, top-10 meters.
- **Network** — Plotly meter graph, theft cluster table.
- **Area Transformer** — ATHI heatmap, NTL per feeder, area risk proxy.
- **Meter Investigation** — daily/night profile, gauge, radar, explainability text.
- **Live Simulation** — demo stream from CSV (not real-time SCADA).
- **Admin Panel** — record lookup, complaint escalation, persistent audit log.
- **Final Analysis** — ML metrics, fleet summary, recommended model verdict.
            """
        )

    st.markdown("### Quick navigation")
    page_link = getattr(st, "page_link", None)
    if page_link is not None:
        c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
        with c1:
            page_link("pages/1_Overview.py", label="Overview", use_container_width=True)
        with c2:
            page_link("pages/2_Network.py", label="Network", use_container_width=True)
        with c3:
            page_link(
                "pages/3_Area_Transformer.py",
                label="Area / TX",
                use_container_width=True,
            )
        with c4:
            page_link(
                "pages/4_Meter_Investigation.py",
                label="Meter",
                use_container_width=True,
            )
        with c5:
            page_link(
                "pages/5_Live_Simulation.py",
                label="Live",
                use_container_width=True,
            )
        with c6:
            page_link(
                "pages/6_Admin_Panel.py",
                label="Admin",
                use_container_width=True,
            )
        with c7:
            page_link(
                "pages/7_Final_Analysis.py",
                label="Analysis",
                use_container_width=True,
            )
        st.caption("Or switch pages from the sidebar list above.")
    else:
        st.info(
            "Upgrade Streamlit to use one-click navigation, or choose a page "
            "from the sidebar manually."
        )


if __name__ == "__main__":
    main()
