"""Dark glassmorphism theme for Streamlit dashboard."""

import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: linear-gradient(135deg, #0a0e1a 0%, #111827 40%, #0f172a 100%);
        }

        /* Fixed department header */
        .dept-header-bar {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            height: 50px;
            background: #0f172a;
            border-bottom: 1px solid rgba(56, 189, 248, 0.35);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 999990;
            box-shadow: 0 4px 24px rgba(0, 0, 0, 0.4);
        }
        .dept-header-bar span {
            color: #38bdf8;
            font-weight: 700;
            font-size: 0.95rem;
            letter-spacing: 0.06em;
        }

        /* Offset main content below header */
        section.main > div.block-container {
            padding-top: 4rem;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f172a 0%, #1e293b 55%, #0f172a 100%) !important;
            backdrop-filter: blur(12px);
            border-right: 1px solid rgba(56, 189, 248, 0.2);
            padding-top: 3.5rem;
        }

        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {
            border-radius: 8px;
            transition: all 0.2s ease;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {
            background: rgba(56, 189, 248, 0.15) !important;
            box-shadow: 0 0 12px rgba(56, 189, 248, 0.35);
        }

        .sidebar-brand {
            color: #38bdf8;
            font-weight: 800;
            font-size: 0.85rem;
            letter-spacing: 0.08em;
            text-align: center;
            margin-bottom: 0.25rem;
        }
        .sidebar-brand-sub {
            color: #64748b;
            font-size: 0.7rem;
            text-align: center;
            margin-bottom: 0.75rem;
        }

        .glass-card {
            background: rgba(30, 41, 59, 0.55);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 16px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            transition: border-color 0.25s ease, box-shadow 0.25s ease;
        }
        .glass-card:hover {
            border-color: rgba(56, 189, 248, 0.45);
            box-shadow: 0 8px 40px rgba(56, 189, 248, 0.12);
        }

        .welcome-banner {
            background: linear-gradient(90deg, rgba(56,189,248,0.12), rgba(99,102,241,0.08));
            border: 1px solid rgba(56, 189, 248, 0.3);
            border-radius: 14px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.5rem;
        }
        .welcome-banner h2 {
            color: #f1f5f9;
            font-size: 1.35rem;
            margin: 0 0 0.35rem 0;
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            color: #38bdf8;
            line-height: 1.2;
        }

        .metric-label {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        .alert-banner {
            background: linear-gradient(90deg, rgba(239,68,68,0.25), rgba(249,115,22,0.15));
            border-left: 4px solid #ef4444;
            padding: 0.75rem 1rem;
            border-radius: 8px;
            margin: 0.5rem 0;
            color: #fecaca;
        }

        .page-title {
            font-size: 2rem;
            font-weight: 800;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            margin-bottom: 0.25rem;
        }

        .page-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-bottom: 1.5rem;
        }

        .table-conclusion {
            background: rgba(30, 41, 59, 0.45);
            border-left: 3px solid #38bdf8;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            color: #cbd5e1;
            font-size: 0.92rem;
            line-height: 1.6;
            margin: 0.75rem 0 1.25rem 0;
        }

        .verdict-card {
            background: linear-gradient(135deg, rgba(56,189,248,0.15), rgba(129,140,248,0.12));
            border: 2px solid rgba(56, 189, 248, 0.5);
            border-radius: 16px;
            padding: 1.5rem;
            margin: 1rem 0;
        }

        .risk-badge-critical { background:#ef444433;color:#ef4444;padding:4px 12px;border-radius:999px;font-weight:600;font-size:0.8rem; }
        .risk-badge-high { background:#f9731633;color:#f97316;padding:4px 12px;border-radius:999px;font-weight:600;font-size:0.8rem; }
        .risk-badge-medium { background:#eab30833;color:#eab308;padding:4px 12px;border-radius:999px;font-weight:600;font-size:0.8rem; }
        .risk-badge-low { background:#22c55e33;color:#22c55e;padding:4px 12px;border-radius:999px;font-weight:600;font-size:0.8rem; }

        div[data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.5);
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 12px;
            padding: 0.75rem;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #0284c7, #38bdf8) !important;
            border: none !important;
            color: #0f172a !important;
            font-weight: 600 !important;
        }
        .stButton > button[kind="primary"]:hover {
            box-shadow: 0 0 16px rgba(56, 189, 248, 0.5) !important;
        }

        .dept-footer {
            text-align: center;
            color: #64748b;
            font-size: 0.78rem;
            padding: 2rem 1rem 1rem 1rem;
            border-top: 1px solid rgba(148, 163, 184, 0.15);
            margin-top: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_department_header() -> None:
    st.markdown(
        """
        <div class="dept-header-bar">
            <span>⚡ ELECTRICITY DEPARTMENT — Power Theft Detection System</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        """
        <div class="dept-footer">
            © Electricity Department | AI-Powered Smart Grid Analytics | Authorized Access Only
        </div>
        """,
        unsafe_allow_html=True,
    )


def table_conclusion(text: str) -> None:
    st.markdown(f'<div class="table-conclusion">{text}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    delta_html = (
        f'<div style="color:#4ade80;font-size:0.8rem;">{delta}</div>' if delta else ""
    )
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
