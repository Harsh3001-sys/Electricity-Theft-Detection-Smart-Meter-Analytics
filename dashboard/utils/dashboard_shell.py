"""Shared Streamlit sidebar + layout widgets for multipage dashboard."""

from __future__ import annotations

import streamlit as st

from dashboard.utils.data_loader import data_available
from dashboard.utils.theme import render_department_header, render_footer


def sidebar_data_footer() -> None:
    """Department chrome, sidebar branding, and pipeline status."""
    render_department_header()

    with st.sidebar:
        st.markdown(
            '<p class="sidebar-brand">⚡ ELECTRICITY DEPT</p>'
            '<p class="sidebar-brand-sub">Power Theft Detection</p>',
            unsafe_allow_html=True,
        )
        st.divider()
        if data_available():
            st.success("Data pipeline connected")
        else:
            st.warning("Run the pipeline first: `python -m src.run_pipeline`")

    render_footer()
