"""Streamlit multipage entry: Area and transformer analytics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.utils.auth import require_login

if not require_login():
    st.stop()

from dashboard.utils.dashboard_shell import sidebar_data_footer
from dashboard.utils.theme import inject_custom_css

inject_custom_css()
sidebar_data_footer()

from dashboard.screen_modules.area_transformer import render  # noqa: E402

render()
