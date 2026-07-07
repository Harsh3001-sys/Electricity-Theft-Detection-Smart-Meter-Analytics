"""Authentication gate for the Electricity Department dashboard."""

from __future__ import annotations

import streamlit as st

from dashboard.utils.log_store import load_logs_for_admin

ADMINS = {
    "admin1": "elect@2024",
    "admin2": "power#dept",
    "superadmin": "grid@admin1",
}


def _hide_sidebar_css() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] { display: none !important; }
        [data-testid="collapsedControl"] { display: none !important; }
        section.main > div { padding-top: 2rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _login_page_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(135deg, #0a0e1a 0%, #0f172a 50%, #111827 100%) !important;
        }
        .login-wrap {
            max-width: 420px;
            margin: 8vh auto 2rem auto;
        }
        .login-card {
            background: rgba(30, 41, 59, 0.65);
            backdrop-filter: blur(20px);
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 20px;
            padding: 2.5rem 2rem;
            box-shadow: 0 0 40px rgba(56, 189, 248, 0.12);
            text-align: center;
        }
        .login-logo {
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: 0.12em;
            color: #38bdf8;
            margin-bottom: 0.35rem;
        }
        .login-sub {
            color: #94a3b8;
            font-size: 0.9rem;
            margin-bottom: 1.75rem;
            line-height: 1.5;
        }
        .login-icon {
            font-size: 3rem;
            margin-bottom: 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _show_login_form() -> None:
    _hide_sidebar_css()
    _login_page_css()

    st.markdown(
        """
        <div class="login-wrap">
          <div class="login-card">
            <div class="login-icon">⚡</div>
            <div class="login-logo">ELECTRICITY DEPARTMENT</div>
            <div class="login-sub">Power Theft Detection System — Authorized Personnel Only</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _c1, col, _c2 = st.columns([1, 1.2, 1])
    with col:
        username = st.text_input("Username", key="login_username", placeholder="Enter username")
        password = st.text_input(
            "Password",
            type="password",
            key="login_password",
            placeholder="Enter password",
        )
        if st.button("Login", type="primary", use_container_width=True, key="login_btn"):
            if username in ADMINS and ADMINS[username] == password:
                st.session_state["authenticated"] = True
                st.session_state["current_admin"] = username
                if "complaint_log" in st.session_state:
                    del st.session_state["complaint_log"]
                st.rerun()
            else:
                st.error("Invalid credentials. Access denied.")


def _show_logout_bar() -> None:
    user = st.session_state.get("current_admin", "unknown")
    with st.sidebar:
        st.markdown(
            f"""
            <div style="text-align:right;font-size:0.85rem;color:#94a3b8;margin-bottom:0.5rem;">
              Logged in as: <strong style="color:#38bdf8;">{user}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Logout", key="auth_logout", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()


def require_login() -> bool:
    """
    Gate the app behind admin login.

    Returns True if authenticated, False otherwise (login UI shown).
    """
    if st.session_state.get("authenticated") and st.session_state.get("current_admin"):
        _show_logout_bar()
        return True

    _show_login_form()
    return False


def restore_admin_logs_to_session() -> None:
    """Load persisted complaint log for the current admin into session state."""
    admin = st.session_state.get("current_admin")
    if not admin:
        return
    if "complaint_log" not in st.session_state:
        st.session_state.complaint_log = list(load_logs_for_admin(admin))
