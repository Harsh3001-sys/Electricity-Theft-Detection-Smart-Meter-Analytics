"""Admin panel: DBMS queries, complaint escalation, and action log."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils.auth import restore_admin_logs_to_session
from dashboard.utils.data_loader import load_final_risk, load_smart_meter
from dashboard.utils.log_store import save_log_entry

RISK_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH": "#f97316",
    "MEDIUM": "#eab308",
    "LOW": "#22c55e",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(15,23,42,0.4)",
    font_color="#e2e8f0",
)

NOTICE_TYPES = [
    "Anomalous Consumption Warning",
    "Suspected Tampering",
    "Unusually Low Night Readings",
    "Meter Bypass Suspicion",
]

TERMINATION_REASONS = [
    "Confirmed meter bypass",
    "Repeated tampering after notice",
    "Non-payment after disconnection notice",
    "Illegal hooking / theft ring member",
    "Regulatory order — criminal investigation",
]

TIME_SLOTS = [
    "09:00 – 11:00",
    "11:30 – 13:30",
    "14:00 – 16:00",
    "16:30 – 18:30",
]

INSPECTION_SCOPES = [
    "Meter tampering",
    "Wiring audit",
    "Bypass route detection",
    "Neighbourhood grid audit",
    "AMI integrity",
    "Photo docs",
]


def _init_session_state() -> None:
    restore_admin_logs_to_session()
    if "escalation_state" not in st.session_state:
        st.session_state.escalation_state = {}
        for entry in st.session_state.get("complaint_log", []):
            mid = entry.get("meter_id")
            stage = int(entry.get("stage", 0))
            if mid is not None:
                st.session_state.escalation_state[mid] = max(
                    st.session_state.escalation_state.get(mid, 0), stage
                )


def _log_action(entry: dict) -> None:
    """Append to session and persist to disk for current admin."""
    st.session_state.complaint_log.append(entry)
    admin = st.session_state.get("current_admin")
    if admin:
        save_log_entry(admin, entry)


def _meter_profile(meter_df: pd.DataFrame, risk_row: pd.Series) -> dict:
    return {
        "meter_id": int(risk_row["meter_id"]),
        "area": meter_df["area"].iloc[0] if "area" in meter_df.columns else "—",
        "transformer_id": meter_df["transformer_id"].iloc[0]
        if "transformer_id" in meter_df.columns
        else "—",
        "customer_type": meter_df["customer_type"].iloc[0]
        if "customer_type" in meter_df.columns
        else "—",
        "days_recorded": len(meter_df),
        "avg_daily_kwh": float(meter_df["daily_consumption"].mean())
        if "daily_consumption" in meter_df.columns
        else 0.0,
        "avg_night_kwh": float(meter_df["night_consumption"].mean())
        if "night_consumption" in meter_df.columns
        else 0.0,
        "monthly_avg": float(meter_df["monthly_average"].iloc[0])
        if "monthly_average" in meter_df.columns
        else 0.0,
        "if_score": float(risk_row.get("if_score", 0)),
        "gnn_score": float(risk_row.get("gnn_score", 0)),
        "behavioral_risk": float(risk_row.get("behavioral_risk", 0)),
        "final_risk_score": float(risk_row.get("final_risk_score", 0)),
        "risk_level": str(risk_row.get("risk_level", "—")),
    }


def _render_meter_card(profile: dict) -> None:
    rl = profile["risk_level"]
    accent = RISK_COLORS.get(rl, "#38bdf8")
    st.markdown(
        f"""
        <div class="glass-card" style="border-left:4px solid {accent};">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <span class="page-title" style="font-size:1.25rem;">Meter #{profile['meter_id']}</span>
                <span style="background:{accent}33;color:{accent};padding:4px 12px;
                border-radius:999px;font-weight:600;">{rl}</span>
            </div>
            <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:12px;color:#cbd5e1;">
                <div><b>Area</b><br>{profile['area']}</div>
                <div><b>Transformer</b><br>{profile['transformer_id']}</div>
                <div><b>Customer Type</b><br>{profile['customer_type']}</div>
                <div><b>Days Recorded</b><br>{profile['days_recorded']}</div>
                <div><b>Avg Daily kWh</b><br>{profile['avg_daily_kwh']:.2f}</div>
                <div><b>Avg Night kWh</b><br>{profile['avg_night_kwh']:.2f}</div>
                <div><b>Monthly Avg</b><br>{profile['monthly_avg']:.2f}</div>
                <div><b>IF Score</b><br>{profile['if_score']:.3f}</div>
                <div><b>GNN Score</b><br>{profile['gnn_score']:.3f}</div>
                <div><b>Behavioral Risk</b><br>{profile['behavioral_risk']:.3f}</div>
                <div><b>Final Risk</b><br>{profile['final_risk_score']:.3f}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _tab_dbms(df: pd.DataFrame, risk: pd.DataFrame) -> None:
    st.markdown("##### Record Retrieval")
    sub1, sub2 = st.tabs(["Single Meter Lookup (PK)", "Customer Segment Query"])

    meter_ids = sorted(df["meter_id"].unique().astype(int).tolist())
    top_meter = int(risk.nlargest(1, "final_risk_score")["meter_id"].iloc[0])

    with sub1:
        st.markdown("**Look up full meter profile by Meter ID**")
        if st.button("Quick: Top Risk Meter", key="admin_quick_top"):
            st.session_state["admin_pk_meter"] = top_meter

        default_meter = st.session_state.get("admin_pk_meter", top_meter)
        idx = meter_ids.index(default_meter) if default_meter in meter_ids else 0
        meter_id = st.selectbox(
            "Meter ID (Primary Key)",
            meter_ids,
            index=idx,
            key="admin_pk_select",
        )

        if st.button("Execute Query", key="admin_pk_exec", type="primary"):
            mdf = df[df["meter_id"] == meter_id].sort_values("day")
            rrow = risk[risk["meter_id"] == meter_id]
            if rrow.empty:
                st.warning("No risk record for this meter.")
                return
            profile = _meter_profile(mdf, rrow.iloc[0])
            _render_meter_card(profile)

            comp_df = pd.DataFrame(
                {
                    "component": ["IF", "GNN", "Behavioral", "Final"],
                    "score": [
                        profile["if_score"],
                        profile["gnn_score"],
                        profile["behavioral_risk"],
                        profile["final_risk_score"],
                    ],
                }
            )
            fig_bar = px.bar(
                comp_df,
                x="component",
                y="score",
                color="component",
                color_discrete_sequence=["#38bdf8", "#a78bfa", "#f97316", "#ef4444"],
                title="Risk Component Scores",
            )
            fig_bar.update_layout(showlegend=False, **PLOTLY_LAYOUT)
            st.plotly_chart(fig_bar, use_container_width=True)

            if not mdf.empty and "day" in mdf.columns:
                fig_ts = go.Figure()
                fig_ts.add_trace(
                    go.Scatter(
                        x=mdf["day"],
                        y=mdf["daily_consumption"],
                        name="Daily kWh",
                        line=dict(color="#38bdf8"),
                    )
                )
                fig_ts.add_trace(
                    go.Scatter(
                        x=mdf["day"],
                        y=mdf["night_consumption"],
                        name="Night kWh",
                        line=dict(color="#f97316"),
                    )
                )
                fig_ts.update_layout(
                    title=f"30-Day Consumption — Meter {meter_id}",
                    **PLOTLY_LAYOUT,
                )
                st.plotly_chart(fig_ts, use_container_width=True)

    with sub2:
        st.markdown("**Query meters by customer segment and risk level**")
        cust_types = sorted(df["customer_type"].dropna().unique().tolist())
        customer_type = st.selectbox("Customer Type", cust_types, key="admin_seg_cust")
        all_levels = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
        risk_filter = st.multiselect(
            "Risk Level Filter",
            all_levels,
            default=all_levels,
            key="admin_seg_risk",
        )

        if st.button("Execute Query", key="admin_seg_exec", type="primary"):
            agg = (
                df.groupby("meter_id")
                .agg(
                    area=("area", "first"),
                    transformer_id=("transformer_id", "first"),
                    customer_type=("customer_type", "first"),
                    avg_daily_kwh=("daily_consumption", "mean"),
                )
                .reset_index()
            )
            merged = agg.merge(risk, on="meter_id", how="inner")
            seg = merged[
                (merged["customer_type"] == customer_type)
                & (merged["risk_level"].isin(risk_filter))
            ].sort_values("final_risk_score", ascending=False)

            if seg.empty:
                st.info("No meters match this segment filter.")
                return

            display_cols = [
                "meter_id",
                "area",
                "transformer_id",
                "avg_daily_kwh",
                "final_risk_score",
                "risk_level",
            ]
            show = seg[display_cols].copy()
            show["avg_daily_kwh"] = show["avg_daily_kwh"].round(2)
            show["final_risk_score"] = show["final_risk_score"].round(4)

            def _risk_cell(val: str) -> str:
                c = RISK_COLORS.get(str(val), "#94a3b8")
                return f"background-color: {c}33; color: #f1f5f9"

            styled = show.style.map(_risk_cell, subset=["risk_level"])
            st.dataframe(styled, use_container_width=True, hide_index=True)

            c1, c2 = st.columns(2)
            with c1:
                fig_hist = px.histogram(
                    seg,
                    x="final_risk_score",
                    nbins=20,
                    color_discrete_sequence=["#38bdf8"],
                    title=f"Risk Score Histogram — {customer_type.title()}",
                )
                fig_hist.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_hist, use_container_width=True)
            with c2:
                lvl = seg["risk_level"].value_counts().reset_index()
                lvl.columns = ["risk_level", "count"]
                fig_pie = px.pie(
                    lvl,
                    names="risk_level",
                    values="count",
                    color="risk_level",
                    color_discrete_map=RISK_COLORS,
                    title="Risk Level Breakdown in Segment",
                )
                fig_pie.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_pie, use_container_width=True)


def _progress_bar_html(stage: int) -> str:
    steps = [
        ("1", "Issue Notice", stage >= 1),
        ("2", "Book Inspection", stage >= 2),
        ("3", "Termination", stage >= 3),
    ]
    parts = []
    for num, label, done in steps:
        bg = "#22c55e" if done else "rgba(51,65,85,0.6)"
        border = "#4ade80" if done else "rgba(148,163,184,0.3)"
        parts.append(
            f'<div style="flex:1;text-align:center;padding:14px 8px;border-radius:10px;'
            f'background:{bg};border:1px solid {border};color:#f1f5f9;">'
            f'<div style="font-size:1.1rem;font-weight:700;">{num}</div>'
            f'<div style="font-size:0.8rem;margin-top:4px;">{label}</div></div>'
        )
    return (
        '<div style="display:flex;gap:10px;margin:12px 0 20px;">'
        + "".join(parts)
        + "</div>"
    )


def _stage_badge(stage_num: int, label: str, color: str) -> None:
    st.markdown(
        f'<span style="background:{color}33;color:{color};padding:4px 10px;'
        f'border-radius:6px;font-size:0.85rem;font-weight:600;">'
        f"✓ Stage {stage_num} — {label}</span>",
        unsafe_allow_html=True,
    )


def _tab_complaints(risk: pd.DataFrame) -> None:
    high_risk = risk[risk["risk_level"].isin(["CRITICAL", "HIGH"])].copy()
    if high_risk.empty:
        st.warning("No CRITICAL or HIGH meters in fusion data.")
        return

    meter_options = high_risk.sort_values("final_risk_score", ascending=False)
    meter_labels: list[str] = []
    label_to_id: dict[str, int] = {}
    for _, r in meter_options.iterrows():
        mid = int(r["meter_id"])
        lbl = f"Meter {mid} — {r['risk_level']} ({r['final_risk_score']:.3f})"
        meter_labels.append(lbl)
        label_to_id[lbl] = mid

    selected_label = st.selectbox(
        "Select meter for enforcement pipeline",
        meter_labels,
        key="admin_esc_meter",
    )
    meter_id = label_to_id[selected_label]
    rrow = risk[risk["meter_id"] == meter_id].iloc[0]
    risk_level = str(rrow["risk_level"])

    stage = int(st.session_state.escalation_state.get(meter_id, 0))
    st.markdown(_progress_bar_html(stage), unsafe_allow_html=True)
    st.caption(f"Current escalation stage: **{stage}** / 3")

    # --- Stage 1 ---
    st.markdown("#### Stage 1 — Issue Notice (Phone / Email)")
    if stage >= 1:
        _stage_badge(1, "Notice issued", "#eab308")

    contact_method = st.radio(
        "Contact method",
        ["📱 Phone (SMS)", "📧 Email"],
        horizontal=True,
        key=f"esc1_method_{meter_id}",
        disabled=stage >= 1,
    )
    contact_value = st.text_input(
        "Contact value (phone or email)",
        key=f"esc1_contact_{meter_id}",
        disabled=stage >= 1,
    )
    notice_type = st.selectbox(
        "Notice type",
        NOTICE_TYPES,
        key=f"esc1_notice_{meter_id}",
        disabled=stage >= 1,
    )
    deadline_days = st.number_input(
        "Response deadline (days)",
        min_value=3,
        max_value=30,
        value=7,
        key=f"esc1_deadline_{meter_id}",
        disabled=stage >= 1,
    )
    notes_s1 = st.text_area("Additional notes", key=f"esc1_notes_{meter_id}", disabled=stage >= 1)

    with st.expander("Preview formal notice"):
        st.markdown(
            f"> Dear Customer (Meter **#{meter_id}**), Our AI monitoring system has "
            f"flagged your meter under risk category **{risk_level}** due to "
            f"**{notice_type}**. You must resolve this within **{deadline_days}** days "
            f"or face strict regulatory action including meter disconnection."
        )

    if st.button(
        "Issue & Log Notice",
        key=f"esc1_btn_{meter_id}",
        type="primary",
        disabled=stage >= 1,
    ):
        st.session_state.escalation_state[meter_id] = 1
        _log_action(
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "meter_id": meter_id,
                "risk_level": risk_level,
                "stage": 1,
                "action": f"Issue Notice — {notice_type}",
                "contact": f"{contact_method}: {contact_value}",
                "notes": notes_s1,
                "status": "Forwarded to Investigation Dept.",
            }
        )
        st.success("Notice issued and logged.")
        st.rerun()

    # --- Stage 2 ---
    if stage >= 1:
        st.markdown("#### Stage 2 — Schedule Call & Book Physical Inspection")
        if stage >= 2:
            _stage_badge(2, "Inspection booked", "#f97316")

        inspector = st.text_input(
            "Lead inspector name",
            key=f"esc2_inspector_{meter_id}",
            disabled=stage >= 2,
        )
        insp_date = st.date_input(
            "Inspection date",
            value=date.today() + timedelta(days=3),
            key=f"esc2_date_{meter_id}",
            disabled=stage >= 2,
        )
        time_slot = st.selectbox(
            "Time slot",
            TIME_SLOTS,
            key=f"esc2_slot_{meter_id}",
            disabled=stage >= 2,
        )
        team_size = st.number_input(
            "Team size",
            min_value=1,
            max_value=12,
            value=2,
            key=f"esc2_team_{meter_id}",
            disabled=stage >= 2,
        )
        scope = st.multiselect(
            "Inspection scope",
            INSPECTION_SCOPES,
            key=f"esc2_scope_{meter_id}",
            disabled=stage >= 2,
        )

        if st.button(
            "Book Inspection & Log",
            key=f"esc2_btn_{meter_id}",
            type="primary",
            disabled=stage >= 2,
        ):
            st.session_state.escalation_state[meter_id] = 2
            _log_action(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "meter_id": meter_id,
                    "risk_level": risk_level,
                    "stage": 2,
                    "action": f"Inspection booked — {insp_date} {time_slot}",
                    "contact": inspector,
                    "notes": f"Team={team_size}; Scope={', '.join(scope) or '—'}",
                    "status": "Inspection scheduled",
                }
            )
            st.success("Inspection booked and logged.")
            st.rerun()

    # --- Stage 3 ---
    if stage >= 2:
        st.markdown("#### Stage 3 — Direct Meter Termination")
        if stage >= 3:
            _stage_badge(3, "Meter terminated", "#ef4444")

        officer = st.text_input(
            "Authorizing officer name",
            key=f"esc3_officer_{meter_id}",
            disabled=stage >= 3,
        )
        term_reason = st.selectbox(
            "Termination reason",
            TERMINATION_REASONS,
            key=f"esc3_reason_{meter_id}",
            disabled=stage >= 3,
        )
        case_ref = st.text_input(
            "Legal case reference number",
            key=f"esc3_case_{meter_id}",
            disabled=stage >= 3,
        )
        recovery = st.number_input(
            "Estimated recovery amount (₹)",
            min_value=0.0,
            value=50000.0,
            step=1000.0,
            key=f"esc3_recovery_{meter_id}",
            disabled=stage >= 3,
        )
        confirm = st.checkbox(
            "I confirm authorization for meter termination",
            key=f"esc3_confirm_{meter_id}",
            disabled=stage >= 3,
        )

        if st.button(
            "Execute Meter Termination",
            key=f"esc3_btn_{meter_id}",
            type="primary",
            disabled=stage >= 3 or not confirm,
        ):
            st.session_state.escalation_state[meter_id] = 3
            _log_action(
                {
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "meter_id": meter_id,
                    "risk_level": risk_level,
                    "stage": 3,
                    "action": f"TERMINATION — {term_reason}",
                    "contact": officer,
                    "notes": f"Case={case_ref}; Recovery=₹{recovery:,.0f}",
                    "status": "TERMINATED — Legal proceedings initiated.",
                }
            )
            st.error("Meter termination executed. Legal proceedings initiated.")
            st.balloons()
            st.rerun()


def _style_log_df(log_df: pd.DataFrame):
    stage_colors = {
        1: "background-color: rgba(254,240,138,0.25)",
        2: "background-color: rgba(253,186,116,0.25)",
        3: "background-color: rgba(252,165,165,0.35)",
    }

    def _row_style(row: pd.Series) -> list[str]:
        stg = int(row.get("stage", 0))
        css = stage_colors.get(stg, "")
        return [css] * len(row)

    return log_df.style.apply(_row_style, axis=1)


def _tab_log() -> None:
    admin = st.session_state.get("current_admin", "unknown")
    st.caption(f"Showing logs for admin: **{admin}**")

    log = st.session_state.get("complaint_log", [])
    log_df = pd.DataFrame(log) if log else pd.DataFrame()

    n_total = len(log_df)
    n_s1 = len(log_df[log_df["stage"] == 1]) if not log_df.empty and "stage" in log_df.columns else 0
    n_s2 = len(log_df[log_df["stage"] == 2]) if not log_df.empty and "stage" in log_df.columns else 0
    n_s3 = len(log_df[log_df["stage"] == 3]) if not log_df.empty and "stage" in log_df.columns else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Actions", n_total)
    c2.metric("Notices Issued", n_s1)
    c3.metric("Inspections Booked", n_s2)
    c4.metric("Meters Terminated", n_s3)

    if log_df.empty:
        st.info("No complaint actions logged yet. Use the escalation tab to record actions.")
        return

    stage_filter = st.multiselect(
        "Filter by stage",
        [1, 2, 3],
        default=[1, 2, 3],
        format_func=lambda x: f"Stage {x}",
        key="admin_log_filter",
    )
    filtered = log_df[log_df["stage"].isin(stage_filter)] if stage_filter else log_df

    st.dataframe(_style_log_df(filtered), use_container_width=True, hide_index=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download complaint log (CSV)",
        data=csv_bytes,
        file_name="complaint_log.csv",
        mime="text/csv",
        key="admin_log_download",
    )

    if len(filtered) >= 2 and "stage" in filtered.columns:
        dist = filtered["stage"].value_counts().reset_index()
        dist.columns = ["stage", "count"]
        dist["stage_label"] = dist["stage"].apply(lambda s: f"Stage {int(s)}")
        fig = px.bar(
            dist,
            x="stage_label",
            y="count",
            color="stage_label",
            color_discrete_sequence=["#fef08a", "#fdba74", "#ef4444"],
            title="Escalation Stage Distribution",
        )
        fig.update_layout(showlegend=False, **PLOTLY_LAYOUT)
        st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    _init_session_state()

    st.markdown('<p class="page-title">Admin Panel</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">DBMS record retrieval, complaint escalation, and audit log</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()

    if df is None or risk is None:
        st.error("No data found. Run: `python -m src.run_pipeline`")
        return

    tab_dbms, tab_esc, tab_log = st.tabs(
        ["🗄️ DBMS Record Retrieval", "⚠️ Raise Complaint & Escalate", "📋 Complaint Log"]
    )

    with tab_dbms:
        _tab_dbms(df, risk)
    with tab_esc:
        _tab_complaints(risk)
    with tab_log:
        _tab_log()
