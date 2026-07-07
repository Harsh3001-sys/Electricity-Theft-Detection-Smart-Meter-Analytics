"""Final analysis — fleet-wide executive summary and multi-view analytics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.utils.data_loader import (
    load_behavioral,
    load_final_risk,
    load_smart_meter,
    load_suspicious_meters,
    load_theft_clusters,
    load_transformer_risk,
)
from dashboard.utils.theme import table_conclusion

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

FUSION_NOTE = (
    "FinalRisk = 0.25·IF + 0.25·GNN + 0.20·ATHI + 0.15·TX_NTL + 0.15·Behavioral. "
    "Risk tiers: LOW (&lt;0.35), MEDIUM (0.35–0.55), HIGH (0.55–0.75), CRITICAL (≥0.75)."
)

MODEL_META = {
    "LogisticRegression": (
        "Logistic Regression (Linear Classifier)",
        "Learns a linear decision boundary on scaled meter features to separate normal vs anomalous readings.",
    ),
    "KNN": (
        "K-Nearest Neighbours (Instance-Based)",
        "Classifies each reading by majority vote among its k closest neighbours in feature space.",
    ),
    "SVM_RBF": (
        "Support Vector Machine — RBF Kernel",
        "Maps features into a higher-dimensional space via an RBF kernel to find a non-linear theft boundary.",
    ),
    "RandomForest": (
        "Random Forest (Ensemble / Bagging)",
        "Combines many decision trees trained on random subsets of data and features for robust classification.",
    ),
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "data" / "model_metrics.json"


def _load_model_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    try:
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _theft_metrics(model_data: dict) -> dict:
    c1 = model_data.get("1", {})
    return {
        "accuracy": float(model_data.get("accuracy", 0)),
        "precision": float(c1.get("precision", 0)),
        "recall": float(c1.get("recall", 0)),
        "f1": float(c1.get("f1-score", 0)),
    }


def _render_ml_model_section() -> None:
    metrics = _load_model_metrics()
    if not metrics:
        st.warning("`data/model_metrics.json` not found. Run the pipeline first.")
        return

    st.markdown("##### ML Model Training Results")

    rows = []
    for key, data in metrics.items():
        if key not in MODEL_META or not isinstance(data, dict):
            continue
        label, technique = MODEL_META[key]
        m = _theft_metrics(data)
        rows.append(
            {
                "Model": label,
                "Technique": technique,
                "Accuracy": m["accuracy"],
                "Precision (Theft)": m["precision"],
                "Recall (Theft)": m["recall"],
                "F1 (Theft)": m["f1"],
                "_key": key,
            }
        )

    if not rows:
        return

    for r in rows:
        st.markdown(f"**{r['Model']}**")
        st.caption(r["Technique"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{r['Accuracy'] * 100:.2f}%")
        c2.metric("Precision — Class 1 (Theft)", f"{r['Precision (Theft)']:.4f}")
        c3.metric("Recall — Class 1 (Theft)", f"{r['Recall (Theft)']:.4f}")
        c4.metric("F1-Score — Class 1 (Theft)", f"{r['F1 (Theft)']:.4f}")
        st.divider()

    cmp_df = pd.DataFrame(rows)
    fig_acc = px.bar(
        cmp_df,
        x="Model",
        y="Accuracy",
        color="Model",
        color_discrete_sequence=["#38bdf8", "#818cf8", "#a78bfa", "#6366f1"],
        title="Model Accuracy Comparison",
        text=cmp_df["Accuracy"].apply(lambda x: f"{x * 100:.2f}%"),
    )
    fig_acc.update_traces(textposition="outside")
    fig_acc.update_layout(**PLOTLY_LAYOUT, showlegend=False, yaxis_tickformat=".0%")
    st.plotly_chart(fig_acc, use_container_width=True)

    table_df = cmp_df[
        ["Model", "Technique", "Accuracy", "Precision (Theft)", "Recall (Theft)", "F1 (Theft)"]
    ].copy()
    for col in ["Accuracy", "Precision (Theft)", "Recall (Theft)", "F1 (Theft)"]:
        table_df[col] = table_df[col].map(lambda x: f"{x:.4f}")

    st.dataframe(table_df, use_container_width=True, hide_index=True)

    best_acc = max(rows, key=lambda x: x["Accuracy"])
    best_rec = max(rows, key=lambda x: x["Recall (Theft)"])
    best_f1 = max(rows, key=lambda x: x["F1 (Theft)"])

    st.markdown(
        f"""
        <div class="glass-card">
            <p style="color:#38bdf8;font-weight:700;margin-bottom:0.5rem;">📊 Table Conclusion</p>
            <p style="color:#e2e8f0;line-height:1.65;">
            <strong>{best_acc['Model']}</strong> achieved the highest overall accuracy
            ({float(best_acc['Accuracy'])*100:.2f}%).
            <strong>{best_rec['Model']}</strong> offers the best recall for theft detection
            (class 1 recall = {float(best_rec['Recall (Theft)']):.4f}), catching more true theft cases.
            <strong>{best_f1['Model']}</strong> delivers the best F1-score for theft
            ({float(best_f1['F1 (Theft)']):.4f}), balancing precision and recall.
            KNN and SVM-RBF closely lead the pack; Random Forest matches SVM-RBF on F1 and is often
            preferred in production for interpretability via feature importance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

def _render_final_verdict() -> None:
    metrics = _load_model_metrics()
    if not metrics:
        return

    best_key = None
    best_f1 = -1.0
    for key, data in metrics.items():
        if key not in MODEL_META:
            continue
        f1 = _theft_metrics(data)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_key = key

    if not best_key:
        return

    label, technique = MODEL_META[best_key]
    m = _theft_metrics(metrics[best_key])

    st.markdown("##### Final Verdict — Recommended Model")
    st.markdown(
        f"""
        <div class="verdict-card">
            <h3 style="color:#38bdf8;margin-top:0;">⚡ {label}</h3>
            <p style="color:#94a3b8;">{technique}</p>
            <p style="color:#e2e8f0;">
            <b>Accuracy:</b> {m['accuracy']*100:.2f}% &nbsp;|&nbsp;
            <b>Precision (Theft):</b> {m['precision']:.4f} &nbsp;|&nbsp;
            <b>Recall (Theft):</b> {m['recall']:.4f} &nbsp;|&nbsp;
            <b>F1 (Theft):</b> {m['f1']:.4f}
            </p>
            <p style="color:#cbd5e1;">
            Selected because it achieves the highest F1-score on theft class (1), optimising the
            precision–recall trade-off for operational flagging.
            </p>
            <p style="color:#94a3b8;font-size:0.85rem;">{FUSION_NOTE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Multi-technique fusion roles**")
    st.markdown(
        """
- **Isolation Forest (IF)** — Unsupervised anomaly isolation on daily/night consumption; catches point outliers.
- **GNN (GCN Autoencoder)** — Graph neighbourhood reconstruction; flags topology-aware anomalies on shared feeders.
- **ATHI** — Area Theft History Index; geographic prior risk from historical incidents.
- **TX-NTL** — Transformer non-technical loss; feeder-level energy balance gaps.
- **Behavioral** — Drift, night-shift, and neighbour-consistency patterns for stealth theft.
        """
    )

    legend = pd.DataFrame(
        {
            "Risk Level": ["LOW", "MEDIUM", "HIGH", "CRITICAL"],
            "Score Range": ["< 0.35", "0.35 – 0.55", "0.55 – 0.75", "≥ 0.75"],
            "Action Required": [
                "Monitor",
                "Flag for review",
                "Issue notice",
                "Immediate action / terminate",
            ],
        }
    )
    st.dataframe(legend, use_container_width=True, hide_index=True)


def render() -> None:
    st.markdown('<p class="page-title">Final Analysis</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="page-subtitle">Comprehensive multi-view fleet intelligence and executive summary</p>',
        unsafe_allow_html=True,
    )

    df = load_smart_meter()
    risk = load_final_risk()
    tx = load_transformer_risk()
    susp = load_suspicious_meters()
    clusters = load_theft_clusters()
    behavioral = load_behavioral()

    if df is None or risk is None:
        st.error("No data found. Run: `python -m src.run_pipeline`")
        return

    n_meters = int(risk["meter_id"].nunique())
    n_suspicious = len(susp) if susp is not None and not susp.empty else 0
    susp_pct = (n_suspicious / n_meters * 100) if n_meters else 0.0

    crit_high = risk[risk["risk_level"].isin(["CRITICAL", "HIGH"])]
    n_crit_high = len(crit_high)
    ch_pct = (n_crit_high / n_meters * 100) if n_meters else 0.0

    n_clusters = len(clusters) if clusters is not None and not clusters.empty else 0
    avg_risk = float(risk["final_risk_score"].mean()) if "final_risk_score" in risk.columns else 0.0

    # --- Section 1: KPIs ---
    st.markdown("##### System-Wide KPIs")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Meters", f"{n_meters:,}")
    k2.metric("Suspicious Meters", f"{n_suspicious:,}", f"{susp_pct:.1f}% of fleet")
    k3.metric("Critical + High", f"{n_crit_high:,}", f"~{ch_pct:.1f}% of fleet")
    k4.metric("Theft Clusters", str(n_clusters))
    k5.metric("Avg Risk Score", f"{avg_risk:.3f}")

    st.divider()

    # --- Section 2: Multi-view distribution ---
    st.markdown("##### Multi-View Risk Distribution")
    c1, c2, c3 = st.columns(3)

    with c1:
        lvl = risk["risk_level"].value_counts().reset_index()
        lvl.columns = ["risk_level", "count"]
        fig_pie = px.pie(
            lvl,
            names="risk_level",
            values="count",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            title="Risk Level Breakdown",
        )
        fig_pie.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_pie, use_container_width=True)
        dominant = lvl.loc[lvl["count"].idxmax(), "risk_level"] if not lvl.empty else "—"
        table_conclusion(
            f"The fleet risk pie chart shows how meters distribute across LOW/MEDIUM/HIGH/CRITICAL tiers. "
            f"The largest share is <b>{dominant}</b>. "
            f"Together, CRITICAL and HIGH account for <b>{ch_pct:.1f}%</b> of all monitored meters."
        )

    with c2:
        fig_hist = px.histogram(
            risk,
            x="final_risk_score",
            nbins=30,
            color_discrete_sequence=["#38bdf8"],
            title="Final Risk Score Distribution",
        )
        fig_hist.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_hist, use_container_width=True)
        table_conclusion(
            f"The histogram of fused risk scores is centred near <b>{avg_risk:.3f}</b> with a right tail "
            f"representing high-priority meters. Scores above 0.55 fall into HIGH or CRITICAL enforcement bands."
        )

    with c3:
        if "if_score" in risk.columns and "gnn_score" in risk.columns:
            fig_sc = px.scatter(
                risk,
                x="if_score",
                y="gnn_score",
                color="risk_level",
                color_discrete_map=RISK_COLORS,
                opacity=0.75,
                title="IF Score vs GNN Score",
            )
            fig_sc.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_sc, use_container_width=True)
            table_conclusion(
                "The IF vs GNN scatter reveals whether point anomalies and topology anomalies agree. "
                "Meters in the upper-right quadrant are flagged by both isolation and graph reconstruction, "
                "strengthening fusion confidence."
            )

    st.divider()

    # --- Section 3: Detection layer performance ---
    st.markdown("##### Detection Layer Performance")
    d1, d2 = st.columns(2)

    radar_cols = ["if_score", "gnn_score", "behavioral_risk", "transformer_ntl", "athi"]
    radar_labels = ["IF", "GNN", "Behavioral", "TX-NTL", "ATHI"]

    with d1:
        if all(c in risk.columns for c in radar_cols):
            grouped = (
                risk.groupby("risk_level")[radar_cols]
                .mean()
                .reindex(["LOW", "MEDIUM", "HIGH", "CRITICAL"])
                .dropna(how="all")
            )
            fig_radar = go.Figure()
            for rl, row in grouped.iterrows():
                vals = [float(row[c]) for c in radar_cols] + [float(row[radar_cols[0]])]
                theta = radar_labels + [radar_labels[0]]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=theta,
                        name=str(rl),
                        line=dict(color=RISK_COLORS.get(str(rl), "#94a3b8")),
                        fill="toself",
                        opacity=0.5,
                    )
                )
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1], gridcolor="#334155"),
                    bgcolor="rgba(15,23,42,0.4)",
                ),
                title="Avg Detection Scores by Risk Level",
                **PLOTLY_LAYOUT,
            )
            st.plotly_chart(fig_radar, use_container_width=True)
            table_conclusion(
                "The radar chart compares average component scores across risk tiers. "
                "CRITICAL and HIGH groups typically show elevated IF, GNN, and behavioral contributions, "
                "confirming that fusion layers align on severe cases."
            )

    with d2:
        top15 = risk.nlargest(15, "final_risk_score")
        fig_top = px.bar(
            top15,
            x="meter_id",
            y="final_risk_score",
            color="risk_level",
            color_discrete_map=RISK_COLORS,
            title="Top 15 Meters by Final Risk",
        )
        fig_top.update_layout(**PLOTLY_LAYOUT, showlegend=True)
        st.plotly_chart(fig_top, use_container_width=True)
        top_id = int(top15.iloc[0]["meter_id"])
        top_score = float(top15.iloc[0]["final_risk_score"])
        thresh_55 = (top15["final_risk_score"] >= 0.55).sum()
        table_conclusion(
            f"The top 15 meters by fused risk account for the fleet's highest-priority enforcement queue. "
            f"Meter <b>#{top_id}</b> leads with score <b>{top_score:.3f}</b>. "
            f"<b>{thresh_55}</b> of these 15 are at or above the HIGH threshold (≥0.55)."
        )

    st.divider()

    # --- ML Model section (between 3 and 4) ---
    _render_ml_model_section()
    st.divider()

    # --- Section 4: Area & transformer ---
    st.markdown("##### Area & Transformer Intelligence")
    a1, a2 = st.columns(2)

    meta = (
        df.groupby("meter_id")
        .agg(area=("area", "first"), transformer_id=("transformer_id", "first"))
        .reset_index()
    )
    merged = risk.merge(meta, on="meter_id", how="left")

    with a1:
        if "area" in merged.columns:
            area_risk = (
                merged.groupby("area")["final_risk_score"]
                .mean()
                .reset_index()
                .sort_values("final_risk_score", ascending=False)
            )
            fig_area = px.bar(
                area_risk,
                x="area",
                y="final_risk_score",
                color="final_risk_score",
                color_continuous_scale="Reds",
                title="Avg Fusion Risk by Area",
            )
            fig_area.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            st.plotly_chart(fig_area, use_container_width=True)
            worst_area = area_risk.iloc[0]["area"] if not area_risk.empty else "—"
            worst_area_score = float(area_risk.iloc[0]["final_risk_score"]) if not area_risk.empty else 0
            table_conclusion(
                f"Average fusion risk varies by geographic area. <b>{worst_area}</b> shows the highest "
                f"mean risk (<b>{worst_area_score:.3f}</b>), suggesting concentrated enforcement focus "
                f"in that distribution band."
            )

    with a2:
        if tx is not None and not tx.empty:
            cols_needed = ["ntl_index", "observed_loss", "meter_consumption"]
            if all(c in tx.columns for c in cols_needed):
                fig_tx = px.scatter(
                    tx,
                    x="ntl_index",
                    y="observed_loss",
                    size="meter_consumption",
                    color="risk_level",
                    color_discrete_map=RISK_COLORS,
                    hover_data=["transformer_id"],
                    title="Transformer NTL vs Observed Loss",
                )
                fig_tx.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_tx, use_container_width=True)
                worst_tx_row = tx.loc[tx["ntl_index"].idxmax()]
                table_conclusion(
                    f"Transformer scatter plots NTL index against observed energy loss. "
                    f"<b>{worst_tx_row.get('transformer_id', '—')}</b> has the highest NTL "
                    f"({float(worst_tx_row['ntl_index']):.3f}), indicating the largest feeder-level gap "
                    f"between input energy and meter totals."
                )

    st.divider()

    # --- Section 5: Theft clusters ---
    st.markdown("##### Theft Cluster Analysis")
    if clusters is not None and not clusters.empty:
        show_cl = clusters.copy()
        if "cluster_risk_score" in show_cl.columns:
            show_cl = show_cl.sort_values("cluster_risk_score", ascending=False)
        st.dataframe(show_cl, use_container_width=True, hide_index=True)

        top_cl = show_cl.iloc[0] if not show_cl.empty else None
        if top_cl is not None and "cluster_risk_score" in show_cl.columns:
            table_conclusion(
                f"<b>{n_clusters}</b> theft clusters were identified on the grid graph. "
                f"Cluster <b>{top_cl.get('cluster_id', '—')}</b> poses the greatest threat with "
                f"cluster risk score <b>{float(top_cl['cluster_risk_score']):.3f}</b> "
                f"({top_cl.get('cluster_type', 'unknown')}). "
                f"These groups may indicate coordinated theft rings sharing feeders or areas."
            )

        if "cluster_risk_score" in show_cl.columns and "cluster_id" in show_cl.columns:
            fig_cl = px.bar(
                show_cl.head(20),
                x="cluster_id",
                y="cluster_risk_score",
                color="cluster_risk_score",
                color_continuous_scale="OrRd",
                title="Cluster Risk Scores (Top 20)",
            )
            fig_cl.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            st.plotly_chart(fig_cl, use_container_width=True)
    else:
        st.info("No theft cluster data available.")

    st.divider()

    # --- Section 6: Behavioral ---
    st.markdown("##### Behavioral Pattern Intelligence")
    if behavioral is not None and not behavioral.empty:
        b1, b2 = st.columns(2)
        with b1:
            if all(
                c in behavioral.columns
                for c in ["behavioral_drift", "night_shift_score", "behavioral_risk_score"]
            ):
                fig_beh = px.scatter(
                    behavioral,
                    x="behavioral_drift",
                    y="night_shift_score",
                    color="behavioral_risk_score",
                    color_continuous_scale="Turbo",
                    title="Behavioral Drift vs Night Shift",
                )
                fig_beh.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_beh, use_container_width=True)
                high_beh = int((behavioral["behavioral_risk_score"] > 0.5).sum())
                table_conclusion(
                    f"The behavioral scatter maps drift against night-shift patterns. "
                    f"<b>{high_beh}</b> meters exceed behavioural risk 0.5, indicating stealth-style "
                    f"manipulation that point-only models may miss."
                )
        with b2:
            if "stability_score" in behavioral.columns:
                fig_stab = px.histogram(
                    behavioral,
                    x="stability_score",
                    nbins=25,
                    color_discrete_sequence=["#a78bfa"],
                    title="Stability Score Distribution",
                )
                fig_stab.update_layout(**PLOTLY_LAYOUT)
                st.plotly_chart(fig_stab, use_container_width=True)
                med_stab = float(behavioral["stability_score"].median())
                table_conclusion(
                    f"Stability scores measure consumption consistency over the month (median "
                    f"<b>{med_stab:.3f}</b>). Low stability combined with high drift often precedes "
                    f"CRITICAL fusion labels in the enforcement pipeline."
                )
    else:
        st.info("Behavioral risk scores not available.")

    st.divider()

    # --- Section 7: Executive summary ---
    st.markdown("##### Executive Summary")

    n_areas = int(df["area"].nunique()) if "area" in df.columns else 0
    n_tx_count = int(df["transformer_id"].nunique()) if "transformer_id" in df.columns else 0
    n_critical = len(risk[risk["risk_level"] == "CRITICAL"])
    n_high = len(risk[risk["risk_level"] == "HIGH"])
    theft_rate = (n_crit_high / n_meters * 100) if n_meters else 0.0

    top_row = risk.nlargest(1, "final_risk_score").iloc[0]
    top_id = int(top_row["meter_id"])
    top_score = float(top_row["final_risk_score"])

    worst_tx_id = "—"
    worst_ntl = 0.0
    if tx is not None and not tx.empty and "ntl_index" in tx.columns:
        worst = tx.loc[tx["ntl_index"].idxmax()]
        worst_tx_id = str(worst.get("transformer_id", "—"))
        worst_ntl = float(worst["ntl_index"])

    beh_anomaly = 0
    if behavioral is not None and "behavioral_risk_score" in behavioral.columns:
        beh_anomaly = int((behavioral["behavioral_risk_score"] > 0.5).sum())

    threshold_note = "above" if avg_risk > 0.4 else "below"
    cluster_interp = (
        f"{n_clusters} coordinated suspicious groups detected on the grid graph"
        if n_clusters
        else "no coordinated theft rings identified"
    )

    narrative = (
        f"The monitored fleet comprises <b>{n_meters:,}</b> smart meters across "
        f"<b>{n_areas}</b> distribution areas and <b>{n_tx_count}</b> transformers. "
        f"Multi-view fusion flags <b>{n_critical}</b> CRITICAL and <b>{n_high}</b> HIGH meters "
        f"(<b>{theft_rate:.1f}%</b> combined high-severity rate). "
        f"Highest-risk meter <b>#{top_id}</b> scores <b>{top_score:.3f}</b>. "
        f"Worst-performing transformer <b>{worst_tx_id}</b> shows NTL index "
        f"<b>{worst_ntl:.3f}</b>. Theft cluster analysis reports {cluster_interp}. "
        f"<b>{beh_anomaly}</b> meters exhibit elevated behavioral anomaly scores (&gt;0.5). "
        f"Fleet-average fusion risk (<b>{avg_risk:.3f}</b>) sits {threshold_note} the "
        f"<b>0.40</b> operational vigilance threshold."
    )

    st.markdown(
        f"""
        <div class="glass-card">
            <p style="color:#e2e8f0;line-height:1.7;font-size:1rem;">{narrative}</p>
            <hr style="border-color:rgba(148,163,184,0.2);margin:16px 0;">
            <p style="color:#94a3b8;font-size:0.85rem;">{FUSION_NOTE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    _render_final_verdict()
