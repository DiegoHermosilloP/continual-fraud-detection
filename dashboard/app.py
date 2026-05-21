"""Streamlit dashboard for monitoring the continual learning fraud detection system."""

import time

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# --- Page config ---
st.set_page_config(
    page_title="Continual Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for polished look ---
st.markdown("""
<style>
    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.9rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 1rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# --- Color palette ---
COLORS = {
    "continual": "#3b82f6",    # Blue
    "static": "#ef4444",       # Red
    "drift": "#f59e0b",        # Amber
    "success": "#10b981",      # Green
    "neutral": "#6b7280",      # Gray
    "bg_dark": "#1e293b",      # Slate
    "precision": "#8b5cf6",    # Purple
    "recall": "#06b6d4",       # Cyan
    "f1": "#3b82f6",           # Blue
    "auc": "#10b981",          # Green
}

PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", color="#e2e8f0"),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        font=dict(size=12),
    ),
)


# --- Sidebar ---
with st.sidebar:
    st.markdown("## Settings")
    api_url = st.text_input("API URL", value="http://localhost:8000")
    refresh_interval = st.slider("Refresh interval (sec)", 1, 10, 2)
    auto_refresh = st.toggle("Auto-refresh", value=True)
    st.divider()
    st.markdown("## Filters")
    window_display = st.slider("Display last N steps", 100, 10000, 5000, step=100)
    st.divider()
    if st.button("🔄 Refresh Now", use_container_width=True):
        st.rerun()


# --- Data fetching ---
@st.cache_data(ttl=2)
def fetch_metrics(api_url: str, last_n: int) -> pd.DataFrame:
    """Fetch metrics from the API."""
    try:
        resp = httpx.get(f"{api_url}/metrics?last_n={last_n}", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        history = data.get("history", [])
        if not history:
            return pd.DataFrame()
        df = pd.DataFrame(history)
        return df.sort_values("step").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=2)
def fetch_model_info(api_url: str) -> dict:
    """Fetch model info from the API."""
    try:
        resp = httpx.get(f"{api_url}/model/info", timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return {}


# --- Fetch data ---
df = fetch_metrics(api_url, window_display)
model_info = fetch_model_info(api_url)

# --- Header ---
col_title, col_status = st.columns([3, 1])
with col_title:
    st.markdown("# Continual Fraud Detection")
    st.caption("Real-time monitoring of stateful online learning with concept drift adaptation")
with col_status:
    if not df.empty:
        version = model_info.get("continual_model", {}).get("version", "?")
        updates = model_info.get("continual_model", {}).get("update_count", 0)
        st.metric("Model Version", f"v{version}")
        st.caption(f"{updates:,} updates processed")
    else:
        st.info("Waiting for data...")

if df.empty:
    st.warning(
        "No metrics data yet. Start the API server and run the simulation script:\n\n"
        "```bash\n"
        "uvicorn api.server:app --reload\n"
        "python scripts/simulate_stream.py\n"
        "```"
    )
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()
    st.stop()

# --- KPI Cards ---
st.markdown("---")
latest = df.iloc[-1] if len(df) > 1 else df.iloc[0]
prev_idx = max(0, len(df) - 50)
prev = df.iloc[prev_idx] if len(df) > 50 else df.iloc[0]

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    delta_f1 = latest["f1"] - prev["f1"]
    st.metric("F1 Score", f"{latest['f1']:.3f}", delta=f"{delta_f1:+.3f}")
with kpi2:
    delta_p = latest["precision_score"] - prev["precision_score"]
    st.metric("Precision", f"{latest['precision_score']:.3f}", delta=f"{delta_p:+.3f}")
with kpi3:
    delta_r = latest["recall"] - prev["recall"]
    st.metric("Recall", f"{latest['recall']:.3f}", delta=f"{delta_r:+.3f}")
with kpi4:
    delta_auc = latest["auc_roc"] - prev["auc_roc"]
    st.metric("AUC-ROC", f"{latest['auc_roc']:.3f}", delta=f"{delta_auc:+.3f}")

st.markdown("---")

# --- Tabs for different views ---
tab_overview, tab_comparison, tab_drift, tab_model = st.tabs(
    ["📊 Overview", "⚔️ Static vs Continual", "🔍 Drift Detection", "🧠 Model History"]
)

# ============================================================
# TAB 1: Overview — Metric Evolution
# ============================================================
with tab_overview:
    st.subheader("Metric Evolution Over Time")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["f1"],
        mode="lines", name="F1",
        line=dict(color=COLORS["f1"], width=2),
    ))
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["precision_score"],
        mode="lines", name="Precision",
        line=dict(color=COLORS["precision"], width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["recall"],
        mode="lines", name="Recall",
        line=dict(color=COLORS["recall"], width=1.5, dash="dot"),
    ))
    fig.add_trace(go.Scatter(
        x=df["step"], y=df["auc_roc"],
        mode="lines", name="AUC-ROC",
        line=dict(color=COLORS["auc"], width=1.5, dash="dash"),
    ))

    # Shade drift zones
    drift_steps = df[df["drift_detected"] == 1]["step"].tolist()
    for ds in drift_steps:
        fig.add_vrect(
            x0=ds - 100, x1=ds + 100,
            fillcolor=COLORS["drift"], opacity=0.15,
            line_width=0,
        )

    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=420,
        xaxis_title="Step",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        hovermode="x unified",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Distribution of predictions
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Accuracy Over Time")
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(
            x=df["step"], y=df["accuracy"],
            mode="lines", name="Accuracy",
            line=dict(color=COLORS["success"], width=2),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.1)",
        ))
        fig_acc.update_layout(**PLOTLY_LAYOUT, height=300, yaxis=dict(range=[0, 1.05]))
        st.plotly_chart(fig_acc, use_container_width=True)

    with col_b:
        st.subheader("Drift Events")
        n_drifts = int(df["drift_detected"].sum())
        st.metric("Total Drift Events Detected", n_drifts)
        if drift_steps:
            drift_df = pd.DataFrame({"step": drift_steps})
            fig_drift_hist = px.histogram(
                drift_df, x="step", nbins=30,
                color_discrete_sequence=[COLORS["drift"]],
            )
            fig_drift_hist.update_layout(**PLOTLY_LAYOUT, height=220, showlegend=False)
            st.plotly_chart(fig_drift_hist, use_container_width=True)
        else:
            st.info("No drift events detected yet.")

# ============================================================
# TAB 2: Static vs Continual Comparison
# ============================================================
with tab_comparison:
    st.subheader("Static Model vs Continual Learner")
    st.caption(
        "The static model was trained once on seed data and never updated. "
        "The continual model adapts with each new transaction."
    )

    fig_comp = go.Figure()
    fig_comp.add_trace(go.Scatter(
        x=df["step"], y=df["f1"],
        mode="lines", name="Continual Model",
        line=dict(color=COLORS["continual"], width=2.5),
    ))
    fig_comp.add_trace(go.Scatter(
        x=df["step"], y=df["static_f1"],
        mode="lines", name="Static Model",
        line=dict(color=COLORS["static"], width=2.5, dash="dash"),
    ))

    for ds in drift_steps:
        fig_comp.add_vrect(
            x0=ds - 100, x1=ds + 100,
            fillcolor=COLORS["drift"], opacity=0.15,
            line_width=0,
            annotation_text="drift" if ds == drift_steps[0] else None,
            annotation_position="top left",
        )

    fig_comp.update_layout(
        **PLOTLY_LAYOUT,
        height=450,
        xaxis_title="Step",
        yaxis_title="F1 Score",
        yaxis=dict(range=[0, 1.05]),
        hovermode="x unified",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # AUC comparison
    st.subheader("AUC-ROC Comparison")
    fig_auc = go.Figure()
    fig_auc.add_trace(go.Scatter(
        x=df["step"], y=df["auc_roc"],
        mode="lines", name="Continual AUC",
        line=dict(color=COLORS["continual"], width=2),
    ))
    fig_auc.add_trace(go.Scatter(
        x=df["step"], y=df["static_auc_roc"],
        mode="lines", name="Static AUC",
        line=dict(color=COLORS["static"], width=2, dash="dash"),
    ))
    fig_auc.update_layout(
        **PLOTLY_LAYOUT,
        height=350,
        xaxis_title="Step",
        yaxis_title="AUC-ROC",
        yaxis=dict(range=[0, 1.05]),
        hovermode="x unified",
    )
    st.plotly_chart(fig_auc, use_container_width=True)

    # Summary stats
    if len(df) > 100:
        st.subheader("Performance Summary")
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            st.markdown("**Continual Model**")
            st.markdown(f"- Mean F1: **{df['f1'].mean():.3f}**")
            st.markdown(f"- Min F1: **{df['f1'].min():.3f}**")
            st.markdown(f"- Final F1: **{df['f1'].iloc[-1]:.3f}**")
        with col_s2:
            st.markdown("**Static Model**")
            st.markdown(f"- Mean F1: **{df['static_f1'].mean():.3f}**")
            st.markdown(f"- Min F1: **{df['static_f1'].min():.3f}**")
            st.markdown(f"- Final F1: **{df['static_f1'].iloc[-1]:.3f}**")

# ============================================================
# TAB 3: Drift Detection Details
# ============================================================
with tab_drift:
    st.subheader("Concept Drift Analysis")

    if len(df) > 100:
        # F1 with drift overlay
        fig_drift = go.Figure()

        # Compute rolling difference
        df["f1_diff"] = df["f1"] - df["static_f1"]

        fig_drift.add_trace(go.Scatter(
            x=df["step"], y=df["f1_diff"],
            mode="lines", name="F1 Advantage (Continual - Static)",
            line=dict(color=COLORS["continual"], width=2),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.15)",
        ))
        fig_drift.add_hline(
            y=0, line_dash="dash",
            line_color=COLORS["neutral"], line_width=1,
        )

        fig_drift.update_layout(
            **PLOTLY_LAYOUT,
            height=350,
            xaxis_title="Step",
            yaxis_title="F1 Advantage",
            hovermode="x unified",
        )
        st.plotly_chart(fig_drift, use_container_width=True)

        st.caption(
            "Positive values = continual model outperforms static. "
            "The gap widens after concept drift occurs."
        )

    # Drift event log
    st.subheader("Drift Event Log")
    drift_events = model_info.get("drift_events", [])
    if drift_events:
        drift_log = pd.DataFrame({
            "Step": drift_events,
            "Status": ["Detected"] * len(drift_events),
        })
        st.dataframe(drift_log, use_container_width=True, hide_index=True)
    else:
        st.info("No drift events logged yet. They will appear as the simulation runs through the drift zone.")

# ============================================================
# TAB 4: Model Version History
# ============================================================
with tab_model:
    st.subheader("Checkpoint History")

    checkpoints = model_info.get("checkpoints", [])
    if checkpoints:
        ckpt_df = pd.DataFrame(checkpoints)
        if "timestamp" in ckpt_df.columns:
            ckpt_df["time"] = pd.to_datetime(ckpt_df["timestamp"], unit="s")

        # Version timeline
        if "f1" in ckpt_df.columns and len(ckpt_df) > 1:
            fig_versions = go.Figure()
            fig_versions.add_trace(go.Scatter(
                x=ckpt_df["version"],
                y=ckpt_df["f1"],
                mode="lines+markers",
                name="Checkpoint F1",
                line=dict(color=COLORS["continual"], width=2),
                marker=dict(size=8, color=COLORS["continual"]),
            ))
            fig_versions.update_layout(
                **PLOTLY_LAYOUT,
                height=300,
                xaxis_title="Model Version",
                yaxis_title="F1 at Checkpoint",
                yaxis=dict(range=[0, 1.05]),
            )
            st.plotly_chart(fig_versions, use_container_width=True)

        st.dataframe(
            ckpt_df[["version", "update_count", "f1", "auc_roc"]].round(3)
            if {"version", "update_count", "f1", "auc_roc"}.issubset(ckpt_df.columns)
            else ckpt_df,
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No checkpoints recorded yet.")

    # Model details
    st.subheader("Current Model Info")
    continual_info = model_info.get("continual_model")
    static_info = model_info.get("static_model")
    if continual_info:
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.json(continual_info)
            st.caption("Continual Model")
        with col_m2:
            if static_info:
                st.json(static_info)
                st.caption("Static Model")


# --- Auto-refresh ---
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
