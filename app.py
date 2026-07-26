"""
Grade Change Intelligence in Paper Making Process
==================================================
Streamlit dashboard entry point — Home page + global configuration.

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path

# ── Page config (must be first Streamlit call) ──
st.set_page_config(
    page_title="Grade Change Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Load custom CSS ──
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Constants ──
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "generated"


@st.cache_data
def load_metadata():
    return pd.read_parquet(DATA_DIR / "metadata.parquet")


@st.cache_data
def load_episodes():
    return pd.read_parquet(DATA_DIR / "episodes.parquet")


@st.cache_data
def load_features():
    return pd.read_parquet(DATA_DIR / "features.parquet")


@st.cache_data
def load_metrics():
    with open(MODELS_DIR / "metrics.json") as f:
        return json.load(f)


@st.cache_data
def load_correlations():
    with open(MODELS_DIR / "correlation_db.json") as f:
        return json.load(f)


# ── Initialize session state ──
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

if "accepted_count" not in st.session_state:
    st.session_state.accepted_count = 0

if "rejected_count" not in st.session_state:
    st.session_state.rejected_count = 0

# ── Load data ──
try:
    metadata = load_metadata()
    metrics = load_metrics()
    data_loaded = True
except Exception as e:
    data_loaded = False
    st.error(f"Data not loaded. Run `py -3.11 setup_and_train.py` first.\n\nError: {e}")

# ── Sidebar ──
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <h1 style="font-size: 1.4rem; color: #ff6b35; margin: 0; font-family: 'Courier New', monospace;">
            GRADE CHANGE<br>INTELLIGENCE
        </h1>
        <p style="color: #8899aa; font-size: 0.75rem; margin-top: 0.3rem;">
            Paper Making Process Monitor
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    if data_loaded:
        n_s = (metadata["outcome"] == "success").sum()
        n_f = (metadata["outcome"] == "failure").sum()

        st.markdown("#### Dataset Summary")
        col1, col2 = st.columns(2)
        col1.metric("Episodes", len(metadata))
        col2.metric("Features", metrics["dataset"]["n_features"])

        col3, col4 = st.columns(2)
        col3.metric("Success", n_s, delta=None)
        col4.metric("Failure", n_f, delta=None)

        st.divider()

        st.markdown("#### Feedback Stats")
        acc = st.session_state.accepted_count
        rej = st.session_state.rejected_count
        total = acc + rej

        col5, col6 = st.columns(2)
        col5.metric("Accepted", acc)
        col6.metric("Rejected", rej)

        if total > 0:
            accuracy = acc / total * 100
            st.progress(acc / total, text=f"Acceptance Rate: {accuracy:.0f}%")

    st.divider()
    st.markdown(
        "<p style='color: #556677; font-size: 0.7rem; text-align: center;'>"
        "Powered by XGBoost + SHAP<br>"
        "Honeywell QCS Hackathon 2026"
        "</p>",
        unsafe_allow_html=True,
    )

# ── Main content (Home page) ──
if data_loaded:
    st.markdown("""
    <div style="text-align: center; padding: 2rem 0 1rem;">
        <h1 style="color: #ff6b35; font-size: 2.2rem; margin-bottom: 0.5rem;">
            Grade Change Intelligence
        </h1>
        <p style="color: #8899aa; font-size: 1.1rem; max-width: 700px; margin: 0 auto;">
            Intelligent prediction and recommendation system for paper making grade transitions.
            Predicts off-spec risk, recommends setpoint adjustments, and learns from operator feedback.
        </p>
        <p style="color: #556677; font-size: 0.75rem; margin-top: 0.8rem; max-width: 600px; margin-left: auto; margin-right: auto;">
            Trained on physics-inspired synthetic telemetry (first-order lag dynamics, S-curve ramps, 6 failure modes).
            All metrics and correlations are derived from simulated data and should be validated on real mill data before operational use.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── Overview metrics ──
    col_a, col_b, col_c, col_d = st.columns(4)

    with col_a:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Classifier Recall</div>
            <div class="metric-value" style="color: #00d4aa;">{:.1%}</div>
        </div>
        """.format(metrics["classifier"]["recall"]), unsafe_allow_html=True)

    with col_b:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Classifier F1</div>
            <div class="metric-value" style="color: #00d4aa;">{:.1%}</div>
        </div>
        """.format(metrics["classifier"]["f1"]), unsafe_allow_html=True)

    with col_c:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Regressor R²</div>
            <div class="metric-value" style="color: #3498db;">{:.3f}</div>
        </div>
        """.format(metrics["regressor"]["r2"]), unsafe_allow_html=True)

    with col_d:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">AUC-ROC</div>
            <div class="metric-value" style="color: #ffa502;">{:.3f}</div>
        </div>
        """.format(metrics["classifier"]["auc_roc"]), unsafe_allow_html=True)

    st.markdown("---")

    # ── Navigation cards ──
    st.markdown("### Navigate to")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="nav-card">
            <h3 style="color: #ff4757;">🔴 Live Monitor</h3>
            <p>Real-time grade change monitoring with early warning,
            trajectory prediction, and SHAP-based root cause analysis.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="nav-card">
            <h3 style="color: #ff6b35;">🤖 AI Recommendations</h3>
            <p>Setpoint recommendations with confidence scores,
            source tagging, and accept/reject feedback logging.</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="nav-card">
            <h3 style="color: #3498db;">🔗 Correlations</h3>
            <p>Discover novel process correlations, view heatmaps,
            and explore global feature importance.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <p style="text-align: center; color: #556677; margin-top: 2rem;">
        Use the sidebar to navigate between pages.
    </p>
    """, unsafe_allow_html=True)
