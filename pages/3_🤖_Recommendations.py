"""
Page 3: AI Recommendations
===========================
Setpoint recommendations with confidence scores, source tagging,
and accept/reject feedback logging.

Features:
- Episode selector with outcome badges
- Multiple recommendation cards per episode
- Accept/reject buttons with running stats
- Source tags (SHAP / Historical / Recipe)
- Recipe limit validation badges
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import csv
import joblib
import sys
from pathlib import Path
from datetime import datetime

# ── Setup ──
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import MANIPULATED_VARS, QUALITY_VARS, VAR_LABELS, FAILURE_MODE_LABELS

st.set_page_config(page_title="AI Recommendations", page_icon="🤖", layout="wide")
css_path = PROJECT_ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "generated"
FEEDBACK_FILE = PROJECT_ROOT / "models" / "feedback_log.csv"


@st.cache_data
def load_data():
    features = pd.read_parquet(DATA_DIR / "features.parquet")
    metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")
    episodes = pd.read_parquet(DATA_DIR / "episodes.parquet")
    return features, metadata, episodes


@st.cache_resource
def load_engines():
    from engines.prediction_engine import PredictionEngine
    from engines.recommendation_engine import RecommendationEngine
    from engines.similarity_engine import SimilarityEngine

    pred = PredictionEngine(str(MODELS_DIR))
    pred.load()

    sim = joblib.load(MODELS_DIR / "similarity_engine.joblib")

    rec = RecommendationEngine(
        prediction_engine=pred,
        similarity_engine=sim,
    )
    return pred, rec, sim


try:
    features_df, metadata_df, episodes_df = load_data()
    pred_engine, rec_engine, sim_engine = load_engines()
    data_ok = True
except Exception as e:
    data_ok = False
    st.error(f"Failed to load: {e}")

if not data_ok:
    st.stop()

# ── Header ──
st.markdown("""
<h1 style="color: #ff6b35; font-size: 1.6rem;">AI Recommendation Engine</h1>
<p style="color: #667788; font-size: 0.85rem;">
    SHAP-driven setpoint recommendations with historical case matching.
    Every suggestion is tagged with its source of inference.
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Layout: Sidebar episode selector | Main recommendations ──
col_sidebar, col_main = st.columns([1, 3])

with col_sidebar:
    st.markdown("#### Select Episode")

    # Filter options
    outcome_filter = st.selectbox("Filter by Outcome", ["All", "Failure", "Success"])

    filtered_meta = metadata_df.copy()
    if outcome_filter == "Failure":
        filtered_meta = filtered_meta[filtered_meta["outcome"] == "failure"]
    elif outcome_filter == "Success":
        filtered_meta = filtered_meta[filtered_meta["outcome"] == "success"]

    # Episode list
    episode_options = []
    for _, row in filtered_meta.iterrows():
        badge = "❌" if row["outcome"] == "failure" else "✅"
        label = f"{badge} {row['episode_id']} | {row['source_grade'][:3]}→{row['target_grade'][:3]} | {row['max_bw_deviation_pct']:.1f}%"
        episode_options.append((label, row["episode_id"]))

    if not episode_options:
        st.warning("No episodes match the filter.")
        st.stop()

    selected_label = st.selectbox(
        "Episode",
        [opt[0] for opt in episode_options],
        label_visibility="collapsed",
    )
    selected_id = dict(episode_options)[selected_label]
    ep_meta = metadata_df[metadata_df["episode_id"] == selected_id].iloc[0]

    st.markdown("---")

    # Episode info
    st.markdown(f"""
    **{ep_meta['source_grade']}** → **{ep_meta['target_grade']}**

    | Metric | Value |
    |--------|-------|
    | Outcome | {'❌ Failure' if ep_meta['outcome'] == 'failure' else '✅ Success'} |
    | Max BW Dev | {ep_meta['max_bw_deviation_pct']:.2f}% |
    | Stab. Time | {ep_meta['stabilization_time_sec']:.0f}s |
    | Failure Mode | {FAILURE_MODE_LABELS.get(ep_meta.get('failure_mode'), 'None')} |
    """)

    st.markdown("---")

    # Feedback stats
    st.markdown("#### Feedback Stats")
    acc = st.session_state.get("accepted_count", 0)
    rej = st.session_state.get("rejected_count", 0)
    total = acc + rej

    c1, c2 = st.columns(2)
    c1.metric("✅ Accepted", acc)
    c2.metric("❌ Rejected", rej)

    if total > 0:
        rate = acc / total * 100
        st.progress(acc / total, text=f"Acceptance: {rate:.0f}%")
    else:
        st.caption("No feedback recorded yet")

with col_main:
    # ── Get episode data ──
    ep_features = features_df[features_df["episode_id"] == selected_id].sort_values("time_seconds")
    ep_episodes = episodes_df[episodes_df["episode_id"] == selected_id].sort_values("time_seconds")

    if len(ep_features) == 0:
        st.warning("No feature data for this episode.")
        st.stop()

    # Use a timestep during the grade change (middle of the episode)
    gc_features = ep_features[ep_features["grade_change_active"] == 1]
    if len(gc_features) == 0:
        gc_features = ep_features

    # Pick the timestep with highest predicted risk
    try:
        preds = pred_engine.predict(gc_features)
        max_risk_idx = np.argmax(preds["offspec_probability"])
        peak_row = gc_features.iloc[[max_risk_idx]]
        peak_result = pred_engine.predict_and_explain(peak_row, top_n=8)
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    peak_time = peak_row["time_seconds"].values[0]
    peak_risk = peak_result["offspec_probability"]

    st.markdown(f"""
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1rem;">
        <div>
            <span style="font-size: 1.1rem; font-weight: 600; color: #e8e8e8;">
                Recommendations for {selected_id}
            </span>
            <span style="color: #667788; font-size: 0.85rem; margin-left: 1rem;">
                Peak risk: {peak_risk:.0%} at t={peak_time:.0f}s
            </span>
        </div>
        <span class="risk-badge risk-{'critical' if peak_risk > 0.8 else 'high' if peak_risk > 0.6 else 'medium' if peak_risk > 0.3 else 'low'}">
            {'CRITICAL' if peak_risk > 0.8 else 'HIGH' if peak_risk > 0.6 else 'MEDIUM' if peak_risk > 0.3 else 'LOW'}
        </span>
    </div>
    """, unsafe_allow_html=True)

    # ── Generate recommendations ──
    try:
        recommendations = rec_engine.generate_recommendations(
            features_row=peak_row,
            prediction_result=peak_result,
            episode_features=gc_features,
            current_episode_id=selected_id,
        )
    except Exception as e:
        recommendations = []
        st.warning(f"Recommendation engine error: {e}")

    if not recommendations:
        st.info("No actionable recommendations for this episode. The system may be within safe limits.")
    else:
        for i, rec in enumerate(recommendations):
            # Source tag HTML
            source = rec.get("source", "")
            source_tags = ""
            if "SHAP" in source:
                source_tags += '<span class="source-tag source-shap">SHAP</span>'
            if "Historical" in source:
                source_tags += '<span class="source-tag source-historical">HISTORICAL</span>'
            source_tags += '<span class="source-tag source-recipe">RECIPE VALIDATED</span>'

            # Recipe status
            recipe_status = rec.get("recipe_status", "✅ In Range")

            # Confidence bar color
            conf = rec.get("confidence", 0.5)
            conf_color = "#00d4aa" if conf > 0.7 else "#ffa502" if conf > 0.4 else "#ff4757"

            st.markdown(f"""
            <div class="rec-card">
                <div class="rec-title">
                    🎯 {rec.get('variable_label', rec.get('variable', 'Unknown'))}
                </div>
                <div class="rec-detail">
                    <strong>Current:</strong> {rec.get('current_value', 0):.1f} →
                    <strong>Suggested:</strong> {rec.get('suggested_value', 0):.1f}
                    ({rec.get('change_pct', 0):+.1f}%)<br>
                    <strong>Confidence:</strong>
                    <span class="rec-confidence" style="color: {conf_color};">{conf:.0%}</span> |
                    <strong>Impact:</strong> {rec.get('impact', 'MEDIUM')} |
                    <strong>Recipe:</strong> {recipe_status}
                    <span style="color: #556677; font-size: 0.75rem;">
                        [{rec.get('recipe_min', 0):.0f} – {rec.get('recipe_max', 0):.0f}]
                    </span><br><br>
                    {source_tags}<br><br>
                    <em style="color: #667788; font-size: 0.8rem;">
                        {rec.get('rationale', 'No rationale available.')}
                    </em>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Accept / Reject buttons
            btn_c1, btn_c2, btn_c3 = st.columns([1, 1, 4])
            with btn_c1:
                if st.button("✅ Accept", key=f"acc_{selected_id}_{i}", type="primary"):
                    st.session_state["accepted_count"] = st.session_state.get("accepted_count", 0) + 1
                    _log_feedback(selected_id, rec, "accept")
                    st.success("Accepted!")

            with btn_c2:
                if st.button("❌ Reject", key=f"rej_{selected_id}_{i}"):
                    st.session_state["rejected_count"] = st.session_state.get("rejected_count", 0) + 1
                    _log_feedback(selected_id, rec, "reject")
                    st.warning("Rejected.")


def _log_feedback(episode_id: str, rec: dict, action: str):
    """Log user feedback to CSV file."""
    row = {
        "timestamp": datetime.now().isoformat(),
        "episode_id": episode_id,
        "variable": rec.get("variable", ""),
        "current_value": rec.get("current_value", ""),
        "suggested_value": rec.get("suggested_value", ""),
        "confidence": rec.get("confidence", ""),
        "source": rec.get("source", ""),
        "action": action,
    }

    file_exists = FEEDBACK_FILE.exists()
    with open(FEEDBACK_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
