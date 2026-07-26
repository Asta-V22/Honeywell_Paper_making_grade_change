"""
Page 2: Correlation Discovery
==============================
Discover novel process correlations and explore feature importance.

Features:
- Interactive Pearson correlation heatmap
- Novel vs. known correlation classification
- Global SHAP feature importance
- Granger causality results
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import sys
from pathlib import Path

# ── Setup ──
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from config import ALL_PROCESS_VARS, VAR_LABELS, QUALITY_VARS, MANIPULATED_VARS, FAILURE_MODE_LABELS

st.set_page_config(page_title="Correlations", page_icon="🔗", layout="wide")
css_path = PROJECT_ROOT / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "generated"


@st.cache_data
def load_correlations():
    with open(MODELS_DIR / "correlation_db.json") as f:
        return json.load(f)


@st.cache_data
def load_episodes():
    return pd.read_parquet(DATA_DIR / "episodes.parquet")


@st.cache_resource
def load_classifier():
    import joblib
    return joblib.load(MODELS_DIR / "offspec_classifier.joblib"), \
           joblib.load(MODELS_DIR / "feature_columns.joblib")


try:
    corr_data = load_correlations()
    episodes_df = load_episodes()
    classifier, feature_cols = load_classifier()
    data_ok = True
except Exception as e:
    data_ok = False
    st.error(f"Failed to load data: {e}")

if not data_ok:
    st.stop()

# ── Header ──
st.markdown("""
<h1 style="color: #3498db; font-size: 1.6rem;">Correlation Discovery Engine</h1>
<p style="color: #667788; font-size: 0.85rem;">
    Analyzing relationships between process variables during simulated grade changes.
    Novel correlations highlight potential hidden dependencies not in the standard QCS control model.
    These are derived from synthetic telemetry and require validation on real mill data.
</p>
""", unsafe_allow_html=True)

st.markdown("---")

# ── Layout: Heatmap | Novel correlations ──
col_heat, col_novel = st.columns([2, 1])

with col_heat:
    st.markdown("#### Correlation Heatmap")

    # Build correlation matrix for grade-change data
    gc_data = episodes_df[episodes_df["grade_change_active"] == 1]
    vars_to_plot = [v for v in ALL_PROCESS_VARS if v in gc_data.columns]
    corr_matrix = gc_data[vars_to_plot].corr()

    # Pretty labels
    labels = [VAR_LABELS.get(v, v).split("(")[0].strip() for v in vars_to_plot]

    fig_heat = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=labels,
        y=labels,
        colorscale=[
            [0, "#ff4757"],    # Strong negative
            [0.25, "#ff6b7a"],
            [0.5, "#1a2332"],  # Zero
            [0.75, "#4fb4e8"],
            [1, "#3498db"],    # Strong positive
        ],
        zmin=-1, zmax=1,
        text=np.round(corr_matrix.values, 2),
        texttemplate="%{text:.2f}",
        textfont={"size": 9, "color": "#c0c8d0"},
        hovertemplate="<b>%{x}</b> vs <b>%{y}</b><br>Correlation: %{z:.3f}<extra></extra>",
        colorbar=dict(
            title=dict(text="r", font=dict(color="#8899aa")),
            tickfont=dict(color="#8899aa"),
        ),
    ))
    fig_heat.update_layout(
        height=450,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#8899aa", size=10),
        margin=dict(l=100, r=20, t=20, b=80),
        xaxis=dict(tickangle=45),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with col_novel:
    st.markdown("#### Novel Correlations Discovered")

    novel = corr_data.get("novel", [])
    known = corr_data.get("known", [])

    if novel:
        for i, corr in enumerate(novel[:8]):
            v1_label = VAR_LABELS.get(corr["var1"], corr["var1"]).split("(")[0].strip()
            v2_label = VAR_LABELS.get(corr["var2"], corr["var2"]).split("(")[0].strip()
            direction = "↑↑" if corr["direction"] == "positive" else "↑↓"

            st.markdown(f"""
            <div class="novel-badge">
                <div class="novel-pair">
                    🆕 {v1_label} {direction} {v2_label}
                </div>
                <div class="novel-detail">
                    r = {corr['correlation']:.3f} | {corr['direction']} |
                    Not in standard QCS loops
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No novel correlations found above threshold.")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("#### Known Correlations (Confirmed)")
    if known:
        for corr in known[:6]:
            v1_label = VAR_LABELS.get(corr["var1"], corr["var1"]).split("(")[0].strip()
            v2_label = VAR_LABELS.get(corr["var2"], corr["var2"]).split("(")[0].strip()
            st.markdown(
                f"✅ **{v1_label}** ↔ **{v2_label}** (r={corr['correlation']:.3f})"
            )

st.markdown("---")

# ── Global SHAP Feature Importance ──
st.markdown("#### Global Feature Importance (XGBoost)")

try:
    importances = classifier.feature_importances_
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=True).tail(15)

    imp_df["label"] = imp_df["feature"].apply(
        lambda x: x.replace("_", " ").title()[:35]
    )

    fig_imp = go.Figure(go.Bar(
        y=imp_df["label"],
        x=imp_df["importance"],
        orientation="h",
        marker_color="#ff6b35",
        text=imp_df["importance"].apply(lambda x: f"{x:.3f}"),
        textposition="outside",
        textfont=dict(size=10, color="#c0c8d0"),
    ))
    fig_imp.update_layout(
        height=400,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,35,50,0.3)",
        font=dict(color="#8899aa", size=10),
        margin=dict(l=200, r=60, t=10, b=30),
        xaxis_title="Feature Importance (Gain)",
        xaxis=dict(gridcolor="#1a2a3a"),
        yaxis=dict(gridcolor="#1a2a3a"),
    )
    st.plotly_chart(fig_imp, use_container_width=True)
except Exception as e:
    st.warning(f"Could not plot feature importance: {e}")

# ── Granger Causality Results ──
st.markdown("---")
granger = corr_data.get("granger", [])

if granger:
    st.markdown("#### Granger Causality (Time-Lagged Causal Relationships)")
    st.markdown(
        "<p style='color: #667788; font-size: 0.8rem;'>"
        "Tests whether lagged values of manipulated variables help predict quality variables. "
        "Significant results (p < 0.05) suggest causal influence with a time delay."
        "</p>",
        unsafe_allow_html=True,
    )

    granger_df = pd.DataFrame(granger)
    granger_df["cause_label"] = granger_df["cause"].map(
        lambda x: VAR_LABELS.get(x, x)
    )
    granger_df["effect_label"] = granger_df["effect"].map(
        lambda x: VAR_LABELS.get(x, x)
    )
    granger_df["lag_seconds"] = granger_df["best_lag"] * 10  # 10s sampling

    st.dataframe(
        granger_df[["cause_label", "effect_label", "best_lag", "lag_seconds", "p_value"]]
        .rename(columns={
            "cause_label": "Cause Variable",
            "effect_label": "Effect Variable",
            "best_lag": "Lag (steps)",
            "lag_seconds": "Lag (seconds)",
            "p_value": "p-value",
        }),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("No significant Granger causality relationships found.")

# ── Mutual Information ──
mi_data = corr_data.get("mutual_info", {})
if mi_data:
    st.markdown("---")
    st.markdown("#### Mutual Information (Non-Linear Dependencies)")

    mi_df = pd.DataFrame([
        {
            "pair": k.replace("|", " → "),
            "mi_score": v,
            "var1": k.split("|")[0],
            "var2": k.split("|")[1],
        }
        for k, v in mi_data.items()
    ]).sort_values("mi_score", ascending=False).head(12)

    mi_df["label"] = mi_df.apply(
        lambda r: f"{VAR_LABELS.get(r['var1'], r['var1']).split('(')[0].strip()} → "
                  f"{VAR_LABELS.get(r['var2'], r['var2']).split('(')[0].strip()}",
        axis=1,
    )

    fig_mi = go.Figure(go.Bar(
        x=mi_df["label"],
        y=mi_df["mi_score"],
        marker_color="#9b59b6",
        text=mi_df["mi_score"].apply(lambda x: f"{x:.3f}"),
        textposition="outside",
        textfont=dict(size=10, color="#c0c8d0"),
    ))
    fig_mi.update_layout(
        height=300,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,35,50,0.3)",
        font=dict(color="#8899aa", size=10),
        margin=dict(l=40, r=20, t=10, b=80),
        xaxis=dict(tickangle=45),
        yaxis_title="Mutual Information Score",
        yaxis=dict(gridcolor="#1a2a3a"),
    )
    st.plotly_chart(fig_mi, use_container_width=True)

# ── Stabilization Insights ──
st.markdown("---")
st.markdown("""
<h3 style="color: #ff6b35; font-size: 1.2rem;">Stabilization Time Analysis</h3>
<p style="color: #667788; font-size: 0.8rem;">
    Average time to reach steady state by failure mode.
    Based on synthetic historical episodes — requires real-mill validation.
</p>
""", unsafe_allow_html=True)

try:
    metadata = pd.read_parquet(DATA_DIR / "metadata.parquet")

    # Build stabilization summary by failure mode
    stab_data = metadata.copy()
    stab_data["failure_label"] = stab_data["failure_mode"].apply(
        lambda x: FAILURE_MODE_LABELS.get(x, str(x)) if x is not None else "Normal Operation"
    )

    stab_summary = (
        stab_data.groupby("failure_label")["stabilization_time_sec"]
        .agg(["mean", "count"])
        .reset_index()
        .sort_values("mean", ascending=True)
    )

    # Bar chart
    bar_colors = ["#00d4aa" if lbl == "Normal Operation" else "#ff6b35"
                  for lbl in stab_summary["failure_label"]]

    fig_stab = go.Figure(go.Bar(
        x=stab_summary["failure_label"],
        y=stab_summary["mean"],
        marker_color=bar_colors,
        text=stab_summary["mean"].apply(lambda x: f"{x:.0f}s"),
        textposition="outside",
        textfont=dict(size=11, color="#c0c8d0"),
    ))
    fig_stab.update_layout(
        height=320,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,35,50,0.3)",
        font=dict(color="#8899aa", size=10),
        margin=dict(l=40, r=20, t=10, b=80),
        xaxis=dict(tickangle=30),
        yaxis_title="Avg Stabilization Time (seconds)",
        yaxis=dict(gridcolor="#1a2a3a"),
    )
    st.plotly_chart(fig_stab, use_container_width=True)

    # Data-driven takeaway
    worst = stab_summary.iloc[-1]
    best = stab_summary.iloc[0]
    normal_row = stab_summary[stab_summary["failure_label"] == "Normal Operation"]
    normal_time = normal_row["mean"].values[0] if len(normal_row) > 0 else best["mean"]

    st.markdown(f"""
    <div style="display: flex; gap: 1rem; flex-wrap: wrap;">
        <div style="flex:1; min-width:250px; background:rgba(255,71,87,0.06); border:1px solid rgba(255,71,87,0.2);
                    border-left:4px solid #ff4757; border-radius:8px; padding:0.8rem 1rem;">
            <div style="color:#ff4757; font-weight:700; font-size:0.85rem;">
                Longest Stabilization
            </div>
            <div style="color:#e8e8e8; font-size:0.9rem; margin-top:0.2rem;">
                <strong>{worst['failure_label']}</strong> episodes average
                <strong>{worst['mean']:.0f}s</strong> to stabilize
                ({worst['mean']/normal_time:.1f}x vs normal).
            </div>
        </div>
        <div style="flex:1; min-width:250px; background:rgba(0,212,170,0.06); border:1px solid rgba(0,212,170,0.2);
                    border-left:4px solid #00d4aa; border-radius:8px; padding:0.8rem 1rem;">
            <div style="color:#00d4aa; font-weight:700; font-size:0.85rem;">
                Historical Reference
            </div>
            <div style="color:#e8e8e8; font-size:0.9rem; margin-top:0.2rem;">
                Fastest successful transitions (avg <strong>{normal_time:.0f}s</strong>)
                are used as the historical reference for stable setpoints.
            </div>
        </div>
    </div>
    <p style="color:#556677; font-size:0.7rem; margin-top:0.6rem; text-align:center;">
        All stabilization metrics are derived from synthetic historical episodes.
    </p>
    """, unsafe_allow_html=True)

except Exception as e:
    st.warning(f"Could not load stabilization data: {e}")

