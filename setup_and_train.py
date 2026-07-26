"""
One-shot setup script: Generate data → Engineer features → Train models → Save artifacts.

Run this once before starting the Streamlit dashboard:
    python setup_and_train.py

It will:
1. Generate 300 synthetic grade change episodes
2. Engineer 50+ features from raw time-series
3. Train XGBoost classifier (off-spec prediction) + regressor (deviation magnitude)
4. Compute SHAP TreeExplainer
5. Run correlation analysis (Pearson, Granger, mutual info)
6. Fit similarity engine
7. Save all artifacts to models/
"""

import os
import sys
import time
import json
import warnings

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# ── Project root ──
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    N_EPISODES, SUCCESS_RATE, RANDOM_SEED,
    OFFSPEC_THRESHOLD_PCT,
)
from data.synthetic_generator import GradeChangeSimulator
from data.feature_engineer import engineer_features, get_feature_columns


def main():
    print("=" * 65)
    print("  PAPER MAKING GRADE CHANGE INTELLIGENCE")
    print("  Setup & Training Pipeline")
    print("=" * 65)

    t0 = time.time()

    # Create output directories
    (PROJECT_ROOT / "data" / "generated").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)

    # ═══════════════════════════════════════════
    # STEP 1: Generate Synthetic Data
    # ═══════════════════════════════════════════
    print("\n[1/6] Generating synthetic grade change episodes...")
    sim = GradeChangeSimulator(seed=RANDOM_SEED)
    episodes_df, metadata_df = sim.generate_dataset(
        n_episodes=N_EPISODES, success_rate=SUCCESS_RATE
    )

    episodes_df.to_parquet(
        PROJECT_ROOT / "data" / "generated" / "episodes.parquet", index=False
    )
    metadata_df.to_parquet(
        PROJECT_ROOT / "data" / "generated" / "metadata.parquet", index=False
    )

    n_s = (metadata_df["outcome"] == "success").sum()
    n_f = (metadata_df["outcome"] == "failure").sum()
    print(f"  [OK] {len(metadata_df)} episodes ({n_s} success, {n_f} failure)")
    print(f"  [OK] {len(episodes_df):,} total datapoints")

    # ═══════════════════════════════════════════
    # STEP 2: Feature Engineering
    # ═══════════════════════════════════════════
    print("\n[2/6] Engineering features...")
    features_df = engineer_features(episodes_df)
    features_df.to_parquet(
        PROJECT_ROOT / "data" / "generated" / "features.parquet", index=False
    )

    feature_cols = get_feature_columns(features_df)
    print(f"  [OK] {len(feature_cols)} features engineered")
    print(f"  [OK] {len(features_df):,} feature rows saved")

    # ═══════════════════════════════════════════
    # STEP 3: Train XGBoost Models
    # ═══════════════════════════════════════════
    print("\n[3/6] Training prediction models...")
    import xgboost as xgb
    from sklearn.metrics import (
        recall_score, precision_score, f1_score,
        roc_auc_score, confusion_matrix,
        mean_squared_error, mean_absolute_error, r2_score,
    )

    # Filter to grade-change-active rows
    train_data = features_df[features_df["grade_change_active"] == 1].copy()
    train_data = train_data.dropna(subset=["will_go_offspec_5min", "max_bw_deviation_5min"])

    # Episode-based split (70/15/15)
    unique_eps = train_data["episode_id"].unique()
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(unique_eps)

    n_train = int(0.70 * len(unique_eps))
    n_val = int(0.15 * len(unique_eps))

    train_eps = unique_eps[:n_train]
    val_eps = unique_eps[n_train : n_train + n_val]
    test_eps = unique_eps[n_train + n_val :]

    m_train = train_data["episode_id"].isin(train_eps)
    m_val = train_data["episode_id"].isin(val_eps)
    m_test = train_data["episode_id"].isin(test_eps)

    X_train = train_data.loc[m_train, feature_cols].fillna(0)
    y_train_cls = train_data.loc[m_train, "will_go_offspec_5min"].astype(int)
    y_train_reg = train_data.loc[m_train, "max_bw_deviation_5min"]

    X_val = train_data.loc[m_val, feature_cols].fillna(0)
    y_val_cls = train_data.loc[m_val, "will_go_offspec_5min"].astype(int)
    y_val_reg = train_data.loc[m_val, "max_bw_deviation_5min"]

    X_test = train_data.loc[m_test, feature_cols].fillna(0)
    y_test_cls = train_data.loc[m_test, "will_go_offspec_5min"].astype(int)
    y_test_reg = train_data.loc[m_test, "max_bw_deviation_5min"]

    # ── Classifier ──
    pos_weight = (y_train_cls == 0).sum() / max((y_train_cls == 1).sum(), 1)

    classifier = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=min(pos_weight, 5.0),
        eval_metric="aucpr",
        early_stopping_rounds=20,
        random_state=RANDOM_SEED,
        use_label_encoder=False,
    )
    classifier.fit(
        X_train, y_train_cls,
        eval_set=[(X_val, y_val_cls)],
        verbose=False,
    )

    # ── Regressor ──
    regressor = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="rmse",
        early_stopping_rounds=20,
        random_state=RANDOM_SEED,
    )
    regressor.fit(
        X_train, y_train_reg,
        eval_set=[(X_val, y_val_reg)],
        verbose=False,
    )

    # ── Evaluate ──
    y_pred_cls = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)[:, 1]
    y_pred_reg = regressor.predict(X_test)

    recall = recall_score(y_test_cls, y_pred_cls, zero_division=0)
    precision = precision_score(y_test_cls, y_pred_cls, zero_division=0)
    f1 = f1_score(y_test_cls, y_pred_cls, zero_division=0)
    try:
        auc = roc_auc_score(y_test_cls, y_pred_proba)
    except ValueError:
        auc = 0.0
    cm = confusion_matrix(y_test_cls, y_pred_cls).tolist()

    rmse = float(np.sqrt(mean_squared_error(y_test_reg, y_pred_reg)))
    mae = float(mean_absolute_error(y_test_reg, y_pred_reg))
    r2 = float(r2_score(y_test_reg, y_pred_reg))

    print(f"  [OK] Off-Spec Classifier:")
    print(f"      Recall:    {recall:.3f}")
    print(f"      Precision: {precision:.3f}")
    print(f"      F1 Score:  {f1:.3f}")
    print(f"      AUC-ROC:   {auc:.3f}")
    print(f"  [OK] Deviation Regressor:")
    print(f"      RMSE: {rmse:.3f}%")
    print(f"      MAE:  {mae:.3f}%")
    print(f"      R²:   {r2:.3f}")

    # Save models + feature list
    joblib.dump(classifier, PROJECT_ROOT / "models" / "offspec_classifier.joblib")
    joblib.dump(regressor, PROJECT_ROOT / "models" / "deviation_regressor.joblib")
    joblib.dump(feature_cols, PROJECT_ROOT / "models" / "feature_columns.joblib")

    # ═══════════════════════════════════════════
    # STEP 4: SHAP Explainer
    # ═══════════════════════════════════════════
    print("\n[4/6] Computing SHAP explainer...")
    import shap

    # Note: shap.TreeExplainer without data= avoids XGBoost 3.x base_score parsing bug
    explainer = shap.TreeExplainer(classifier)
    joblib.dump(explainer, PROJECT_ROOT / "models" / "shap_explainer.joblib")
    print("  [OK] SHAP TreeExplainer saved")

    # ═══════════════════════════════════════════
    # STEP 5: Correlation Analysis
    # ═══════════════════════════════════════════
    print("\n[5/6] Running correlation analysis...")
    from engines.correlation_engine import compute_correlations

    corr_results = compute_correlations(episodes_df, metadata_df)
    with open(PROJECT_ROOT / "models" / "correlation_db.json", "w") as f:
        json.dump(corr_results, f, indent=2, default=str)
    print(f"  [OK] {len(corr_results.get('novel', []))} novel correlations discovered")

    # ═══════════════════════════════════════════
    # STEP 6: Similarity Engine
    # ═══════════════════════════════════════════
    print("\n[6/6] Fitting similarity engine...")
    from engines.similarity_engine import SimilarityEngine

    sim_engine = SimilarityEngine()
    sim_engine.fit(features_df, metadata_df)
    joblib.dump(sim_engine, PROJECT_ROOT / "models" / "similarity_engine.joblib")
    print("  [OK] Similarity engine fitted and saved")

    # ═══════════════════════════════════════════
    # Save Metrics Summary
    # ═══════════════════════════════════════════
    metrics = {
        "classifier": {
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "auc_roc": round(auc, 4),
            "confusion_matrix": cm,
        },
        "regressor": {
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "r2": round(r2, 4),
        },
        "dataset": {
            "n_episodes": int(len(metadata_df)),
            "n_success": int(n_s),
            "n_failure": int(n_f),
            "n_train_episodes": int(len(train_eps)),
            "n_val_episodes": int(len(val_eps)),
            "n_test_episodes": int(len(test_eps)),
            "n_features": len(feature_cols),
            "n_datapoints": int(len(features_df)),
            "offspec_threshold_pct": OFFSPEC_THRESHOLD_PCT,
        },
    }
    with open(PROJECT_ROOT / "models" / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ═══════════════════════════════════════════
    # Done
    # ═══════════════════════════════════════════
    elapsed = time.time() - t0
    print(f"\n{'=' * 65}")
    print(f"  [DONE] Setup complete in {elapsed:.1f}s")
    print(f"")
    print(f"  Artifacts saved:")
    for p in sorted((PROJECT_ROOT / "models").glob("*")):
        size_kb = p.stat().st_size / 1024
        print(f"    {p.name:.<40s} {size_kb:>8.1f} KB")
    print(f"")
    print(f"  Next: streamlit run app.py")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
