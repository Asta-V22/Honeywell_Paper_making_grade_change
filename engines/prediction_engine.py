"""
Prediction Engine — XGBoost classifier + regressor + SHAP wrapper.

Provides a unified interface for:
- Loading trained models
- Predicting off-spec risk (classification)
- Predicting deviation magnitude (regression)
- Generating SHAP explanations for any prediction
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Tuple, Optional

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import OFFSPEC_THRESHOLD_PCT


class PredictionEngine:
    """
    Wraps trained XGBoost models and SHAP explainer for prediction + explainability.
    """

    def __init__(self, models_dir: Optional[str] = None):
        if models_dir is None:
            models_dir = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                "models",
            )
        self.models_dir = Path(models_dir)

        self.classifier = None
        self.regressor = None
        self.explainer = None
        self.feature_columns = None
        self._loaded = False

    def load(self):
        """Load all trained artifacts from disk."""
        self.classifier = joblib.load(self.models_dir / "offspec_classifier.joblib")
        self.regressor = joblib.load(self.models_dir / "deviation_regressor.joblib")
        self.explainer = joblib.load(self.models_dir / "shap_explainer.joblib")
        self.feature_columns = joblib.load(self.models_dir / "feature_columns.joblib")
        self._loaded = True

    def predict(self, features_row: pd.DataFrame) -> Dict:
        """
        Run full prediction pipeline on one or more feature rows.

        Parameters
        ----------
        features_row : pd.DataFrame
            One or more rows with all feature columns.

        Returns
        -------
        dict with keys:
            - offspec_probability: float (0-1)
            - predicted_max_deviation: float (%)
            - risk_level: str ("LOW" / "MEDIUM" / "HIGH" / "CRITICAL")
            - is_offspec_predicted: bool
        """
        if not self._loaded:
            self.load()

        X = features_row[self.feature_columns].fillna(0)

        # Classification: probability of going off-spec
        proba = self.classifier.predict_proba(X)[:, 1]

        # Regression: predicted max deviation
        pred_dev = self.regressor.predict(X)

        # Risk level
        risk_levels = []
        for p in proba:
            if p < 0.3:
                risk_levels.append("LOW")
            elif p < 0.6:
                risk_levels.append("MEDIUM")
            elif p < 0.8:
                risk_levels.append("HIGH")
            else:
                risk_levels.append("CRITICAL")

        return {
            "offspec_probability": proba,
            "predicted_max_deviation": pred_dev,
            "risk_level": risk_levels,
            "is_offspec_predicted": proba > 0.5,
        }

    def explain(self, features_row: pd.DataFrame, top_n: int = 10) -> Dict:
        """
        Generate SHAP explanation for a single prediction.

        Parameters
        ----------
        features_row : pd.DataFrame
            Single row of features.
        top_n : int
            Number of top features to return.

        Returns
        -------
        dict with keys:
            - shap_values: array of SHAP values
            - top_features: list of (feature_name, shap_value) tuples
            - base_value: float (expected model output)
            - feature_values: dict of actual feature values
        """
        if not self._loaded:
            self.load()

        X = features_row[self.feature_columns].fillna(0)

        # For single row
        if len(X) > 1:
            X = X.iloc[[0]]

        shap_values = self.explainer.shap_values(X)

        # Handle different SHAP output formats
        if isinstance(shap_values, list):
            # Binary classification: take class 1
            sv = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
        elif len(shap_values.shape) == 3:
            sv = shap_values[0, :, 1]
        else:
            sv = shap_values[0]

        # Get base value
        if hasattr(self.explainer, "expected_value"):
            base = self.explainer.expected_value
            if isinstance(base, (list, np.ndarray)):
                base = base[1] if len(base) > 1 else base[0]
        else:
            base = 0.0

        # Top features by absolute SHAP value
        indices = np.argsort(np.abs(sv))[::-1][:top_n]
        top_features = [
            {
                "feature": self.feature_columns[i],
                "shap_value": round(float(sv[i]), 4),
                "feature_value": round(float(X.iloc[0, i]), 4),
            }
            for i in indices
        ]

        return {
            "shap_values": sv,
            "top_features": top_features,
            "base_value": float(base),
            "feature_names": self.feature_columns,
            "feature_values": X.iloc[0].to_dict(),
        }

    def predict_and_explain(
        self, features_row: pd.DataFrame, top_n: int = 10
    ) -> Dict:
        """Convenience: run predict + explain in one call."""
        pred = self.predict(features_row)
        expl = self.explain(features_row, top_n=top_n)

        return {
            "offspec_probability": float(pred["offspec_probability"][0]),
            "predicted_max_deviation": float(pred["predicted_max_deviation"][0]),
            "risk_level": pred["risk_level"][0],
            "is_offspec_predicted": bool(pred["is_offspec_predicted"][0]),
            "shap_values": expl["shap_values"],
            "top_features": expl["top_features"],
            "base_value": expl["base_value"],
            "feature_names": expl["feature_names"],
            "feature_values": expl["feature_values"],
        }
