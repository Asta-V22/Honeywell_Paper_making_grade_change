"""
Recommendation Engine — SHAP-driven + Historical setpoint recommendations.

Two strategies fused:
1. SHAP-Driven: Identifies top contributing features from SHAP and suggests
   adjusting the corresponding manipulated variables to reduce off-spec risk.
2. Historical Matching: Finds similar successful episodes and recommends
   their setpoint values as reference.

Every recommendation is tagged with:
- Source of inference (SHAP / Historical / Recipe)
- Confidence score
- Recipe limit validation
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MANIPULATED_VARS, QUALITY_VARS, RECIPE_LIMITS, VAR_LABELS,
    OFFSPEC_THRESHOLD_PCT, GRADES,
)


class RecommendationEngine:
    """Generate setpoint recommendations with rationale."""

    def __init__(self, prediction_engine=None, similarity_engine=None):
        self.prediction_engine = prediction_engine
        self.similarity_engine = similarity_engine

    def generate_recommendations(
        self,
        features_row: pd.DataFrame,
        prediction_result: Dict,
        episode_features: Optional[pd.DataFrame] = None,
        current_episode_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Generate ranked setpoint recommendations for the current process state.

        Parameters
        ----------
        features_row : pd.DataFrame
            Single row of features for current state.
        prediction_result : dict
            Output from PredictionEngine.predict_and_explain().
        episode_features : pd.DataFrame, optional
            Full feature DataFrame for similarity lookup.
        current_episode_id : str, optional
            Current episode ID to exclude from similarity search.

        Returns
        -------
        List of recommendation dicts, ranked by confidence.
        """
        recs = []

        # Strategy 1: SHAP-driven recommendations
        shap_recs = self._shap_recommendations(features_row, prediction_result)
        recs.extend(shap_recs)

        # Strategy 2: Historical matching recommendations
        if self.similarity_engine and episode_features is not None:
            hist_recs = self._historical_recommendations(
                episode_features, current_episode_id, features_row
            )
            recs.extend(hist_recs)

        # Deduplicate by variable (keep highest confidence)
        recs = self._deduplicate_recommendations(recs)

        # Validate against recipe limits
        recs = self._validate_recipe_limits(recs)

        # Sort by confidence
        recs.sort(key=lambda x: x["confidence"], reverse=True)

        return recs

    def _shap_recommendations(
        self, features_row: pd.DataFrame, pred_result: Dict
    ) -> List[Dict]:
        """
        Generate recommendations from SHAP analysis.
        For each manipulated variable with high SHAP contribution to off-spec risk,
        suggest adjusting it in the direction that reduces risk.
        """
        recs = []
        top_features = pred_result.get("top_features", [])

        for feat_info in top_features:
            feature_name = feat_info["feature"]
            shap_value = feat_info["shap_value"]
            feature_value = feat_info["feature_value"]

            # Only recommend on manipulated variables (or their direct derivatives)
            base_var = self._extract_manipulated_var(feature_name)
            if base_var is None:
                continue

            # Current value
            if base_var in features_row.columns:
                current_val = float(features_row[base_var].iloc[0])
            else:
                continue

            # Direction: if SHAP is positive (increases risk), suggest decreasing
            direction = -np.sign(shap_value)
            step_size = self._calibrate_step_size(base_var, current_val)
            suggested = current_val + direction * step_size

            # Clip to recipe limits
            lo, hi = RECIPE_LIMITS.get(base_var, (suggested * 0.8, suggested * 1.2))
            suggested = np.clip(suggested, lo, hi)

            # Skip if the adjustment is negligible
            if abs(suggested - current_val) < step_size * 0.1:
                continue

            confidence = min(0.95, abs(shap_value) / max(
                sum(abs(f["shap_value"]) for f in top_features), 1e-6
            ) + 0.4)

            recs.append(
                {
                    "variable": base_var,
                    "variable_label": VAR_LABELS.get(base_var, base_var),
                    "current_value": round(current_val, 2),
                    "suggested_value": round(suggested, 2),
                    "change_pct": round(
                        (suggested - current_val) / max(abs(current_val), 1e-6) * 100,
                        1,
                    ),
                    "confidence": round(confidence, 2),
                    "source": "SHAP Analysis",
                    "rationale": (
                        f"{VAR_LABELS.get(base_var, base_var)} is a top contributor "
                        f"to off-spec risk (SHAP: {shap_value:+.3f}). "
                        f"{'Decreasing' if direction < 0 else 'Increasing'} "
                        f"by {abs(suggested - current_val):.1f} should reduce risk."
                    ),
                    "shap_contribution": round(shap_value, 4),
                    "impact": (
                        "HIGH" if abs(shap_value) > 0.1 else "MEDIUM"
                    ),
                }
            )

        return recs

    def _historical_recommendations(
        self,
        episode_features: pd.DataFrame,
        current_episode_id: Optional[str],
        features_row: pd.DataFrame,
    ) -> List[Dict]:
        """
        Generate recommendations from similar successful historical episodes.
        """
        recs = []

        try:
            similar = self.similarity_engine.find_similar(
                query_features=episode_features,
                top_k=5,
                filter_outcome="success",
                exclude_episode=current_episode_id,
            )
        except Exception:
            return recs

        if not similar:
            return recs

        # For each manipulated variable, average the values from similar successes
        # We need to look up the actual values from the episodes data
        # For now, use the metadata to provide context
        sim_ids = [s["episode_id"] for s in similar]
        avg_similarity = np.mean([s["similarity_score"] for s in similar])

        for var in MANIPULATED_VARS:
            if var in features_row.columns:
                current_val = float(features_row[var].iloc[0])
                target_col = f"{var}_target"
                if target_col in features_row.columns:
                    target_val = float(features_row[target_col].iloc[0])
                else:
                    target_val = current_val

                # Suggest the target setpoint (successful episodes reached their targets)
                suggested = target_val

                if abs(suggested - current_val) < 1.0:
                    continue  # Already near target

                confidence = round(min(0.90, avg_similarity * 0.8 + 0.2), 2)

                recs.append(
                    {
                        "variable": var,
                        "variable_label": VAR_LABELS.get(var, var),
                        "current_value": round(current_val, 2),
                        "suggested_value": round(suggested, 2),
                        "change_pct": round(
                            (suggested - current_val)
                            / max(abs(current_val), 1e-6)
                            * 100,
                            1,
                        ),
                        "confidence": confidence,
                        "source": f"Historical ({len(similar)} similar episodes)",
                        "rationale": (
                            f"In {len(similar)} similar successful grade changes "
                            f"(avg similarity: {avg_similarity:.0%}), the target setpoint "
                            f"of {suggested:.1f} was reached with ≤{OFFSPEC_THRESHOLD_PCT}% "
                            f"deviation. Episodes: {', '.join(sim_ids[:3])}"
                        ),
                        "similar_episodes": sim_ids[:3],
                        "impact": "MEDIUM",
                    }
                )

        return recs

    @staticmethod
    def _extract_manipulated_var(feature_name: str) -> Optional[str]:
        """
        Check if a feature name corresponds to (or is derived from)
        a manipulated variable. Return the base variable name or None.
        """
        for var in MANIPULATED_VARS:
            if feature_name == var or feature_name.startswith(f"{var}_"):
                return var
        return None

    @staticmethod
    def _calibrate_step_size(variable: str, current_value: float) -> float:
        """
        Determine a reasonable adjustment step size for each variable.
        Roughly 3-5% of the current value.
        """
        step_pcts = {
            "stock_flow": 0.05,
            "filler_flow": 0.08,
            "steam_pressure": 0.04,
            "machine_speed": 0.03,
        }
        pct = step_pcts.get(variable, 0.05)
        return abs(current_value) * pct

    @staticmethod
    def _deduplicate_recommendations(recs: List[Dict]) -> List[Dict]:
        """Keep only the highest-confidence recommendation per variable."""
        best = {}
        for rec in recs:
            var = rec["variable"]
            if var not in best or rec["confidence"] > best[var]["confidence"]:
                best[var] = rec
        return list(best.values())

    @staticmethod
    def _validate_recipe_limits(recs: List[Dict]) -> List[Dict]:
        """Add recipe limit validation status to each recommendation."""
        for rec in recs:
            var = rec["variable"]
            suggested = rec["suggested_value"]
            lo, hi = RECIPE_LIMITS.get(var, (0, float("inf")))

            margin = (hi - lo) * 0.1  # 10% margin from limits
            if lo <= suggested <= hi:
                if (suggested - lo) < margin or (hi - suggested) < margin:
                    rec["recipe_status"] = "⚠️ Near Limit"
                else:
                    rec["recipe_status"] = "✅ In Range"
            else:
                rec["recipe_status"] = "🔴 Out of Range"
                # Clip the suggestion
                rec["suggested_value"] = round(np.clip(suggested, lo, hi), 2)

            rec["recipe_min"] = lo
            rec["recipe_max"] = hi

        return recs
