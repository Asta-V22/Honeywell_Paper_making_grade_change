"""
Correlation Discovery Engine.

Discovers relationships between process variables during grade changes:
- Pearson correlation matrix
- Granger causality tests (time-lagged causal relationships)
- Mutual information (non-linear dependencies)
- Novel correlation detection (compare discovered vs. known control loops)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import sys
import os
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_PROCESS_VARS, KNOWN_CORRELATIONS, MANIPULATED_VARS, QUALITY_VARS


def compute_correlations(
    episodes_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
) -> Dict:
    """
    Run full correlation analysis on episode data.

    Returns
    -------
    dict with keys:
        - pearson_matrix: dict of {(var1,var2): correlation}
        - novel: list of novel correlations not in known control loops
        - known: list of confirmed known correlations
        - granger: list of significant Granger causality results
        - mutual_info: dict of {(var1,var2): MI score}
    """
    # Use only grade-change-active portions of data
    gc_data = episodes_df[episodes_df["grade_change_active"] == 1].copy()

    results = {}

    # 1. Pearson correlation matrix
    print("    Computing Pearson correlations...")
    pearson = _compute_pearson(gc_data)
    results["pearson_matrix"] = pearson

    # 2. Classify as known vs. novel
    known, novel = _classify_correlations(pearson)
    results["known"] = known
    results["novel"] = novel
    print(f"    Found {len(novel)} novel correlations, {len(known)} known")

    # 3. Granger causality (simplified — catch errors gracefully)
    print("    Computing Granger causality...")
    granger = _compute_granger(gc_data)
    results["granger"] = granger
    print(f"    Found {len(granger)} significant Granger relationships")

    # 4. Mutual information
    print("    Computing mutual information...")
    mi = _compute_mutual_info(gc_data)
    results["mutual_info"] = mi

    return results


def _compute_pearson(gc_data: pd.DataFrame) -> Dict:
    """Compute pairwise Pearson correlations during grade changes."""
    # Aggregate per-episode correlations for robustness
    vars_to_use = [v for v in ALL_PROCESS_VARS if v in gc_data.columns]
    corr_matrix = gc_data[vars_to_use].corr(method="pearson")

    result = {}
    for i, v1 in enumerate(vars_to_use):
        for j, v2 in enumerate(vars_to_use):
            if i < j:
                r = corr_matrix.loc[v1, v2]
                if not np.isnan(r):
                    result[f"{v1}|{v2}"] = round(float(r), 4)

    return result


def _classify_correlations(
    pearson: Dict, threshold: float = 0.3
) -> Tuple[List[Dict], List[Dict]]:
    """
    Classify correlations as known (in KNOWN_CORRELATIONS) or novel.
    Only include correlations with |r| > threshold.
    """
    known = []
    novel = []

    for key, r in pearson.items():
        v1, v2 = key.split("|")
        if abs(r) < threshold:
            continue

        pair = (v1, v2)
        pair_rev = (v2, v1)

        entry = {
            "var1": v1,
            "var2": v2,
            "correlation": r,
            "abs_correlation": abs(r),
            "direction": "positive" if r > 0 else "negative",
        }

        if pair in KNOWN_CORRELATIONS or pair_rev in KNOWN_CORRELATIONS:
            entry["type"] = "known"
            known.append(entry)
        else:
            entry["type"] = "novel"
            novel.append(entry)

    # Sort novel by strength (strongest first)
    novel.sort(key=lambda x: x["abs_correlation"], reverse=True)
    known.sort(key=lambda x: x["abs_correlation"], reverse=True)

    return known, novel


def _compute_granger(gc_data: pd.DataFrame, max_lag: int = 5) -> List[Dict]:
    """
    Simplified Granger causality: test if lagged values of X help predict Y.
    Only tests manipulated → quality variable pairs.
    """
    results = []

    try:
        from statsmodels.tsa.stattools import grangercausalitytests
    except ImportError:
        warnings.warn("statsmodels not available — skipping Granger causality")
        return results

    # Test each manipulated → quality pair
    for mvar in MANIPULATED_VARS:
        for qvar in QUALITY_VARS:
            if mvar not in gc_data.columns or qvar not in gc_data.columns:
                continue

            try:
                # Use first 5000 rows (subsample for speed)
                subset = gc_data[[qvar, mvar]].dropna().head(5000)
                if len(subset) < max_lag * 10:
                    continue

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    test_result = grangercausalitytests(
                        subset, maxlag=max_lag, verbose=False
                    )

                # Find best lag (lowest p-value)
                best_lag = None
                best_p = 1.0
                for lag in range(1, max_lag + 1):
                    p_val = test_result[lag][0]["ssr_ftest"][1]
                    if p_val < best_p:
                        best_p = p_val
                        best_lag = lag

                if best_p < 0.05:  # Significant at 5%
                    results.append(
                        {
                            "cause": mvar,
                            "effect": qvar,
                            "best_lag": best_lag,
                            "p_value": round(best_p, 6),
                            "significant": True,
                        }
                    )
            except Exception:
                continue  # Skip problematic pairs silently

    return results


def _compute_mutual_info(gc_data: pd.DataFrame) -> Dict:
    """Compute pairwise mutual information (non-linear dependencies)."""
    try:
        from sklearn.feature_selection import mutual_info_regression
    except ImportError:
        return {}

    vars_to_use = [v for v in ALL_PROCESS_VARS if v in gc_data.columns]
    subset = gc_data[vars_to_use].dropna().head(5000)

    if len(subset) < 100:
        return {}

    result = {}
    for target_var in QUALITY_VARS:
        if target_var not in subset.columns:
            continue
        y = subset[target_var].values
        X = subset[[v for v in vars_to_use if v != target_var]].values
        feature_names = [v for v in vars_to_use if v != target_var]

        try:
            mi_scores = mutual_info_regression(
                X, y, random_state=42, n_neighbors=5
            )
            for fname, score in zip(feature_names, mi_scores):
                key = f"{fname}|{target_var}"
                result[key] = round(float(score), 4)
        except Exception:
            continue

    return result
