"""
Feature engineering pipeline for grade change episodes.

Transforms raw time-series process data into ML-ready features:
- Deviation from target setpoints (8 vars)
- Rate of change / first derivatives (8 vars)
- Rolling mean & std over 60-second window (16 vars)
- Rolling max deviation (8 vars)
- Interaction features (4)
- Context features (5)
- Recipe headroom (4)
- Target labels for supervised learning

Total: ~53 features per datapoint.
"""

import numpy as np
import pandas as pd
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MANIPULATED_VARS, QUALITY_VARS, ALL_PROCESS_VARS,
    ROLLING_WINDOW_STEPS, OFFSPEC_THRESHOLD_PCT,
    PREDICTION_HORIZON_STEPS, SAMPLING_INTERVAL_SEC,
    RECIPE_LIMITS,
)


def engineer_features(episodes_df: pd.DataFrame) -> pd.DataFrame:
    """
    Transform raw episode data into ML features.

    Parameters
    ----------
    episodes_df : pd.DataFrame
        Raw time-series data with columns for all process variables,
        targets, sources, and episode IDs.

    Returns
    -------
    pd.DataFrame
        Feature matrix with target labels for supervised learning.
    """
    result_dfs = []

    for episode_id, group in episodes_df.groupby("episode_id"):
        group = group.sort_values("time_seconds").copy()
        features = _compute_features_for_episode(group)
        result_dfs.append(features)

    result = pd.concat(result_dfs, ignore_index=True)

    # Add supervised learning targets
    result = _add_targets(result, episodes_df)

    return result


def _compute_features_for_episode(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all features for a single episode."""
    n = len(df)
    features = pd.DataFrame()

    # ── Identity & context columns ──
    features["episode_id"] = df["episode_id"].values
    features["time_seconds"] = df["time_seconds"].values
    features["grade_change_active"] = df["grade_change_active"].values

    # ── 1. Raw process values (8) ──
    for var in ALL_PROCESS_VARS:
        features[var] = df[var].values

    # ── 2. Deviation from target setpoint (16: abs + pct) ──
    for var in ALL_PROCESS_VARS:
        target_col = f"{var}_target"
        if target_col in df.columns:
            target_vals = df[target_col].values
            features[f"{var}_deviation"] = df[var].values - target_vals
            features[f"{var}_deviation_pct"] = np.where(
                np.abs(target_vals) > 1e-6,
                (df[var].values - target_vals) / target_vals * 100,
                0.0,
            )

    # ── 3. Rate of change — first derivative (8) ──
    for var in ALL_PROCESS_VARS:
        values = df[var].values
        roc = np.gradient(values, SAMPLING_INTERVAL_SEC)
        features[f"{var}_roc"] = roc

    # ── 4. Rolling statistics — 60-second window (24) ──
    window = ROLLING_WINDOW_STEPS
    for var in ALL_PROCESS_VARS:
        series = pd.Series(df[var].values)
        features[f"{var}_rolling_mean"] = (
            series.rolling(window, min_periods=1).mean().values
        )
        features[f"{var}_rolling_std"] = (
            series.rolling(window, min_periods=1).std().fillna(0).values
        )
        # Rolling max absolute deviation from target
        target_col = f"{var}_target"
        if target_col in df.columns:
            dev = np.abs(df[var].values - df[target_col].values)
            features[f"{var}_rolling_max_dev"] = (
                pd.Series(dev).rolling(window, min_periods=1).max().values
            )

    # ── 5. Interaction features (4) ──
    features["sf_ms_ratio"] = (
        df["stock_flow"].values / np.maximum(df["machine_speed"].values, 1.0)
    )
    features["ff_sf_ratio"] = (
        df["filler_flow"].values / np.maximum(df["stock_flow"].values, 1.0)
    )
    features["steam_speed_product"] = (
        df["steam_pressure"].values * df["machine_speed"].values / 1e5
    )
    # Cross-quality risk: BW deviation × moisture deviation
    bw_dev = features.get("basis_weight_deviation_pct")
    m_dev = features.get("moisture_deviation_pct")
    if bw_dev is not None and m_dev is not None:
        features["bw_moisture_interaction"] = bw_dev.values * m_dev.values
    else:
        features["bw_moisture_interaction"] = 0.0

    # ── 6. Context features (5) ──
    gc_active = df["grade_change_active"].values
    gc_indices = np.where(gc_active == 1)[0]
    gc_start_time = (
        df["time_seconds"].values[gc_indices[0]] if len(gc_indices) > 0 else 9999
    )

    features["time_since_gc"] = np.maximum(
        0, df["time_seconds"].values - gc_start_time
    )

    # Ramp progress (how far through the grade change)
    source_bw = df["basis_weight_source"].values[0]
    target_bw = df["basis_weight_target"].values[0]
    bw_delta = target_bw - source_bw
    if abs(bw_delta) > 0.1:
        features["bw_ramp_progress"] = np.clip(
            (df["basis_weight"].values - source_bw) / bw_delta, -0.2, 1.2
        )
    else:
        features["bw_ramp_progress"] = 1.0

    features["grade_delta_bw"] = abs(bw_delta)

    # Total percentage change magnitude across all manipulated vars
    total_change = 0.0
    for var in MANIPULATED_VARS:
        src = df[f"{var}_source"].values[0]
        tgt = df[f"{var}_target"].values[0]
        if abs(src) > 1e-6:
            total_change += abs((tgt - src) / src) * 100
    features["total_manip_change_pct"] = total_change

    # ── 7. Recipe headroom (4) ──
    for var in MANIPULATED_VARS:
        lo, hi = RECIPE_LIMITS[var]
        dist_lo = df[var].values - lo
        dist_hi = hi - df[var].values
        features[f"{var}_recipe_headroom"] = np.minimum(dist_lo, dist_hi)

    return features


def _add_targets(
    features_df: pd.DataFrame, episodes_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Add supervised learning target columns:

    - will_go_offspec_5min : binary
        Will Basis Weight deviate > threshold from its *expected trajectory*
        within the next 5 minutes (strictly future, excludes current step)?

    - max_bw_deviation_5min : float
        Maximum % deviation from expected trajectory in the next 5 minutes.

    Expected trajectory logic:
    - During the ramp: deviation is measured against the S-curve interpolation
      between source and target BW (process lag makes the actual value trail,
      which is normal and should not count as off-spec).
    - Post-ramp: deviation is measured against the final target BW.
    """
    result = features_df.copy()
    result["will_go_offspec_5min"] = 0
    result["max_bw_deviation_5min"] = 0.0

    for episode_id, group in episodes_df.groupby("episode_id"):
        mask = result["episode_id"] == episode_id
        n_rows = mask.sum()

        sorted_group = group.sort_values("time_seconds")
        bw = sorted_group["basis_weight"].values
        bw_target_final = sorted_group["basis_weight_target"].values
        bw_source = sorted_group["basis_weight_source"].values
        times = sorted_group["time_seconds"].values
        gc_active = sorted_group["grade_change_active"].values

        # Estimate ramp timing from the data:
        # gc_start = first time gc_active == 1
        # Ramp progress is approximated by how far manipulated vars have moved.
        # For label computation, we use a conservative approach:
        # only measure deviation against final target in the post-ramp
        # settling region (last 40% of the episode after gc starts).
        gc_indices = np.where(gc_active == 1)[0]
        if len(gc_indices) > 0:
            gc_start_idx = gc_indices[0]
            gc_duration = len(gc_indices)
            # Post-ramp starts at ~60% of the grade-change duration
            ramp_end_idx = gc_start_idx + int(gc_duration * 0.6)
        else:
            gc_start_idx = 0
            ramp_end_idx = 0

        # Compute ramp-aware deviation at each timestep
        bw_dev_pct = np.zeros(n_rows)
        for j in range(n_rows):
            if j < ramp_end_idx:
                # During ramp: compute expected BW via linear interpolation
                # between source and target based on ramp progress
                if gc_start_idx < ramp_end_idx and j >= gc_start_idx:
                    progress = (j - gc_start_idx) / (ramp_end_idx - gc_start_idx)
                    expected_bw = bw_source[j] + progress * (bw_target_final[j] - bw_source[j])
                else:
                    expected_bw = bw_source[j]  # Before GC starts
                denom = max(abs(expected_bw), 1e-6)
                bw_dev_pct[j] = abs(bw[j] - expected_bw) / denom * 100
            else:
                # Post-ramp: deviation against final target
                denom = max(abs(bw_target_final[j]), 1e-6)
                bw_dev_pct[j] = abs(bw[j] - bw_target_final[j]) / denom * 100

        horizon = PREDICTION_HORIZON_STEPS
        offspec = np.zeros(n_rows, dtype=int)
        max_dev = np.zeros(n_rows)

        for i in range(n_rows):
            # Strictly future: start at i+1 (exclude current observation)
            start = i + 1
            end = min(i + 1 + horizon, n_rows)
            if start < end:
                future = bw_dev_pct[start:end]
                md = future.max()
            else:
                md = 0.0
            max_dev[i] = md
            offspec[i] = 1 if md > OFFSPEC_THRESHOLD_PCT else 0

        result.loc[mask, "will_go_offspec_5min"] = offspec
        result.loc[mask, "max_bw_deviation_5min"] = max_dev

    return result


def get_feature_columns(features_df: pd.DataFrame) -> list:
    """
    Return the list of feature column names (excludes IDs, targets, metadata).
    """
    exclude_suffixes = ("_target", "_source")
    exclude_exact = {
        "episode_id",
        "time_seconds",
        "grade_change_active",
        "will_go_offspec_5min",
        "max_bw_deviation_5min",
    }

    return [
        c
        for c in features_df.columns
        if c not in exclude_exact and not any(c.endswith(s) for s in exclude_suffixes)
    ]


# ─────────────── CLI entry point ───────────────
if __name__ == "__main__":
    import pyarrow.parquet as pq

    print("Loading episodes...")
    episodes_df = pd.read_parquet(
        os.path.join(os.path.dirname(__file__), "generated", "episodes.parquet")
    )
    print(f"  Loaded {len(episodes_df):,} rows")

    print("Engineering features...")
    features_df = engineer_features(episodes_df)
    feature_cols = get_feature_columns(features_df)

    print(f"  {len(feature_cols)} features created")
    print(f"  {len(features_df):,} total rows")
    print(f"\nFeature columns:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i:2d}. {col}")
