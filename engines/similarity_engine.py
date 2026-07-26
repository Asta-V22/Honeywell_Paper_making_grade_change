"""
Similarity Engine — Historical episode matching.

Finds the most similar past grade change episodes using cosine similarity
on aggregated feature vectors. Used to:
- Retrieve similar successful episodes for setpoint recommendations
- Compare current transition against historical outcomes
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ALL_PROCESS_VARS, MANIPULATED_VARS, QUALITY_VARS


class SimilarityEngine:
    """Find historically similar grade change episodes."""

    def __init__(self):
        self.episode_vectors = None
        self.episode_ids = None
        self.episode_metadata = None
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(
        self,
        features_df: pd.DataFrame,
        metadata_df: pd.DataFrame,
    ):
        """
        Build the similarity index from historical episodes.

        Each episode is represented by an aggregated feature vector:
        mean, std, min, max, and final value of key process variables.
        """
        vectors = []
        ids = []

        for episode_id, group in features_df.groupby("episode_id"):
            # Only use grade-change-active portion
            gc = group[group["grade_change_active"] == 1]
            if len(gc) == 0:
                gc = group

            vec = self._vectorize_episode(gc)
            vectors.append(vec)
            ids.append(episode_id)

        self.episode_vectors = np.array(vectors)
        self.episode_ids = np.array(ids)
        self.episode_metadata = metadata_df.set_index("episode_id")

        # Normalize for cosine similarity
        self.episode_vectors = self.scaler.fit_transform(self.episode_vectors)
        # Replace NaN with 0 after scaling
        self.episode_vectors = np.nan_to_num(self.episode_vectors, nan=0.0)
        self._fitted = True

    def find_similar(
        self,
        query_features: pd.DataFrame,
        top_k: int = 5,
        filter_outcome: Optional[str] = None,
        exclude_episode: Optional[str] = None,
    ) -> List[Dict]:
        """
        Find top-K most similar historical episodes to a query.

        Parameters
        ----------
        query_features : pd.DataFrame
            Feature data for the query episode (during grade change).
        top_k : int
            Number of similar episodes to return.
        filter_outcome : str, optional
            Filter by outcome ("success" or "failure").
        exclude_episode : str, optional
            Episode ID to exclude (e.g., the query itself).

        Returns
        -------
        List of dicts with episode_id, similarity_score, outcome, metadata.
        """
        if not self._fitted:
            raise RuntimeError("Must call fit() before find_similar()")

        gc = query_features[query_features["grade_change_active"] == 1]
        if len(gc) == 0:
            gc = query_features

        query_vec = self._vectorize_episode(gc).reshape(1, -1)
        query_vec = self.scaler.transform(query_vec)
        query_vec = np.nan_to_num(query_vec, nan=0.0)

        # Cosine similarity against all stored episodes
        sims = cosine_similarity(query_vec, self.episode_vectors)[0]

        # Build candidate list
        candidates = []
        for i, (eid, score) in enumerate(zip(self.episode_ids, sims)):
            if exclude_episode and eid == exclude_episode:
                continue
            if eid in self.episode_metadata.index:
                meta = self.episode_metadata.loc[eid]
                outcome = meta.get("outcome", "unknown")
                if filter_outcome and outcome != filter_outcome:
                    continue
                candidates.append(
                    {
                        "episode_id": eid,
                        "similarity_score": round(float(score), 4),
                        "outcome": outcome,
                        "source_grade": meta.get("source_grade", ""),
                        "target_grade": meta.get("target_grade", ""),
                        "max_bw_deviation_pct": meta.get("max_bw_deviation_pct", 0),
                        "stabilization_time_sec": meta.get(
                            "stabilization_time_sec", 0
                        ),
                        "failure_mode": meta.get("failure_mode", None),
                    }
                )

        # Sort by similarity (highest first)
        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
        return candidates[:top_k]

    def _vectorize_episode(self, gc_data: pd.DataFrame) -> np.ndarray:
        """
        Create a fixed-length feature vector from variable-length episode data.

        Statistics computed per variable: mean, std, min, max, last_value, range.
        """
        features = []

        for var in ALL_PROCESS_VARS:
            if var not in gc_data.columns:
                features.extend([0.0] * 6)
                continue

            vals = gc_data[var].values
            features.extend(
                [
                    np.nanmean(vals),
                    np.nanstd(vals),
                    np.nanmin(vals),
                    np.nanmax(vals),
                    vals[-1] if len(vals) > 0 else 0.0,
                    np.nanmax(vals) - np.nanmin(vals),  # range
                ]
            )

        # Add rate-of-change statistics for key variables
        for var in MANIPULATED_VARS:
            roc_col = f"{var}_roc"
            if roc_col in gc_data.columns:
                roc = gc_data[roc_col].values
                features.extend(
                    [np.nanmean(roc), np.nanstd(roc), np.nanmax(np.abs(roc))]
                )
            else:
                features.extend([0.0, 0.0, 0.0])

        return np.array(features, dtype=np.float64)
