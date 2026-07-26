"""
Physics-based synthetic grade change episode generator.

Simulates paper making process dynamics during grade transitions using:
- First-order lag response for manipulated variables (stock flow, filler flow, etc.)
- Progress-based quality variable computation (basis weight, moisture, etc.)
- Six realistic failure modes (aggressive ramp, steam drop, oscillation, etc.)

Generates labeled episodes (success/failure) with full time-series and metadata.
"""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Tuple, List
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    GRADES, MANIPULATED_VARS, QUALITY_VARS, ALL_PROCESS_VARS,
    TIME_CONSTANTS, NOISE_STD_FRACTION, QUALITY_DRIVERS,
    FAILURE_MODES, RECIPE_LIMITS, N_EPISODES, SUCCESS_RATE,
    SAMPLING_INTERVAL_SEC, EPISODE_DURATION_SEC, N_STEPS,
    OFFSPEC_THRESHOLD_PCT, RANDOM_SEED
)


class GradeChangeSimulator:
    """Generates synthetic grade change episodes with realistic process dynamics."""

    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = np.random.RandomState(seed)
        self.grades = GRADES
        self.grade_names = list(GRADES.keys())
        self.dt = SAMPLING_INTERVAL_SEC
        self.n_steps = N_STEPS

    # ──────────────── Public API ────────────────

    def generate_dataset(
        self,
        n_episodes: int = N_EPISODES,
        success_rate: float = SUCCESS_RATE,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate complete dataset of grade change episodes.

        Returns
        -------
        episodes_df : pd.DataFrame
            One row per timestep per episode (n_episodes × n_steps rows).
        metadata_df : pd.DataFrame
            One row per episode with summary metrics.
        """
        all_episodes: List[pd.DataFrame] = []
        all_metadata: List[Dict] = []

        n_success = int(n_episodes * success_rate)
        n_failure = n_episodes - n_success

        # Success episodes (no failure mode injected)
        for i in range(n_success):
            source, target = self._pick_grade_pair()
            ep_df, meta = self._simulate_episode(
                episode_id=f"EP_{i:04d}",
                source_grade=source,
                target_grade=target,
                failure_mode=None,
            )
            all_episodes.append(ep_df)
            all_metadata.append(meta)

        # Failure episodes (failure mode injected)
        for i in range(n_failure):
            source, target = self._pick_grade_pair()
            failure_mode = self._pick_failure_mode()
            ep_df, meta = self._simulate_episode(
                episode_id=f"EP_{n_success + i:04d}",
                source_grade=source,
                target_grade=target,
                failure_mode=failure_mode,
            )
            all_episodes.append(ep_df)
            all_metadata.append(meta)

        # Combine
        episodes_df = pd.concat(all_episodes, ignore_index=True)
        metadata_df = pd.DataFrame(all_metadata)

        # Shuffle episode order (so success/failure are mixed)
        episode_ids = metadata_df["episode_id"].values.copy()
        self.rng.shuffle(episode_ids)
        id_map = {old: f"EP_{i:04d}" for i, old in enumerate(episode_ids)}
        episodes_df["episode_id"] = episodes_df["episode_id"].map(id_map)
        metadata_df["episode_id"] = metadata_df["episode_id"].map(id_map)

        # Sort cleanly
        metadata_df = metadata_df.sort_values("episode_id").reset_index(drop=True)
        episodes_df = episodes_df.sort_values(
            ["episode_id", "time_seconds"]
        ).reset_index(drop=True)

        return episodes_df, metadata_df

    # ──────────────── Private Helpers ────────────────

    def _pick_grade_pair(self) -> Tuple[str, str]:
        """Pick a random source → target grade pair (always different)."""
        source = self.rng.choice(self.grade_names)
        target = self.rng.choice([g for g in self.grade_names if g != source])
        return source, target

    def _pick_failure_mode(self) -> str:
        """Pick a failure mode weighted by defined probabilities."""
        modes = list(FAILURE_MODES.keys())
        probs = [FAILURE_MODES[m]["probability"] for m in modes]
        return self.rng.choice(modes, p=probs)

    def _simulate_episode(
        self,
        episode_id: str,
        source_grade: str,
        target_grade: str,
        failure_mode: Optional[str],
    ) -> Tuple[pd.DataFrame, Dict]:
        """Simulate a single grade change episode end-to-end."""

        source = self.grades[source_grade]
        target = self.grades[target_grade]

        # ── Ramp timing ──
        bw_change = abs(target["basis_weight"] - source["basis_weight"])
        base_ramp_duration = 300 + bw_change * 3  # bigger change → longer ramp
        ramp_duration = base_ramp_duration * (1 + self.rng.uniform(-0.15, 0.15))

        # Brief steady-state before grade change starts
        gc_start_time = self.rng.uniform(60, 120)

        # ── Time constants (with randomness for realism) ──
        # Success episodes: tighter dynamics, less lag
        tau_jitter = 0.1 if failure_mode is None else 0.2
        tau = {}
        for var in MANIPULATED_VARS:
            tau[var] = TIME_CONSTANTS[var] * (1 + self.rng.uniform(-tau_jitter, tau_jitter))
        for var in QUALITY_VARS:
            base_tau = TIME_CONSTANTS[var] * (0.08 if failure_mode is None else 1.0)
            tau[var] = base_tau * (1 + self.rng.uniform(-tau_jitter, tau_jitter))

        # ── Apply failure mode modifications ──
        failure_params = {}
        if failure_mode:
            failure_params = self._get_failure_params(
                failure_mode, tau, ramp_duration, gc_start_time
            )
            ramp_duration = failure_params.get("ramp_duration", ramp_duration)
            gc_start_time = failure_params.get("gc_start_time", gc_start_time)

        # ── Initialize at source steady-state ──
        actual_manip = {var: source[var] for var in MANIPULATED_VARS}
        actual_quality = {var: source[var] for var in QUALITY_VARS}

        # ── Main simulation loop ──
        rows = []
        for step in range(self.n_steps):
            t = step * self.dt
            t_since_gc = max(0, t - gc_start_time)

            # 1) Reference setpoints (S-curve ramp)
            ref_manip = self._compute_reference(
                t, gc_start_time, ramp_duration, source, target
            )

            # 2) Actual manipulated variables (first-order lag + noise)
            for var in MANIPULATED_VARS:
                alpha = 1 - np.exp(-self.dt / tau[var])
                actual_manip[var] += alpha * (ref_manip[var] - actual_manip[var])
                noise_std = abs(source[var]) * NOISE_STD_FRACTION[var] * (0.15 if failure_mode is None else 1.0)
                actual_manip[var] += self.rng.normal(0, noise_std)
                # Clip to safe physical range
                lo, hi = RECIPE_LIMITS[var]
                actual_manip[var] = np.clip(actual_manip[var], lo * 0.8, hi * 1.2)

            # 3) Failure mode disturbances
            if failure_mode:
                actual_manip = self._apply_disturbance(
                    actual_manip, t, t_since_gc, failure_mode, failure_params, source, target
                )

            # 4) Compute instantaneous quality targets from manipulated vars
            target_quality = self._compute_quality_targets(
                actual_manip, source, target
            )

            # 5) Actual quality variables (first-order lag + noise)
            # Success episodes get much less noise for clean transitions
            noise_scale = 0.1 if failure_mode is None else 1.0
            for var in QUALITY_VARS:
                alpha_q = 1 - np.exp(-self.dt / tau[var])
                actual_quality[var] += alpha_q * (target_quality[var] - actual_quality[var])
                noise_std = abs(source[var]) * NOISE_STD_FRACTION[var] * noise_scale
                actual_quality[var] += self.rng.normal(0, noise_std)

            # 6) Build row
            row = {
                "episode_id": episode_id,
                "time_seconds": t,
                "grade_change_active": 1 if t >= gc_start_time else 0,
            }
            for var in MANIPULATED_VARS:
                row[var] = round(actual_manip[var], 2)
            for var in QUALITY_VARS:
                row[var] = (
                    round(actual_quality[var], 4)
                    if var == "caliper"
                    else round(actual_quality[var], 2)
                )
            # Setpoint references (needed for feature engineering)
            for var in ALL_PROCESS_VARS:
                row[f"{var}_target"] = target[var]
                row[f"{var}_source"] = source[var]

            rows.append(row)

        # ── Build DataFrame & compute metadata ──
        episode_df = pd.DataFrame(rows)
        metadata = self._compute_metadata(
            episode_id, episode_df, source_grade, target_grade,
            failure_mode, gc_start_time, ramp_duration, source, target
        )

        return episode_df, metadata

    def _compute_reference(
        self, t: float, gc_start: float, ramp_dur: float,
        source: Dict, target: Dict
    ) -> Dict[str, float]:
        """Compute reference setpoints at time t using smooth S-curve ramp."""
        ref = {}
        for var in MANIPULATED_VARS:
            if t < gc_start:
                ref[var] = source[var]
            elif (t - gc_start) < ramp_dur:
                progress = (t - gc_start) / ramp_dur
                smooth = 0.5 * (1 - np.cos(np.pi * progress))  # S-curve
                ref[var] = source[var] + smooth * (target[var] - source[var])
            else:
                ref[var] = target[var]
        return ref

    def _compute_quality_targets(
        self, manipulated: Dict, source: Dict, target: Dict
    ) -> Dict[str, float]:
        """
        Compute instantaneous quality targets based on current manipulated values.
        Uses progress-based interpolation so steady-state always matches recipes.
        """
        # Progress of each manipulated variable (0=source, 1=target, can overshoot)
        progress = {}
        for var in MANIPULATED_VARS:
            delta = target[var] - source[var]
            if abs(delta) < 1e-6:
                progress[var] = 1.0
            else:
                progress[var] = np.clip(
                    (manipulated[var] - source[var]) / delta, -0.5, 1.5
                )

        quality = {}
        for qvar in QUALITY_VARS:
            drivers = QUALITY_DRIVERS[qvar]
            weighted_progress = sum(
                drivers.get(mvar, 0) * progress.get(mvar, 0)
                for mvar in MANIPULATED_VARS
            )
            quality[qvar] = (
                source[qvar] + weighted_progress * (target[qvar] - source[qvar])
            )

        return quality

    def _get_failure_params(
        self, mode: str, tau: Dict, ramp_dur: float, gc_start: float
    ) -> Dict:
        """Configure failure mode parameters, modifying tau/ramp_dur in-place if needed."""
        params = {"ramp_duration": ramp_dur, "gc_start_time": gc_start}

        if mode == "aggressive_ramp":
            params["ramp_duration"] = ramp_dur * FAILURE_MODES[mode]["ramp_multiplier"]

        elif mode == "sluggish_response":
            mult = FAILURE_MODES[mode]["tau_multiplier"]
            for var in list(tau.keys()):
                tau[var] *= mult

        elif mode == "stock_consistency_upset":
            params["upset_start"] = gc_start + self.rng.uniform(120, 300)
            params["upset_duration"] = self.rng.uniform(60, 180)
            params["upset_magnitude_pct"] = FAILURE_MODES[mode]["magnitude_pct"]

        elif mode == "steam_header_drop":
            params["drop_start"] = gc_start + self.rng.uniform(60, 240)
            params["drop_duration"] = FAILURE_MODES[mode]["duration_sec"]
            params["drop_pct"] = FAILURE_MODES[mode]["drop_pct"]

        elif mode == "loop_oscillation":
            params["osc_freq"] = FAILURE_MODES[mode]["frequency_hz"]
            params["osc_amp_pct"] = FAILURE_MODES[mode]["amplitude_pct"]
            params["osc_start"] = gc_start + self.rng.uniform(30, 120)

        elif mode == "operator_delay":
            params["gc_start_time"] = gc_start + FAILURE_MODES[mode]["delay_sec"]

        return params

    def _apply_disturbance(
        self, manip: Dict, t: float, t_gc: float,
        mode: str, params: Dict, source: Dict, target: Dict
    ) -> Dict[str, float]:
        """Apply failure-mode-specific disturbances to manipulated variables."""
        m = manip.copy()

        if mode == "stock_consistency_upset":
            s, d = params.get("upset_start", 0), params.get("upset_duration", 60)
            mag = params.get("upset_magnitude_pct", 8)
            if s <= t <= s + d:
                progress = (t - s) / d
                disturbance = mag / 100 * source["stock_flow"] * np.sin(np.pi * progress)
                m["stock_flow"] += disturbance

        elif mode == "steam_header_drop":
            s = params.get("drop_start", 0)
            d = params.get("drop_duration", 180)
            pct = params.get("drop_pct", 15)
            if s <= t <= s + d:
                recovery = (t - s) / d
                drop = pct / 100 * m["steam_pressure"] * (1 - recovery)
                m["steam_pressure"] -= drop

        elif mode == "loop_oscillation":
            osc_start = params.get("osc_start", 0)
            freq = params.get("osc_freq", 0.008)
            amp = params.get("osc_amp_pct", 5)
            if t >= osc_start:
                dt_osc = t - osc_start
                damping = np.exp(-dt_osc / 300)
                osc = amp / 100 * damping * np.sin(2 * np.pi * freq * dt_osc)
                m["stock_flow"] *= 1 + osc
                m["steam_pressure"] *= 1 - 0.5 * osc  # counter-phase coupling

        return m

    def _compute_metadata(
        self, episode_id: str, df: pd.DataFrame,
        source_grade: str, target_grade: str, failure_mode: Optional[str],
        gc_start: float, ramp_dur: float, source: Dict, target: Dict
    ) -> Dict:
        """Compute episode-level summary metrics.

        Deviation is measured only in the post-ramp settling region.
        During the ramp, process lag is expected and not penalized.
        """
        gc_rows = df[df["grade_change_active"] == 1].copy()

        if len(gc_rows) > 0:
            times = gc_rows["time_seconds"].values
            actual_bw = gc_rows["basis_weight"].values

            # Post-ramp region: after gc_start + ramp_duration
            ramp_end_time = gc_start + ramp_dur
            post_ramp_mask = times >= ramp_end_time

            if post_ramp_mask.sum() > 0:
                post_bw = actual_bw[post_ramp_mask]
                post_devs = np.abs(post_bw - target["basis_weight"]) / target["basis_weight"] * 100
                max_dev = float(post_devs.max())
            else:
                final_dev = abs(actual_bw[-1] - target["basis_weight"]) / target["basis_weight"] * 100
                max_dev = float(final_dev)

            # Stabilization time
            final_devs = np.abs(actual_bw - target["basis_weight"]) / target["basis_weight"] * 100
            stab_time = self._find_stabilization_time(
                (final_devs < 1.0), times
            )
        else:
            max_dev = 0.0
            stab_time = 0.0

        return {
            "episode_id": episode_id,
            "source_grade": source_grade,
            "target_grade": target_grade,
            "outcome": "failure" if max_dev > OFFSPEC_THRESHOLD_PCT else "success",
            "failure_mode": failure_mode,
            "max_bw_deviation_pct": round(max_dev, 2),
            "stabilization_time_sec": round(stab_time, 1),
            "gc_start_time_sec": round(gc_start, 1),
            "ramp_duration_sec": round(ramp_dur, 1),
            "bw_change_gsm": round(target["basis_weight"] - source["basis_weight"], 1),
        }

    @staticmethod
    def _dynamic_bw_trajectory(
        times: np.ndarray, gc_start: float, ramp_dur: float,
        source_bw: float, target_bw: float
    ) -> np.ndarray:
        """Compute the expected BW at each timestep using S-curve ramp."""
        expected = np.full_like(times, target_bw, dtype=float)
        for i, t in enumerate(times):
            t_gc = t - gc_start
            if t_gc < 0:
                expected[i] = source_bw
            elif t_gc < ramp_dur:
                progress = 0.5 * (1 - np.cos(np.pi * t_gc / ramp_dur))
                expected[i] = source_bw + progress * (target_bw - source_bw)
            else:
                expected[i] = target_bw
        return expected

    @staticmethod
    def _find_stabilization_time(
        within_threshold: np.ndarray, times: np.ndarray, n_consec: int = 6
    ) -> float:
        """Time when signal first stays within threshold for n_consec consecutive steps."""
        count = 0
        for i, ok in enumerate(within_threshold):
            if ok:
                count += 1
                if count >= n_consec:
                    return times[i] - times[0]
            else:
                count = 0
        return times[-1] - times[0]  # never stabilized


# ─────────────── CLI entry point ───────────────
if __name__ == "__main__":
    print("Generating synthetic grade change dataset...")
    sim = GradeChangeSimulator()
    episodes_df, metadata_df = sim.generate_dataset()

    print(f"\nGenerated {len(metadata_df)} episodes")
    print(f"  Success: {(metadata_df['outcome'] == 'success').sum()}")
    print(f"  Failure: {(metadata_df['outcome'] == 'failure').sum()}")
    print(f"  Total datapoints: {len(episodes_df):,}")
    print(f"\nFailure mode distribution:")
    print(metadata_df[metadata_df['failure_mode'].notna()]['failure_mode'].value_counts().to_string())
    print(f"\nSample metadata:")
    print(metadata_df.head(10).to_string(index=False))
