"""
Configuration for Paper Making Grade Change Intelligence System.
All constants, grade recipes, process parameters, thresholds, and theme colors.
"""

# ─────────────────────────────────────────────
# Sampling & Episode Parameters
# ─────────────────────────────────────────────
SAMPLING_INTERVAL_SEC = 10
EPISODE_DURATION_SEC = 1800  # 30 minutes
N_STEPS = EPISODE_DURATION_SEC // SAMPLING_INTERVAL_SEC  # 180 timesteps

# ─────────────────────────────────────────────
# Off-Spec & Prediction Parameters
# ─────────────────────────────────────────────
OFFSPEC_THRESHOLD_PCT = 2.5  # Basis Weight deviation > 2.5% from setpoint = off-spec
PREDICTION_HORIZON_STEPS = 30  # Predict 5 minutes ahead (30 × 10s)

# ─────────────────────────────────────────────
# Grade Recipes
# Each grade defines target setpoints for all process variables.
# Manipulated variables (operator controls) + Quality variables (measured outputs).
# ─────────────────────────────────────────────
GRADES = {
    "Newsprint": {
        "basis_weight": 45.0,    # gsm
        "moisture": 7.0,         # %
        "ash": 12.0,             # %
        "caliper": 0.065,        # mm
        "stock_flow": 650.0,     # L/min
        "filler_flow": 80.0,     # L/min
        "steam_pressure": 280.0, # kPa
        "machine_speed": 1100.0, # m/min
    },
    "Copy Paper": {
        "basis_weight": 80.0,
        "moisture": 6.0,
        "ash": 18.0,
        "caliper": 0.105,
        "stock_flow": 1100.0,
        "filler_flow": 180.0,
        "steam_pressure": 400.0,
        "machine_speed": 850.0,
    },
    "Cardstock": {
        "basis_weight": 120.0,
        "moisture": 5.5,
        "ash": 15.0,
        "caliper": 0.155,
        "stock_flow": 1600.0,
        "filler_flow": 240.0,
        "steam_pressure": 520.0,
        "machine_speed": 600.0,
    },
    "Premium Bond": {
        "basis_weight": 100.0,
        "moisture": 5.0,
        "ash": 10.0,
        "caliper": 0.130,
        "stock_flow": 1350.0,
        "filler_flow": 130.0,
        "steam_pressure": 460.0,
        "machine_speed": 720.0,
    },
    "Lightweight": {
        "basis_weight": 60.0,
        "moisture": 7.5,
        "ash": 14.0,
        "caliper": 0.080,
        "stock_flow": 800.0,
        "filler_flow": 110.0,
        "steam_pressure": 320.0,
        "machine_speed": 1000.0,
    },
}

# ─────────────────────────────────────────────
# Variable Classifications
# ─────────────────────────────────────────────
MANIPULATED_VARS = ["stock_flow", "filler_flow", "steam_pressure", "machine_speed"]
QUALITY_VARS = ["basis_weight", "moisture", "ash", "caliper"]
ALL_PROCESS_VARS = MANIPULATED_VARS + QUALITY_VARS

# Human-readable variable labels for dashboard
VAR_LABELS = {
    "stock_flow": "Stock Flow (L/min)",
    "filler_flow": "Filler Flow (L/min)",
    "steam_pressure": "Steam Pressure (kPa)",
    "machine_speed": "Machine Speed (m/min)",
    "basis_weight": "Basis Weight (gsm)",
    "moisture": "Moisture (%)",
    "ash": "Ash Content (%)",
    "caliper": "Caliper (mm)",
}

# ─────────────────────────────────────────────
# Process Dynamics — Time Constants (seconds)
# First-order lag response for each variable.
# ─────────────────────────────────────────────
TIME_CONSTANTS = {
    "stock_flow": 30,
    "filler_flow": 45,
    "steam_pressure": 120,
    "machine_speed": 60,
    "basis_weight": 90,
    "moisture": 150,
    "ash": 75,
    "caliper": 100,
}

# ─────────────────────────────────────────────
# Noise Levels (std dev as fraction of typical value)
# ─────────────────────────────────────────────
NOISE_STD_FRACTION = {
    "stock_flow": 0.005,
    "filler_flow": 0.008,
    "steam_pressure": 0.003,
    "machine_speed": 0.002,
    "basis_weight": 0.008,
    "moisture": 0.010,
    "ash": 0.012,
    "caliper": 0.006,
}

# ─────────────────────────────────────────────
# Quality Variable Dependencies on Manipulated Variables
# Weights represent how much each manipulated variable
# influences each quality variable during grade transitions.
# ─────────────────────────────────────────────
QUALITY_DRIVERS = {
    "basis_weight": {"stock_flow": 0.60, "machine_speed": 0.30, "filler_flow": 0.10},
    "moisture": {"steam_pressure": 0.65, "machine_speed": 0.25, "stock_flow": 0.10},
    "ash": {"filler_flow": 0.55, "stock_flow": 0.35, "steam_pressure": 0.10},
    "caliper": {"stock_flow": 0.45, "steam_pressure": 0.30, "machine_speed": 0.25},
}

# ─────────────────────────────────────────────
# Known Control Loops
# Standard relationships defined in QCS. Used to identify
# NOVEL correlations (anything discovered that's not here).
# ─────────────────────────────────────────────
KNOWN_CORRELATIONS = {
    ("stock_flow", "basis_weight"),
    ("machine_speed", "basis_weight"),
    ("steam_pressure", "moisture"),
    ("filler_flow", "ash"),
    ("basis_weight", "caliper"),
    ("stock_flow", "ash"),
}

# ─────────────────────────────────────────────
# Failure Modes for Synthetic Data Generation
# ─────────────────────────────────────────────
FAILURE_MODES = {
    "aggressive_ramp": {"probability": 0.25, "ramp_multiplier": 0.35},
    "sluggish_response": {"probability": 0.20, "tau_multiplier": 2.5},
    "stock_consistency_upset": {"probability": 0.20, "magnitude_pct": 8.0},
    "steam_header_drop": {"probability": 0.15, "drop_pct": 15.0, "duration_sec": 180},
    "loop_oscillation": {"probability": 0.10, "frequency_hz": 0.008, "amplitude_pct": 5.0},
    "operator_delay": {"probability": 0.10, "delay_sec": 180},
}

# Human-readable failure mode labels
FAILURE_MODE_LABELS = {
    "aggressive_ramp": "Aggressive Ramp Rate",
    "sluggish_response": "Sluggish Response",
    "stock_consistency_upset": "Stock Consistency Upset",
    "steam_header_drop": "Steam Header Pressure Drop",
    "loop_oscillation": "Control Loop Oscillation",
    "operator_delay": "Operator Delay",
    None: "Normal Operation",
}

# ─────────────────────────────────────────────
# Recipe Limits (min, max) for manipulated variables
# Hard constraints from process safety / recipe specs.
# ─────────────────────────────────────────────
RECIPE_LIMITS = {
    "stock_flow": (500, 1800),
    "filler_flow": (50, 300),
    "steam_pressure": (200, 600),
    "machine_speed": (400, 1200),
}

# ─────────────────────────────────────────────
# Dataset Generation Parameters
# ─────────────────────────────────────────────
N_EPISODES = 300
SUCCESS_RATE = 0.65
RANDOM_SEED = 42

# ─────────────────────────────────────────────
# Feature Engineering Parameters
# ─────────────────────────────────────────────
ROLLING_WINDOW_SEC = 60  # 60-second rolling window
ROLLING_WINDOW_STEPS = ROLLING_WINDOW_SEC // SAMPLING_INTERVAL_SEC  # 6 steps

# ─────────────────────────────────────────────
# Dashboard Theme (Industrial Dark)
# ─────────────────────────────────────────────
THEME = {
    "bg_primary": "#0a0f1a",
    "bg_card": "#1a2332",
    "bg_card_hover": "#1f2d3d",
    "accent_amber": "#ff6b35",
    "accent_green": "#00d4aa",
    "accent_red": "#ff4757",
    "accent_yellow": "#ffa502",
    "accent_blue": "#3498db",
    "text_primary": "#e8e8e8",
    "text_secondary": "#8899aa",
    "border": "#2a3a4a",
}
