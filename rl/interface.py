"""Versioned observation and action contract shared by environments and policies."""
from math import radians

OBSERVATION_FEATURES = (
    "cross_track_error",
    "altitude_error",
    "preview_1s_forward",
    "preview_1s_right",
    "preview_1s_up",
    "preview_3s_forward",
    "preview_3s_right",
    "preview_3s_up",
    "preview_5s_forward",
    "preview_5s_right",
    "preview_5s_up",
    "preview_8s_forward",
    "preview_8s_right",
    "preview_8s_up",
    "preview_12s_forward",
    "preview_12s_right",
    "preview_12s_up",
    "steady_wind_forward",
    "steady_wind_right",
    "wind_delta_forward",
    "wind_delta_right",
    "roll",
    "pitch",
    "roll_rate",
    "pitch_rate",
    "yaw_rate",
    "airspeed",
    "ground_velocity_forward",
    "ground_velocity_right",
    "ground_velocity_down",
)
OBSERVATION_DIM = len(OBSERVATION_FEATURES)

ACTION_NAMES = ("bank_command", "pitch_command", "airspeed_command")
ACTION_DIM = len(ACTION_NAMES)
PREVIEW_TIMES = (1.0, 3.0, 5.0, 8.0, 12.0)
PHI_LIMIT = radians(42.0)
THETA_LIMITS = (radians(-20.0), radians(25.0))
VA_LIMITS = (12.0, 18.0)

INTERFACE_VERSION = 2
