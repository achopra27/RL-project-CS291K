# Results

## Evaluation

The `rl/evaluate.py` module runs paired episodes (classical vs. learned policy) on identical
fixed paths, wind conditions, and seeds, then reports per-episode summary metrics in a JSON
file. Each episode produces a `summary` dict with the following fields:

### Completion & Timing

| Field | Type | Description |
|-------|------|-------------|
| `finished` | bool | Whether the agent reached the end of the planned path (task completed successfully). |
| `termination` | str | Termination reason string from the environment (e.g. `"finished"`, `"timeout"`, `"crash"`). |
| `simulated_seconds` | float | Total simulated flight time in seconds (`steps × dt`). |
| `planned_seconds` | float | Duration of the planned path (`path.t_total`) — the reference time the offline plan assumes. |
| `wall_seconds` | float | Real (wall-clock) seconds spent running the episode, including physics stepping and controller overhead. |
| `real_time_factor` | float | Ratio `simulated_seconds / wall_seconds` — how many simulated seconds per real second (simulation speed). |
| `controller_seconds` | float | Cumulative CPU time spent in the classical guidance/autopilot controller across all steps. |
| `policy_inference_seconds` | float | Cumulative CPU time spent in the learned policy's forward pass (neural network inference). |

### Path-Following Accuracy

| Field | Type | Description |
|-------|------|-------------|
| `cross_track_rms_m` | float | RMS of the signed cross-track error (metres) over all steps. Measures average lateral deviation from the planned path. |
| `cross_track_max_m` | float | Maximum absolute cross-track error (metres) observed during the episode. |
| `cross_track_time_above_5m_s` | float | Total simulated seconds the aircraft was more than 5 m off-path. |
| `cross_track_time_above_10m_s` | float | Total simulated seconds the aircraft was more than 10 m off-path. |
| `altitude_error_rms_m` | float | RMS altitude error (metres) relative to the commanded altitude throughout the episode. |

### Airspeed & Ground Speed

| Field | Type | Description |
|-------|------|-------------|
| `airspeed_error_rms_mps` | float | RMS error of actual airspeed relative to the target 15 m/s cruise airspeed. |
| `airspeed_min_mps` | float | Minimum airspeed observed during the episode (m/s). Detects stalls or excessive slowdown. |
| `airspeed_max_mps` | float | Maximum airspeed observed during the episode (m/s). |
| `ground_speed_mean_mps` | float | Mean ground speed (m/s), computed from successive position deltas divided by `dt`. Reflects wind-triangle effects. |
| `ground_speed_std_mps` | float | Standard deviation of ground speed (m/s). Indicates how much the agent's speed varied along the path. |

### Attitude & Control Limits

| Field | Type | Description |
|-------|------|-------------|
| `max_abs_bank_deg` | float | Maximum absolute bank (roll) angle in degrees reached during the episode. Indicates how aggressively the controller turns. |
| `max_abs_alpha_deg` | float | Maximum absolute pitch angle α (attack angle) in degrees. Indicates aggressive pitch control usage. |

### Mission Efficiency

| Field | Type | Description |
|-------|------|-------------|
| `mission_efficiency` | float | Ratio `planned_seconds / simulated_seconds` if the mission was completed, else `0.0`. A value of 1.0 means the agent matched the planned time; >1.0 means it finished faster than planned (exploiting wind); <1.0 means it was slower than planned. |

### Output Structure

The full evaluation writes a JSON file (default `rl/results/comparison.json`) with:

```json
{
  "policy_metadata": { ... },
  "planning_wind_ne_mps": [0.0, 0.0],
  "offline_planning_seconds": 0.0,
  "use_wind_schedule": false,
  "results": [
    {
      "path_index": 0,
      "wind_index": 0,
      "seed": 0,
      "classical": { /* summary dict as above */ },
      "learned":    { /* summary dict as above */ }
    },
    ...
  ]
}
```

Each entry in `results` pairs a classical and learned run under identical conditions,
enabling direct comparison of every metric above.
