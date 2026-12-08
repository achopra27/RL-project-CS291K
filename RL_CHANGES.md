# RL Environment & Training Changes

## CUDA Support
```
train.py CLI
    │
    └─ _resolve_device() → "cpu" or "cuda"
           │
           ├─ ActorCritic().to(device)          # model on target device
           ├─ load_policy(..., device=device)   # checkpoint → target device
           │
           └─ train_dagger / train_ppo
                  │
                  └─ device = next(policy.parameters()).device  # read from model
                         │
                         └─ all torch.as_tensor(..., device=device)
```

## Context

We are training an RL policy to follow pre-planned paths for a fixed-wing UAV (Skywalker X8) in wind. The baseline is a classical autopilot from Benders et al. (2018) that already handles wind well — it uses an EKF wind estimate for crab-angle compensation and a LOS guidance law. Our earlier analysis showed that at ≤8 m/s steady wind the classical controller keeps cross-track error to a ~3m RMS floor, mostly from turn lag and LOS damping. This means the RL agent won't beat the classical controller by doing the same job slightly better — it needs harder conditions and richer information to demonstrate an advantage.

The simplified codebase (`benders/` + `rl/`) had been refactored from an older `bendersetal/` layout, but the refactor stripped out several features that were critical for meaningful training. This work restores and improves those features.

---

## What Changed

### 1. Wind Randomization (intra-episode dynamics)

**Problem:** The old code used a single static wind vector per episode. The classical controller absorbs steady wind easily via its EKF, so the RL agent had no edge.

**Solution:** We introduced a `WindSchedule` that makes the wind *change during the episode*. At the start of each episode:
- An initial wind is sampled within ±5 m/s of the path's planning forecast.
- 1–3 drift events are scheduled throughout the episode. Each drift is a slow linear ramp over 5–8 seconds that shifts the wind by up to ±2 m/s per component. Drifts are spaced 8–15 seconds apart.

The aircraft experiences wind that disagrees with the plan *and* keeps changing. The classical controller's steady-state crab compensation can't instantly track this — exactly where an RL agent with trend awareness could do better.

### 2. Path Randomization (per-episode fresh paths)

**Problem:** The old code had only 2 fixed L-shaped routes. The agent memorized geometry instead of learning general path-following.

**Solution:** Every episode attempts to generate a *fresh* random 3D path:
- 4 legs, 90–150m each
- Random turn angles at each waypoint, constrained by the bank-limited turn radius
- Random altitude changes per leg: up to +30m climb or −8m descent, total altitude kept between 50–200m
- A fallback pool (2 fixed + 8 random routes) is built at startup. If the on-the-fly planner fails after 3 attempts, it samples from this pool.

The agent almost never sees the same path twice, forcing it to learn actual path-following rather than route memorization.

### 3. Expanded Observation Space (30 features, up from 21)

**Problem:** The agent only saw 1s, 3s, and 5s path previews and had no awareness of wind changes.

**New features added:**
- **8s and 12s path previews** — At 15 m/s the agent now sees ~180m ahead, covering 2–3 upcoming turns. This gives it lead time to anticipate geometry.
- **Wind delta (2 features)** — The change in the EKF wind estimate over the last 1 second, in body-frame forward/right. This tells the agent whether the wind is currently shifting, which the classical controller's integral terms react to slowly.

The plan-wind vector was deliberately *not* added — the agent should respond to what it senses, not what was assumed at planning time.

### 4. Dataset / Checkpoint Separation

**Problem:** No way to save or resume a DAgger dataset separately from model weights. If training crashed you had to start from scratch.

**Solution:**
- The DAgger dataset (observations + expert actions) is now saved as a `.npz` file, separate from the policy checkpoint (`.pt`).
- To resume, pass `--resume-dataset path/to/dataset.npz` and specify how many more DAgger iterations to run. The loaded dataset is the starting point and new data is appended.
- PPO supports `--checkpoint-every` that saves optimizer state, RNG state, and training history after each update.

### 5. Evaluation Metrics

**Problem:** The old evaluator only reported cross-track RMS, altitude error RMS, and airspeed error — not enough to understand *where* each controller struggled.

**New metrics:**
- **Time above cross-track threshold** — seconds spent with |cross-track| > 5m and > 10m. Much more informative than RMS for safety.
- **Planned vs. actual ground speed** — planned ground speed from the path's time samples; actual from position during the episode.
- **Mission efficiency** — ratio of planned time to actual completion time. 1.0 means the agent completed the route in exactly the planned time.
- **Per-step traces** — full time-series of cross-track, altitude error, airspeed, ground speed, bank, AoA, position, actual wind, and estimated wind. These can be plotted or post-processed however you want.

### 6. Verbose Mode

All CLIs accept `--verbose` / `-v`. When enabled, each episode prints whether the path was freshly generated or from the fallback pool, the corner waypoints, and planned duration:

```
[expert 1/5]
  path (random): (+0.0N, +0.0E, 100.0m) → (+155N, +26E, 117m) → …  [43.1s planned]
[DAgger iter 1 episode 1/2]
  path (fallback): (+0.0N, +0.0E, 100.0m) → (+300N, +0E, 100m) → …  [58.4s planned]
```

---

## Why This Matters

The classical autopilot is already good at steady-state path following. For RL to have any shot at doing better, it needs:

1. **Harder scenarios** — Wind that changes mid-flight and disagrees with the plan.
2. **More information** — Longer previews for turn anticipation; wind delta for shift detection.
3. **Diverse training data** — Fresh random 3D paths every episode prevent memorization.
4. **Proper evaluation** — Time-above-threshold and mission efficiency capture what RMS hides.

---

## File Map

| File | Role |
|------|------|
| `rl/interface.py` | Observation/action contract (30 features, version 2) |
| `rl/env.py` | Gym environment — `WindSchedule`, wind delta, 5 preview points |
| `rl/training.py` | Path generation, wind schedules, dataset I/O, DAgger resume, PPO checkpointing |
| `rl/evaluate.py` | Per-step traces, expanded metrics, verbose support |
| `rl/rl.py` | CLI entry point (`dagger` and `ppo` subcommands) |
| `test/test_rl.py` | 9 tests including WindSchedule unit + integration tests |

