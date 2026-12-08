"""Compare classical and learned followers on identical fixed paths and winds.

Computes per-step traces and summary metrics including:
- Cross-track RMS/max and time above threshold
- Altitude error RMS
- Planned vs actual ground speed
- Mission efficiency (actual time / planned time)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import FixedPathEnv, WindSchedule
from .policy import load_policy
from .training import _format_corners, build_default_paths, random_wind_schedule


def planned_ground_speed_profile(path):
    """Compute planned ground speed from the path's dense time samples.

    Returns (times, ground_speeds) arrays.
    """
    s = path.samples
    if not s or "t" not in s:
        return np.array([]), np.array([])
    t = np.asarray(s["t"], dtype=float)
    n = np.asarray(s["n"], dtype=float)
    e = np.asarray(s["e"], dtype=float)
    dt = np.diff(t)
    gs = np.sqrt(np.diff(n)**2 + np.diff(e)**2) / np.maximum(dt, 1e-9)
    return 0.5 * (t[:-1] + t[1:]), gs


def run_episode(env, path, wind, seed, policy=None, verbose=False):
    """Run a single episode returning (summary_dict, trace_dict).

    ``wind`` may be a WindSchedule or a static NED vector.
    """
    if verbose:
        controller_label = "learned" if policy is not None else "classical"
        print(f"  [{controller_label}] path: {_format_corners(path)}  "
              f"[{path.t_total:.1f}s planned]")
    if isinstance(wind, WindSchedule):
        wind_opt = {"wind_schedule": wind}
    else:
        wind_opt = {"wind": wind}
    observation, _ = env.reset(seed=seed, options={
        "path": path, **wind_opt,
        "sim_seed": seed, "sensor_seed": seed + 1,
    })
    if policy is not None:
        policy.deterministic_action(observation)

    trace = {k: [] for k in (
        "cross_track", "altitude_error", "airspeed", "airspeed_error",
        "ground_speed", "bank_rad", "alpha_rad",
        "position_n", "position_e", "position_d",
        "wind_actual_n", "wind_actual_e",
        "wind_estimate_n", "wind_estimate_e",
    )}
    controller_time = inference_time = 0.0
    started = time.perf_counter()
    steps = 0
    while True:
        if policy is None:
            action = np.zeros(env.action_space.shape, dtype=np.float32)
        else:
            tick = time.perf_counter()
            action = policy.deterministic_action(observation)
            inference_time += time.perf_counter() - tick
        observation, _, terminated, truncated, info = env.step(action)
        trace["cross_track"].append(info["cross_track_error"])
        trace["altitude_error"].append(info["altitude_error"])
        trace["airspeed_error"].append(info["airspeed_error"])
        trace["airspeed"].append(info["airspeed_mps"])
        trace["bank_rad"].append(info["roll_rad"])
        trace["alpha_rad"].append(info["alpha_rad"])
        pos = info["position"]
        trace["position_n"].append(float(pos[0]))
        trace["position_e"].append(float(pos[1]))
        trace["position_d"].append(float(pos[2]))
        wa = info.get("wind_actual", np.zeros(3))
        trace["wind_actual_n"].append(float(wa[0]))
        trace["wind_actual_e"].append(float(wa[1]))
        we = info.get("wind_estimate", np.zeros(3))
        trace["wind_estimate_n"].append(float(we[0]))
        trace["wind_estimate_e"].append(float(we[1]))
        if len(trace["position_n"]) >= 2:
            dn = trace["position_n"][-1] - trace["position_n"][-2]
            de = trace["position_e"][-1] - trace["position_e"][-2]
            gs = np.sqrt(dn**2 + de**2) / env.dt
        else:
            gs = 15.0
        trace["ground_speed"].append(float(gs))
        controller_time += info["controller_seconds"]
        steps += 1
        if terminated or truncated:
            break
    wall_time = time.perf_counter() - started
    for k in trace:
        trace[k] = np.array(trace[k], dtype=float)

    ct = trace["cross_track"]
    sim_s = float(steps * env.dt)
    plan_s = float(getattr(path, "t_total", sim_s))
    summary = {
        "finished": bool(info["finished"]),
        "termination": info["termination"],
        "simulated_seconds": sim_s,
        "planned_seconds": plan_s,
        "wall_seconds": float(wall_time),
        "real_time_factor": float(sim_s / max(wall_time, 1e-9)),
        "controller_seconds": float(controller_time),
        "policy_inference_seconds": float(inference_time),
        "cross_track_rms_m": float(np.sqrt(np.mean(ct**2))),
        "cross_track_max_m": float(np.max(np.abs(ct))),
        "cross_track_time_above_5m_s": float(
            np.sum(np.abs(ct) > 5.0) * env.dt),
        "cross_track_time_above_10m_s": float(
            np.sum(np.abs(ct) > 10.0) * env.dt),
        "altitude_error_rms_m": float(
            np.sqrt(np.mean(trace["altitude_error"]**2))),
        "airspeed_error_rms_mps": float(
            np.sqrt(np.mean(trace["airspeed_error"]**2))),
        "airspeed_min_mps": float(np.min(trace["airspeed"])),
        "airspeed_max_mps": float(np.max(trace["airspeed"])),
        "ground_speed_mean_mps": float(np.mean(trace["ground_speed"])),
        "ground_speed_std_mps": float(np.std(trace["ground_speed"])),
        "max_abs_bank_deg": float(
            np.degrees(np.max(np.abs(trace["bank_rad"])))),
        "max_abs_alpha_deg": float(
            np.degrees(np.max(np.abs(trace["alpha_rad"])))),
        "mission_efficiency": float(
            plan_s / max(sim_s, 1e-9)) if info["finished"] else 0.0,
    }
    return summary, trace


def compare(policy, paths, winds, seeds, verbose=False):
    """Run classical vs. learned on identical conditions."""
    results = []
    classical_env = FixedPathEnv(
        paths[0], controller="classical", sensors=True)
    learned_env = FixedPathEnv(
        paths[0], controller="policy", sensors=True)
    try:
        for path_index, path in enumerate(paths):
            for wind_index, wind in enumerate(winds):
                for seed in seeds:
                    if verbose:
                        print(f"[path {path_index} wind {wind_index} "
                              f"seed {seed}]")
                    c_summary, _ = run_episode(
                        classical_env, path, wind, seed,
                        verbose=verbose)
                    l_summary, _ = run_episode(
                        learned_env, path, wind, seed, policy,
                        verbose=verbose)
                    case = {
                        "path_index": path_index,
                        "wind_index": wind_index,
                        "seed": int(seed),
                        "classical": c_summary,
                        "learned": l_summary,
                    }
                    results.append(case)
    finally:
        classical_env.close()
        learned_env.close()
    return results


def main(argv=None):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", type=str)
    parser.add_argument("--episodes-per-condition", type=int, default=1)
    parser.add_argument("--plan-wind-n", type=float, default=0.0)
    parser.add_argument("--plan-wind-e", type=float, default=0.0)
    parser.add_argument(
        "--wind", nargs=2, type=float, action="append",
        help="actual steady N/E wind; repeat to add conditions")
    parser.add_argument("--use-wind-schedule", action="store_true",
                        help="use random wind schedules instead of static")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-random-paths", type=int, default=0)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="print per-episode path corners and progress")
    args = parser.parse_args(argv)
    if args.episodes_per_condition < 1:
        parser.error("--episodes-per-condition must be positive")

    policy, metadata = load_policy(args.checkpoint)
    planning_started = time.perf_counter()
    paths = build_default_paths(
        (args.plan_wind_n, args.plan_wind_e),
        num_random=args.num_random_paths)
    planning_seconds = time.perf_counter() - planning_started

    if args.use_wind_schedule:
        rng = np.random.default_rng(args.seed + 1000)
        winds = [
            random_wind_schedule(rng, paths[0], forecast_limit=5.0)
            for _ in range(max(3, len(args.wind or [])))
        ]
    else:
        winds = args.wind or [[0.0, 0.0], [-5.0, 0.0], [0.0, 5.0]]

    seeds = range(args.seed, args.seed + args.episodes_per_condition)
    results = compare(policy, paths, winds, seeds, verbose=args.verbose)

    output = Path(args.output) if args.output is not None else Path(f"rl/results/comparison_{metadata["stage"]}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "policy_metadata": metadata,
        "planning_wind_ne_mps": [args.plan_wind_n, args.plan_wind_e],
        "offline_planning_seconds": float(planning_seconds),
        "use_wind_schedule": args.use_wind_schedule,
        "results": results,
    }, indent=2, default=str))
    print(f"Saved paired comparison ({len(results)} episodes): {output}")


if __name__ == "__main__":
    main()
