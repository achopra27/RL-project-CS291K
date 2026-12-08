"""Compare classical and learned followers on identical fixed paths and winds."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import FixedPathEnv
from .policy import load_policy
from .training import build_default_paths


TRACE_FIELDS = (
    "time_s", "position_ned", "cross_track_m", "altitude_error_m", "airspeed_mps",
    "roll_rad", "bank_command_rad", "wind_estimate_ned",
)


def run_episode(env, path, wind, seed, policy=None, trace=None):
    """Fly one episode and return summary metrics.

    If ``trace`` is a dict, it is filled with per-step arrays (see ``TRACE_FIELDS``).
    """
    observation, _ = env.reset(seed=seed, options={
        "path": path,
        "wind": wind,
        "sim_seed": seed,
        "sensor_seed": seed + 1,
    })
    if policy is not None:
        policy.deterministic_action(observation)
    cross_track, altitude, airspeed, airspeed_values, bank, alpha = [], [], [], [], [], []
    positions, bank_commands, wind_estimates = [], [], []
    controller_time = 0.0
    inference_time = 0.0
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
        applied = info["expert_action"] if policy is None else action
        bank_commands.append(env.decode_action(applied)[0])
        positions.append(info["position"])
        wind_estimates.append(info["wind_estimate"])
        cross_track.append(info["cross_track_error"])
        altitude.append(info["altitude_error"])
        airspeed.append(info["airspeed_error"])
        airspeed_values.append(info["airspeed_mps"])
        bank.append(info["roll_rad"])
        alpha.append(info["alpha_rad"])
        controller_time += info["controller_seconds"]
        steps += 1
        if terminated or truncated:
            break
    wall_time = time.perf_counter() - started

    if trace is not None:
        trace.update({
            "time_s": np.arange(1, steps + 1) * env.dt,
            "position_ned": np.asarray(positions),
            "cross_track_m": np.asarray(cross_track),
            "altitude_error_m": np.asarray(altitude),
            "airspeed_mps": np.asarray(airspeed_values),
            "roll_rad": np.asarray(bank),
            "bank_command_rad": np.asarray(bank_commands),
            "wind_estimate_ned": np.asarray(wind_estimates),
        })

    return {
        "finished": bool(info["finished"]),
        "termination": info["termination"],
        "simulated_seconds": float(steps * env.dt),
        "wall_seconds": float(wall_time),
        "real_time_factor": float(steps * env.dt / max(wall_time, 1e-9)),
        "controller_seconds": float(controller_time),
        "policy_inference_seconds": float(inference_time),
        "cross_track_rms_m": float(np.sqrt(np.mean(np.square(cross_track)))),
        "cross_track_max_m": float(np.max(np.abs(cross_track))),
        "altitude_error_rms_m": float(np.sqrt(np.mean(np.square(altitude)))),
        "airspeed_error_rms_mps": float(np.sqrt(np.mean(np.square(airspeed)))),
        "airspeed_min_mps": float(min(airspeed_values)),
        "max_abs_bank_deg": float(np.degrees(np.max(np.abs(bank)))),
        "max_abs_alpha_deg": float(np.degrees(np.max(np.abs(alpha)))),
        "wind_ne_mps": [float(x) for x in wind[:2]],
    }


def compare(policy, paths, winds, seeds, traces=None):
    """Fly every path/wind/seed with both controllers.

    If ``traces`` is a list, one ``{"classical": {...}, "learned": {...}}`` dict of
    per-step arrays is appended per case, in the same order as the results.
    """
    results = []
    classical_env = FixedPathEnv(paths[0], controller="classical", sensors=True)
    learned_env = FixedPathEnv(paths[0], controller="policy", sensors=True)
    try:
        for path_index, path in enumerate(paths):
            for wind_index, wind in enumerate(winds):
                for seed in seeds:
                    case_trace = {"classical": {}, "learned": {}}
                    case = {
                        "path_index": path_index,
                        "wind_index": wind_index,
                        "seed": int(seed),
                        "classical": run_episode(classical_env, path, wind, seed,
                                                 trace=case_trace["classical"]),
                        "learned": run_episode(learned_env, path, wind, seed, policy,
                                               trace=case_trace["learned"]),
                    }
                    results.append(case)
                    if traces is not None:
                        traces.append(case_trace)
    finally:
        classical_env.close()
        learned_env.close()
    return results


def main(argv=None):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="bendersetal/rl/results/comparison.json")
    parser.add_argument("--episodes-per-condition", type=int, default=1)
    parser.add_argument("--plan-wind-n", type=float, default=0.0)
    parser.add_argument("--plan-wind-e", type=float, default=0.0)
    parser.add_argument("--wind", nargs=2, type=float, action="append",
                        help="actual steady N/E wind; repeat to add conditions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-traces", action="store_true",
                        help="skip writing per-step traces (<output>.npz) for plotting")
    args = parser.parse_args(argv)
    if args.episodes_per_condition < 1:
        parser.error("--episodes-per-condition must be positive")
    if not Path(args.checkpoint).is_file():
        parser.error(f"checkpoint not found: {args.checkpoint} (train one first with "
                     "`python -m rl.rl dagger` and `python -m rl.rl ppo`)")

    policy, metadata = load_policy(args.checkpoint)
    planning_started = time.perf_counter()
    paths = build_default_paths((args.plan_wind_n, args.plan_wind_e))
    planning_seconds = time.perf_counter() - planning_started
    winds = args.wind or [[0.0, 0.0], [-5.0, 0.0], [0.0, 5.0]]
    seeds = range(args.seed, args.seed + args.episodes_per_condition)
    traces = [] if not args.no_traces else None
    results = compare(policy, paths, winds, seeds, traces)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "policy_metadata": metadata,
        "planning_wind_ne_mps": [args.plan_wind_n, args.plan_wind_e],
        "offline_planning_seconds": float(planning_seconds),
        "results": results,
    }, indent=2))
    print(f"Saved paired comparison ({len(results)} episodes): {output}")

    if traces is not None:
        arrays = {f"path{i}_waypoints": np.asarray(path.waypoints) for i, path in enumerate(paths)}
        for index, case_trace in enumerate(traces):
            for controller, fields in case_trace.items():
                for name, values in fields.items():
                    arrays[f"case{index}_{controller}_{name}"] = values
        trace_output = output.with_suffix(".npz")
        np.savez_compressed(trace_output, **arrays)
        print(f"Saved per-step traces: {trace_output}")


if __name__ == "__main__":
    main()
