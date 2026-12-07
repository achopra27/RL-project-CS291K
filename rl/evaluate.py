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


def run_episode(env, path, wind, seed, policy=None):
    observation, _ = env.reset(seed=seed, options={
        "path": path,
        "wind": wind,
        "sim_seed": seed,
        "sensor_seed": seed + 1,
    })
    if policy is not None:
        policy.deterministic_action(observation)
    cross_track, altitude, airspeed, airspeed_values, bank, alpha = [], [], [], [], [], []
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


def compare(policy, paths, winds, seeds):
    results = []
    classical_env = FixedPathEnv(paths[0], controller="classical", sensors=True)
    learned_env = FixedPathEnv(paths[0], controller="policy", sensors=True)
    try:
        for path_index, path in enumerate(paths):
            for wind_index, wind in enumerate(winds):
                for seed in seeds:
                    case = {
                        "path_index": path_index,
                        "wind_index": wind_index,
                        "seed": int(seed),
                        "classical": run_episode(classical_env, path, wind, seed),
                        "learned": run_episode(learned_env, path, wind, seed, policy),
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
    parser.add_argument("--output", default="bendersetal/rl/results/comparison.json")
    parser.add_argument("--episodes-per-condition", type=int, default=1)
    parser.add_argument("--plan-wind-n", type=float, default=0.0)
    parser.add_argument("--plan-wind-e", type=float, default=0.0)
    parser.add_argument("--wind", nargs=2, type=float, action="append",
                        help="actual steady N/E wind; repeat to add conditions")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.episodes_per_condition < 1:
        parser.error("--episodes-per-condition must be positive")

    policy, metadata = load_policy(args.checkpoint)
    planning_started = time.perf_counter()
    paths = build_default_paths((args.plan_wind_n, args.plan_wind_e))
    planning_seconds = time.perf_counter() - planning_started
    winds = args.wind or [[0.0, 0.0], [-5.0, 0.0], [0.0, 5.0]]
    seeds = range(args.seed, args.seed + args.episodes_per_condition)
    results = compare(policy, paths, winds, seeds)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "policy_metadata": metadata,
        "planning_wind_ne_mps": [args.plan_wind_n, args.plan_wind_e],
        "offline_planning_seconds": float(planning_seconds),
        "results": results,
    }, indent=2))
    print(f"Saved paired comparison ({len(results)} episodes): {output}")


if __name__ == "__main__":
    main()
