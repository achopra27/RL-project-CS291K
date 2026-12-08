"""Compare classical and learned followers on training-style randomized episodes.

Pass ``--deterministic-only`` (no ``--checkpoint`` needed) to evaluate only the
deterministic classical controller and skip the learned-policy runs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import FixedPathEnv
from .policy import load_policy
from .training import build_random_path_pool, sample_episode_options

TRACE_FIELDS = (
    "time_s", "position_ned", "cross_track_m", "altitude_error_m", "airspeed_mps",
    "roll_rad", "bank_command_rad", "wind_estimate_ned", "wind_actual_ned",
)


def run_episode(env, episode_options, policy=None, trace=None):
    """Fly one episode and return summary metrics.

    If ``trace`` is a dict, it is filled with per-step arrays (see ``TRACE_FIELDS``).
    """
    observation, _ = env.reset(options=episode_options)
    if policy is not None:
        policy.deterministic_action(observation)
    cross_track, altitude, airspeed, airspeed_values, bank, alpha = [], [], [], [], [], []
    positions, bank_commands, wind_estimates, wind_actuals = [], [], [], []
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
        wind_actuals.append(info["wind_actual"])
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
            "wind_actual_ned": np.asarray(wind_actuals),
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
        "wind_ne_mps": [
            float(x) for x in episode_options["wind_schedule"].initial[:2]
        ],
    }


def compare(policy, episodes, traces=None, deterministic_only=False, verbose: bool=False):
    """Fly every path/wind/seed with both controllers.

    Pass ``deterministic_only=True`` to skip the learned-policy runs entirely.
    ``policy`` is ignored when ``deterministic_only`` is True.

    If ``traces`` is a list, one dict of per-step arrays is appended per case,
    in the same order as the results.  The dict always has a ``"classical"`` key
    and, when ``deterministic_only`` is False, a ``"learned"`` key as well.
    """
    results = []
    classical_env = FixedPathEnv(
        episodes[0]["path"], controller="classical", sensors=True)
    learned_env = None if deterministic_only else FixedPathEnv(
        episodes[0]["path"], controller="policy", sensors=True)
    try:
        for path_index, episode_options in enumerate(episodes):
            case_trace = {"classical": {}}
            case = {
                "path_index": path_index,
                "seed": int(episode_options["sim_seed"]),
                "classical": run_episode(
                    classical_env, episode_options, trace=case_trace["classical"]),
            }
            if not deterministic_only:
                case["learned"] = run_episode(
                    learned_env, episode_options, policy, case_trace["learned"])
            if verbose:
                print(case["learned"])
            results.append(case)
            if traces is not None:
                traces.append(case_trace)
    finally:
        classical_env.close()
        if learned_env is not None:
            learned_env.close()
    return results


def main(argv=None):
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",
                        help="policy checkpoint (required unless --deterministic-only)")
    parser.add_argument("--deterministic-only", action="store_true",
                        help="evaluate only the deterministic classical controller "
                             "(no --checkpoint needed)")
    parser.add_argument("--output", type=str,
                        default=str(Path(__file__).parent / "results" / "comparison.json"))
    parser.add_argument("--episodes", type=int, default=1,
                        help="training-style episodes to evaluate")
    parser.add_argument("--plan-wind-n", type=float, default=0.0)
    parser.add_argument("--plan-wind-e", type=float, default=0.0)
    parser.add_argument("--forecast-limit", type=float, default=5.0,
                        help="max initial wind offset from forecast [m/s]")
    parser.add_argument("--drift-magnitude", type=float, default=2.0,
                        help="max wind drift per event [m/s]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="print per-episode path corners and progress")
    parser.add_argument("--no-traces", action="store_true",
                        help="skip writing per-step traces (<output>.npz) for plotting")
    args = parser.parse_args(argv)
    if not args.deterministic_only and args.episodes < 1:
        parser.error("--episodes must be positive")
    if not args.deterministic_only and not args.checkpoint:
        parser.error("--checkpoint is required unless --deterministic-only is set")
    if args.checkpoint and not Path(args.checkpoint).is_file():
        parser.error(f"checkpoint not found: {args.checkpoint} (train one first with "
                     "`python -m rl.rl dagger` and `python -m rl.rl ppo`)")

    policy, metadata = (None, {})
    if not args.deterministic_only:
        policy, metadata = load_policy(args.checkpoint)

    planning_started = time.perf_counter()
    fallback_paths = build_random_path_pool(
        1,
        plan_wind=(args.plan_wind_n, args.plan_wind_e),
        seed=args.seed,
    )
    rng = np.random.default_rng(args.seed)
    episode_count = 1 if args.deterministic_only else args.episodes
    episodes = [
        sample_episode_options(
            rng, fallback_paths,
            plan_wind=(args.plan_wind_n, args.plan_wind_e),
            forecast_limit=args.forecast_limit,
            drift_magnitude=args.drift_magnitude,
        )
        for _ in range(episode_count)
    ]
    planning_seconds = time.perf_counter() - planning_started
    traces = [] if not args.no_traces else None
    results = compare(policy, episodes, traces,
                      deterministic_only=args.deterministic_only, verbose=args.verbose)

    output = Path(args.output) if args.output is not None else Path(f"rl/results/comparison_{metadata["stage"]}.json")  
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "planning_wind_ne_mps": [args.plan_wind_n, args.plan_wind_e],
        "offline_planning_seconds": float(planning_seconds),
        "results": results,
    }
    if not args.deterministic_only:
        doc["policy_metadata"] = metadata
    output.write_text(json.dumps(doc, indent=2))
    label = "classical-only" if args.deterministic_only else "paired comparison"
    print(f"Saved {label} ({len(results)} episodes): {output}")

    if traces is not None:
        arrays = {
            f"path{i}_waypoints": np.asarray(episode["path"].waypoints)
            for i, episode in enumerate(episodes)
        }
        for index, case_trace in enumerate(traces):
            for controller, fields in case_trace.items():
                for name, values in fields.items():
                    arrays[f"case{index}_{controller}_{name}"] = values
        trace_output = output.with_suffix(".npz")
        np.savez_compressed(trace_output, **arrays)
        print(f"Saved per-step traces: {trace_output}")


if __name__ == "__main__":
    main()

