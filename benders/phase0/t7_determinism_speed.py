"""T7 - Determinism, speed, and API pitfalls.

  * Same seed + same initial state -> bit-identical trajectory (with turbulence on).
  * Different seed -> different turbulence trajectory.
  * Wall time per simulated second, with and without turbulence; projected for the
    paper's longest scenario (~200 s).
  * Pitfalls found while writing phase 0:
      - PyFly.seed() with no argument raises TypeError;
      - position_d has no constraint, so flight continues below ground;
      - the attitude quaternion history grows on every ODE right-hand-side call
        (memory grows several times faster than the step count).

Pass: deterministic and seed-sensitive. Speed and pitfalls are reported (WARN).
"""
import numpy as np

from .common import (VA_PAPER, full_trim, make_sim, pid_action, preload_pid, print_result, result, run,
                    save_result, trim_state)
from pyfly.pid_controller import PIDController

DURATION = 10.0
LONGEST_SCENARIO_S = 200.0


def fly(seed, turbulence, trim, duration=DURATION):
    kw = {"turbulence": True, "turbulence_intensity": "moderate"} if turbulence else {"turbulence": False}
    sim = make_sim(seed=seed, **kw)
    sim.reset(trim_state(sim, trim, alt=100.0, wind=(-5.0, 0.0, 0.0)))
    pid = PIDController(sim.dt)
    preload_pid(pid, trim)
    pid.set_reference(phi=np.radians(20), theta=trim["pitch"], va=VA_PAPER)
    log = run(sim, lambda s, k: pid_action(pid, s), duration)
    return sim, log


def traj(log):
    return np.stack([log[k] for k in ("position_n", "position_e", "position_d", "roll", "pitch", "yaw", "Va")])


def main():
    trim = full_trim(make_sim())
    notes, metrics = [], {}

    _, a = fly(0, True, trim)
    _, b = fly(0, True, trim)
    _, c = fly(1, True, trim)
    same = float(np.abs(traj(a) - traj(b)).max())
    diff = float(np.abs(traj(a) - traj(c)).max())
    deterministic, seed_sensitive = same == 0.0, diff > 1e-6
    metrics["determinism"] = {"max_diff_same_seed": same, "max_diff_seed_0_vs_1": diff,
                              "deterministic": deterministic, "seed_sensitive": seed_sensitive}

    sim_calm, calm = fly(0, False, trim)
    speed = {"wall_s_per_sim_s_no_turbulence": round(calm["wall_time"] / DURATION, 3),
             "wall_s_per_sim_s_turbulence": round(a["wall_time"] / DURATION, 3)}
    speed["projected_wall_s_200s_scenario"] = round(max(speed.values()) * LONGEST_SCENARIO_S, 1)
    metrics["speed"] = speed

    # pitfalls
    try:
        make_sim().seed()
        seed_none = "ok"
    except TypeError as e:
        seed_none = f"TypeError: {e}"
        notes.append("PyFly.seed() with no argument raises TypeError; always pass an int.")
    pos_d_cfg = next(v for v in sim_calm.cfg["variables"] if v["name"] == "position_d")
    no_ground = pos_d_cfg.get("constraint_max") is None
    if no_ground:
        notes.append("position_d has no constraint_max, so the simulation continues below ground "
                     "(seen in check_wind.py: final position_d = +1.07 m). Add a ground check in phase 1.")
    n_steps = len(calm["t"]) - 1
    att_hist = len(sim_calm.state["attitude"].history)
    roll_hist = len(sim_calm.state["roll"].history)
    grows = att_hist > 2 * (n_steps + 1)
    if grows:
        notes.append(f"Attitude quaternion history holds {att_hist} entries after {n_steps} steps "
                     f"(roll history: {roll_hist}): _set_states_from_ode_solution appends on every ODE "
                     "evaluation. Harmless for 200 s runs, but don't use it as a per-step log.")
    metrics["pitfalls"] = {"seed_without_argument": seed_none, "position_d_unconstrained": no_ground,
                           "attitude_history_len": att_hist, "steps": n_steps, "roll_history_len": roll_hist}

    status = "FAIL" if not (deterministic and seed_sensitive) else ("WARN" if notes else "PASS")
    res = result(
        "T7", "Determinism, speed, pitfalls", status,
        f"deterministic={deterministic}, seed-sensitive={seed_sensitive}; "
        f"{speed['wall_s_per_sim_s_no_turbulence']} / {speed['wall_s_per_sim_s_turbulence']} wall s per sim s "
        f"(calm / turbulence), ~{speed['projected_wall_s_200s_scenario']:.0f} s for a 200 s scenario",
        metrics=metrics, notes=notes)
    save_result(res)
    print_result(res)
    return res


if __name__ == "__main__":
    main()
