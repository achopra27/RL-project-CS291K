"""Phase 3: in-flight re-planning at Pos. B with the estimated wind (paper Fig. 5, 7, 8).

The level-flight route of Fig. 7 (phase1/fig7_path.py corners). The aircraft starts at
Pos. A on Part A, planned without wind knowledge, in a 5 m/s wind from the north, with a
wind estimator running on the paper's sensor measurements. When it reaches Pos. B (the end
of the Part A path, the second pass), Part B is planned with the estimator's horizontal
steady-wind estimate and guidance switches to it, as in the paper (re-planning at
t_f ~ 105 s).

Runs (all eq. 16, sensor noise, Va 15 m/s, 100 m):
  ekf_replan     Part B planned with the EKF estimate at Pos. B   (the paper's setup)
  oracle_replan  Part B planned with the oracle estimate            (estimator stage (a))
  no_replan      Part B planned without wind                        (no estimator)
  truth_replan   Part B planned with the true wind                  (Phase 2 reference)

Reported: the wind estimate used, t_est vs t_sim and RMS / max cross-track error per part,
estimated vs simulated wind over time (cf. Fig. 8), cross-track error over time (cf. Fig. 5).

Usage: .venv/bin/python bendersetal/phase3/s3_replanning.py
Writes results/s3_replanning.json and .png next to this file.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase1"))
from harness import VA, run, trim, trim_state  # noqa: E402  (also puts bendersetal/ and phase0/ on sys.path)
from common import to_jsonable  # noqa: E402
from fig7_path import ALTITUDE, END, PART_A, PART_B, POS_A, POS_B  # noqa: E402
from autopilot import Autopilot  # noqa: E402
from autopilot.signals import R_nb_from_quat  # noqa: E402
from estimator import OracleWind, WindEKF  # noqa: E402
from guidance import Guidance  # noqa: E402
from planner import plan  # noqa: E402
from sim import PaperPyFly, Sensors  # noqa: E402

RESULTS = HERE / "results"
WIND_N = (-5.0, 0.0, 0.0)
DURATION = 240.0
EST_RATE_HZ = 10
PAPER = {"t_replan_s": 105, "estimate_at_B_mps": 5.0,
         "A": {"rms": 5.0, "max": 19.6, "t_est": 94, "t_sim": 105},
         "B": {"rms": 1.43, "max": 7.9, "t_est": 93, "t_sim": 96},
         "fig5_rms_before_after_m": [5.0, 1.4]}

CORNERS_A = [(*POS_A, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_A] + [(*POS_B, ALTITUDE)]
CORNERS_B = [(*POS_B, ALTITUDE)] + [(*c, ALTITUDE) for c in PART_B] + [(*END, ALTITUDE)]


def fly_with_replanning(part_b_wind, wind=WIND_N, seed=0, sensor_seed=0):
    """part_b_wind: "ekf", "oracle", or a fixed (w_n, w_e) for Part B's plan."""
    plan_a = plan(CORNERS_A, wind=(0.0, 0.0))
    tr = trim()
    sim = PaperPyFly()
    sim.seed(seed)
    wp_a = plan_a.waypoints
    sim.reset(trim_state(sim, tr, alt=-wp_a[0, 2], wind=wind, yaw=0.0, north=wp_a[0, 0], east=wp_a[0, 1]))
    ap = Autopilot(sim.dt, sim.params, tr, crab_compensation=True)
    meas = Sensors(seed=sensor_seed)
    ekf = WindEKF(1.0 / EST_RATE_HZ, sim.params["mass"], sim.params["S_wing"], V_wG=5.0)
    oracle = OracleWind(1.0 / EST_RATE_HZ)
    every = int(round(1.0 / (EST_RATE_HZ * sim.dt)))
    state = {"guide": Guidance(wp_a, va_c=VA), "part": "A", "plan_b": None, "t_replan": None,
             "estimate_used": None, "t_finished": None}
    rec = {k: [] for k in ("part", "e_py", "e_h", "mode")}
    est = {"t": [], "ekf": [], "oracle": [], "true": []}

    def controller(s, k):
        t = k * s.dt
        m = meas.measure(s)
        if k % every == 0:
            R_bn = R_nb_from_quat(m["attitude"].value).T
            ekf.step(R_bn @ m["v_g_ned"].value, R_bn, m["Va"].value, -m["position_d"].value, m["f_z"].value)
            oracle.step(np.array(wind))
            est["t"].append(t)
            est["ekf"].append(ekf.steady_wind.copy())
            est["oracle"].append(oracle.steady_wind.copy())
            est["true"].append(np.array(s.wind_ned))
        g = state["guide"]
        chi_c, h_c, va = g.command(m)
        if g.finished and state["part"] == "A":   # at Pos. B: re-plan Part B
            if part_b_wind == "ekf":
                w = ekf.steady_wind[:2]
            elif part_b_wind == "oracle":
                w = oracle.steady_wind[:2]
            else:
                w = np.asarray(part_b_wind, dtype=float)
            state["plan_b"] = plan(CORNERS_B, wind=tuple(w))
            state["guide"] = Guidance(state["plan_b"].waypoints, va_c=VA)
            state.update(part="B", t_replan=t, estimate_used=[float(w[0]), float(w[1])])
            g = state["guide"]
            chi_c, h_c, va = g.command(m)
        if g.finished and state["part"] == "B" and state["t_finished"] is None:
            state["t_finished"] = t
        u = ap.action(m, chi_c, h_c, va)
        rec["part"].append(state["part"])
        rec["e_py"].append(g.last["e_py"])
        rec["e_h"].append(g.last["e_h"])
        rec["mode"].append(ap.last["mode"])
        return u

    log = run(sim, controller, DURATION)
    for key, val in rec.items():
        log[key] = np.array(val)
    log["est"] = {k: np.array(v) for k, v in est.items()}
    log.update(plan_a=plan_a, plan_b=state["plan_b"], t_replan=state["t_replan"],
               estimate_used=state["estimate_used"], t_finished=state["t_finished"])
    return log


def rms(x):
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def metrics(log):
    t = log["t"][1:]
    fin = log["t_finished"]
    act = t <= (fin if fin is not None else t[-1])
    a, b = act & (log["part"] == "A"), act & (log["part"] == "B")
    e = log["e_py"]
    tr, pa, pb = log["t_replan"], log["plan_a"], log["plan_b"]
    out = {"t_replan_s": tr, "estimate_used_mps": log["estimate_used"], "finished": fin is not None,
           "terminated": log["terminated"],
           "A": {"t_est": round(pa.t_total, 1), "t_sim": tr, "rms": round(rms(e[a]), 2), "max": round(float(np.abs(e[a]).max()), 1)},
           "B": {"t_est": None if pb is None else round(pb.t_total, 1),
                 "t_sim": None if (fin is None or tr is None) else round(fin - tr, 2),
                 "rms": round(rms(e[b]), 2) if b.any() else None,
                 "max": round(float(np.abs(e[b]).max()), 1) if b.any() else None}}
    est = log["est"]
    if tr is not None:
        i = int(np.argmin(np.abs(est["t"] - tr)))
        out["ekf_estimate_at_B_mps"] = est["ekf"][i].round(3).tolist()
        out["ekf_error_at_B_mps"] = round(float(np.linalg.norm(est["ekf"][i][:2] - est["true"][i][:2])), 3)
    return out


def main():
    runs = {"ekf_replan": "ekf", "oracle_replan": "oracle", "no_replan": (0.0, 0.0), "truth_replan": WIND_N[:2]}
    logs, res = {}, {}
    for name, how in runs.items():
        logs[name] = fly_with_replanning(how)
        res[name] = metrics(logs[name])
        print(f"{name}: {res[name]}", flush=True)

    out = {"scenario": "level flight with in-flight re-planning at Pos. B (Fig. 5, 7, 8)", "runs": res,
           "paper": PAPER, "figures": ["s3_replanning.png"]}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "s3_replanning.json").write_text(json.dumps(to_jsonable(out), indent=2, default=str))

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
    lg = logs["ekf_replan"]
    est = lg["est"]
    ax = axes[0]
    ax.plot(est["t"], est["ekf"][:, 0], label="Est. wind north (EKF)")
    ax.plot(est["t"], est["true"][:, 0], label="Sim. wind north")
    ax.plot(est["t"], est["ekf"][:, 1], label="Est. wind east (EKF)")
    ax.plot(est["t"], est["true"][:, 1], label="Sim. wind east")
    ax.plot(est["t"], est["oracle"][:, 0], ":", label="oracle north")
    ax.axvline(lg["t_replan"], color="k", ls="--", lw=0.8)
    ax.set(xlabel="Time [s]", ylabel="Wind [m/s]", title="Estimated and simulated wind (cf. Fig. 8)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[1]
    for name in ("no_replan", "ekf_replan"):
        lg2 = logs[name]
        t = lg2["t"][1:]
        m = t <= (lg2["t_finished"] or t[-1])
        ax.plot(t[m], lg2["e_py"][m], label=name)
    ax.axvline(logs["ekf_replan"]["t_replan"], color="k", ls="--", lw=0.8)
    ax.set(xlabel="Time [s]", ylabel="Cross-track error [m]", title="Cross-track error (cf. Fig. 5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axes[2]
    pa, pb = lg["plan_a"], lg["plan_b"]
    ax.plot(pa.waypoints[:, 1], pa.waypoints[:, 0], "k", lw=2.5, label="planned A (no wind)")
    ax.plot(pb.waypoints[:, 1], pb.waypoints[:, 0], color="0.45", lw=2.5, label="re-planned B (EKF estimate)")
    m = lg["t"] <= (lg["t_finished"] or lg["t"][-1])
    ax.plot(lg["position_e"][m], lg["position_n"][m], "C0", lw=1.2, label="flown")
    ax.plot(POS_B[1], POS_B[0], "ko")
    ax.set(xlabel="Position East [m]", ylabel="Position North [m]", title="Track with re-planning at Pos. B (cf. Fig. 7)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "s3_replanning.png", dpi=105)
    plt.close(fig)
    return out


if __name__ == "__main__":
    main()
