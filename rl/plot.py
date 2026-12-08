"""Plot RL evaluation results and training curves.

Reads the files written by ``rl.evaluate`` (``comparison.json`` and its per-step
``comparison.npz`` traces) and, optionally, policy checkpoints written by ``rl.rl``.
Writes PNG figures:

- ``metrics.png``: classical vs learned summary metrics for every evaluated case;
- ``case<i>_path.png``: top-down and altitude path views plus true N/E wind;
- ``case<i>_diagnostics.png``: airspeed, errors, estimated wind and bank angle;
- ``training.png``: imitation loss, DAgger returns and PPO returns from a checkpoint.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

CONTROLLERS = ("classical", "learned")
COLORS = {"classical": "#257de0", "learned": "#f47230"}
REFERENCE = "#8a8a8a"
TEXT = "#191919"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 120,
    "font.size": 9,
    "axes.edgecolor": "#b5b5b5",
    "axes.labelcolor": TEXT,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "legend.frameon": False,
    "xtick.color": "#666666",
    "ytick.color": "#666666",
})


def _present_controllers(results):
    """Return the list of controller keys that are actually present in results."""
    present = [c for c in CONTROLLERS if any(c in case for case in results)]
    return present if present else list(CONTROLLERS)


def case_label(case):
    # Use whichever controller is present for the wind info
    ctrl = next(c for c in CONTROLLERS if c in case)
    wind = case[ctrl]["wind_ne_mps"]
    return f"route {case['path_index']}\nwind N{wind[0]:+.0f} E{wind[1]:+.0f}\nseed {case['seed']}"


def plot_metrics(results, output):
    metrics = (
        ("cross_track_rms_m", "Cross-track error, RMS (m)"),
        ("cross_track_max_m", "Cross-track error, max (m)"),
        ("altitude_error_rms_m", "Altitude error, RMS (m)"),
        ("airspeed_error_rms_mps", "Airspeed error, RMS (m/s)"),
    )
    present = _present_controllers(results)
    n = len(present)
    # For a single controller use centred bars; for two use side-by-side
    offsets = [0.0] if n == 1 else [-0.19, 0.19]
    width = 0.34 if n == 1 else 0.34
    x = np.arange(len(results))
    fig, axes = plt.subplots(2, 2, figsize=(max(8, 1.6 * len(results) + 3), 6.5),
                             constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, metrics):
        for offset, controller in zip(offsets, present):
            values = [case[controller][key] for case in results]
            bars = ax.bar(x + offset, values, width * 0.94, color=COLORS[controller],
                          label=controller)
            ax.bar_label(bars, fmt="{:.3g}", fontsize=7, color=TEXT, padding=2)
            for xi, case in zip(x + offset, results):
                if not case[controller]["finished"]:
                    ax.annotate("did not\nfinish", (xi, 0), ha="center", va="bottom",
                                fontsize=6, color=TEXT, xytext=(0, 2),
                                textcoords="offset points")
        ax.set_title(title, loc="left")
        ax.set_xticks(x, [case_label(case) for case in results], fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    axes.flat[0].legend(loc="upper left")
    suptitle = (
        "Classical vs learned path following" if len(present) > 1
        else f"{present[0].capitalize()} controller path following"
    )
    fig.suptitle(suptitle, x=0.01, ha="left", fontweight="bold")
    fig.savefig(output)
    plt.close(fig)


def _trace(traces, index, controller, field):
    return traces.get(f"case{index}_{controller}_{field}", None)


def _case_title(index, case):
    ctrl = next(c for c in CONTROLLERS if c in case)
    wind = case[ctrl]["wind_ne_mps"]
    finished = ", ".join(
        f"{c}: {'finished' if case[c]['finished'] else 'did not finish'}"
        for c in CONTROLLERS if c in case)
    return (
        f"Case {index}: route {case['path_index']}, wind N{wind[0]:+.1f} "
        f"E{wind[1]:+.1f} m/s, seed {case['seed']} ({finished})"
    )


def plot_case(index, case, traces, path_output, diagnostics_output):
    waypoints = traces.get(f"path{case['path_index']}_waypoints")
    present = [c for c in CONTROLLERS if c in case]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    top, side, wind_ax = axes

    if waypoints is not None:
        top.plot(waypoints[:, 1], waypoints[:, 0], color=REFERENCE, linestyle="--",
                 linewidth=1.2, label="planned path")
        planned_distance = np.r_[0.0, np.cumsum(
            np.linalg.norm(np.diff(waypoints[:, :2], axis=0), axis=1))]
        side.plot(planned_distance, -waypoints[:, 2], color=REFERENCE,
                  linestyle="--", linewidth=1.2, label="planned path")
        top.plot(waypoints[0, 1], waypoints[0, 0], "o", color=REFERENCE, markersize=8)
        top.annotate("start", (waypoints[0, 1], waypoints[0, 0]), xytext=(6, -10),
                     textcoords="offset points", fontsize=8, color=TEXT)

    for controller in present:
        color = COLORS[controller]
        t = _trace(traces, index, controller, "time_s")
        if t is None:
            continue
        position = _trace(traces, index, controller, "position_ned")
        top.plot(position[:, 1], position[:, 0], color=color, label=controller)
        actual_distance = np.r_[0.0, np.cumsum(
            np.linalg.norm(np.diff(position[:, :2], axis=0), axis=1))]
        side.plot(actual_distance, -position[:, 2], color=color, label=controller)
        wind_ax.plot(t, _trace(traces, index, controller, "wind_actual_ned")[:, 0],
                     color=color, label=f"{controller} true N")
        wind_ax.plot(t, _trace(traces, index, controller, "wind_actual_ned")[:, 1],
                     color=color, linestyle="--", label=f"{controller} true E")

    top.set_title("Top-down path", loc="left")
    top.set_xlabel("East (m)")
    top.set_ylabel("North (m)")
    top.set_aspect("equal", adjustable="datalim")
    top.legend(loc="best")
    side.set_title("Altitude path (side view)", loc="left")
    side.set_xlabel("Along-track distance (m)")
    side.set_ylabel("Altitude (m)")
    side.legend(loc="best")
    wind_ax.set_title("True wind (m/s)", loc="left")
    wind_ax.set_xlabel("Time (s)")
    wind_ax.set_ylabel("Wind velocity")
    wind_ax.legend(loc="best", fontsize=7)
    fig.suptitle(_case_title(index, case), x=0.01, ha="left", fontweight="bold")
    fig.savefig(path_output)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), constrained_layout=True)
    airspeed_ax, altitude_ax, wind_ax, cross_track_ax, bank_ax, unused_ax = axes.flat
    for controller in present:
        color = COLORS[controller]
        t = _trace(traces, index, controller, "time_s")
        if t is None:
            continue
        airspeed_ax.plot(t, _trace(traces, index, controller, "airspeed_mps"),
                         color=color, label=controller)
        altitude_ax.plot(t, _trace(traces, index, controller, "altitude_error_m"),
                         color=color, label=controller)
        wind = _trace(traces, index, controller, "wind_estimate_ned")
        wind_ax.plot(t, wind[:, 0], color=color, label=f"{controller} N")
        wind_ax.plot(t, wind[:, 1], color=color, linestyle="--", label=f"{controller} E")
        cross_track_ax.plot(t, _trace(traces, index, controller, "cross_track_m"),
                            color=color, label=controller)
        bank_ax.plot(t, np.degrees(_trace(traces, index, controller, "roll_rad")),
                     color=color, label=f"{controller} actual")
        bank_ax.plot(t, np.degrees(_trace(traces, index, controller, "bank_command_rad")),
                     color=color, linestyle=":", linewidth=1.2,
                     label=f"{controller} command")

    airspeed_ax.axhline(15.0, color=REFERENCE, linestyle="--", linewidth=1.0)
    airspeed_ax.set_title("Airspeed (m/s, target 15)", loc="left")
    altitude_ax.axhline(0.0, color=REFERENCE, linewidth=1.0)
    altitude_ax.set_title("Altitude error (m)", loc="left")
    wind_ax.set_title("Estimated wind (m/s): N solid, E dashed", loc="left")
    wind_ax.legend(ncol=2, fontsize=7, loc="best")
    cross_track_ax.axhline(0.0, color=REFERENCE, linewidth=1.0)
    cross_track_ax.set_title("Cross-track error (m, + = right of path)", loc="left")
    bank_ax.set_title("Bank angle: actual vs commanded (deg)", loc="left")
    bank_ax.legend(ncol=2, fontsize=7, loc="best")
    unused_ax.set_visible(False)
    for ax in (airspeed_ax, altitude_ax, wind_ax, cross_track_ax, bank_ax):
        ax.set_xlabel("Time (s)")
    fig.suptitle(_case_title(index, case), x=0.01, ha="left", fontweight="bold")
    fig.savefig(diagnostics_output)
    plt.close(fig)


def _histories(metadata):
    """Return (dagger_history, ppo_history) from DAgger or PPO checkpoint metadata."""
    if metadata.get("stage") == "ppo_finetuning":
        return metadata.get("initial_metadata", {}).get("history"), metadata.get("history")
    return metadata.get("history"), None


def _empty(ax, message):
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes, color=TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)


def plot_training(checkpoint, output):
    import torch

    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    dagger, ppo = _histories(data.get("metadata", {}))
    if not dagger and not ppo:
        print(f"No training history in {checkpoint}; skipping training plot")
        return False

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
    color = COLORS["learned"]
    if dagger and dagger.get("bc_loss"):
        loss = dagger["bc_loss"]
        axes[0].plot(np.arange(1, len(loss) + 1), loss, color=color, marker="o", markersize=3)
        axes[0].set_yscale("log")
    axes[0].set_title("Imitation loss (BC + DAgger)", loc="left")
    axes[0].set_xlabel("Training epoch (all rounds)")

    if dagger:
        expert = dagger.get("expert_returns", [])
        axes[1].plot(np.zeros(len(expert)), expert, "o", color=COLORS["classical"],
                     markersize=6, label="classical (demonstrations)")
        for entry in dagger.get("dagger_episodes", []):
            returns = entry["returns"]
            axes[1].plot(np.full(len(returns), entry["iteration"]), returns, "o",
                         color=color, markersize=6,
                         label="learned" if entry["iteration"] == 1 else None)
        axes[1].legend(loc="best", fontsize=7)
    axes[1].set_title("Episode return during DAgger", loc="left")
    axes[1].set_xlabel("DAgger iteration (0 = demonstrations)")
    for ax in axes[:2]:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    if ppo and ppo.get("updates"):
        updates = [u for u in ppo["updates"] if u["mean_return"] is not None]
        if updates:
            axes[2].plot([u["steps"] for u in updates], [u["mean_return"] for u in updates],
                         color=color, marker="o", markersize=4)
        else:
            _empty(axes[2], "no episode finished\nwithin a single rollout")
    else:
        _empty(axes[2], "no PPO stage\nin this checkpoint")
    axes[2].set_title("PPO mean episode return", loc="left")
    axes[2].set_xlabel("Environment steps")
    fig.suptitle(f"Training history: {Path(checkpoint).name}", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(output)
    plt.close(fig)
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--comparison", help="comparison JSON written by rl.evaluate")
    parser.add_argument("--traces", help="per-step traces (default: comparison path with .npz)")
    parser.add_argument("--checkpoint", help="policy checkpoint for training curves")
    parser.add_argument("--out-dir", help="figure directory (default: <comparison or "
                                          "checkpoint dir>/figures)")
    args = parser.parse_args(argv)
    if not args.comparison and not args.checkpoint:
        parser.error("give --comparison and/or --checkpoint")
    if args.comparison and not Path(args.comparison).is_file():
        parser.error(f"comparison file not found: {args.comparison} (run `python -m rl.evaluate` first)")
    if args.checkpoint and not Path(args.checkpoint).is_file():
        parser.error(f"checkpoint not found: {args.checkpoint}")

    base = Path(args.comparison or args.checkpoint).parent
    out_dir = Path(args.out_dir) if args.out_dir else base / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    if args.comparison:
        comparison = json.loads(Path(args.comparison).read_text())
        results = comparison["results"]
        plot_metrics(results, out_dir / "metrics.png")
        written.append(out_dir / "metrics.png")

        trace_path = Path(args.traces) if args.traces else Path(args.comparison).with_suffix(".npz")
        if trace_path.exists():
            with np.load(trace_path) as loaded:
                traces = dict(loaded)
            for index, case in enumerate(results):
                path_output = out_dir / f"case{index}_path.png"
                diagnostics_output = out_dir / f"case{index}_diagnostics.png"
                plot_case(index, case, traces, path_output, diagnostics_output)
                written.extend((path_output, diagnostics_output))
        else:
            print(f"No traces at {trace_path}; skipping flight-path plots "
                  "(re-run rl.evaluate without --no-traces)")

    if args.checkpoint and plot_training(args.checkpoint, out_dir / "training.png"):
        written.append(out_dir / "training.png")

    for path in written:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
