"""Plot RL evaluation results and training curves.

Reads the files written by ``rl.evaluate`` (``comparison.json`` and its per-step
``comparison.npz`` traces) and, optionally, policy checkpoints written by ``rl.rl``.
Writes PNG figures:

- ``metrics.png``: classical vs learned summary metrics for every evaluated case;
- ``case<i>.png``: flight path, tracking errors, bank, airspeed and wind estimate
  over time for one case (needs the ``.npz`` traces);
- ``training.png``: imitation loss, DAgger returns and PPO returns from a checkpoint.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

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


def case_label(case):
    wind = case["classical"]["wind_ne_mps"]
    return f"route {case['path_index']}\nwind N{wind[0]:+.0f} E{wind[1]:+.0f}\nseed {case['seed']}"


def plot_metrics(results, output):
    metrics = (
        ("cross_track_rms_m", "Cross-track error, RMS (m)"),
        ("cross_track_max_m", "Cross-track error, max (m)"),
        ("altitude_error_rms_m", "Altitude error, RMS (m)"),
        ("airspeed_error_rms_mps", "Airspeed error, RMS (m/s)"),
    )
    x = np.arange(len(results))
    width = 0.38
    fig, axes = plt.subplots(2, 2, figsize=(max(8, 1.6 * len(results) + 3), 6.5),
                             constrained_layout=True)
    for ax, (key, title) in zip(axes.flat, metrics):
        for offset, controller in zip((-width / 2, width / 2), CONTROLLERS):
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
    fig.suptitle("Classical vs learned path following", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(output)
    plt.close(fig)


def _trace(traces, index, controller, field):
    key = f"case{index}_{controller}_{field}"
    return traces[key] if key in traces else None


def plot_case(index, case, traces, output):
    waypoints = traces.get(f"path{case['path_index']}_waypoints")
    true_wind = case["classical"]["wind_ne_mps"]
    fig = plt.figure(figsize=(13, 7.5), constrained_layout=True)
    grid = fig.add_gridspec(3, 3, width_ratios=(1.3, 1, 1))
    top = fig.add_subplot(grid[:, 0])
    axes = {
        "cross_track": fig.add_subplot(grid[0, 1]),
        "altitude": fig.add_subplot(grid[0, 2]),
        "bank": fig.add_subplot(grid[1, 1:]),
        "airspeed": fig.add_subplot(grid[2, 1]),
        "wind": fig.add_subplot(grid[2, 2]),
    }

    if waypoints is not None:
        top.plot(waypoints[:, 1], waypoints[:, 0], color=REFERENCE, linestyle="--",
                 linewidth=1.2, label="planned path")
        top.plot(waypoints[0, 1], waypoints[0, 0], "o", color=REFERENCE, markersize=8)
        top.annotate("start", (waypoints[0, 1], waypoints[0, 0]), xytext=(6, -10),
                     textcoords="offset points", fontsize=8, color=TEXT)

    for controller in CONTROLLERS:
        color = COLORS[controller]
        t = _trace(traces, index, controller, "time_s")
        if t is None:
            continue
        position = _trace(traces, index, controller, "position_ned")
        top.plot(position[:, 1], position[:, 0], color=color, label=controller)
        axes["cross_track"].plot(t, _trace(traces, index, controller, "cross_track_m"),
                                 color=color)
        axes["altitude"].plot(t, _trace(traces, index, controller, "altitude_error_m"),
                              color=color)
        axes["bank"].plot(t, np.degrees(_trace(traces, index, controller, "roll_rad")),
                          color=color, label=f"{controller} actual")
        axes["bank"].plot(t, np.degrees(_trace(traces, index, controller, "bank_command_rad")),
                          color=color, linestyle=":", linewidth=1.2,
                          label=f"{controller} command")
        axes["airspeed"].plot(t, _trace(traces, index, controller, "airspeed_mps"),
                              color=color)
        wind = _trace(traces, index, controller, "wind_estimate_ned")
        axes["wind"].plot(t, wind[:, 0], color=color, label=f"{controller} N")
        axes["wind"].plot(t, wind[:, 1], color=color, linestyle="--", label=f"{controller} E")

    top.set_title("Flight path (top-down)", loc="left")
    top.set_xlabel("East (m)")
    top.set_ylabel("North (m)")
    top.set_aspect("equal", adjustable="datalim")
    top.legend(loc="best")

    for ax in (axes["cross_track"], axes["altitude"]):
        ax.axhline(0.0, color=REFERENCE, linewidth=1.0)
    axes["cross_track"].set_title("Cross-track error (m, + = right of path)", loc="left")
    axes["altitude"].set_title("Altitude error (m)", loc="left")
    axes["bank"].set_title("Bank angle: actual (solid) vs commanded (dotted), deg", loc="left")
    axes["bank"].legend(ncol=4, loc="upper right", fontsize=7)
    axes["airspeed"].axhline(15.0, color=REFERENCE, linestyle="--", linewidth=1.0)
    axes["airspeed"].set_title("Airspeed (m/s, target 15)", loc="left")
    for value in true_wind:
        axes["wind"].axhline(value, color=REFERENCE, linestyle=":", linewidth=1.0)
    axes["wind"].set_title("Wind estimate (m/s; gray = true N, E)", loc="left")
    axes["wind"].legend(ncol=2, fontsize=7, loc="best")
    for name in ("airspeed", "wind"):
        axes[name].set_xlabel("Time (s)")

    finished = ", ".join(
        f"{c}: {'finished' if case[c]['finished'] else 'did not finish'}" for c in CONTROLLERS)
    fig.suptitle(
        f"Case {index}: route {case['path_index']}, wind N{true_wind[0]:+.1f} "
        f"E{true_wind[1]:+.1f} m/s, seed {case['seed']} ({finished})",
        x=0.01, ha="left", fontweight="bold")
    fig.savefig(output)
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
                output = out_dir / f"case{index}.png"
                plot_case(index, case, traces, output)
                written.append(output)
        else:
            print(f"No traces at {trace_path}; skipping flight-path plots "
                  "(re-run rl.evaluate without --no-traces)")

    if args.checkpoint and plot_training(args.checkpoint, out_dir / "training.png"):
        written.append(out_dir / "training.png")

    for path in written:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
