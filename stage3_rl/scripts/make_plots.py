"""Plots for stage 3, from the training logs and the evaluation files.

    uv run python stage3_rl/scripts/make_plots.py

Writes to ``outputs/plots``: learning_curves.png, conditions.png, robustness_grip.png, goal_grid.png,
traces.png.  Tasks that have not been trained or evaluated yet are left out.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rx7_rl.factory import OUTPUTS  # noqa: E402

PLOTS, DATA, RUNS = OUTPUTS / "plots", OUTPUTS / "data", OUTPUTS / "runs"
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, GREEN, ORANGE, PURPLE, GREY = "#257de0", "#00b894", "#f47230", "#6a4ce2", "#a8adb5"
RAMP = ("#eaf3fd", "#c5dcf9", "#84b9f3", "#4b97e8", "#257de0", "#1a62b8", "#0f4a96")
TASKS = (("a_circle", "a. Circle, grip ±10 %"), ("b_random", "b. Circle, full randomization"),
         ("c_goal", "c. Any radius and slip angle"), ("d_eight", "d. Figure-eight"))
AGENT_COLOUR = {"a_circle": BLUE, "b_random": GREEN, "c_goal": PURPLE, "d_eight": ORANGE}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "text.color": INK, "axes.titlecolor": INK, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "lines.linewidth": 2, "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round",
    "legend.frameon": False,
})


def style(ax, grid="y"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)


def titles(fig, title, subtitle, y=0.975, dy=0.045):
    fig.text(0.04, y, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.04, y - dy, subtitle, fontsize=12, color=INK_2, va="top")


def save(fig, name):
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, dpi=150)
    plt.close(fig)
    print("wrote", PLOTS / name)


def progress(task: str) -> list[dict[str, np.ndarray]]:
    out = []
    for d in sorted((RUNS / task).glob("seed*")):
        with open(d / "progress.csv") as f:
            rows = list(csv.DictReader(f))
        if rows:
            out.append({k: np.array([float(r[k]) for r in rows]) for k in rows[0]})
    return out


def evaluation(task: str) -> dict | None:
    p = DATA / f"eval_{task}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ---------------------------------------------------------------------------- learning curves
def plot_learning_curves() -> None:
    tasks = [(t, label) for t, label in TASKS if (RUNS / t).exists() and progress(t)]
    if not tasks:
        return
    cols = (("train_reward", "Training reward per episode"), ("eval_success", "Validation: episodes held to the end"),
            ("eval_drift_time", "Validation: share of time drifting"), ("eval_line_mean", "Validation: distance from the line, m"))
    fig, axes = plt.subplots(len(tasks), 4, figsize=(15.5, 2.9 * len(tasks) + 1.4), squeeze=False)
    fig.subplots_adjust(left=0.05, right=0.985, top=1 - 1.25 / (2.9 * len(tasks) + 1.4), bottom=0.5 / (2.9 * len(tasks) + 1.4) + 0.03,
                        hspace=0.5, wspace=0.22)
    titles(fig, "Learning curves, every seed",
           "Thin lines: the three seeds.  Thick line: their mean.  Validation = 12 deterministic episodes on fixed seeds, "
           "separate from the final evaluation.", dy=0.3 / (2.9 * len(tasks) + 1.4) + 0.012)
    for r, (task, label) in enumerate(tasks):
        seeds = progress(task)
        n = min(len(s["steps"]) for s in seeds)
        x = seeds[0]["steps"][:n] / 1e3
        for c, (key, name) in enumerate(cols):
            ax = axes[r, c]
            ys = np.array([s[key][:n] for s in seeds])
            for y in ys:
                ax.plot(x, y, color=AGENT_COLOUR[task], lw=1, alpha=0.45)
            ax.plot(x, np.nanmean(ys, axis=0), color=AGENT_COLOUR[task], lw=2.4)
            ax.set_title((label + "\n" if c == 0 else "\n") + name, fontsize=11.5, loc="left", pad=6)
            if key in ("eval_success", "eval_drift_time"):
                ax.set_ylim(-0.03, 1.03)
            if key == "eval_line_mean":
                ax.set_ylim(0, max(4.0, float(np.nanmax(ys)) * 1.05))
            ax.set_xlim(0, x[-1])
            if r == len(tasks) - 1:
                ax.set_xlabel("Environment steps per seed, thousands")
            style(ax)
    save(fig, "learning_curves.png")


# ------------------------------------------------------------------------- conditions
def plot_conditions() -> None:
    have = [(t, label, evaluation(t)) for t, label in TASKS]
    have = [(t, label, e) for t, label, e in have if e and "conditions_across_seeds" in e]
    if not have:
        return
    rows = (len(have) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(15.0, 4.3 * rows + 1.6), squeeze=False)
    fig.subplots_adjust(left=0.215, right=0.975, top=1 - 1.6 / (4.3 * rows + 1.6), bottom=1.0 / (4.3 * rows + 1.6), wspace=0.72, hspace=0.42)
    titles(fig, "Episodes held to the end, by condition",
           "50 held-out episodes per condition.  Dot: mean of the three seeds; bar: lowest and highest seed.  "
           "Diamond: the hand-written controller\non the same cars and starts.  A named condition fixes that one thing; the rest "
           "stays as in training.", dy=0.4 / (4.3 * rows + 1.6))
    for ax in axes.ravel()[len(have):]:
        ax.set_visible(False)
    for ax, (task, label, e) in zip(axes.ravel(), have):
        conds = list(e["conditions_across_seeds"])
        y = np.arange(len(conds))[::-1]
        for yi, c in zip(y, conds):
            row = e["conditions_across_seeds"][c]["success_rate"]
            ax.plot([100 * row["min"], 100 * row["max"]], [yi, yi], color=AGENT_COLOUR[task], lw=3, alpha=0.45, solid_capstyle="butt")
            ax.plot(100 * row["mean"], yi, "o", ms=10, color=AGENT_COLOUR[task], zorder=3)
            sc = 100 * e["conditions"]["scripted"][c]["success_rate"]
            ax.plot(sc, yi, "D", ms=8, mfc=SURFACE, mec=INK, mew=1.6, zorder=2)
            ax.text(104, yi, f"{100 * row['mean']:.0f}", va="center", fontsize=11)
        ax.set_yticks(y)
        ax.set_yticklabels(conds, fontsize=10.5)
        ax.set_xlim(-3, 112)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, len(conds) - 0.4)
        ax.set_title(label, fontsize=12.5, loc="left", pad=8)
        ax.set_xlabel("Success, % of episodes")
        style(ax, grid="x")
    last = axes.ravel()[len(have) - 1]
    last.plot([], [], "o", ms=10, color=INK_2, label="RL agent (three seeds)")
    last.plot([], [], "D", ms=8, mfc=SURFACE, mec=INK, mew=1.6, label="Hand-written controller")
    last.legend(loc="upper right", bbox_to_anchor=(1.0, -0.16), ncol=2, fontsize=11)
    save(fig, "conditions.png")


# ---------------------------------------------------------------------------- grip sweep
def plot_robustness() -> None:
    series = []
    for task, label in TASKS:
        e = evaluation(task)
        if e and "sweep" in e:
            series.append((task, label, e))
    if not series:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.80, bottom=0.21, wspace=0.2)
    titles(fig, "Robustness to tyre grip on the 15 m circle",
           "50 held-out episodes at each grip level, everything else nominal; best seed of each agent.  "
           "Shaded: the grip range each agent was trained on\n(±10 % for a, ±20 % for b).", dy=0.05)
    grips = None
    for task, label, e in series:
        best = e["best_seed"]
        names = list(e["sweep"][best])
        grips = np.array([float(n.split()[1]) for n in names])
        for ax, key in zip(axes, ("success_rate", "drift_time")):
            ax.plot(grips, [100 * e["sweep"][best][n][key] for n in names], "-o", ms=6, color=AGENT_COLOUR[task], label=label)
    e0 = series[0][2]
    names = list(e0["sweep"]["scripted"])
    for ax, key in zip(axes, ("success_rate", "drift_time")):
        ax.plot(grips, [100 * e0["sweep"]["scripted"][n][key] for n in names], "-D", ms=6, color=INK, mfc=SURFACE, mew=1.5,
                label="Hand-written controller")
        ax.axvspan(0.8, 1.2, color=GRID, alpha=0.45, lw=0)
        ax.axvspan(0.9, 1.1, color=GRID, alpha=0.8, lw=0)
        ax.set_xlim(0.68, 1.32)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Tyre grip, times nominal")
        style(ax)
    axes[0].set_title("Episodes held to the end, %", fontsize=12.5, loc="left", pad=8)
    axes[1].set_title("Share of the episode spent drifting, %", fontsize=12.5, loc="left", pad=8)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=len(series) + 1, fontsize=11)
    save(fig, "robustness_grip.png")


# -------------------------------------------------------------------------------- goal grid
def plot_goal_grid() -> None:
    e = evaluation("c_goal")
    if not e or "grid_across_seeds" not in e:
        return
    radii, slips = e["grid_axes"]["radius"], e["grid_axes"]["slip_deg"]
    cell = lambda src, key, r, b: src[f"R{r:.0f} slip{b:.0f}"][key]
    panels = (
        ("Success, % (mean of seeds)", lambda r, b: 100 * cell(e["grid_across_seeds"], "success_rate", r, b)["mean"], "{:.0f}", (0, 100), False),
        ("Time drifting, %", lambda r, b: 100 * cell(e["grid_across_seeds"], "drift_time", r, b)["mean"], "{:.0f}", (0, 100), False),
        ("Slip angle off target, deg", lambda r, b: cell(e["grid_across_seeds"], "slip_abs_error", r, b)["mean"], "{:.1f}", (0, 10), True),
        ("Distance from the line, m", lambda r, b: cell(e["grid_across_seeds"], "line_mean", r, b)["mean"], "{:.2f}", (0, 2), True),
        ("Scripted controller: success, %", lambda r, b: 100 * cell(e["grid"]["scripted"], "success_rate", r, b), "{:.0f}", (0, 100), False),
    )
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", RAMP)
    fig, axes = plt.subplots(1, 5, figsize=(17.5, 4.9))
    fig.subplots_adjust(left=0.045, right=0.99, top=0.74, bottom=0.14, wspace=0.28)
    titles(fig, "Goal-conditioned agent across circle radius and target slip angle",
           f"{e['grid_axes']['episodes_per_cell']} held-out episodes per cell and seed, full randomization, noise and delay.  "
           "Darker is more.  Last panel: the hand-written controller\nwith its radius, target and speed reference set to each cell.",
           dy=0.065)
    for ax, (name, f, fmt, lim, _) in zip(axes, panels):
        z = np.array([[f(r, b) for r in radii] for b in slips])
        ax.imshow(z, cmap=cmap, vmin=lim[0], vmax=lim[1], origin="lower", aspect="auto")
        for i in range(len(slips)):
            for j in range(len(radii)):
                dark = (z[i, j] - lim[0]) / (lim[1] - lim[0]) > 0.55
                ax.text(j, i, fmt.format(z[i, j]), ha="center", va="center", fontsize=11, color="#ffffff" if dark else INK)
        ax.set_xticks(range(len(radii)))
        ax.set_xticklabels([f"{r:.0f}" for r in radii])
        ax.set_yticks(range(len(slips)))
        ax.set_yticklabels([f"{b:.0f}" for b in slips])
        ax.set_xlabel("Radius, m")
        ax.set_title(name, fontsize=12, loc="left", pad=8)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.tick_params(length=0)
        # 2 px gaps between cells
        ax.set_xticks(np.arange(-0.5, len(radii)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(slips)), minor=True)
        ax.grid(which="minor", color=SURFACE, lw=2)
        ax.tick_params(which="minor", length=0)
    axes[0].set_ylabel("Target slip angle, deg")
    save(fig, "goal_grid.png")


# ----------------------------------------------------------------------------------- traces
def plot_traces() -> None:
    p = DATA / "traces.npz"
    if not p.exists():
        return
    with np.load(p, allow_pickle=True) as z:
        traces = {k: z[k].item() for k in z.files}
    names = [k for k in ("a_circle", "b_random low grip", "c_goal goal change", "d_eight") if k in traces]
    labels = {"a_circle": "a. Circle (grip 1.0)", "b_random low grip": "b. Randomized agent, grip 0.8",
              "c_goal goal change": "c. Goal changes on the way", "d_eight": "d. Figure-eight"}
    fig, axes = plt.subplots(2, len(names), figsize=(4.4 * len(names) + 0.8, 7.2), squeeze=False, sharex="col")
    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.14, hspace=0.25, wspace=0.2)
    titles(fig, "Slip angle and distance from the line through one held-out episode",
           "Coloured: the RL agent.  Black: the hand-written controller on the same car from the same start "
           "(where it has one).  Grey: the target.", dy=0.045)
    for c, name in enumerate(names):
        t = traces[name]
        task = name.split()[0]
        for who, col, lw in (("scripted", INK, 1.4), ("agent", AGENT_COLOUR[task], 2.0)):
            if who not in t:
                continue
            tr = t[who]
            axes[0, c].plot(tr["t"], tr["slip"], color=col, lw=lw, label="RL agent" if who == "agent" else "Hand-written controller")
            axes[1, c].plot(tr["t"], tr["line_error"], color=col, lw=lw)
        tr = t["agent"]
        axes[0, c].plot(tr["t"], tr["target"], color=GREY, lw=1.5, ls=(0, (4, 3)), label="Target")
        for ts in tr["t"][tr["switched"]]:
            for ax in axes[:, c]:
                ax.axvline(ts, color=AXIS, lw=1)
        axes[0, c].set_title(labels[name] + "\nSlip angle, deg" if True else "", fontsize=12, loc="left", pad=6)
        axes[1, c].set_title("Distance outside the line, m", fontsize=12, loc="left", pad=6)
        axes[0, c].set_ylim(-45, 60)
        axes[1, c].set_ylim(-6, 8.5)
        axes[1, c].set_xlabel("Time, s")
        for ax in axes[:, c]:
            ax.set_xlim(0, float(tr["t"][-1]) if len(tr["t"]) else 30)
            style(ax)
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(len(names) / 2 + 0.1, -1.52), ncol=3, fontsize=11)
    save(fig, "traces.png")


def main() -> None:
    plot_learning_curves()
    plot_conditions()
    plot_robustness()
    plot_goal_grid()
    plot_traces()


if __name__ == "__main__":
    main()
