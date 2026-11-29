"""Plots for stage 2, drawn from the files ``run_checks.py`` wrote.

    uv run python stage2_vehicle/scripts/run_checks.py
    uv run python stage2_vehicle/scripts/make_plots.py

PNG files go to ``outputs/plots``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rx7_engine.viz import AXIS, GRID, INK, INK_2, SURFACE  # noqa: E402
from rx7_vehicle import published, tyre  # noqa: E402
from rx7_vehicle.specs import G, RHO_AIR, CarSpec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "outputs"
PLOTS, DATA, LOGS = ROOT / "plots", ROOT / "data", ROOT / "data" / "logs"
BLUE, GREEN, ORANGE, GREY = "#257de0", "#00b894", "#f47230", "#a8adb5"
RAMP3 = ("#84b9f3", "#257de0", "#0f4a96")                      # one hue, light to dark, for ordered series
RAMP5 = ("#a9cef7", "#6aa8ee", "#257de0", "#1a62b8", "#0f4a96")
PSI, MPH = 6894.76, 0.44704

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK, "axes.titlecolor": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "lines.linewidth": 2,
    "lines.solid_joinstyle": "round", "lines.solid_capstyle": "round", "legend.frameon": False,
})


def style(ax, grid="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)


def titles(fig, title, subtitle, y=0.965, dy=0.055):
    fig.text(0.05, y, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.05, y - dy, subtitle, fontsize=12.5, color=INK_2, va="top")


def log(name: str) -> dict:
    with np.load(LOGS / f"{name}.npz") as z:
        return {k: z[k] for k in z.files}


def save(fig, name: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / name, dpi=160)
    plt.close(fig)
    print("wrote", PLOTS / name)


# ------------------------------------------------------------------------------ validation
def plot_validation(res: dict) -> None:
    cal, raw = res["road_tests"]["calibrated"], res["road_tests"]["uncalibrated"]
    panels = [
        ("0-60 mph (1 ft rollout)", "0–60 mph, 1 ft rollout", "s", "{:.2f}"),
        ("0-100 km/h", "0–100 km/h, from rest", "s", "{:.2f}"),
        ("quarter_mile_s (1 ft rollout)", "Quarter mile, 1 ft rollout", "s", "{:.2f}"),
        ("quarter_mile_kmh", "Quarter-mile trap speed", "km/h", "{:.0f}"),
        ("top_speed_kmh", "Top speed", "km/h", "{:.0f}"),
        ("brake_60_m", "Braking 60–0 mph", "m", "{:.1f}"),
        ("brake_70_m", "Braking 70–0 mph", "m", "{:.1f}"),
        ("skidpad_200ft_g", "Skidpad, 200 ft (calibrated to)", "g", "{:.2f}"),
        ("skidpad_300ft_g", "Skidpad, 300 ft", "g", "{:.2f}"),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 8.6))
    fig.subplots_adjust(left=0.135, right=0.975, top=0.84, bottom=0.07, hspace=0.62, wspace=0.16)
    titles(fig, "Simulation against published road tests",
           "Each panel is one test.  Top row: published figures (filled = R1, the simulated car; open = other trim or "
           "unsourced).\nBelow: the simulation with the two calibrations, and with the values it started from.", dy=0.045)
    for ax, (key, title, unit, fmt) in zip(axes.ravel(), panels):
        pub = published.figures(key)
        vals = [f.value for f in pub] + [cal[key], raw[key]]
        lo, hi = min(vals), max(vals)
        pad = 0.22 * (hi - lo) + 0.004 * hi
        for f in pub:
            solid = f.car == "R1" and f.confidence == "high"
            ax.plot(f.value, 2, "o", ms=9, mfc=INK if solid else SURFACE, mec=INK, mew=1.6, zorder=3)
        ax.plot(cal[key], 1, "o", ms=10, color=BLUE, zorder=3)
        ax.plot(raw[key], 0, "o", ms=10, color=ORANGE, zorder=3)
        for y, v in ((1, cal[key]), (0, raw[key])):
            right = v < 0.5 * (lo + hi)
            ax.annotate(fmt.format(v), (v, y), xytext=(10 if right else -10, 0), textcoords="offset points",
                        ha="left" if right else "right", va="center", fontsize=11.5)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(-0.6, 2.6)
        ax.set_yticks([2, 1, 0])
        ax.set_yticklabels(["Published", "Simulation", "Uncalibrated"] if ax in axes[:, 0] else ["", "", ""], fontsize=11.5)
        ax.set_title(f"{title}, {unit}", fontsize=12.5, loc="left", pad=8)
        style(ax, grid="x")
        ax.tick_params(axis="x", labelsize=10.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    save(fig, "validation.png")


# ------------------------------------------------------------------------------------ turbo
def plot_boost_response(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.0), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.2, wspace=0.2)
    s25, s50 = res["turbo"]["step"]["2500"], res["turbo"]["step"]["5000"]
    titles(fig, "Throttle snapped open at constant engine speed",
           f"Turbos start at rest.  90 % of target boost after {s25['t90_s']:.2f} s at 2500 rpm (primary turbo alone) and "
           f"{s50['t90_s']:.2f} s at 5000 rpm (both).")
    for (rpm, col) in ((2500, RAMP3[0]), (5000, RAMP3[2])):
        L = log(f"turbo_step_{rpm}")
        axes[0].plot(L["t"], L["boost"] / 1e5, color=col, label=f"{rpm} rpm")
        axes[1].plot(L["t"], L["torque"], color=col, label=f"{rpm} rpm")
        axes[0].plot([0, 3], [L["target"] / 1e5] * 2, color=INK_2, lw=1, ls=(0, (4, 3)))
    axes[0].text(2.98, 0.70, "wastegate target", ha="right", va="bottom", fontsize=11, color=INK_2)
    axes[0].set_ylabel("Boost, bar gauge")
    axes[1].set_ylabel("Torque at the flywheel, Nm")
    for ax in axes:
        ax.set_xlim(0, 3)
        ax.set_xlabel("Time after the throttle opens, s")
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.16), ncol=2, fontsize=11.5)
    save(fig, "boost_response.png")


def plot_boost_vs_rpm(res: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.2, wspace=0.2)
    p3 = res["turbo"]["pull"]["3"]
    titles(fig, "Boost and torque through a full-throttle pull in third gear",
           f"The secondary turbo joins at 4500 rpm: boost dips to {p3['dip_psi']:.1f} psi and is back in {p3['recovery_s']:.2f} s.  "
           "Dotted: boost with the engine held\nat each speed until the turbos settle.  Circles: owners' boost logs, and Mazda's "
           "0.627 bar at the power peak.  Uncalibrated = no pre-spin calibration, raw torque map.", dy=0.045)
    pull, raw, steady = log("pull_gear3"), log("pull_gear3_uncalibrated"), log("turbo_steady")
    for ax in axes:
        ax.axvspan(3000, 4500, color=GRID, alpha=0.55, lw=0)
        ax.axvline(4500, color=AXIS, lw=1)
    axes[0].plot(steady["rpm"], steady["boost"] / PSI, color=INK_2, lw=1.5, ls=(0, (1, 2)), label="Held at each speed")
    axes[0].plot(raw["rpm"], raw["boost"] / PSI, color=ORANGE, label="Third-gear pull, uncalibrated")
    axes[0].plot(pull["rpm"], pull["boost"] / PSI, color=BLUE, label="Third-gear pull")
    axes[0].plot([3000, 4500, 6500], [10.0, 8.0, 0.627e5 / PSI], "o", ms=8, mfc=SURFACE, mec=INK, mew=1.6, label="Published / owners' logs")
    axes[0].text(3750, 1.0, "secondary\npre-spinning", ha="center", fontsize=10.5, color=INK_2)
    axes[0].text(2000, 1.0, "primary alone", ha="center", fontsize=10.5, color=INK_2)
    axes[0].text(6200, 1.0, "both turbos", ha="center", fontsize=10.5, color=INK_2)
    axes[0].set_ylabel("Boost, psi gauge")
    axes[0].set_ylim(0, 11.5)
    axes[1].plot(raw["rpm"], raw["engine_torque"], color=ORANGE)
    axes[1].plot(pull["rpm"], pull["engine_torque"], color=BLUE)
    axes[1].plot([5000], [294], "o", ms=8, mfc=SURFACE, mec=INK, mew=1.6)
    axes[1].set_ylabel("Torque at the flywheel, Nm")
    axes[1].set_ylim(0, 330)
    for ax in axes:
        ax.set_xlim(1500, 8000)
        ax.set_xlabel("Engine speed, rpm")
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=4, fontsize=10.5, columnspacing=1.2, handlelength=1.6)
    save(fig, "boost_vs_rpm.png")


def plot_engine_curve(res: dict) -> None:
    cap, raw, pull = log("engine_curve_capped"), log("engine_curve_raw_map"), log("pull_gear4")
    dyno = res["wheel_torque"]["chassis_dyno_4th"]
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.79, bottom=0.2, wspace=0.2)
    titles(fig, "Full-throttle torque and power",
           f"Flywheel curves with the turbos settled, and what reaches the wheels in a fourth-gear pull "
           f"(peak {dyno['peak_wheel_power_kw']:.0f} kW = {dyno['peak_wheel_power_hp']:.0f} hp).\n"
           "Stage 1's map keeps climbing past the published power peak; the car holds it at 190 kW above 6500 rpm.", dy=0.045)
    axes[0].plot(raw["rpm"], raw["torque"], color=ORANGE, label="Flywheel, raw stage-1 map")
    axes[0].plot(cap["rpm"], cap["torque"], color=BLUE, label="Flywheel, as used in the car")
    axes[0].plot(pull["rpm"], pull["wheel_torque_at_engine"], color=GREEN, label="At the wheels, fourth gear")
    axes[0].plot([5000], [294], "o", ms=8, mfc=SURFACE, mec=INK, mew=1.6, label="Published")
    axes[0].set_ylabel("Torque referred to the engine, Nm")
    axes[0].set_ylim(0, 330)
    axes[1].plot(raw["rpm"], raw["power_kw"], color=ORANGE)
    axes[1].plot(cap["rpm"], cap["power_kw"], color=BLUE)
    axes[1].plot(pull["rpm"], pull["wheel_power_kw"], color=GREEN)
    axes[1].plot([6500], [190], "o", ms=8, mfc=SURFACE, mec=INK, mew=1.6)
    lo, hi = published.span("wheel_power_kw")
    axes[1].plot([6500, 6500], [lo, hi], color=INK, lw=5, solid_capstyle="butt")
    axes[1].annotate("stock cars on chassis dynos:\n219–230 hp at the rollers", (6500, lo), xytext=(5500, 112), fontsize=10.5,
                     color=INK_2, ha="left", va="top", arrowprops=dict(arrowstyle="-", color=AXIS, lw=1))
    axes[1].set_ylabel("Power, kW")
    axes[1].set_ylim(0, 230)
    for ax in axes:
        ax.set_xlim(1000, 8000)
        ax.set_xlabel("Engine speed, rpm")
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=4, fontsize=11)
    save(fig, "engine_curve.png")


# -------------------------------------------------------------------------------- driveline
def plot_wheel_torque(res: dict) -> None:
    sp = CarSpec()
    a, t = sp.aero, sp.tyre
    r_eff = t.radius - (sp.test_mass * G / 4 / t.k_vert) / 3.0
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 6.3))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.2, wspace=0.2)
    top = res["road_tests"]["calibrated"]["top_speed_kmh"]
    titles(fig, "Torque at the rear wheels in each gear",
           f"Full-throttle pulls on the road, after driveline losses; boost lag and the turbo hand-over are in the curves.  "
           f"Right: the same as thrust,\nagainst the drag and rolling resistance it has to beat.  They cross at {top:.0f} km/h.",
           dy=0.045)
    names = ("1st", "2nd", "3rd", "4th", "5th")
    for gear in range(1, 6):
        L = log(f"gear_{gear}")
        kmh = L["speed"] * 3.6
        axes[0].plot(kmh, L["wheel_torque"], color=RAMP5[gear - 1], label=names[gear - 1])
        axes[1].plot(kmh, L["wheel_torque"] / r_eff / 1e3, color=RAMP5[gear - 1])
        i = int(np.argmax(L["wheel_torque"]))
        axes[0].annotate(names[gear - 1], (kmh[i], L["wheel_torque"][i]), xytext=(0, 7), textcoords="offset points",
                         ha="center", fontsize=11)
    v = np.linspace(0, 290 / 3.6, 200)
    load = 0.5 * RHO_AIR * a.cd * a.frontal_area * v**2 + (t.rr0 + t.rr2 * v**2) * sp.test_mass * G
    axes[1].plot(v * 3.6, load / 1e3, color=INK, ls=(0, (4, 3)), label="Drag + rolling resistance")
    axes[0].set_ylabel("Torque at the rear wheels, Nm")
    axes[1].set_ylabel("Thrust and resistance, kN")
    axes[1].set_ylim(0, 14)
    axes[0].set_ylim(0, 4400)
    for ax in axes:
        ax.set_xlim(0, 290)
        ax.set_xlabel("Road speed, km/h")
        style(ax)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    axes[0].legend(h0 + h1, l0 + l1, loc="upper center", bbox_to_anchor=(1.1, -0.15), ncol=6, fontsize=11)
    save(fig, "wheel_torque_per_gear.png")


def plot_launch(res: dict) -> None:
    L = log("accel_calibrated")
    c = res["road_tests"]["calibrated"]
    t = L["t"]
    keep = t <= 15.0
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 7.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.09, hspace=0.28, wspace=0.18)
    titles(fig, "Standing start through the gears",
           f"0–100 km/h in {c['0-100 km/h']:.2f} s, quarter mile in {c['quarter_mile_s']:.2f} s at {c['quarter_mile_kmh']:.0f} km/h, "
           f"timed from first movement.  Clutch slipped off the line, then full throttle.", dy=0.047)
    panels = ((L["speed"] * 3.6, "Speed, km/h", (0, 200)), (L["rpm"], "Engine speed, rpm", (0, 9000)),
              (L["boost"] / 1e5, "Boost, bar gauge", (0, 0.8)), (L["slip"], "Rear wheel slip (larger of the two)", (-0.05, 0.5)))
    for ax, (y, label, lim) in zip(axes.ravel(), panels):
        ax.plot(t[keep], y[keep], color=BLUE)
        ax.set_ylim(*lim)
        ax.set_title(label, fontsize=12.5, loc="left", pad=6)
        ax.set_xlim(0, 15)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Time from first movement, s")
    ax = axes[0, 0]
    for key, label in (("0-100 km/h", "100 km/h"), ("quarter_mile_s", "quarter mile")):
        ts = c[key]
        vs = float(np.interp(ts, t, L["speed"] * 3.6))
        ax.plot(ts, vs, "o", ms=8, mfc=SURFACE, mec=INK, mew=1.6)
        ax.annotate(f"{label}\n{ts:.2f} s", (ts, vs), xytext=(-12, 10) if ts > 10 else (8, -30), textcoords="offset points",
                    fontsize=11, color=INK_2, ha="right" if ts > 10 else "left")
    gear_t = t[keep][np.flatnonzero(np.diff(L["gear"][keep]) > 0)]
    for gt, name in zip(gear_t, ("2nd", "3rd", "4th", "5th")):
        axes[0, 1].annotate(name, (gt + 0.3, 8500), fontsize=10.5, color=INK_2, ha="left", va="center")
    save(fig, "launch.png")


def plot_braking(res: dict) -> None:
    L = log("brake60_calibrated")
    c = res["road_tests"]["calibrated"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.14, wspace=0.22)
    titles(fig, "Full-pedal stop from 60 mph on the ABS",
           f"{c['brake_60_m']:.1f} m ({c['brake_60_m'] / 0.3048:.0f} ft), {c['brake_60_mean_g']:.2f} g on average.  "
           "Front channels cycle near the grip peak; the rear line is held down by the proportioning valve.")
    axes[0].plot(L["t"], L["speed"] * 3.6, color=BLUE)
    axes[0].set_title("Speed, km/h", fontsize=12.5, loc="left", pad=6)
    axes[1].plot(L["t"], -L["ax"] / G, color=BLUE)
    axes[1].set_title("Deceleration, g", fontsize=12.5, loc="left", pad=6)
    axes[1].set_ylim(0, 1.5)
    axes[2].plot(L["t"], L["abs"][:, 0], color=BLUE, label="Front left")
    axes[2].plot(L["t"], L["abs"][:, 2], color=ORANGE, label="Rear (both, select-low)")
    axes[2].set_title("Fraction of line pressure the ABS lets through", fontsize=12.5, loc="left", pad=6)
    axes[2].set_ylim(0, 1.08)
    axes[2].legend(loc="lower right", fontsize=11)
    for ax in axes:
        ax.set_xlabel("Time from pedal application, s")
        ax.set_xlim(0, float(L["t"][-1]))
        style(ax)
    save(fig, "braking.png")


# --------------------------------------------------------------------------------- handling
def plot_skidpad(res: dict) -> None:
    c = res["road_tests"]["calibrated"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.2, wspace=0.24)
    titles(fig, "200 ft skidpad: speed raised slowly until the car runs wide",
           f"Understeer gradient {c['understeer_gradient_deg_per_g']:.2f} deg/g at the road wheels "
           f"({c['understeer_gradient_handwheel_deg_per_g']:.0f} deg/g at the steering wheel, which includes steering compliance); "
           f"roll {c['roll_gradient_deg_per_g']:.1f} deg/g.\nThe front tyres give up first.  Limit: {c['skidpad_200ft_g']:.2f} g "
           f"calibrated, {res['road_tests']['uncalibrated']['skidpad_200ft_g']:.2f} g before.", dy=0.05)
    for tag, col, label in (("uncalibrated", ORANGE, "Before calibrating tyre grip"), ("calibrated", BLUE, "Calibrated")):
        L = log(f"skidpad_{tag}")
        ok = (L["t"] > 6.0) & (np.arange(len(L["t"])) <= int(np.argmax(L["ay"])))      # up to the limit, not the slide after it
        axes[0].plot(L["ay"][ok], L["steer_deg"][ok], color=col, label=label)
        axes[1].plot(L["ay"][ok], np.abs(L["roll_deg"][ok]), color=col)
        axes[2].plot(L["ay"][ok], L["beta_deg"][ok], color=col)
    axes[0].plot([0.95], [0.3], marker="v", ms=9, mfc=SURFACE, mec=INK, mew=1.6, ls="", label="Road & Track, R1: 0.95 g")
    axes[0].set_title("Mean front-wheel steer angle, deg", fontsize=12.5, loc="left", pad=6)
    axes[0].set_ylim(0, 14)
    axes[1].set_title("Body roll, deg", fontsize=12.5, loc="left", pad=6)
    axes[1].set_ylim(0, 6)
    axes[2].set_title("Sideslip at the centre of gravity, deg", fontsize=12.5, loc="left", pad=6)
    for ax in axes:
        ax.set_xlim(0.2, 1.05)
        ax.set_xlabel("Lateral acceleration, g")
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.17), ncol=3, fontsize=11)
    save(fig, "skidpad.png")


def plot_step_steer(res: dict) -> None:
    L = log("step_calibrated")
    s = res["road_tests"]["calibrated"]["step_steer"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.14, wspace=0.22)
    titles(fig, f"Step steer at {s['speed_kmh']:.0f} km/h",
           f"{s['handwheel_deg']:.0f} deg at the steering wheel, applied at 900 deg/s.  Settles at {s['lateral_g_ss']:.2f} g; "
           f"yaw rate reaches 90 % in {s['yaw_rate_rise_time_s']:.2f} s and overshoots {s['yaw_rate_overshoot_pct']:.0f} %.")
    for ax, (key, label) in zip(axes, (("yaw_rate_deg_s", "Yaw rate, deg/s"), ("ay_g", "Lateral acceleration, g"),
                                        ("roll_deg", "Body roll, deg"))):
        y = np.abs(L[key]) if key == "roll_deg" else L[key]
        ax.plot(L["t"], y, color=BLUE)
        ax.set_title(label, fontsize=12.5, loc="left", pad=6)
        ax.set_xlim(-0.5, 3.0)
        ax.set_xlabel("Time after the step, s")
        ax.set_ylim(bottom=0)
        style(ax)
    save(fig, "step_steer.png")


def plot_drift(res: dict) -> None:
    L = log("drift_counter_clockwise")
    d = res["drift"]["counter_clockwise"]
    R = d["radius_m"]
    fig = plt.figure(figsize=(13.5, 6.6))
    titles(fig, "Scripted drift round a 15 m circle",
           f"Held for {d['duration_s']:.0f} s ({d['laps']:.1f} laps).  After the first four seconds: slip angle "
           f"{d['mean_slip_angle_deg']:.1f} ± {d['slip_angle_std_deg']:.1f} deg, {d['mean_abs_line_error_m']:.2f} m from the line on "
           f"average ({d['max_abs_line_error_m']:.2f} m at most), {d['mean_speed_kmh']:.0f} km/h.")
    ax = fig.add_axes([0.04, 0.08, 0.36, 0.70])
    th = np.linspace(0, 2 * math.pi, 400)
    ax.plot(R * np.cos(th), R + R * np.sin(th), color=INK_2, lw=1.2, ls=(0, (4, 3)), label="15 m circle")
    ax.plot(L["x"], L["y"], color=BLUE, lw=1.6, label="Path of the centre of gravity")
    for i in range(300, len(L["t"]), 350):                      # car outline every 3.5 s: shows the attitude
        c, s = math.cos(L["yaw"][i]), math.sin(L["yaw"][i])
        ax.plot([L["x"][i] - 2.0 * c, L["x"][i] + 2.2 * c], [L["y"][i] - 2.0 * s, L["y"][i] + 2.2 * s], color=INK, lw=3.2,
                solid_capstyle="butt")
    ax.set_aspect("equal")
    ax.set_xlim(-20, 20)
    ax.set_ylim(-5, 35)
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    style(ax, grid="both")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11)
    ax.text(0, 15, "black bars:\nthe car's attitude", ha="center", va="center", fontsize=10.5, color=INK_2)
    rows = ((L["beta_deg"], "Slip angle at the centre of gravity, deg", (0, 50)), (L["line_error"], "Distance outside the line, m", (-2, 6)),
            (L["throttle"], "Throttle", (0, 1.05)), (L["steer"], "Steering (negative = opposite lock)", (-1.05, 1.05)))
    for k, (y, label, lim) in enumerate(rows):
        a2 = fig.add_axes([0.47 + 0.27 * (k % 2), 0.47 - 0.39 * (k // 2), 0.235, 0.27])
        a2.plot(L["t"], y, color=BLUE)
        a2.set_title(label, fontsize=12, loc="left", pad=6)
        a2.set_xlim(0, 30)
        a2.set_ylim(*lim)
        if k >= 2:
            a2.set_xlabel("Time, s")
        style(a2)
    save(fig, "drift.png")


# ------------------------------------------------------------------------------- suspension
def plot_kinematics(res: dict) -> None:
    f, r = res["suspension"]["front"], res["suspension"]["rear"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.8), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.2, wspace=0.24)
    titles(fig, "Suspension kinematics from the estimated hard points",
           f"Camber gain {f['camber_gain_deg_per_25mm']:.2f} (front) and {r['camber_gain_deg_per_25mm']:.2f} deg (rear) per 25 mm of bump; "
           f"roll centres {f['roll_centre_height_mm']:.0f} and {r['roll_centre_height_mm']:.0f} mm above the road;\nbump steer "
           f"{f['bump_steer_deg_per_25mm']:+.3f} and {r['bump_steer_deg_per_25mm']:+.3f} deg per 25 mm (toe-in positive).", dy=0.05)
    for axle, col, label in (("front", BLUE, "Front"), ("rear", ORANGE, "Rear")):
        L = log(f"kinematics_{axle}")
        z = L["travel"] * 1e3
        axes[0].plot(z, np.degrees(L["camber"]), color=col, label=label)
        axes[1].plot(z, np.degrees(L["toe"]), color=col)
        axes[2].plot(z, L["roll_centre"] * 1e3, color=col)
    axes[0].set_title("Camber, deg (negative = top in)", fontsize=12.5, loc="left", pad=6)
    axes[1].set_title("Toe, deg per wheel (positive = toe-in)", fontsize=12.5, loc="left", pad=6)
    axes[1].set_ylim(-0.3, 0.3)
    axes[2].set_title("Roll-centre height, mm", fontsize=12.5, loc="left", pad=6)
    axes[2].set_ylim(0, 200)
    for ax in axes:
        ax.set_xlim(-70, 70)
        ax.set_xlabel("Wheel travel, mm (bump positive)")
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.17), ncol=2, fontsize=11.5)
    save(fig, "suspension_kinematics.png")


def plot_tyre() -> None:
    t = CarSpec().tyre
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.8))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.2, wspace=0.24)
    titles(fig, "Tyre model: steady-state curves at three loads",
           f"Magic Formula with peak friction {t.mu_x:.2f} (longitudinal) and {t.mu_y:.2f} (lateral) at {t.fz0:.0f} N, "
           f"falling {100 * t.load_sens:.0f} % per doubling of load.  Estimated shapes; grip level calibrated.")
    for fz, col in zip((2000.0, 3350.0, 5000.0), RAMP3):
        c = tyre.pure_slip_curves(t, fz)
        pos = c["kappa"] >= 0
        axes[0].plot(c["kappa"][pos], c["fx"][pos] / fz, color=col, label=f"{fz:.0f} N")
        apos = c["alpha"] <= 0
        axes[1].plot(-np.degrees(c["alpha"][apos]), c["fy"][apos] / fz, color=col)
        axes[2].plot(-np.degrees(c["alpha"][apos]), -c["mz"][apos], color=col)
    axes[0].set_title("Longitudinal force / load", fontsize=12.5, loc="left", pad=6)
    axes[0].set_xlabel("Slip ratio")
    axes[0].set_xlim(0, 0.6)
    axes[1].set_title("Lateral force / load", fontsize=12.5, loc="left", pad=6)
    axes[2].set_title("Aligning torque, Nm", fontsize=12.5, loc="left", pad=6)
    for ax in axes[1:]:
        ax.set_xlabel("Slip angle, deg")
        ax.set_xlim(0, 20)
    for ax in axes:
        ax.set_ylim(bottom=0)
        style(ax)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.7, -0.17), ncol=3, fontsize=11.5, title="Vertical load", title_fontsize=11)
    save(fig, "tyre_curves.png")


def main() -> None:
    res = json.loads((DATA / "checks.json").read_text())
    plot_validation(res)
    plot_boost_response(res)
    plot_boost_vs_rpm(res)
    plot_engine_curve(res)
    plot_wheel_torque(res)
    plot_launch(res)
    plot_braking(res)
    plot_skidpad(res)
    plot_step_steer(res)
    plot_drift(res)
    plot_kinematics(res)
    plot_tyre()


if __name__ == "__main__":
    main()
