"""Plots (d): volume vs angle, P-V diagram, shaft torque vs angle, mean torque vs rpm.

    uv run stage1_engine/scripts/make_plots.py

PNG files go to outputs/plots, the plotted numbers to outputs/data/plot_*.csv.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from rx7_engine import geometry as g  # noqa: E402
from rx7_engine import thermo as th  # noqa: E402
from rx7_engine.specs import EngineSpec  # noqa: E402
from rx7_engine.viz import AXIS, GRID, INK, INK_2, PHASE_HEX, PHASE_NAMES, ROTOR_HEX, SURFACE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "outputs"
PLOTS, DATA = ROOT / "plots", ROOT / "data"
GREY = "#a8adb5"
BOOST_RAMP = ("#84b9f3", "#257de0", "#0f4a96")          # one hue, light to dark: more boost is darker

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


def titles(fig, title, subtitle, y=0.965):
    fig.text(0.06, y, title, fontsize=17, fontweight="bold", va="top")
    fig.text(0.06, y - 0.055, subtitle, fontsize=12.5, color=INK_2, va="top")


def save_csv(name, header, cols):
    DATA.mkdir(parents=True, exist_ok=True)
    np.savetxt(DATA / name, np.column_stack(cols), delimiter=",", header=",".join(header), comments="", fmt="%.6g")


def phase_spans(events, spark):
    return [(-540.0, events["io_secondary"], 3), (events["io_secondary"], events["ic"], 0),
            (events["ic"], spark, 1), (spark, events["eo"], 2), (events["eo"], 540.0, 3)]


def plot_volume(spec, events):
    theta = np.arange(0.0, 1080.0 + 0.5, 1.0)
    vols = [g.chamber_volume(spec, g.chamber_phi_deg(np.radians(theta), 0, j)) * 1e6 for j in range(3)]
    th_meas = np.arange(0.0, 1081.0, 45.0)
    recess = g.recess_volume(spec)
    meas = np.array([g.chamber_volume_geometric(spec, np.radians(t), 0, 0, 361) + recess for t in th_meas]) * 1e6

    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.12)
    titles(fig, "Chamber volume against shaft angle",
           f"Front rotor.  Each chamber takes 1080° of shaft rotation per cycle; the three run 360° apart.  "
           f"Swept volume {spec.displacement * 1e6:.1f} cc.")
    # chamber 0 fires at theta = 0: shade its phases along theta (phi = theta wrapped)
    for a, b, ph in phase_spans(events, -18.0):
        for shift in (0.0, 1080.0):
            lo, hi = max(a + shift, 0.0), min(b + shift, 1080.0)
            if hi > lo:
                ax.axvspan(lo, hi, color=PHASE_HEX[ph], alpha=0.12, lw=0)
                if hi - lo > 110:
                    ax.text(0.5 * (lo + hi), 815, PHASE_NAMES[ph], ha="center", va="center", fontsize=11)
    ax.plot(theta, vols[1], color=GREY, label="Chambers 2 and 3")
    ax.plot(theta, vols[2], color=GREY)
    ax.plot(theta, vols[0], color=INK, lw=2.4, label="Chamber 1 (phases shaded)")
    ax.plot(th_meas, meas, "o", ms=7, mfc=SURFACE, mec=INK, mew=1.6, label="Chamber 1 measured from the part outlines")
    ax.text(270, vols[0].max() + 16, f"maximum {vols[0].max():.0f} cc", ha="center", fontsize=11, color=INK_2)
    ax.text(540, 30, f"minimum {vols[0].min():.1f} cc, compression ratio {vols[0].max() / vols[0].min():.1f}",
            ha="center", fontsize=11, color=INK_2)
    ax.set_xlim(0, 1080)
    ax.set_ylim(0, 850)
    ax.set_xticks(np.arange(0, 1081, 90))
    ax.set_xlabel("Eccentric shaft angle, degrees (0 = firing top dead centre of chamber 1)")
    ax.set_ylabel("Volume, cc")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=11)
    fig.subplots_adjust(bottom=0.2)
    fig.savefig(PLOTS / "volume_vs_angle.png", dpi=160)
    plt.close(fig)
    save_csv("plot_volume_vs_angle.csv", ["shaft_deg", "chamber1_cc", "chamber2_cc", "chamber3_cc"], [theta, *vols])


def plot_pv(spec, params, events):
    rpm, boost = spec.pub_torque_rpm, spec.pub_boost_torque_pa
    r = th.run_steady(spec, params, rpm, 1.0, boost)
    o = np.argsort(r.phi)
    phi, P, V = r.phi[o], r.P[o] / 1e5, r.V[o] * 1e6
    spark = float(th.spark_leading_deg(params, rpm, r.p_manifold))
    phase = th.phase_index(phi, events, spark)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.80, bottom=0.2, wspace=0.2)
    titles(fig, "Pressure against volume for one chamber",
           f"{rpm:.0f} rpm, full throttle, {boost / 1e5:.2f} bar boost.  Same loop on linear and logarithmic axes; "
           f"the enclosed area is the work per cycle.")
    for ax, log in zip(axes, (False, True)):
        for ph in range(4):
            m = phase == ph
            seg = np.where(m, P, np.nan)
            ax.plot(V, seg, color=PHASE_HEX[ph], lw=2.4, label=PHASE_NAMES[ph] if not log else None)
        ax.plot(np.r_[V[-1], V[0]], np.r_[P[-1], P[0]], color=PHASE_HEX[3], lw=2.4)
        style(ax, grid="both")
        ax.set_xlabel("Chamber volume, cc")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xticks([80, 100, 200, 400, 700], labels=["80", "100", "200", "400", "700"])
            ax.set_yticks([1, 2, 5, 10, 20, 50], labels=["1", "2", "5", "10", "20", "50"])
            ax.minorticks_off()
            ax.set_title("Logarithmic axes", loc="left", fontsize=12.5)
        else:
            ax.set_ylabel("Pressure, bar (absolute)")
            ax.set_ylim(0, None)
            ax.set_xlim(0, None)
            ax.set_title("Linear axes", loc="left", fontsize=12.5)
        marks = [(spark, "spark", (12, -2), "left"), (events["eo"], "exhaust opens", (4, 12), "left"),
                 (events["ic"], "intake closes", (-16, 8), "right")]
        for ang, text, off, ha in marks:
            i = int(np.argmin(np.abs(phi - ang)))
            ax.plot(V[i], P[i], "o", ms=8, mfc=INK, mec=SURFACE, mew=2, zorder=5)
            if not log:
                ax.annotate(text, (V[i], P[i]), textcoords="offset points", xytext=off, ha=ha, fontsize=10.5, color=INK_2)
        if not log:
            i = int(np.argmax(P))
            ax.annotate(f"peak {P[i]:.0f} bar, {phi[i]:.0f}° after TDC", (V[i], P[i]), textcoords="offset points",
                        xytext=(14, -4), fontsize=11, color=INK_2)
    fig.legend(loc="lower center", ncol=4, fontsize=11.5, bbox_to_anchor=(0.5, 0.02))
    fig.savefig(PLOTS / "pv_diagram.png", dpi=160)
    plt.close(fig)
    save_csv("plot_pv_diagram.csv", ["phi_deg", "volume_cc", "pressure_bar", "phase"], [phi, V, P, phase])
    return r


def plot_torque_angle(spec, params, r):
    rpm, boost = float(r.rpm), float(r.boost)
    th_deg = r.theta_deg - r.theta_deg[0]
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.80, bottom=0.2)
    mean_gas, fr = float(r.torque_indicated), float(r.torque_friction)
    titles(fig, "Shaft torque against shaft angle",
           f"{rpm:.0f} rpm, full throttle, {boost / 1e5:.2f} bar boost.  Gas torque of each rotor and their sum; "
           f"one power stroke every 180°.")
    ax.axhline(0, color=AXIS, lw=1)
    ax.plot(th_deg, r.torque_front, color=ROTOR_HEX["front"], lw=1.8, label="Front rotor")
    ax.plot(th_deg, r.torque_rear, color=ROTOR_HEX["rear"], lw=1.8, label="Rear rotor")
    ax.plot(th_deg, r.torque_trace, color=INK, lw=2.4, label="Both rotors")
    ax.axhline(mean_gas, color=INK, lw=1)
    ax.text(1076, 1.13 * float(np.max(r.torque_front)),
            f"thin line: mean gas torque {mean_gas:.0f} Nm  −  friction {fr:.0f} Nm  =  brake torque {mean_gas - fr:.0f} Nm",
            ha="right", va="center", fontsize=11, color=INK)
    ax.set_ylim(None, 1.22 * float(np.max(r.torque_front)))
    ax.set_xlim(0, 1080)
    ax.set_xticks(np.arange(0, 1081, 90))
    ax.set_xlabel("Eccentric shaft angle, degrees")
    ax.set_ylabel("Torque on the eccentric shaft, Nm")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=11.5)
    fig.savefig(PLOTS / "torque_vs_angle.png", dpi=160)
    plt.close(fig)
    save_csv("plot_torque_vs_angle.csv", ["shaft_deg", "front_nm", "rear_nm", "total_nm"],
             [th_deg, r.torque_front, r.torque_rear, r.torque_trace])


def plot_torque_rpm(spec, params):
    rpm = np.arange(1000.0, 8001.0, 250.0)
    boosts = np.array([0.0, 0.35e5, 0.69e5])
    R, B = np.meshgrid(rpm, boosts, indexing="ij")
    res = th.run_steady(spec, params, R, 1.0, B, max_cycles=60)
    # the stock car: about 10 psi to the torque peak, 62.7 kPa at the power peak
    stock_boost = np.interp(rpm, [spec.pub_torque_rpm, spec.pub_power_rpm],
                            [spec.pub_boost_torque_pa, spec.pub_boost_power_pa])
    stock = th.run_steady(spec, params, rpm, 1.0, stock_boost, max_cycles=60)
    pub_t = spec.pub_power_kw * 1e3 / (spec.pub_power_rpm / th.RPM)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4), sharex=True)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.76, bottom=0.21, wspace=0.17)
    titles(fig, "Mean brake torque and power against engine speed, full throttle",
           "Boost is an input, held constant along each blue line.\n"
           "The model is calibrated to pass through the two published points; it does not predict them.")
    for ax, field, unit, name in ((axes[0], "torque_brake", "Nm", "Brake torque"), (axes[1], "power_kw", "kW", "Brake power")):
        for j, b in enumerate(boosts):
            ax.plot(rpm, getattr(res, field)[:, j], color=BOOST_RAMP[j], label=f"{b / 1e5:.2f} bar boost" if j else "no boost")
        m = rpm >= 2000
        ax.plot(rpm[m], getattr(stock, field)[m], color=INK, lw=1.6, label="stock boost: 0.69 bar to 5000 rpm, 0.63 bar at 6500")
        style(ax)
        ax.set_ylim(0, None)
        ax.set_xlim(1000, 8000)
        ax.set_xlabel("Engine speed, rpm")
        ax.set_title(f"{name}, {unit}", loc="left", fontsize=12.5)
    pts = [(spec.pub_torque_rpm, spec.pub_torque_nm, spec.pub_torque_nm * spec.pub_torque_rpm / th.RPM / 1e3),
           (spec.pub_power_rpm, pub_t, spec.pub_power_kw)]
    for n, (x, tq, kw) in enumerate(pts):
        for ax, y, unit in ((axes[0], tq, "Nm"), (axes[1], kw, "kW")):
            ax.plot(x, y, "o", ms=10, mfc=INK, mec=SURFACE, mew=2, zorder=6,
                    label="published (Mazda): 294 Nm at 5000 rpm, 190 kW at 6500 rpm" if n == 0 and ax is axes[0] else None)
            ax.annotate(f"{y:.0f} {unit}", (x, y), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=11)
    # independent reference: a naturally aspirated 13B measured on a dynamometer
    axes[0].plot([3500, 4000], [176, 180], "s", ms=8, mfc=SURFACE, mec=INK, mew=1.8, zorder=6,
                 label="measured on a naturally aspirated 13B (NASA, NTRS 19890008228); not used for calibration")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=10.5, bbox_to_anchor=(0.5, 0.005), columnspacing=2.5)
    fig.savefig(PLOTS / "torque_vs_rpm.png", dpi=160)
    plt.close(fig)
    save_csv("plot_torque_vs_rpm.csv",
             ["rpm", "torque_nm_boost0", "torque_nm_boost0.35", "torque_nm_boost0.69", "torque_nm_stock_boost",
              "power_kw_boost0", "power_kw_boost0.35", "power_kw_boost0.69", "power_kw_stock_boost", "stock_boost_pa"],
             [rpm, *res.torque_brake.T, stock.torque_brake, *res.power_kw.T, stock.power_kw, stock_boost])


def main():
    spec, params = EngineSpec(), th.ThermoParams()
    PLOTS.mkdir(parents=True, exist_ok=True)
    events = th.PortTables(spec, params).events
    plot_volume(spec, events)
    r = plot_pv(spec, params, events)
    plot_torque_angle(spec, params, r)
    plot_torque_rpm(spec, params)
    print("wrote", *sorted(p.name for p in PLOTS.glob("*.png")))


if __name__ == "__main__":
    main()
