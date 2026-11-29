"""Video (b): slow motion of one chamber through one full cycle (1080 deg of shaft rotation).

    uv run stage1_engine/scripts/render_cycle.py

Left: the front rotor with one chamber coloured by phase.  Right: that chamber's volume and
pressure against shaft angle with a moving cursor, and its current phase, volume, pressure
and temperature.  All values are a playback of the coupled MuJoCo + thermodynamics run.
"""

import io

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from rx7_engine import mjcf, viz  # noqa: E402
from rx7_engine.specs import EngineSpec  # noqa: E402

RPM, THROTTLE = 3000.0, 1.0
FPS = 60
W, H, W3D = 1920, 1080, 1140
PANEL_W = W - W3D
CHAMBER = 0                      # front rotor, chamber 0


def phase_spans(events, spark):
    return [(-540.0, events["io_secondary"], 3), (events["io_secondary"], events["ic"], 0),
            (events["ic"], spark, 1), (spark, events["eo"], 2), (events["eo"], 540.0, 3)]


def build_panel(phi, vol_cc, p_bar, spans):
    """Static chart panel as an RGBA image plus functions mapping data to panel pixels."""
    dpi = 100
    fig = plt.figure(figsize=(PANEL_W / dpi, 6.9), dpi=dpi, facecolor=viz.SURFACE)
    axes = [fig.add_axes([0.135, 0.56, 0.80, 0.36]), fig.add_axes([0.135, 0.10, 0.80, 0.36])]
    for ax, y, title in ((axes[0], vol_cc, "Chamber volume, cc"), (axes[1], p_bar, "Chamber pressure, bar")):
        for a, b, ph in spans:
            ax.axvspan(a, b, color=viz.PHASE_HEX[ph], alpha=0.12, lw=0)
        ax.plot(phi, y, color=viz.INK, lw=2, solid_joinstyle="round")
        ax.set_xlim(-540, 540)
        ax.set_ylim(0, None)
        ax.set_xticks([-540, -270, 0, 270, 540])
        ax.set_title(title, loc="left", fontsize=14, color=viz.INK, pad=8)
        ax.grid(axis="y", color=viz.GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(viz.AXIS)
        ax.tick_params(colors=viz.INK_2, labelsize=12, length=0)
        ax.tick_params(axis="x", pad=9)
    top = axes[0].get_ylim()[1]
    names = {0: "Intake", 1: "Compression", 2: "Power", 3: "Exhaust"}
    for a, b, ph in spans:
        if b - a > 120:                                  # label only the bands wide enough to hold the word
            axes[0].text(0.5 * (a + b), top * 0.965, names[ph], ha="center", va="top", fontsize=11.5, color=viz.INK)
    axes[1].set_xlabel("Shaft angle from firing top dead centre, degrees", fontsize=12.5, color=viz.INK_2, labelpad=8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=viz.SURFACE)
    img = Image.open(buf).convert("RGBA")
    hpx = img.size[1]
    to_px = [lambda x, y, ax=ax: (ax.transData.transform((x, y))[0], hpx - ax.transData.transform((x, y))[1])
             for ax in axes]
    spans_px = [(ax.transData.transform((0, ax.get_ylim()[0]))[1], ax.transData.transform((0, ax.get_ylim()[1]))[1])
                for ax in axes]
    spans_px = [(hpx - a, hpx - b) for a, b in spans_px]
    plt.close(fig)
    return img, to_px, spans_px


def main():
    spec = EngineSpec()
    boost = spec.pub_boost_torque_pa
    rec = viz.recording(RPM, THROTTLE, boost, revs=7.0, sample_deg=1.0)
    phi_all = rec["phi"][:, CHAMBER]
    k0 = int(np.argmax(np.diff(phi_all) < -500.0)) + 1          # first sample after the wrap to -540
    idx = np.arange(k0, k0 + 1081)
    phi = phi_all[idx]
    phi[-1] = 540.0 if phi[-1] < 0 else phi[-1]
    vol = rec["V"][idx, CHAMBER] * 1e6
    pres = rec["P"][idx, CHAMBER] / 1e5
    temp = rec["T"][idx, CHAMBER]
    phase = rec["phase"][idx, CHAMBER].astype(int)
    spark = float(rec["spark"][idx, CHAMBER][np.argmin(np.abs(phi))])
    panel, to_px, spans_px = build_panel(phi, vol, pres, phase_spans(rec["events"], spark))

    view = viz.EngineView(mjcf.build_engine(spec), spec, W3D, H)
    view.hide("front_housing", "pulley", "counterweight_f")
    cam = view.camera((-spec.rotor_z[0], 0.0, 0.312), 1.10, 180.0, 0.0)
    px0, py0 = W3D, 150                                         # panel origin on the frame
    slow = RPM * 6.0 / (1.0 * FPS)

    def frame(i):
        viz.apply_sample(view, rec, int(idx[i]), gas_alpha=0.9, highlight=CHAMBER)
        full = np.full((H, W, 3), 255, dtype=np.uint8)
        full[:, :W3D] = view.render(cam, shadows=False)
        c = viz.Canvas(full)
        viz.header(c, "One chamber through one cycle", f"{RPM:.0f} rpm, full throttle, {boost / 1e5:.2f} bar boost"
                   f"  ·  shown {slow:.0f}× slower")
        c.text((56, H - 70), "Front rotor, one of its three chambers highlighted", 24, color=viz.INK_2)
        c.paste(panel, (px0, py0))
        c.text((px0 + 40, 52), "1080° of shaft rotation = one turn of the rotor", 25, color=viz.INK_2)
        col = viz.PHASE_HEX[phase[i]]
        for j, y in enumerate((vol[i], pres[i])):
            x, yy = to_px[j](phi[i], y)
            y_lo, y_hi = spans_px[j]
            c.draw.line([px0 + x, py0 + y_hi, px0 + x, py0 + y_lo], fill=(25, 25, 25, 150), width=1)
            c.draw.ellipse([px0 + x - 8, py0 + yy - 8, px0 + x + 8, py0 + yy + 8], fill=col, outline="#ffffff", width=2)
        # stat tiles
        ty = py0 + panel.size[1] + 8
        c.draw.rounded_rectangle([px0 + 40, ty + 6, px0 + 64, ty + 30], radius=5, fill=col)
        c.text((px0 + 78, ty), viz.PHASE_NAMES[phase[i]], 30, bold=True)
        angle = f"{phi[i]:+.0f}".replace("-", "−")
        c.text((px0 + PANEL_W - 40, ty + 2), f"{angle}° from firing TDC", 25, color=viz.INK_2, anchor="ra")
        tiles = [("Volume", f"{vol[i]:.0f} cc"), ("Pressure", f"{pres[i]:.1f} bar"), ("Gas temperature", f"{temp[i]:.0f} K")]
        tw = (PANEL_W - 80) / 3
        for j, (label, value) in enumerate(tiles):
            x = px0 + 40 + j * tw
            c.text((x, ty + 62), label, 21, color=viz.INK_2)
            c.text((x, ty + 92), value, 34, bold=True)
        return c.array()

    with viz.VideoWriter(viz.OUTPUTS / "videos" / "b_one_chamber_cycle.mp4", W, H, FPS) as out:
        first = frame(0)
        for _ in range(FPS):
            out.write(first)
        for i in range(len(idx)):
            f = frame(i)
            out.write(f)
            if i in (330, 575):
                Image.fromarray(f).save(viz.OUTPUTS / "videos" / f"b_cycle_still_{i}.png")
        for _ in range(FPS):
            out.write(f)
    print("wrote", out.path, out.frames, "frames")


if __name__ == "__main__":
    main()
