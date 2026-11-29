"""Rendering helpers for the car: chase camera, gauge overlay, tyre marks.

Frames come from MuJoCo's offscreen renderer; gauges and text are drawn on top with Pillow,
using the drawing helpers and video writer from stage 1.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from rx7_engine.viz import AXIS, INK, INK_2, Canvas, VideoWriter, ease, font  # noqa: F401  (re-exported)

from . import tyre
from .vehicle import Vehicle

OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"


def video_dir(body: str) -> Path:
    """Where a video goes.  Renders that show the third-party body model are kept in their own
    directory, because they carry its licence (CC BY-NC-SA 4.0); ``videos`` holds the placeholder body."""
    from . import bodymesh

    uses_model = body == "mesh" or (body == "auto" and bodymesh.available())
    return OUTPUTS / ("videos_body_model" if uses_model else "videos")
ACCENT = "#257de0"        # needle / bar colour (one hue; state colours below)
WARN = "#dc3c3d"          # red zone
BOOST = "#f47230"
PSI = 6894.76


class CarCamera:
    """Free camera that follows the car smoothly from behind."""

    def __init__(self, distance: float = 7.0, elevation: float = -14.0, azimuth_offset: float = 20.0,
                 height: float = 0.55, follow: float = 3.0, fixed_azimuth: float | None = None):
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.elevation = distance, elevation
        self.offset, self.height, self.follow, self.fixed = azimuth_offset, height, follow, fixed_azimuth
        self._az = None

    def update(self, tel: dict, dt: float) -> mujoco.MjvCamera:
        self.cam.lookat[:] = [tel["x"], tel["y"], self.height]
        if self.fixed is not None:
            self.cam.azimuth = self.fixed
            return self.cam
        # look along the direction of travel rather than the nose, so slides are visible
        course = math.degrees(tel["yaw"] + (tel["beta"] if tel["speed"] > 3.0 else 0.0)) + self.offset
        if self._az is None:
            self._az = course
        d = (course - self._az + 180.0) % 360.0 - 180.0
        self._az += d * min(self.follow * dt, 1.0)
        self.cam.azimuth = self._az
        return self.cam


class TyreMarks:
    """Dark streaks where a tyre slides, drawn into the scene as flat boxes (visual only)."""

    def __init__(self, car: Vehicle, max_marks: int = 2500, threshold: float = 0.55):
        self.car, self.max, self.threshold = car, max_marks, threshold
        self.marks: list[tuple[np.ndarray, np.ndarray, float]] = []
        self._last = [None] * 4

    def update(self) -> None:
        car = self.car
        o = car.tyre_out
        for i in range(4):
            fz = o[tyre.FZ, i]
            if fz < 200.0:
                self._last[i] = None
                continue
            # how far past the grip peak the tyre is working: combined slip against its peak values
            sliding = math.hypot(o[tyre.KAPPA, i] / 0.11, math.tan(o[tyre.ALPHA, i]) / 0.10)
            p = car.data.xpos[car.wheel_bids[i]].copy()
            p[2] = 0.008                         # just above anything painted on the ground
            if sliding > 1.0 / self.threshold and self._last[i] is not None:
                if np.linalg.norm(p - self._last[i]) > 0.06:
                    self.marks.append((self._last[i], p, min(0.25 + 0.12 * sliding, 0.8)))
                    self._last[i] = p
            else:
                self._last[i] = p
        if len(self.marks) > self.max:
            self.marks = self.marks[-self.max:]

    def draw(self, scene: mujoco.MjvScene, width: float = 0.20) -> None:
        for a, b, alpha in self.marks:
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]
            d = b - a
            length = float(np.linalg.norm(d))
            yaw = math.atan2(d[1], d[0])
            c, s = math.cos(yaw), math.sin(yaw)
            mat = np.array([c, -s, 0, s, c, 0, 0, 0, 1], dtype=np.float64)
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array([0.5 * length + 0.02, 0.5 * width, 0.001]),
                                0.5 * (a + b), mat, np.array([0.03, 0.03, 0.03, alpha], dtype=np.float32))
            scene.ngeom += 1


class CarRenderer:
    def __init__(self, car: Vehicle, width: int = 1920, height: int = 1080, marks: bool = False):
        self.car, self.width, self.height = car, width, height
        self.renderer = mujoco.Renderer(car.model, height, width, max_geom=6000)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 0, 0, 0, 0]          # body and wheels; suspension links hidden
        self.marks = TyreMarks(car) if marks else None

    def render(self, cam: mujoco.MjvCamera | str) -> np.ndarray:
        self.renderer.update_scene(self.car.data, cam, self.opt)
        scene = self.renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0      # the body model has single-sided panels
        if self.marks is not None:
            self.marks.draw(scene)
        return self.renderer.render()

    def close(self) -> None:
        self.renderer.close()


# ---- things painted on the ground (visual only) ----------------------------------------------
def painted_circle(radius: float, centre=(0.0, 0.0), width: float = 0.12, rgba: str = "0.95 0.95 0.95 1", n: int = 160) -> str:
    """A circle painted on the ground, as short flat boxes."""
    seg = 2 * math.pi * radius / n
    out = []
    for k in range(n):
        a = 2 * math.pi * (k + 0.5) / n
        out.append(f'<geom type="box" size="{0.52 * seg:.4f} {0.5 * width:.3f} 0.002" pos="{centre[0] + radius * math.cos(a):.3f} '
                   f'{centre[1] + radius * math.sin(a):.3f} 0.003" euler="0 0 {a + math.pi / 2:.5f}" rgba="{rgba}"/>')
    return "\n    ".join(out)


def drag_strip(length: float = 900.0, lane: float = 4.0, marks=(0.0, 402.336), posts_every: float = 100.0) -> str:
    """Two lane edges, cross lines at the given distances and marker posts beside the lane."""
    white, yellow = "0.95 0.95 0.95 1", "0.98 0.78 0.10 1"
    out = [f'<geom type="box" size="{0.5 * length:.1f} 0.06 0.002" pos="{0.5 * length - 20:.1f} {y:.2f} 0.003" rgba="{white}"/>'
           for y in (-lane, lane)]
    out += [f'<geom type="box" size="0.25 {lane:.2f} 0.002" pos="{x:.3f} 0 0.003" rgba="{yellow}"/>' for x in marks]
    x = posts_every
    while x < length - 20:
        for y in (-lane - 1.5, lane + 1.5):
            out.append(f'<geom type="cylinder" size="0.07 0.6" pos="{x:.1f} {y:.2f} 0.6" rgba="0.95 0.45 0.05 1"/>')
        x += posts_every
    return "\n    ".join(out)


# ---- gauges --------------------------------------------------------------------------------
def _arc_gauge(c: Canvas, centre, radius: float, value: float, vmax: float, label: str, text: str, ticks,
               red_from: float | None = None, colour: str = ACCENT, k: float = 1.0) -> None:
    """A 270-degree dial: recessive track, coloured sweep to the value, big number in the middle."""
    cx, cy = centre
    box = [cx - radius, cy - radius, cx + radius, cy + radius]
    a0, sweep, w = 135.0, 270.0, max(int(round(10 * k)), 3)
    c.draw.arc(box, a0, a0 + sweep, fill=(194, 194, 194, 255), width=w)
    if red_from is not None:
        c.draw.arc(box, a0 + sweep * red_from / vmax, a0 + sweep, fill=WARN, width=w)
    frac = min(max(value / vmax, 0.0), 1.0)
    if frac > 0.002:
        c.draw.arc(box, a0, a0 + sweep * frac, fill=colour, width=w)
    for t in ticks:
        ang = math.radians(a0 + sweep * t / vmax)
        r1, r2, r3 = radius + 8 * k, radius + 18 * k, radius + 36 * k
        c.draw.line([cx + r1 * math.cos(ang), cy + r1 * math.sin(ang), cx + r2 * math.cos(ang), cy + r2 * math.sin(ang)],
                    fill=(102, 102, 102, 255), width=max(int(2 * k), 1))
        c.text((cx + r3 * math.cos(ang), cy + r3 * math.sin(ang)), f"{t:g}", int(17 * k), color=INK_2, anchor="mm")
    c.text((cx, cy - 6 * k), text, int(46 * k), bold=True, anchor="mm")
    c.text((cx, cy + 38 * k), label, int(19 * k), color=INK_2, anchor="mm")


def gauges(c: Canvas, tel: dict, extra: list[tuple[str, str]] | None = None, brake: float = 0.0) -> None:
    """Speed, engine speed, boost and gear, plus pedal bars, in a panel at the bottom left; ``extra`` rows
    (label, value) go in a second panel beside it.  Sizes scale with the frame (designed at 1920 wide)."""
    w, h = c.img.size
    k = w / 1920.0
    x0, y0 = 40 * k, h - 300 * k
    c.panel([x0, y0, x0 + 970 * k, y0 + 270 * k], fill=(255, 255, 255, 222), radius=int(14 * k))
    kmh = tel["speed"] * 3.6
    _arc_gauge(c, (x0 + 150 * k, y0 + 140 * k), 88 * k, kmh, 280.0, "km/h", f"{kmh:.0f}", (0, 70, 140, 210, 280), k=k)
    rpm = tel["rpm"]
    _arc_gauge(c, (x0 + 420 * k, y0 + 140 * k), 88 * k, rpm / 1000.0, 9.0, "rpm × 1000", f"{rpm / 1000.0:.1f}", (0, 3, 6, 9),
               red_from=8.0, k=k)
    psi = max(tel["boost"], 0.0) / PSI
    _arc_gauge(c, (x0 + 690 * k, y0 + 140 * k), 88 * k, psi, 12.0, "boost, psi", f"{psi:.1f}", (0, 4, 8, 12), colour=BOOST, k=k)
    # gear and pedals
    gx = x0 + 878 * k
    c.text((gx, y0 + 34 * k), "gear", int(19 * k), color=INK_2, anchor="mm")
    g = tel["gear_engaged"]
    c.text((gx, y0 + 88 * k), "N" if g == 0 else ("R" if g < 0 else str(g)), int(62 * k), bold=True, anchor="mm")
    for i, (name, val, col) in enumerate((("throttle", tel["throttle"], "#00b894"), ("brake", brake, WARN))):
        bx, by = gx - 60 * k, y0 + (150 + 46 * i) * k
        c.text((bx, by - 22 * k), name, int(17 * k), color=INK_2)
        c.draw.rounded_rectangle([bx, by, bx + 120 * k, by + 12 * k], radius=int(6 * k), fill=(231, 231, 231, 255))
        if val > 0.01:
            c.draw.rounded_rectangle([bx, by, bx + 120 * k * min(val, 1.0), by + 12 * k], radius=int(6 * k), fill=col)
    if extra:
        ex = x0 + 1000 * k
        c.panel([ex, y0, ex + 430 * k, y0 + (26 + 44 * len(extra)) * k], fill=(255, 255, 255, 222), radius=int(14 * k))
        for i, (label, value) in enumerate(extra):
            c.text((ex + 22 * k, y0 + (22 + 44 * i) * k), label, int(22 * k), color=INK_2)
            c.text((ex + 408 * k, y0 + (18 + 44 * i) * k), value, int(27 * k), bold=True, anchor="ra")


def header(c: Canvas, title: str, subtitle: str = "") -> None:
    k = c.img.size[0] / 1920.0
    width = max(c.draw.textlength(title, font=font(int(36 * k), True)), c.draw.textlength(subtitle, font=font(int(23 * k))))
    c.panel([28 * k, 24 * k, 60 * k + width, (138 if subtitle else 92) * k], fill=(255, 255, 255, 215), radius=int(14 * k))
    c.text((44 * k, 36 * k), title, int(36 * k), bold=True)
    if subtitle:
        c.text((44 * k, 88 * k), subtitle, int(23 * k), color=INK_2)
