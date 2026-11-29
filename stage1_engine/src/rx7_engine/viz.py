"""Offscreen rendering of the engine: chamber colouring, spark flashes, overlays, video.

MuJoCo's renderer has no deformable solids, so the gas in each chamber is a mesh whose
vertices are recomputed every frame (``meshes.GasShape``) and re-uploaded to the GPU with
``mjr_uploadMesh``; its colour is set through ``geom_rgba``.  Text, legends and plots are
composited onto the rendered frames with Pillow, which gives proper typography.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import meshes as M
from . import mjcf
from .specs import EngineSpec

# ---- colours -----------------------------------------------------------------------------
# Phase colours: three hues that pass the colour-vision-deficiency separation check against
# each other on a light surface, plus a neutral grey for spent gas.  Always shown with a legend.
PHASE_NAMES = ("Intake", "Compression", "Power", "Exhaust")
PHASE_HEX = ("#257de0", "#00b894", "#f47230", "#5b616b")
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SURFACE = "#ffffff"
ROTOR_HEX = {"front": "#6a4ce2", "rear": "#f2a600"}


def hex_rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


PHASE_RGB = np.array([hex_rgb(h) for h in PHASE_HEX])
FLASH_RGB = np.array([1.0, 0.93, 0.62])


def chamber_rgba(phase, xb, alpha: float = 1.0) -> np.ndarray:
    """Colour of each chamber: its phase colour, brightened towards yellow-white while burning."""
    phase = np.asarray(phase, dtype=int)
    rgb = PHASE_RGB[phase].copy()
    burn = np.where(phase == 2, 4.0 * np.asarray(xb) * (1.0 - np.asarray(xb)), 0.0)     # peaks mid-burn
    rgb = rgb + (FLASH_RGB - rgb) * (0.55 * burn)[..., None]
    return np.concatenate([rgb, np.full(rgb.shape[:-1] + (1,), alpha)], axis=-1)


def spark_intensity(phi, spark_phi, split: float) -> tuple[np.ndarray, np.ndarray]:
    """Flash strength (0..1) of the leading and trailing plug of each rotor from chamber angles (6,)."""
    def pulse(x):
        return np.where((x >= 0) & (x < 22.0), np.clip(1.25 - x / 18.0, 0.0, 1.0), 0.0)
    lead = pulse(np.asarray(phi) - spark_phi).reshape(2, 3).max(axis=1)
    trail = pulse(np.asarray(phi) - spark_phi - split).reshape(2, 3).max(axis=1)
    return lead, trail


# ---- the view ----------------------------------------------------------------------------
class EngineView:
    """A loaded engine model with a renderer and the hooks to pose and colour it."""

    def __init__(self, xml: str | Path | None = None, spec: EngineSpec | None = None, width: int = 1920,
                 height: int = 1080, fovy: float = 24.0):
        self.spec = spec or EngineSpec()
        self.model = mujoco.MjModel.from_xml_path(str(xml or mjcf.model_path()))
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.fovy = fovy
        self.width, self.height = width, height
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[:] = [1, 1, 1, 1, 1, 0]            # group 5 is the "hidden" group
        m = self.model
        self._geom = {m.geom(i).name: i for i in range(m.ngeom)}
        self._group0 = m.geom_group.copy()
        self._rgba0 = m.geom_rgba.copy()
        self._size0 = m.geom_size.copy()
        self._joint_q = {m.joint(i).name: int(m.jnt_qposadr[i]) for i in range(m.njnt)}
        self.engine_body = m.body("engine").id
        self._init_gas()
        mujoco.mj_forward(m, self.data)

    # ---- gas meshes
    def _init_gas(self):
        m = self.model
        self.gas_items = []
        names = [f"gas_{r}{j}" for r in mjcf.ROTORS for j in range(3)]
        if names[0] not in self._geom:
            self.gas_shape = None
            return
        n_vert = int(m.mesh_vertnum[m.geom_dataid[self._geom[names[0]]]])
        self.gas_shape = M.GasShape(self.spec, n_rays=n_vert // 4)
        for idx, name in enumerate(names):
            gid = self._geom[name]
            mid = int(m.geom_dataid[gid])
            adr, n = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.mesh_quat[mid])
            R = R.reshape(3, 3)
            pos = m.mesh_pos[mid].copy()
            # the compiler may reorder vertices: match compiled vertices to ours at theta = 0
            ref = (self.gas_shape.vertices(0.0, idx // 3, idx % 3) - pos) @ R
            d2 = ((m.mesh_vert[adr:adr + n][:, None, :] - ref[None, :, :]) ** 2).sum(-1)
            perm = d2.argmin(axis=1)
            if np.sqrt(d2.min(axis=1).max()) > 1e-6:
                raise RuntimeError(f"cannot map vertices of {name}; rebuild the model")
            self.gas_items.append((gid, mid, adr, n, R, pos, perm))
            m.geom_rbound[gid] = 0.4                         # the shape moves: never frustum-cull it
            m.geom_aabb[gid] = [0, 0, 0, 0.4, 0.4, 0.4]

    def update_gas(self, theta: float, rgba: np.ndarray) -> None:
        """Reshape the six gas meshes for shaft angle ``theta`` and colour them (rgba: (6, 4))."""
        if self.gas_shape is None:
            return
        m = self.model
        self.renderer._gl_context.make_current()
        for idx, (gid, mid, adr, n, R, pos, perm) in enumerate(self.gas_items):
            v = self.gas_shape.vertices(theta, idx // 3, idx % 3)
            m.mesh_vert[adr:adr + n] = (v[perm] - pos) @ R
            mujoco.mjr_uploadMesh(m, self.renderer._mjr_context, mid)
            m.geom_rgba[gid] = rgba[idx]

    def hide_gas(self) -> None:
        for gid, *_ in self.gas_items:
            self.model.geom_rgba[gid, 3] = 0.0
            self.model.geom_group[gid] = mjcf.GROUP["hidden"]

    def show_gas(self) -> None:
        for gid, *_ in self.gas_items:
            self.model.geom_group[gid] = mjcf.GROUP["gas"]

    # ---- visibility and colour
    def match(self, *prefixes: str) -> list[int]:
        return [i for n, i in self._geom.items() if any(n.startswith(p) for p in prefixes)]

    def hide(self, *prefixes: str) -> None:
        self.model.geom_group[self.match(*prefixes)] = mjcf.GROUP["hidden"]

    def show(self, *prefixes: str) -> None:
        ids = self.match(*prefixes)
        self.model.geom_group[ids] = self._group0[ids]

    def set_alpha(self, alpha: float, *prefixes: str) -> None:
        """Make matching geoms translucent (their material colour with the given alpha)."""
        m = self.model
        for i in self.match(*prefixes):
            mat = m.geom_matid[i]
            rgb = m.mat_rgba[mat, :3] if mat >= 0 else self._rgba0[i, :3]
            # rgba equal to MuJoCo's default (0.5, 0.5, 0.5, 1) would be ignored in favour of the material
            m.geom_rgba[i] = [*rgb, min(alpha, 0.999)]

    def set_rgba(self, rgba, *prefixes: str) -> None:
        self.model.geom_rgba[self.match(*prefixes)] = rgba

    def set_sparks(self, lead, trail) -> None:
        """Flash the four plugs: ``lead``/``trail`` = intensity 0..1 per rotor."""
        m = self.model
        for i, r in enumerate(mjcf.ROTORS):
            for tag, val in (("L", lead[i]), ("T", trail[i])):
                gid = self._geom[f"spark_{r}_{tag}"]
                val = float(min(val, 1.0))
                m.geom_group[gid] = mjcf.GROUP["detail"] if val > 0.02 else mjcf.GROUP["hidden"]
                m.geom_rgba[gid] = [1.0, 0.97 - 0.15 * (1 - val), 0.75 - 0.35 * (1 - val), 0.35 + 0.65 * val]
                m.geom_size[gid, 0] = self._size0[gid, 0] * (0.6 + 1.1 * val)

    # ---- pose
    def set_pose(self, theta: float, q_rotor=None, slides: dict | None = None) -> None:
        """Kinematic pose: shaft angle, rotor joint angles (default: ideal gearing), exploded slides."""
        d = self.data
        d.qpos[self._joint_q["eshaft"]] = theta
        for i, r in enumerate(mjcf.ROTORS):
            d.qpos[self._joint_q[f"rotor_{r}"]] = -2.0 / 3.0 * theta if q_rotor is None else q_rotor[i]
        for name, val in (slides or {}).items():
            d.qpos[self._joint_q[f"x_{name}"]] = val
        mujoco.mj_forward(self.model, d)

    # ---- camera and render
    @staticmethod
    def camera(lookat, distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = distance, azimuth, elevation
        return cam

    def render(self, cam: mujoco.MjvCamera, shadows: bool = True) -> np.ndarray:
        self.renderer.update_scene(self.data, cam, self.opt)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        return self.renderer.render()

    def to_world(self, p_engine) -> np.ndarray:
        """Engine-frame point(s) to world."""
        R = self.data.xmat[self.engine_body].reshape(3, 3)
        return np.atleast_2d(p_engine) @ R.T + self.data.xpos[self.engine_body]

    def project(self, p_world) -> np.ndarray:
        """World point(s) to pixel coordinates of the last rendered frame."""
        c0, c1 = self.renderer.scene.camera[0], self.renderer.scene.camera[1]
        pos = 0.5 * (np.array(c0.pos) + np.array(c1.pos))
        fwd, up = np.array(c0.forward), np.array(c0.up)
        right = np.cross(fwd, up)
        v = np.atleast_2d(p_world) - pos
        z = v @ fwd
        half_h = c0.frustum_top / c0.frustum_near
        half_w = half_h * self.width / self.height
        x = (v @ right) / z / half_w
        y = (v @ up) / z / half_h
        return np.column_stack([(x + 1) * 0.5 * self.width, (1 - y) * 0.5 * self.height])

    def close(self) -> None:
        self.renderer.close()


# ---- 2D overlays -------------------------------------------------------------------------
def _font_path(bold: bool) -> str:
    from matplotlib import font_manager
    return font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))


_fonts: dict = {}


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(_font_path(bold), size)
    return _fonts[key]


class Canvas:
    """A frame being annotated.  Coordinates are pixels."""

    def __init__(self, frame: np.ndarray):
        self.img = Image.fromarray(frame).convert("RGBA")
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def text(self, xy, s: str, size: int = 26, color: str = INK, bold: bool = False, anchor: str = "la") -> None:
        self.draw.text(xy, s, font=font(size, bold), fill=color, anchor=anchor)

    def panel(self, box, fill=(255, 255, 255, 215), radius: int = 14, outline=(11, 11, 11, 26)) -> None:
        layer = Image.new("RGBA", self.img.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)
        self.img = Image.alpha_composite(self.img, layer)
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def legend(self, xy, items, size: int = 24, gap: int = 38, swatch: int = 20) -> None:
        """Vertical legend: items = [(hex colour, label), ...]; text stays in ink, the swatch carries colour."""
        x, y = xy
        for col, label in items:
            self.draw.rounded_rectangle([x, y + 4, x + swatch, y + 4 + swatch], radius=4, fill=col)
            self.text((x + swatch + 12, y), label, size)
            y += gap

    def callout(self, anchor_px, label_px, s: str, size: int = 22, align: str = "l") -> None:
        """Leader line from a point on the model to a label."""
        ax, ay = anchor_px
        lx, ly = label_px
        self.draw.line([ax, ay, lx, ly], fill=(25, 25, 25, 200), width=2)
        self.draw.ellipse([ax - 4, ay - 4, ax + 4, ay + 4], fill=(25, 25, 25, 255), outline=(255, 255, 255, 255), width=2)
        w = self.draw.textlength(s, font=font(size))
        pad = 8
        tx = lx + 6 if align == "l" else lx - 6 - w
        self.draw.rounded_rectangle([tx - pad, ly - size * 0.7 - 2, tx + w + pad, ly + size * 0.7 + 2], radius=8,
                                    fill=(255, 255, 255, 225))
        self.text((tx, ly), s, size, anchor="lm")

    def paste(self, rgba: Image.Image, xy) -> None:
        self.img.alpha_composite(rgba, tuple(int(v) for v in xy))
        self.draw = ImageDraw.Draw(self.img, "RGBA")

    def array(self) -> np.ndarray:
        return np.asarray(self.img.convert("RGB"))


def fade(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Cross-fade between two frames."""
    return (a.astype(np.float32) * (1 - t) + b.astype(np.float32) * t).astype(np.uint8)


def ease(t: float) -> float:
    """Smooth 0..1 ramp (zero slope at both ends)."""
    t = min(max(t, 0.0), 1.0)
    return t * t * t * (t * (6 * t - 15) + 10)


class VideoWriter:
    """H.264 MP4 through the ffmpeg binary that ships with imageio-ffmpeg."""

    def __init__(self, path: str | Path, width: int, height: int, fps: int = 60, crf: int = 18):
        import imageio_ffmpeg
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (width, height)
        self.frames = 0
        self.proc = subprocess.Popen(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
             "-crf", str(crf), "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)],
            stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        assert frame.shape[1::-1] == self.size, (frame.shape, self.size)
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {self.path}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---- playing back a recorded run ----------------------------------------------------------
OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
NEUTRAL_GAS = np.array([0.78, 0.80, 0.84])


def recording(rpm: float, throttle: float, boost: float, revs: float, sample_deg: float,
              cache: bool = True) -> dict:
    """Simulate (or load from cache) a run of the coupled engine sampled every ``sample_deg``."""
    import hashlib
    import json
    from .engine import Engine, record_run
    from .thermo import ThermoParams
    key = f"run_{rpm:.0f}rpm_thr{throttle:.2f}_boost{boost / 1e5:.2f}_{revs:.0f}rev_{sample_deg:g}deg"
    path = OUTPUTS / "data" / "cache" / f"{key}.npz"
    # the cache is only valid for the exact model that produced it: parameters and source
    src = Path(__file__).parent
    code = hashlib.md5(b"".join((src / f).read_bytes() for f in ("thermo.py", "engine.py", "geometry.py", "specs.py")))
    stamp = json.dumps([repr(ThermoParams()), repr(EngineSpec()), code.hexdigest()])
    if cache and path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z["stamp"]) == stamp:
            rec = {k: z[k] for k in z.files if k not in ("meta", "stamp")}
            rec.update(json.loads(str(z["meta"])))
            return rec
    rec = record_run(Engine(xml=mjcf.build_engine()), rpm, throttle, boost, revs, sample_deg)
    arrays = {k: v for k, v in rec.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in rec.items() if not isinstance(v, np.ndarray)}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=json.dumps(meta), stamp=stamp, **arrays)
    return rec


def apply_sample(view: EngineView, rec: dict, k: int, gas_alpha: float = 1.0, highlight: int | None = None,
                 slides: dict | None = None, sparks: bool = True) -> None:
    """Pose and colour ``view`` as sample ``k`` of a recording.

    ``highlight`` = index 0..5 of one chamber to colour; the others turn pale and translucent.
    """
    theta = float(rec["theta"][k])
    view.set_pose(theta, rec["q_rotor"][k], slides)
    rgba = chamber_rgba(rec["phase"][k], rec["xb"][k], gas_alpha)
    if highlight is not None:
        pale = np.array([*NEUTRAL_GAS, 0.30 * gas_alpha])
        rgba = np.where((np.arange(6) == highlight)[:, None], rgba, pale)
    view.update_gas(theta, rgba)
    if sparks:
        lead, trail = spark_intensity(rec["phi"][k], rec["spark"][k], rec["trailing_split"])
        if highlight is not None:                      # only the highlighted chamber's rotor sparks visibly
            keep = np.arange(2) == highlight // 3
            lead, trail = lead * keep, trail * keep
        view.set_sparks(lead, trail)
    else:
        view.set_sparks(np.zeros(2), np.zeros(2))


def header(c: Canvas, title: str, subtitle: str = "", xy=(56, 44)) -> None:
    c.text(xy, title, 38, bold=True)
    if subtitle:
        c.text((xy[0], xy[1] + 52), subtitle, 25, color=INK_2)


def phase_legend(c: Canvas, xy, title: str = "Chamber phase") -> None:
    x, y = xy
    c.panel([x - 22, y - 20, x + 250, y + 208])
    c.text((x, y), title, 22, color=INK_2)
    c.legend((x, y + 40), list(zip(PHASE_HEX, PHASE_NAMES)), size=25, gap=40, swatch=22)


def readout(c: Canvas, xy, rows, width: int = 330) -> None:
    """Right-aligned value column: rows = [(label, value), ...]."""
    x, y = xy
    c.panel([x - 22, y - 18, x + width, y + 18 + 44 * len(rows)])
    for i, (label, value) in enumerate(rows):
        c.text((x, y + 8 + 44 * i), label, 23, color=INK_2)
        c.text((x + width - 24, y + 4 + 44 * i), value, 28, bold=True, anchor="ra")
