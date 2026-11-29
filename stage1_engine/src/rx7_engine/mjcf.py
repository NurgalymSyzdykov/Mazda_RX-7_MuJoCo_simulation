"""MJCF builder for the 13B-REW.

``build_engine`` writes the part meshes and an MJCF file and returns the path.

Mechanism
---------
* ``eshaft``             hinge about the engine z-axis (the only real degree of freedom)
* ``rotor_f``/``rotor_r`` hinge on the eccentric journal of each rotor
* joint equalities      ``q_rotor = -2/3 q_shaft`` – the 3:2 phasing gears, so each rotor's
                        absolute speed is 1/3 of the shaft's.  No tooth contact is simulated.

Variants (``BuildOptions``)
---------------------------
* ``exploded``   adds slide joints along the shaft so parts can be pulled apart for the
                 exploded-view animation.  Never used for dynamics.
* ``cut_deg``    removes a sector from all housings for a cutaway model.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import geometry as g
from . import meshes as M
from .specs import FRAME, EngineSpec

STEEL = 7850.0
ASSETS = Path(__file__).resolve().parents[2] / "assets"
ROTORS = ("f", "r")


@dataclass(frozen=True)
class BuildOptions:
    name: str = "engine_13b_rew"
    timestep: float = 2.5e-5
    exploded: bool = False
    cut_deg: tuple[float, float] | None = None
    scene: bool = True              # lights and cameras
    floor: bool = False             # ground plane (off: clean studio background)
    gas: bool = True
    gas_rays: int = 49
    engine_pos: tuple[float, float, float] = (0.0, 0.0, 0.30)
    # engine +x (major axis) -> world up, engine +z (flywheel) -> world -x, engine +y -> world +y
    engine_quat: tuple[float, float, float, float] = (0.70710678, 0.0, -0.70710678, 0.0)
    offscreen: tuple[int, int] = (1920, 1080)


# --------------------------------------------------------------------------- mass properties
@dataclass(frozen=True)
class RotatingAssembly:
    mass: float
    z_cm: float
    izz: float
    ixx: float
    parts: tuple            # (name, mass, z0, z1, r_outer) for the README table
    cw_front: dict
    cw_rear: dict
    journal_z: tuple        # ((z0, z1) front, (z0, z1) rear)
    layout: dict


def _cyl(name, r, z0, z1, r_in=0.0, offset=0.0, rho=STEEL):
    m = rho * np.pi * (r * r - r_in * r_in) * (z1 - z0)
    izz = 0.5 * m * (r * r + r_in * r_in) + m * offset * offset
    ixx_own = m * (3 * (r * r + r_in * r_in) + (z1 - z0) ** 2) / 12.0 + 0.5 * m * offset * offset
    return dict(name=name, m=m, z=0.5 * (z0 + z1), izz=izz, ixx_own=ixx_own, z0=z0, z1=z1, r=r)


def _sector_props(r0, r1, span):
    area = 0.5 * span * (r1 * r1 - r0 * r0)
    rc = (2.0 / 3.0) * (r1**3 - r0**3) / (r1 * r1 - r0 * r0) * np.sin(0.5 * span) / (0.5 * span)
    return area, rc


def rotating_assembly(spec: EngineSpec) -> RotatingAssembly:
    """Eccentric shaft + pulley + counterweights + flywheel as one rigid body.

    Masses come from the drawn geometry at steel density; the flywheel is scaled to
    ``spec.flywheel_mass``.  The two counterweights are sized to cancel the rocking couple of
    the rotors and eccentric journals (which are 180 deg apart, so forces already cancel).
    """
    zf, zr = spec.rotor_z
    hb = 0.5 * spec.b
    cb = spec.gear_face_width + 0.002
    rj, rm = 0.5 * spec.rotor_journal_d, 0.5 * spec.main_journal_d
    z_front, z_rear = spec.z_front_face, spec.z_rear_face
    jz_f = (zf - hb + cb + 0.0008, zf + hb + 0.003)
    jz_r = (zr - hb - 0.003, zr + hb - cb - 0.0008)
    lay = dict(
        shaft=(z_front - 0.085, z_rear + 0.012 + spec.flywheel_thickness + 0.004),
        pulley=(z_front - 0.080, z_front - 0.052),
        cw_front_z=z_front - 0.030,
        fly_z0=z_rear + 0.012,
        web=(jz_f[1], jz_r[0]),
    )
    fz0 = lay["fly_z0"]
    ft = spec.flywheel_thickness
    parts = [
        _cyl("main shaft front", rm, lay["shaft"][0], jz_f[0]),
        _cyl("front journal", rj, *jz_f, offset=spec.e),
        _cyl("centre web", 0.030, *lay["web"]),
        _cyl("rear journal", rj, *jz_r, offset=spec.e),
        _cyl("main shaft rear", rm, jz_r[1], lay["shaft"][1]),
        _cyl("front pulley", spec.front_pulley_radius, *lay["pulley"], r_in=rm, rho=2700.0),
    ]
    fly = [
        _cyl("flywheel hub", 0.062, fz0, fz0 + ft, r_in=rm),
        _cyl("flywheel web", 0.108, fz0 + 0.008, fz0 + 0.020, r_in=0.062),
        _cyl("flywheel rim", spec.flywheel_radius, fz0, fz0 + ft, r_in=0.108),
    ]
    scale = spec.flywheel_mass / sum(p["m"] for p in fly)
    for p in fly:
        p["m"] *= scale
        p["izz"] *= scale
        p["ixx_own"] *= scale
    parts += fly

    # rocking couple: (rotor + journal) * e at +-z, cancelled by two counterweights
    m_j = STEEL * np.pi * rj * rj * (jz_f[1] - jz_f[0])
    unbalance = (spec.rotor_mass + m_j) * spec.e
    z_cwf = lay["cw_front_z"]
    z_cwr = fz0 - 0.003          # sits on the engine side of the flywheel
    u_cw = unbalance * (zr - zf) / (z_cwr - z_cwf)
    cws = {}
    for key, r0, r1, span, zc in (("front", 0.028, 0.078, np.radians(160), z_cwf),
                                  ("rear", 0.062, 0.122, np.radians(120), z_cwr)):
        area, rc = _sector_props(r0, r1, span)
        t = u_cw / (STEEL * area * rc)
        m = STEEL * area * t
        cws[key] = dict(r0=r0, r1=r1, span=span, t=t, m=m, rc=rc, z=zc, u=u_cw)
        izz = m * 0.5 * (r0 * r0 + r1 * r1)
        parts.append(dict(name=f"{key} counterweight", m=m, z=zc, izz=izz, ixx_own=0.5 * izz + m * t * t / 12,
                          z0=zc - 0.5 * t, z1=zc + 0.5 * t, r=r1))

    mass = sum(p["m"] for p in parts)
    z_cm = sum(p["m"] * p["z"] for p in parts) / mass
    izz = sum(p["izz"] for p in parts)
    ixx = sum(p["ixx_own"] + p["m"] * (p["z"] - z_cm) ** 2 for p in parts)
    table = tuple((p["name"], p["m"], p["z0"], p["z1"], p["r"]) for p in parts)
    return RotatingAssembly(mass, z_cm, izz, ixx, table, cws["front"], cws["rear"], (jz_f, jz_r), lay)


def rotor_inertia(spec: EngineSpec) -> tuple[float, float]:
    """(Izz, Ixx) of a rotor: uniform prism with the rotor outline, scaled to the weighed mass."""
    k2 = g.rotor_polar_inertia_per_mass(spec, 0.5 * spec.rotor_journal_d)
    izz = spec.rotor_mass * k2
    return izz, 0.5 * izz + spec.rotor_mass * spec.b**2 / 12.0


def effective_inertia(spec: EngineSpec) -> float:
    """Inertia of the whole mechanism reflected to the shaft [kg m^2]."""
    ra = rotating_assembly(spec)
    izz_r, _ = rotor_inertia(spec)
    return ra.izz + spec.n_rotors * (izz_r / 9.0 + spec.rotor_mass * spec.e**2)


# --------------------------------------------------------------------------- XML helpers
def _f(x) -> str:
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.9g}"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, str):
        return x
    return " ".join(_f(v) for v in x)


def _el(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.rstrip("_"): _f(v) for k, v in attrs.items() if v is not None})


def _zquat(a: float):
    return (np.cos(0.5 * a), 0.0, 0.0, np.sin(0.5 * a))


def _quat_z_to(v):
    """Quaternion turning +z onto unit vector v."""
    v = np.asarray(v, dtype=float)
    v = v / np.linalg.norm(v)
    c = np.cross([0, 0, 1.0], v)
    w = 1.0 + v[2]
    if w < 1e-9:
        return (0.0, 1.0, 0.0, 0.0)
    q = np.array([w, *c])
    return tuple(q / np.linalg.norm(q))


MATERIALS = {
    # name: (rgba, specular, shininess, emission, reflectance)
    "aluminium": ((0.63, 0.66, 0.71, 1), 0.40, 0.50, 0.0, 0.0),
    "cast_iron": ((0.40, 0.42, 0.46, 1), 0.20, 0.30, 0.0, 0.0),
    "rotor":     ((0.80, 0.78, 0.73, 1), 0.35, 0.50, 0.0, 0.0),
    "steel":     ((0.60, 0.64, 0.70, 1), 0.70, 0.80, 0.0, 0.0),
    "journal":   ((0.72, 0.75, 0.80, 1), 0.80, 0.90, 0.0, 0.0),
    "brass":     ((0.85, 0.62, 0.20, 1), 0.50, 0.70, 0.0, 0.0),
    "bronze":    ((0.66, 0.46, 0.27, 1), 0.40, 0.60, 0.0, 0.0),
    "seal":      ((0.10, 0.10, 0.11, 1), 0.30, 0.40, 0.0, 0.0),
    "seal_line": ((0.30, 0.31, 0.34, 1), 0.40, 0.60, 0.0, 0.0),
    "flywheel":  ((0.27, 0.28, 0.31, 1), 0.40, 0.60, 0.0, 0.0),
    "port":      ((0.06, 0.06, 0.07, 1), 0.10, 0.10, 0.0, 0.0),
    "ceramic":   ((0.92, 0.92, 0.90, 1), 0.50, 0.80, 0.0, 0.0),
    "plug":      ((0.62, 0.61, 0.58, 1), 0.60, 0.70, 0.0, 0.0),
    "mark":      ((0.90, 0.15, 0.10, 1), 0.30, 0.30, 0.3, 0.0),
    "gas":       ((0.50, 0.50, 0.50, 1), 0.00, 0.00, 0.25, 0.0),
    "spark":     ((1.00, 0.95, 0.70, 0), 0.00, 0.00, 1.00, 0.0),
    "floor":     ((0.93, 0.94, 0.95, 1), 0.10, 0.10, 0.0, 0.08),
}

# geom groups, toggled by the render scripts
GROUP = dict(rotating=0, rotor_housing=1, side_housing=2, gas=3, detail=4, hidden=5)


class _Builder:
    def __init__(self, spec: EngineSpec, opts: BuildOptions, out_dir: Path):
        self.spec, self.opts = spec, opts
        self.out_dir = Path(out_dir)
        self.mesh_dir = self.out_dir / "meshes" / opts.name
        self.root = ET.Element("mujoco", model=opts.name)
        self.asset = None
        self.mesh_names: set[str] = set()
        self.cut = None if opts.cut_deg is None else M.cut_wedge(*opts.cut_deg)
        self.ra = rotating_assembly(spec)

    # ---- assets
    def mesh(self, name: str, mesh: M.Mesh) -> str:
        if name not in self.mesh_names:
            mesh.write_obj(self.mesh_dir / f"{name}.obj")
            _el(self.asset, "mesh", name=name, file=f"{self.opts.name}/{name}.obj")
            self.mesh_names.add(name)
        return name

    def mgeom(self, body, name, mesh, material, group, **kw):
        """Mesh geom; ``mesh`` is a Mesh (registered under the geom's name) or the name of one already registered."""
        if isinstance(mesh, M.Mesh) and len(mesh.f) < 4:
            return None                    # the part lies entirely inside the cutaway sector
        mesh_name = self.mesh(name, mesh) if isinstance(mesh, M.Mesh) else mesh
        return _el(body, "geom", name=name, type="mesh", mesh=mesh_name, material=material, group=group, **kw)

    def cyl(self, body, name, r, p0, p1, material, group):
        return _el(body, "geom", name=name, type="cylinder", size=(r,), fromto=(*p0, *p1), material=material, group=group)

    def static_body(self, parent, name: str):
        """Fixed sub-assembly; gets a slide joint along the shaft in the exploded variant."""
        b = _el(parent, "body", name=name)
        if self.opts.exploded:
            _el(b, "inertial", pos=(0, 0, 0), mass=1.0, diaginertia=(0.01, 0.01, 0.01))
            _el(b, "joint", name=f"x_{name}", type="slide", axis=(0, 0, 1))
        return b

    # ---- top level
    def build(self) -> Path:
        o = self.opts
        _el(self.root, "compiler", angle="radian", meshdir="../meshes", autolimits="true")
        opt = _el(self.root, "option", timestep=o.timestep, integrator="implicitfast", gravity=(0, 0, -9.81))
        _el(opt, "flag", contact="disable")
        vis = _el(self.root, "visual")
        _el(vis, "global", offwidth=o.offscreen[0], offheight=o.offscreen[1], azimuth=140, elevation=-20)
        _el(vis, "quality", shadowsize=8192, offsamples=8)
        _el(vis, "headlight", ambient=(0.30, 0.30, 0.32), diffuse=(0.26, 0.26, 0.26), specular=(0.12, 0.12, 0.12))
        _el(vis, "map", znear=0.02, zfar=60)
        _el(vis, "rgba", haze=(0.96, 0.97, 0.98, 1))
        _el(self.root, "statistic", center=o.engine_pos, extent=0.7)
        dflt = _el(self.root, "default")
        _el(dflt, "geom", contype=0, conaffinity=0, density=0)
        _el(dflt, "site", size=(0.0015,), rgba=(1, 0, 0, 0))
        _el(dflt, "joint", damping=0, armature=0)

        self.asset = _el(self.root, "asset")
        _el(self.asset, "texture", type="skybox", builtin="gradient", rgb1=(0.99, 0.99, 1.0), rgb2=(0.86, 0.89, 0.93),
            width=64, height=512)
        for name, (rgba, spec_, shin, emis, refl) in MATERIALS.items():
            _el(self.asset, "material", name=name, rgba=rgba, specular=spec_, shininess=shin, emission=emis,
                reflectance=refl)

        world = _el(self.root, "worldbody")
        if o.scene and o.floor:
            _el(world, "geom", name="floor", type="plane", size=(4, 4, 0.1), material="floor")
        if o.scene:
            _el(world, "light", name="key", pos=(1.2, -1.4, 2.4), dir=(-0.45, 0.5, -0.75), directional="true",
                diffuse=(0.50, 0.50, 0.48), specular=(0.30, 0.30, 0.30), castshadow="true")
            _el(world, "light", name="fill", pos=(-1.5, 1.5, 1.5), dir=(0.6, -0.6, -0.5), directional="true",
                diffuse=(0.20, 0.21, 0.24), specular=(0.08, 0.08, 0.08), castshadow="false")
            _el(world, "camera", name="front", pos=(1.25, 0, o.engine_pos[2]), xyaxes=(0, 1, 0, 0, 0, 1), fovy=30)
            _el(world, "camera", name="three_quarter", pos=(0.95, 0.85, 0.75), xyaxes=(-0.67, 0.74, 0, -0.25, -0.23, 0.94),
                fovy=35)
        eng = _el(world, "body", name="engine", pos=o.engine_pos, quat=o.engine_quat)
        self.static_parts(eng)
        self.rotating_parts(eng)
        if o.gas:
            self.gas(eng)

        eq = _el(self.root, "equality")
        for r in ROTORS:
            # 3:2 phasing gears.  Stiff critically damped constraint: time constant 4 steps.
            _el(eq, "joint", name=f"gear_{r}", joint1=f"rotor_{r}", joint2="eshaft",
                polycoef=(0, -2.0 / 3.0, 0, 0, 0), solref=(4 * o.timestep, 1.0), solimp=(0.999, 0.9999, 1e-4, 0.5, 2))

        act = _el(self.root, "actuator")
        _el(act, "motor", name="shaft_torque", joint="eshaft", gear=(1,), ctrlrange=(-2000, 2000))

        sens = _el(self.root, "sensor")
        _el(sens, "jointpos", name="shaft_angle", joint="eshaft")
        _el(sens, "jointvel", name="shaft_speed", joint="eshaft")
        for r in ROTORS:
            # "xbody" = the body frame itself ("body" would mean its inertial frame)
            _el(sens, "frameangvel", name=f"rotor_{r}_angvel", objtype="xbody", objname=f"rotor_{r}",
                reftype="xbody", refname="engine")
            for k in range(3):
                _el(sens, "framepos", name=f"apex_{r}{k}", objtype="site", objname=f"apex_{r}{k}",
                    reftype="xbody", refname="engine")

        ET.indent(self.root, space="  ")
        path = self.out_dir / "mjcf" / f"{o.name}.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        header = ("<!-- Mazda 13B-REW twin-rotor Wankel engine.  Generated by rx7_engine.mjcf; do not edit by hand.\n"
                  "     Engine frame: +z shaft axis towards the flywheel, +x major axis, +y spark-plug side. -->\n")
        path.write_text(header + ET.tostring(self.root, encoding="unicode") + "\n")
        return path

    # ---- fixed parts
    def static_parts(self, eng):
        sp = self.spec
        zf, zr = sp.rotor_z
        hb = 0.5 * sp.b
        ports = g.build_ports(sp)
        cut = self.cut
        sfx = "" if cut is None else "_cut"
        rh_mesh = M.rotor_housing_mesh(sp, cut)
        sleeve = M.exhaust_sleeve_mesh(sp)
        plugs = g.plug_bore_parameters(sp)

        for i, r in enumerate(ROTORS):
            z = sp.rotor_z[i]
            b = self.static_body(eng, f"rotor_housing_{r}")
            self.mgeom(b, f"rotor_housing_{r}", self.mesh("rotor_housing" + sfx, rh_mesh), "aluminium",
                       GROUP["rotor_housing"], pos=(0, 0, z))
            self.mgeom(b, f"exhaust_sleeve_{r}", self.mesh("exhaust_sleeve", sleeve), "port", GROUP["detail"],
                       pos=(0, 0, z))
            for key, t in plugs.items():
                self.spark_plug(b, f"{r}_{key[0].upper()}", t, z)

        # side housings: front (secondary port), intermediate (primary ports both faces), rear (secondary)
        gear_bore = 0.5 * sp.main_journal_d + 0.008
        defs = [
            ("front_housing", sp.z_front_face, zf - hb, gear_bore, None, ports.intake_secondary),
            ("intermediate_housing", zf + hb, zr - hb, 0.5 * sp.intermediate_bore_d, ports.intake_primary,
             ports.intake_primary),
            ("rear_housing", zr + hb, sp.z_rear_face, gear_bore, ports.intake_secondary, None),
        ]
        for name, z0, z1, bore, lo, hi in defs:
            b = self.static_body(eng, name)
            self.mgeom(b, name, self.mesh(name + sfx, M.side_housing_mesh(sp, z0, z1, bore, lo, hi, cut)), "cast_iron",
                       GROUP["side_housing"])
            if lo is not None:
                self.mgeom(b, f"{name}_port_lo", M.port_floor_mesh(sp, lo, z0, +1.0, cut), "port", GROUP["side_housing"])
            if hi is not None:
                self.mgeom(b, f"{name}_port_hi", M.port_floor_mesh(sp, hi, z1, -1.0, cut), "port", GROUP["side_housing"])
            if name == "front_housing":
                self.mgeom(b, "stationary_gear_f", M.stationary_gear_mesh(sp, z1 - 0.004, z1 + sp.gear_face_width),
                           "brass", GROUP["detail"])
            if name == "rear_housing":
                self.mgeom(b, "stationary_gear_r", M.stationary_gear_mesh(sp, z0 - sp.gear_face_width, z0 + 0.004),
                           "brass", GROUP["detail"])

    def spark_plug(self, body, tag: str, t: float, z: float):
        sp = self.spec
        p = g.housing_point(sp, t)
        n = g.housing_normal(sp, t)
        at = lambda d: (*(p + d * n), z)
        w = sp.housing_wall
        rt = 0.5 * sp.plug_thread_d
        self.cyl(body, f"plug_{tag}_tip", 0.0022, at(-0.0004), at(0.004), "plug", GROUP["detail"])
        self.cyl(body, f"plug_{tag}_thread", rt, at(0.003), at(w + 0.004), "plug", GROUP["detail"])
        self.cyl(body, f"plug_{tag}_hex", rt + 0.0035, at(w + 0.004), at(w + 0.016), "plug", GROUP["detail"])
        self.cyl(body, f"plug_{tag}_insulator", rt - 0.0015, at(w + 0.016), at(w + 0.044), "ceramic", GROUP["detail"])
        self.cyl(body, f"plug_{tag}_terminal", 0.003, at(w + 0.044), at(w + 0.052), "plug", GROUP["detail"])
        _el(body, "site", name=f"plug_{tag}", pos=at(0.0))
        # Spark flash: a bar across the chamber at the plug, invisible until the render scripts light it.
        # It is a marker, not a flame model.  It ends 0.02 mm short of the side walls, i.e. just in front of
        # the rotor's side face, so from the front it reads as a glow at the plug even at top dead centre.
        c = p - 0.003 * n
        hw = 0.5 * sp.b - 0.00002
        _el(body, "geom", name=f"spark_{tag}", type="cylinder", size=(0.007,), fromto=(*c, z - hw, *c, z + hw),
            material="spark", group=GROUP["hidden"])

    # ---- rotating parts
    def rotating_parts(self, eng):
        sp, ra, o = self.spec, self.ra, self.opts
        rm, rj = 0.5 * sp.main_journal_d, 0.5 * sp.rotor_journal_d
        lay = ra.layout
        shaft = _el(eng, "body", name="eshaft")
        _el(shaft, "inertial", pos=(0, 0, ra.z_cm), mass=ra.mass, diaginertia=(ra.ixx, ra.ixx, ra.izz))
        _el(shaft, "joint", name="eshaft", type="hinge", axis=(0, 0, 1))
        if o.exploded:
            _el(shaft, "joint", name="x_eshaft", type="slide", axis=(0, 0, 1))
        G = GROUP["rotating"]
        self.cyl(shaft, "shaft_main", rm, (0, 0, lay["shaft"][0]), (0, 0, lay["shaft"][1]), "steel", G)
        self.cyl(shaft, "shaft_web", 0.030, (0, 0, lay["web"][0]), (0, 0, lay["web"][1]), "steel", G)
        for i, r in enumerate(ROTORS):
            c = sp.e * g.cis(FRAME.ecc_phase[i])
            z0, z1 = ra.journal_z[i]
            self.cyl(shaft, f"journal_{r}", rj, (*c, z0), (*c, z1), "journal", G)

        # front pulley + counterweight, flywheel + counterweight: separate bodies only when exploded
        def sub(name):
            if not o.exploded:
                return shaft
            b = _el(shaft, "body", name=name)
            _el(b, "inertial", pos=(0, 0, 0), mass=1.0, diaginertia=(0.01, 0.01, 0.01))
            _el(b, "joint", name=f"x_{name}", type="slide", axis=(0, 0, 1))
            return b

        front = sub("front_pulley")
        self.cyl(front, "pulley", sp.front_pulley_radius, (0, 0, lay["pulley"][0]), (0, 0, lay["pulley"][1]), "flywheel", G)
        self.cyl(front, "pulley_hub", 0.032, (0, 0, lay["pulley"][0] - 0.004), (0, 0, lay["pulley"][1] + 0.004), "steel", G)
        cw = ra.cw_front
        self.mgeom(front, "counterweight_f", M.counterweight_mesh(cw["r0"], cw["r1"], cw["span"],
                   FRAME.ecc_phase[0] + np.pi, cw["z"] - 0.5 * cw["t"], cw["z"] + 0.5 * cw["t"]), "steel", G)
        a = FRAME.ecc_phase[0]
        _el(front, "geom", name="pulley_mark", type="box", size=(0.012, 0.003, 0.0006), material="mark", group=G,
            pos=(*(0.05 * g.cis(a)), lay["pulley"][0] - 0.0004), quat=_zquat(a))

        fly = sub("flywheel")
        fz0, ft = lay["fly_z0"], sp.flywheel_thickness
        self.cyl(fly, "flywheel_hub", 0.062, (0, 0, fz0), (0, 0, fz0 + ft), "flywheel", G)
        self.cyl(fly, "flywheel_web", 0.108, (0, 0, fz0 + 0.008), (0, 0, fz0 + 0.020), "flywheel", G)
        self.mgeom(fly, "flywheel_rim", M.prism(M.disc(sp.flywheel_radius - 0.004, 160).difference(M.disc(0.108, 128)),
                   fz0, fz0 + ft), "flywheel", G)
        self.mgeom(fly, "flywheel_ring_gear", M.ring_gear_mesh(sp.flywheel_radius - 0.004, 96, fz0 + 0.002, fz0 + 0.014),
                   "steel", G)
        cw = ra.cw_rear
        self.mgeom(fly, "counterweight_r", M.counterweight_mesh(cw["r0"], cw["r1"], cw["span"],
                   FRAME.ecc_phase[1] + np.pi, cw["z"] - 0.5 * cw["t"], cw["z"] + 0.5 * cw["t"]), "steel", G)
        for k in range(6):
            ang = k * np.pi / 3
            self.cyl(fly, f"flywheel_bolt{k}", 0.006, (*(0.04 * g.cis(ang)), fz0 + ft - 0.001),
                     (*(0.04 * g.cis(ang)), fz0 + ft + 0.005), "steel", G)
        _el(fly, "geom", name="flywheel_mark", type="box", size=(0.014, 0.004, 0.0006), material="mark", group=G,
            pos=(*(0.122 * g.cis(FRAME.ecc_phase[0])), fz0 + ft + 0.0004), quat=_zquat(FRAME.ecc_phase[0]))

        izz, ixx = rotor_inertia(sp)
        w = sp.b - 2 * sp.rotor_side_clearance
        outline = M.Polygon(g.rotor_profile(sp, 121))
        side_seal = outline.buffer(-0.0036).difference(outline.buffer(-0.0046))
        for i, r in enumerate(ROTORS):
            gamma0 = FRAME.ecc_phase[i]
            c = sp.e * g.cis(gamma0)
            b = _el(shaft, "body", name=f"rotor_{r}", pos=(*c, sp.rotor_z[i]), quat=_zquat(gamma0 / 3.0))
            _el(b, "inertial", pos=(0, 0, 0), mass=sp.rotor_mass, diaginertia=(ixx, ixx, izz))
            _el(b, "joint", name=f"rotor_{r}", type="hinge", axis=(0, 0, 1))
            if o.exploded:
                _el(b, "joint", name=f"x_rotor_{r}", type="slide", axis=(0, 0, 1))
            rm_ = M.rotor_meshes(sp, i)
            self.mgeom(b, f"rotor_{r}_body", rm_["body"], "rotor", G)
            self.mgeom(b, f"rotor_{r}_gear", rm_["gear"], "brass", G)
            self.mgeom(b, f"rotor_{r}_bearing", rm_["bearing"], "bronze", G)
            lines = M.prism(side_seal, -0.5 * w - 6e-5, 0.5 * w + 6e-5)
            for rr in (0.0585, 0.0645):
                lines = lines + M.prism(M.disc(rr + 0.0012, 96).difference(M.disc(rr, 96)), -0.5 * w - 6e-5, 0.5 * w + 6e-5)
            self.mgeom(b, f"rotor_{r}_seals", self.mesh("rotor_seal_lines", lines), "seal_line", G)
            for k in range(3):
                a = k * g.THIRD
                u = g.cis(a)
                h = sp.apex_seal_height
                _el(b, "geom", name=f"apex_seal_{r}{k}", type="box", material="seal", group=G,
                    size=(0.5 * h, 0.5 * sp.apex_seal_thickness, 0.5 * w), pos=(*((sp.R - 0.5 * h) * u), 0), quat=_zquat(a))
                _el(b, "geom", name=f"corner_seal_{r}{k}", type="cylinder", material="seal_line", group=G,
                    size=(0.5 * sp.corner_seal_d, 0.5 * w + 8e-5), pos=(*((sp.R - 0.0075) * u), 0))
                _el(b, "site", name=f"apex_{r}{k}", pos=(*(sp.R * u), 0))

    # ---- chamber gas
    def gas(self, eng):
        shape = M.GasShape(self.spec, self.opts.gas_rays)
        for i, r in enumerate(ROTORS):
            for j in range(3):
                name = f"gas_{r}{j}"
                _el(eng, "geom", name=name, type="mesh", mesh=self.mesh(name, shape.mesh(0.0, i, j)), material="gas",
                    group=GROUP["gas"], rgba=(0.5, 0.6, 0.7, 0.0))


def build_engine(spec: EngineSpec | None = None, opts: BuildOptions | None = None, out_dir: Path | None = None) -> Path:
    """Generate meshes + MJCF; returns the XML path."""
    return _Builder(spec or EngineSpec(), opts or BuildOptions(), out_dir or ASSETS).build()


def model_path(name: str = "engine_13b_rew", spec: EngineSpec | None = None, **opt_kw) -> Path:
    """Path of a built model, building it first if it does not exist yet."""
    path = ASSETS / "mjcf" / f"{name}.xml"
    if not path.exists():
        build_engine(spec, BuildOptions(name=name, **opt_kw))
    return path


# the three models the demo scripts use
VARIANTS = {
    "engine_13b_rew": {},                                          # dynamics + most renders
    "engine_13b_rew_cut": {"cut_deg": (-100.0, 20.0)},             # quarter of every housing removed
    "engine_13b_rew_exploded": {"exploded": True},                 # slide joints for the exploded view
}


def build_all(spec: EngineSpec | None = None) -> dict[str, Path]:
    return {name: build_engine(spec, BuildOptions(name=name, **kw)) for name, kw in VARIANTS.items()}
