"""MJCF builder for the car.

Frames
------
Design frame: x forward, y left, z up, origin on the ground under the middle of the wheelbase.
The ``chassis`` body frame sits at the centre of gravity of the curb car (no driver), so the
free joint's velocity is the CG velocity that sideslip is defined at.

Mechanism (28 joint coordinates, less 12 link constraints)
----------------------------------------------------------
* ``root``            free joint of the chassis
* per corner          lower A-arm on a hinge (carries the spring, damper and anti-roll bar),
                      upright on a ball joint at the lower ball joint, wheel on a hinge.
                      The upper A-arm and the tie rod are massless distance constraints
                      (spatial tendons held at fixed length: two for the arm, one for the rod),
                      which leaves two freedoms per corner: suspension travel and wheel spin
                      (the front tie rods end on the rack, so those wheels also steer).
* ``rack``            steering rack on a slider, moved by a position servo
* ``engine``          the flywheel: a hinge about the car's x-axis carrying the engine-side inertia

Driveline, as dry friction that MuJoCo solves implicitly (so things lock and slip by themselves):

* tendon ``clutch`` = engine angle - G * mean rear-wheel angle; its friction-loss limit is the
  clutch's torque capacity.  Changing gear rewrites G.
* tendon ``diff``   = left - right rear wheel angle; its friction-loss limit is the Torsen's
  bias torque.
* brakes            friction loss on each wheel's spin joint.

Wheels do not use MuJoCo contact: tyre forces come from ``tyre.tyre_forces``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import bodymesh
from . import suspension as su
from .powertrain import EngineSpec, engine_inertia
from .specs import G, CarSpec

ASSETS = Path(__file__).resolve().parents[2] / "assets"
CORNERS = ("FL", "FR", "RL", "RR")
RACK_MASS, FLYWHEEL_BODY_MASS = 3.5, 0.5
FIXED_EXTRAS = RACK_MASS + FLYWHEEL_BODY_MASS


@dataclass(frozen=True)
class BuildOptions:
    body: str = "auto"                  # "mesh", "procedural" or "auto" (mesh if it has been converted)
    extra_world: str = ""               # extra MJCF for the world body (cones, markings)
    offscreen: tuple[int, int] = (1920, 1080)
    show_suspension: bool = True


corner_points = su.corner_points


@dataclass(frozen=True)
class MassModel:
    """Masses and inertias the builder uses, derived from the whole-car figures."""

    sprung_mass: float              # mass of the chassis body (the car less its separately modelled parts)
    sprung_pos: np.ndarray          # its CG in the chassis frame (origin at the car's CG)
    sprung_inertia: np.ndarray      # its roll, pitch, yaw inertia about that CG
    total_inertia: np.ndarray       # roll, pitch, yaw of the curb car about its CG
    corner_loads: np.ndarray        # static tyre loads FL, FR, RL, RR with the driver aboard [N]


ENGINE_POS = (0.62, 0.0, 0.36)      # flywheel body: front-midship, behind the front axle line (design frame)


def mass_model(spec: CarSpec, engine: EngineSpec | None = None) -> MassModel:
    """Mass, CG and inertia of the chassis body such that the whole car has the published totals.

    Everything that is its own body in the model (arms, uprights, wheels, steering rack, flywheel)
    is subtracted from the curb car where it actually sits; what is left is the chassis body.
    """
    L, h, m = spec.wheelbase, spec.cg_height, spec.curb_mass
    a = (1.0 - spec.front_weight_frac) * L          # CG to front axle
    b = L - a
    izz = spec.yaw_radius_factor * m * a * b
    total = np.array([spec.roll_inertia, spec.pitch_inertia_ratio * izz, izz])
    cg = np.array([spec.cg_x, 0.0, h])
    pts = corner_points(spec)
    I_e = engine_inertia(engine or EngineSpec())["engine_side"]
    I_s = spec.wheel_spin_inertia
    parts = []                                      # (mass, position in the design frame, own inertia xx yy zz)
    for c in CORNERS:
        P = pts[c].arrays()
        li = 0.5 * (P["lower_front"] + P["lower_rear"])
        parts.append((spec.lower_arm_mass, 0.5 * (li + P["lower_ball"]), (0.04, 0.04, 0.04)))
        parts.append((spec.upright_mass, P["wheel_centre"], (0.09, 0.09, 0.06)))
        parts.append((spec.wheel_rotating_mass, P["wheel_centre"], (0.58 * I_s, I_s, 0.58 * I_s)))
    parts.append((RACK_MASS, np.array([pts["FL"].tie_inner[0], 0.0, pts["FL"].tie_inner[2]]), (0.02, 0.02, 0.02)))
    parts.append((FLYWHEEL_BODY_MASS, np.array(ENGINE_POS), (I_e, 0.5 * I_e + 0.005, 0.5 * I_e + 0.005)))
    m_parts = sum(q[0] for q in parts)
    ms = m - m_parts
    first = sum(q[0] * (q[1] - cg) for q in parts)
    s_pos = -first / ms                              # chassis-body CG relative to the car's CG
    inertia = total.copy()
    for mass, pos, own in parts + [(ms, cg + s_pos, (0.0, 0.0, 0.0))]:
        d = pos - cg
        inertia -= np.asarray(own) + mass * np.array([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2])
    # static loads with the driver: moments about the axles and the centreline
    dx, dy, _ = spec.driver_pos
    xd = dx - spec.cg_x                              # driver ahead of the CG
    wf = (m * G * b + spec.driver_mass * G * (b + xd)) / L
    wr = (m + spec.driver_mass) * G - wf
    lat = spec.driver_mass * G * dy                  # moment shifting load to the left
    loads = np.array([wf / 2 + lat * (wf / (wf + wr)) / spec.track_front, wf / 2 - lat * (wf / (wf + wr)) / spec.track_front,
                      wr / 2 + lat * (wr / (wf + wr)) / spec.track_rear, wr / 2 - lat * (wr / (wf + wr)) / spec.track_rear])
    return MassModel(ms, s_pos, inertia, total, loads)


def spring_setup(spec: CarSpec) -> dict[str, dict]:
    """Hinge stiffness, damping, travel limits and first-guess preload of each corner's lower arm."""
    pts = corner_points(spec)
    mm = mass_model(spec)
    out = {}
    for i, c in enumerate(CORNERS):
        front = c[0] == "F"
        sw = su.sweep(pts[c[0] + "L"], travel=(-spec.droop_travel, spec.bump_travel), n=41)
        lever = sw["dz_dtheta"]
        k_wheel = spec.wheel_rate_front if front else spec.wheel_rate_rear
        m_corner = mm.corner_loads[i] / G - spec.unsprung_corner
        zeta = spec.damping_ratio_front if front else spec.damping_ratio_rear
        c_wheel = 2.0 * zeta * np.sqrt(k_wheel * m_corner)
        k_t = k_wheel * lever**2
        out[c] = dict(k_wheel=k_wheel, c_wheel=c_wheel, lever=lever, stiffness=k_t, damping=c_wheel * lever**2,
                      preload_angle=-(m_corner * G) * lever / k_t, range=(float(sw["theta"][0]), float(sw["theta"][-1])),
                      ride_freq=float(np.sqrt(k_wheel / m_corner) / (2 * np.pi)))
    return out


def roll_stiffness(spec: CarSpec) -> dict:
    """Roll stiffness of each axle from springs and bars [Nm/rad], and the front share."""
    s = spring_setup(spec)
    kf = 0.5 * s["FL"]["k_wheel"] * spec.track_front**2 + spec.arb_roll_front
    kr = 0.5 * s["RL"]["k_wheel"] * spec.track_rear**2 + spec.arb_roll_rear
    return dict(front=kf, rear=kr, front_share=kf / (kf + kr))


def _f(v) -> str:
    if isinstance(v, (int, float, np.floating, np.integer)):
        return f"{float(v):.7g}"
    return " ".join(f"{float(x):.7g}" for x in v)


def _quat_camber_toe(camber: float, toe: float, left: bool) -> np.ndarray:
    """Wheel orientation in the upright frame for static camber and toe (signs as in ``suspension``)."""
    side = 1.0 if left else -1.0
    ax = -camber * side          # rotation about x: negative camber leans the top in
    az = -toe * side             # rotation about z: toe-in turns the left wheel to the right
    cx, sx, cz, sz = np.cos(ax / 2), np.sin(ax / 2), np.cos(az / 2), np.sin(az / 2)
    # q = qz * qx
    return np.array([cz * cx, cz * sx, sz * sx, sz * cx])


def build_car(spec: CarSpec | None = None, engine: EngineSpec | None = None, opts: BuildOptions | None = None,
              spring_refs: dict[str, float] | None = None) -> str:
    """MJCF of the car as a string.

    ``spring_refs`` = hinge spring reference angle per corner (from the ride-height calibration);
    defaults to the analytic first guess.
    """
    spec, engine, opts = spec or CarSpec(), engine or EngineSpec(), opts or BuildOptions()
    pts = corner_points(spec)
    mm = mass_model(spec, engine)
    springs = spring_setup(spec)
    origin = np.array([spec.cg_x, 0.0, spec.cg_height])       # chassis frame origin in the design frame
    inert = engine_inertia(engine)
    t = spec.tyre
    R = t.radius

    def loc(p):                                               # design frame -> chassis frame
        return np.asarray(p, dtype=float) - origin

    bodies, tendons, equalities, sites = [], [], [], []
    # Clutch, differential and brakes are dry friction (MuJoCo "frictionloss").  The solver's friction
    # is slightly soft, which shows as creep under load; these settings make it stiff enough that a
    # locked clutch slips less than 0.02 % and a locked wheel turns less than 0.01 rad/s.
    dry = f'solreffriction="{_f(2.0 * spec.timestep)} 1" solimpfriction="0.999 0.9999 0.001"'
    rack_sites = []
    rack_z = pts["FL"].tie_inner[2]
    rack_x = pts["FL"].tie_inner[0]
    for c in CORNERS:
        P = {k: loc(v) for k, v in pts[c].arrays().items()}
        left, front = c[1] == "L", c[0] == "F"
        sp = springs[c]
        li = 0.5 * (P["lower_front"] + P["lower_rear"])
        axis = (1, 0, 0) if left else (-1, 0, 0)              # positive angle = bump on both sides
        ref = spring_refs[c] if spring_refs else sp["preload_angle"]
        wq = _quat_camber_toe(pts[c].static_camber, pts[c].static_toe, left)
        I_s = spec.wheel_spin_inertia
        m_rot = spec.wheel_rotating_mass
        vis = "2" if opts.show_suspension else "4"
        bodies.append(f"""
      <body name="lower_{c}" pos="{_f(li)}">
        <joint name="susp_{c}" type="hinge" axis="{_f(axis)}" stiffness="{_f(sp['stiffness'])}"
               springref="{_f(ref)}" damping="{_f(sp['damping'])}" range="{_f(sp['range'])}"
               solreflimit="0.03 1" armature="0.02"/>
        <inertial pos="{_f(0.5 * (P['lower_ball'] - li))}" mass="{_f(spec.lower_arm_mass)}" diaginertia="0.04 0.04 0.04"/>
        <geom class="link" fromto="{_f(P['lower_front'] - li)} {_f(P['lower_ball'] - li)}" size="0.014" group="{vis}"/>
        <geom class="link" fromto="{_f(P['lower_rear'] - li)} {_f(P['lower_ball'] - li)}" size="0.014" group="{vis}"/>
        <body name="upright_{c}" pos="{_f(P['lower_ball'] - li)}">
          <joint name="ball_{c}" type="ball" damping="1.0" armature="0.01"/>
          <inertial pos="{_f(P['wheel_centre'] - P['lower_ball'])}" mass="{_f(spec.upright_mass)}" diaginertia="0.09 0.09 0.06"/>
          <geom class="link" fromto="0 0 0 {_f(P['upper_ball'] - P['lower_ball'])}" size="0.02" rgba="0.45 0.46 0.5 1" group="{vis}"/>
          <geom class="link" fromto="{_f(P['wheel_centre'] - P['lower_ball'])} {_f(P['tie_outer'] - P['lower_ball'])}"
                size="0.012" rgba="0.45 0.46 0.5 1" group="{vis}"/>
          CALIPER_{c}
          <site name="ubj_{c}" pos="{_f(P['upper_ball'] - P['lower_ball'])}"/>
          <site name="tie_out_{c}" pos="{_f(P['tie_outer'] - P['lower_ball'])}"/>
          <body name="wheel_{c}" pos="{_f(P['wheel_centre'] - P['lower_ball'])}" quat="{_f(wq)}">
            <joint name="spin_{c}" type="hinge" axis="0 1 0" {dry}/>
            <inertial pos="0 0 0" mass="{_f(m_rot)}" diaginertia="{_f((0.58 * I_s, I_s, 0.58 * I_s))}"/>
            WHEEL_GEOMS_{c}
          </body>
        </body>
      </body>""")
        sites.append(f'<site name="up_f_{c}" pos="{_f(P["upper_front"])}"/><site name="up_r_{c}" pos="{_f(P["upper_rear"])}"/>')
        for tag in ("f", "r"):
            tendons.append(f'<spatial name="upper_{tag}_{c}" class="rod"><site site="up_{tag}_{c}"/><site site="ubj_{c}"/></spatial>')
            equalities.append(f'<tendon name="upper_{tag}_{c}" tendon1="upper_{tag}_{c}" class="rigid"/>')
        tendons.append(f'<spatial name="tie_{c}" class="rod" rgba="0.75 0.62 0.2 1"><site site="tie_in_{c}"/><site site="tie_out_{c}"/></spatial>')
        equalities.append(f'<tendon name="tie_{c}" tendon1="tie_{c}" class="rigid"/>')
        if front:
            rack_sites.append(f'<site name="tie_in_{c}" pos="{_f((0.0, P["tie_inner"][1], 0.0))}"/>')
        else:
            sites.append(f'<site name="tie_in_{c}" pos="{_f(P["tie_inner"])}"/>')

    # anti-roll bars: tendon length = left angle - right angle, with stiffness
    for axle, k_roll, track in (("F", spec.arb_roll_front, spec.track_front), ("R", spec.arb_roll_rear, spec.track_rear)):
        lever = springs[axle + "L"]["lever"]
        k_ten = k_roll * lever**2 / track**2
        tendons.append(f'<fixed name="arb_{axle}" stiffness="{_f(k_ten)}" springlength="0">'
                       f'<joint joint="susp_{axle}L" coef="1"/><joint joint="susp_{axle}R" coef="-1"/></fixed>')
    g1 = spec.driveline.gears[0] * spec.driveline.final_drive
    tendons.append(f'<fixed name="clutch" frictionloss="0" {dry}>'
                   f'<joint joint="engine" coef="1"/><joint joint="spin_RL" coef="{_f(-0.5 * g1)}"/>'
                   f'<joint joint="spin_RR" coef="{_f(-0.5 * g1)}"/></fixed>')
    tendons.append(f'<fixed name="diff" frictionloss="0" {dry}>'
                   '<joint joint="spin_RL" coef="1"/><joint joint="spin_RR" coef="-1"/></fixed>')

    use_mesh = opts.body == "mesh" or (opts.body == "auto" and bodymesh.available())
    mesh = bodymesh.body_xml(origin) if use_mesh else None
    asset_xml, body_geoms = (mesh["assets"], mesh["body"]) if mesh else ("", procedural_body(spec, origin))
    wheel_default = (f'<geom type="cylinder" size="{_f(R)} {_f(0.5 * t.width)}" euler="1.5708 0 0" rgba="0.07 0.07 0.08 1" group="1"/>'
                     f'<geom type="cylinder" size="{_f(0.215)} {_f(0.5 * t.width + 0.002)}" euler="1.5708 0 0" rgba="0.72 0.73 0.76 1" group="1"/>'
                     f'<geom type="box" size="0.19 {_f(0.5 * t.width + 0.004)} 0.022" rgba="0.25 0.25 0.27 1" group="1"/>')
    xml_bodies = "".join(bodies)
    for c in CORNERS:
        if mesh:
            side = mesh["wheels"][c[1]]
            xml_bodies = xml_bodies.replace(f"WHEEL_GEOMS_{c}", "".join(side["rotating"]))
            xml_bodies = xml_bodies.replace(f"CALIPER_{c}", "".join(
                g.replace("<geom ", f'<geom pos="{_f(loc(pts[c].wheel_centre) - loc(pts[c].lower_ball))}" ') for g in side["caliper"]))
        else:
            xml_bodies = xml_bodies.replace(f"WHEEL_GEOMS_{c}", wheel_default).replace(f"CALIPER_{c}", "")

    eng_pos = loc(ENGINE_POS)
    I_e = inert["engine_side"]
    return f"""<!-- Mazda RX-7 (FD3S), 1993 US-spec R1.  Generated by rx7_vehicle.mjcf; do not edit by hand. -->
<mujoco model="rx7_fd3s">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{_f(spec.timestep)}" integrator="implicitfast" iterations="50" ls_iterations="20">
    <flag contact="disable"/>
  </option>
  <size memory="30M"/>
  <statistic extent="5" center="0 0 0.5"/>
  <visual>
    <global offwidth="{opts.offscreen[0]}" offheight="{opts.offscreen[1]}" fovy="40"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map znear="0.03" zfar="400" shadowclip="1.6" shadowscale="0.7"/>
    <headlight ambient="0.35 0.35 0.37" diffuse="0.35 0.35 0.35" specular="0.1 0.1 0.1"/>
    <rgba haze="0.82 0.86 0.92 1"/>
  </visual>
  <default>
    <geom contype="0" conaffinity="0" density="0"/>
    <site size="0.01" rgba="0.8 0.2 0.2 0" group="4"/>
    <default class="link"><geom type="capsule" rgba="0.16 0.16 0.18 1"/></default>
    <default class="rod"><tendon width="0.011" rgba="0.16 0.16 0.18 1" group="{'2' if opts.show_suspension else '4'}"/></default>
    <default class="rigid"><equality solref="0.004 1" solimp="0.95 0.99 0.001"/></default>
  </default>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.50 0.66 0.86" rgb2="0.90 0.93 0.97" width="256" height="256"/>
    <texture name="asphalt" type="2d" builtin="checker" rgb1="0.30 0.31 0.33" rgb2="0.27 0.28 0.30" width="512" height="512"
             mark="edge" markrgb="0.36 0.37 0.39"/>
    <material name="asphalt" texture="asphalt" texrepeat="150 150" reflectance="0.03"/>
    {asset_xml}
  </asset>
  <worldbody>
    <geom name="ground" type="plane" size="600 600 0.1" material="asphalt"/>
    {opts.extra_world}
    <body name="chassis" pos="{_f((0, 0, spec.cg_height))}">
      <freejoint name="root"/>
      <inertial pos="{_f(mm.sprung_pos)}" mass="{_f(mm.sprung_mass)}" diaginertia="{_f(mm.sprung_inertia)}"/>
      <!-- the sun travels with the car (fixed direction), so that the shadow map always covers it -->
      <light name="sun" mode="trackcom" pos="-20 -28 80" dir="0.25 0.35 -1" directional="true" castshadow="true"
             diffuse="0.75 0.75 0.72" specular="0.25 0.25 0.25"/>
      <camera name="chase" mode="trackcom" pos="-6.5 -3.2 2.2" xyaxes="0.44 -0.9 0 0.23 0.11 0.97"/>
      <camera name="top" mode="track" pos="0 0 30" xyaxes="1 0 0 0 1 0"/>
      <camera name="onboard" mode="fixed" pos="{_f(loc((-0.35, 0.36, 1.02)))}" xyaxes="0 -1 0 0.08 0 1" fovy="60"/>
      {body_geoms}
      {''.join(sites)}
      <body name="driver" pos="{_f(loc(spec.driver_pos))}">
        <inertial pos="0 0 0" mass="{_f(spec.driver_mass)}" diaginertia="2.5 2.5 1.0"/>
      </body>
      <body name="engine" pos="{_f(eng_pos)}">
        <joint name="engine" type="hinge" axis="1 0 0"/>
        <inertial pos="0 0 0" mass="{_f(FLYWHEEL_BODY_MASS)}" diaginertia="{_f((I_e, 0.5 * I_e + 0.005, 0.5 * I_e + 0.005))}"/>
        <geom type="cylinder" size="0.14 0.014" euler="0 1.5708 0" rgba="0.3 0.3 0.33 1" group="2"/>
      </body>
      <body name="rack" pos="{_f((loc((rack_x, 0, rack_z))))}">
        <joint name="rack" type="slide" axis="0 1 0" range="{_f((-spec.rack_travel * 1.02, spec.rack_travel * 1.02))}" damping="400"/>
        <inertial pos="0 0 0" mass="{_f(RACK_MASS)}" diaginertia="0.02 0.02 0.02"/>
        <geom class="link" fromto="{_f((0, -abs(pts['FL'].tie_inner[1]), 0))} {_f((0, abs(pts['FL'].tie_inner[1]), 0))}" size="0.018"
              rgba="0.75 0.62 0.2 1" group="2"/>
        {''.join(rack_sites)}
      </body>
      {xml_bodies}
    </body>
  </worldbody>
  <tendon>
    {chr(10).join('    ' + x for x in tendons)}
  </tendon>
  <equality>
    {chr(10).join('    ' + x for x in equalities)}
  </equality>
  <actuator>
    <position name="steer" joint="rack" kp="600000" kv="6000" ctrlrange="{_f((-spec.rack_travel, spec.rack_travel))}"/>
  </actuator>
</mujoco>
"""


def procedural_body(spec: CarSpec, origin: np.ndarray) -> str:
    """Stand-in body made of a few primitives (used when no converted mesh is available)."""
    def box(pos, size, rgba, euler="0 0 0"):
        p = np.asarray(pos, dtype=float) - origin
        return f'<geom type="box" pos="{_f(p)}" size="{_f(size)}" euler="{euler}" rgba="{rgba}" group="1"/>'

    def ell(pos, size, rgba):
        p = np.asarray(pos, dtype=float) - origin
        return f'<geom type="ellipsoid" pos="{_f(p)}" size="{_f(size)}" rgba="{rgba}" group="1"/>'

    red, glass, black = "0.70 0.06 0.08 1", "0.10 0.12 0.15 0.92", "0.08 0.08 0.09 1"
    hw, hl, a = 0.5 * spec.width, 0.5 * spec.length, 0.5 * spec.wheelbase
    x0 = 0.5 * (0.5 * spec.length - a - (0.5 * spec.length - a + 0.12))        # body sits slightly rearward of the axles' middle
    return "\n      ".join([
        box((x0, 0, 0.44), (hl - 0.30, hw - 0.10, 0.20), red),                 # lower body between the wheels' outer faces
        ell((x0 + hl - 0.55, 0, 0.44), (0.55, hw - 0.10, 0.20), red),          # rounded nose
        ell((x0 - hl + 0.50, 0, 0.47), (0.50, hw - 0.10, 0.23), red),          # rounded tail
        ell((x0 + 0.75, 0, 0.60), (1.05, hw - 0.16, 0.10), red),               # bonnet crown
        ell((x0 - 0.35, 0, 0.78), (0.92, hw - 0.24, 0.32), glass),             # glasshouse
        ell((x0 - 0.42, 0, 0.86), (0.55, hw - 0.30, 0.27), red),               # roof
        box((x0, 0, 0.20), (hl - 0.40, hw - 0.14, 0.04), black),               # floor
        box((x0 - hl + 0.22, 0, 0.93), (0.09, hw - 0.20, 0.012), red),         # rear wing ...
        box((x0 - hl + 0.24, hw - 0.30, 0.80), (0.05, 0.015, 0.13), red),      # ... on two posts
        box((x0 - hl + 0.24, -(hw - 0.30), 0.80), (0.05, 0.015, 0.13), red),
    ])
