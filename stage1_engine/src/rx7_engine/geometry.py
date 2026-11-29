"""Trochoid geometry and kinematics of the twin-rotor Wankel (pure math, no MuJoCo).

Everything is generated from three numbers: generating radius R, eccentricity e
and rotor width b.

* housing bore   – epitrochoid  H(t) = e*cis(3t) + R*cis(t)
* rotor flank    – inner envelope of the bore seen from the rotor (closed form below)
* kinematics     – rotor centre on a circle of radius e, rotor turning at 1/3 shaft speed
* chambers       – volume, wall area, and the pressure-force line of action
* ports          – side intake ports and the peripheral exhaust port are *constructed*
                   from the published open/close timing, so geometry and timing agree

See ``specs.Frame`` for the axis and angle conventions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .specs import FRAME, EngineSpec

TWO_PI = 2.0 * np.pi
THIRD = TWO_PI / 3.0


def cis(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


# --------------------------------------------------------------------------- housing
def housing_point(spec: EngineSpec, t) -> np.ndarray:
    """Epitrochoid bore; ``t`` is also the direction of the apex seen from the rotor centre."""
    return spec.e * cis(3 * np.asarray(t)) + spec.R * cis(t)


def housing_tangent(spec: EngineSpec, t) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return 3 * spec.e * cis(3 * t + 0.5 * np.pi) + spec.R * cis(t + 0.5 * np.pi)


def housing_normal(spec: EngineSpec, t) -> np.ndarray:
    """Outward unit normal of the bore."""
    T = housing_tangent(spec, t)
    n = np.stack([T[..., 1], -T[..., 0]], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def housing_offset(spec: EngineSpec, t, d: float) -> np.ndarray:
    """Curve parallel to the bore at distance ``d`` (positive = outwards)."""
    return housing_point(spec, t) + d * housing_normal(spec, t)


@lru_cache(maxsize=8)
def _arclength_table(spec: EngineSpec, n: int = 7201):
    t = np.linspace(0.0, TWO_PI, n)
    speed = np.linalg.norm(housing_tangent(spec, t), axis=-1)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * np.diff(t))])
    return t, s


def housing_arclength(spec: EngineSpec, t) -> np.ndarray:
    """Arc length along the bore from t = 0 (monotonic, continues past 2*pi)."""
    tt, ss = _arclength_table(spec)
    t = np.asarray(t, dtype=float)
    turns = np.floor(t / TWO_PI)
    return turns * ss[-1] + np.interp(t - turns * TWO_PI, tt, ss)


def housing_t_at_arclength(spec: EngineSpec, s) -> np.ndarray:
    tt, ss = _arclength_table(spec)
    s = np.asarray(s, dtype=float)
    turns = np.floor(s / ss[-1])
    return turns * TWO_PI + np.interp(s - turns * ss[-1], ss, tt)


def distance_to_housing(spec: EngineSpec, pts: np.ndarray) -> np.ndarray:
    """Signed distance from points to the bore (positive = outside the bore)."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    t = np.arctan2(pts[:, 1], pts[:, 0])
    # coarse search around the polar guess, then Newton on d/dt |H(t)-p|^2 = 0
    offs = np.linspace(-0.35, 0.35, 141)
    cand = t[:, None] + offs[None, :]
    d2 = np.sum((housing_point(spec, cand) - pts[:, None, :]) ** 2, axis=-1)
    t = cand[np.arange(len(pts)), np.argmin(d2, axis=1)]
    for _ in range(6):
        H = housing_point(spec, t)
        T = housing_tangent(spec, t)
        A = -9 * spec.e * cis(3 * t) - spec.R * cis(t)          # d2H/dt2
        r = H - pts
        g = np.sum(r * T, axis=-1)
        h = np.sum(T * T, axis=-1) + np.sum(r * A, axis=-1)
        t = t - g / h
    r = pts - housing_point(spec, t)
    return np.sum(r * housing_normal(spec, t), axis=-1)


# --------------------------------------------------------------------------- rotor
def flank_point(spec: EngineSpec, sigma, k: int = 0) -> np.ndarray:
    """Ideal rotor flank ``k`` in the rotor frame (apex j sits at angle 120*j deg).

    Closed form of the inner envelope of the bore.  With the envelope condition
    cos(2t + s) = -(3e/R) cos(s) the contact point, written in a frame turned by
    2s/3, has radial and tangential parts

        rho(s) = R - 2e sin(s) sqrt(1 - (3e/R)^2 cos(s)^2)
        tau(s) = (3e^2/R) sin(2s)

    ``sigma`` in [0, pi] runs from apex k to apex k+1.  rho(pi/2) = R - 2e.
    """
    R, e = spec.R, spec.e
    s = np.asarray(sigma, dtype=float)
    rho = R - 2 * e * np.sin(s) * np.sqrt(1.0 - (3 * e / R) ** 2 * np.cos(s) ** 2)
    tau = (3 * e * e / R) * np.sin(2 * s)
    a = 2 * s / 3 + k * THIRD
    c, sn = np.cos(a), np.sin(a)
    return np.stack([c * rho + sn * tau, sn * rho - c * tau], axis=-1)


def flank_normal(spec: EngineSpec, sigma, k: int = 0) -> np.ndarray:
    """Outward unit normal of the ideal flank."""
    h = 1e-6
    T = flank_point(spec, np.asarray(sigma) + h, k) - flank_point(spec, np.asarray(sigma) - h, k)
    n = np.stack([T[..., 1], -T[..., 0]], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


@lru_cache(maxsize=16)
def _flank_trim(spec: EngineSpec, clearance: float) -> float:
    """sigma at which the set-back flank crosses its apex ray (the profile corner)."""
    if clearance <= 0:
        return 0.0

    def ang(s):
        p = flank_point(spec, s) - clearance * flank_normal(spec, s)
        return np.arctan2(p[1], p[0])

    lo, hi = 0.0, 0.5
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ang(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def flank_profile(spec: EngineSpec, n: int = 121, k: int = 0, clearance: float | None = None,
                  return_sigma: bool = False):
    """Actual flank ``k``: the ideal envelope set back by ``clearance`` and trimmed at the apex rays."""
    c = spec.rotor_flank_clearance if clearance is None else clearance
    s0 = _flank_trim(spec, c)
    # cosine spacing puts more points near the apexes where curvature is highest
    u = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    s = s0 + (np.pi - 2 * s0) * u
    p = flank_point(spec, s, k) - c * flank_normal(spec, s, k)
    return (p, s) if return_sigma else p


def rotor_profile(spec: EngineSpec, n_per_flank: int = 121, clearance: float | None = None) -> np.ndarray:
    """Closed counter-clockwise rotor outline in the rotor frame."""
    return np.concatenate([flank_profile(spec, n_per_flank, k, clearance)[:-1] for k in range(3)])


def flank_length(spec: EngineSpec) -> float:
    p = flank_profile(spec, 2001)
    return float(np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1)))


@lru_cache(maxsize=8)
def _flank_polar_table(spec: EngineSpec, n: int = 1441):
    p = flank_profile(spec, n)
    ang = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
    return ang, np.hypot(p[:, 0], p[:, 1])


def flank_radius(spec: EngineSpec, beta) -> np.ndarray:
    """Rotor radius along a ray at angle ``beta`` (rotor frame, any angle; 3-fold symmetric)."""
    ang, rad = _flank_polar_table(spec)
    return np.interp(np.mod(beta, THIRD), ang, rad)


def rotor_polar_inertia_per_mass(spec: EngineSpec, bore_r: float) -> float:
    """k^2 = Izz/m of a uniform prism with the rotor outline and a central bore."""
    p = rotor_profile(spec, 241)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    area = 0.5 * np.sum(cr)
    j = np.sum(cr * (x * x + x * xn + xn * xn + y * y + y * yn + yn * yn)) / 12.0
    a_h = np.pi * bore_r**2
    return float((j - 0.5 * a_h * bore_r**2) / (area - a_h))


# --------------------------------------------------------------------------- kinematics
def rotor_pose(spec: EngineSpec, theta, rotor: int):
    """Rotor centre (xy) and orientation ``alpha`` (direction of apex 0) at shaft angle ``theta``."""
    g = np.asarray(theta, dtype=float) + FRAME.ecc_phase[rotor]
    return spec.e * cis(g), g / 3.0


def apex_positions(spec: EngineSpec, theta: float, rotor: int) -> np.ndarray:
    c, alpha = rotor_pose(spec, theta, rotor)
    return c + spec.R * cis(alpha + THIRD * np.arange(3))


def chamber_direction(spec: EngineSpec, theta, rotor: int, j: int):
    """Direction (angle) from the rotor centre to the middle of flank ``j``."""
    return rotor_pose(spec, theta, rotor)[1] + THIRD * (j + 0.5)


def wrap_phi(phi_deg):
    """Cycle angle wrapped to [-540, 540): 0 = firing TDC, +-270 = BDC, +-540 = overlap TDC."""
    return np.mod(np.asarray(phi_deg, dtype=float) + 540.0, 1080.0) - 540.0


FIRE_DEG = np.array(FRAME.fire_deg, dtype=float)          # [rotor, chamber]


def chamber_phi_deg(theta, rotor=None, j=None) -> np.ndarray:
    """Cycle angle of chamber ``j`` of ``rotor``; with no indices, all six as shape (..., 2, 3)."""
    th = np.degrees(np.asarray(theta, dtype=float))
    if rotor is None:
        return wrap_phi(th[..., None, None] - FIRE_DEG)
    return wrap_phi(th - FIRE_DEG[rotor, j])


def chamber_volume(spec: EngineSpec, phi_deg) -> np.ndarray:
    """Chamber volume [m^3]; exact for a trochoid machine: sinusoidal in 2/3 of the shaft angle."""
    return spec.v_min + 0.5 * spec.displacement * (1.0 - np.cos(np.radians(phi_deg) * (2.0 / 3.0)))


def chamber_dv_dtheta(spec: EngineSpec, phi_deg) -> np.ndarray:
    """dV/dtheta [m^3/rad].  Also equals the shaft torque per unit chamber pressure."""
    return spec.displacement / 3.0 * np.sin(np.radians(phi_deg) * (2.0 / 3.0))


def chamber_outline(spec: EngineSpec, theta: float, rotor: int, j: int, n: int = 161) -> np.ndarray:
    """Chamber cross-section as a CCW polygon: bore arc apex j -> j+1, then back along the flank."""
    c, alpha = rotor_pose(spec, theta, rotor)
    t = np.linspace(alpha + j * THIRD, alpha + (j + 1) * THIRD, n)
    arc = housing_point(spec, t)
    fl = c + flank_profile(spec, n, j) @ rot2(alpha).T
    return np.concatenate([arc, fl[::-1]])


def chamber_volume_geometric(spec: EngineSpec, theta: float, rotor: int, j: int, n: int = 721) -> float:
    """Volume from the actual outlines (no recess): polygon area times rotor width."""
    return polygon_area(chamber_outline(spec, theta, rotor, j, n)) * spec.b


def recess_volume(spec: EngineSpec) -> float:
    """Recess volume per flank that brings the outline's geometric CR down to the specified CR."""
    return spec.v_min - chamber_volume_geometric(spec, 0.0, 0, 0)


def gas_force_direction(spec: EngineSpec, theta, rotor: int, j: int) -> np.ndarray:
    """Unit vector of the gas force of chamber ``j`` on its rotor.

    Uniform pressure on a flank between two apex seals is statically equivalent to a
    force  p * b * sqrt(3) * R  through the rotor centre, normal to the apex chord.
    """
    return -cis(chamber_direction(spec, theta, rotor, j))


def gas_force_area(spec: EngineSpec) -> float:
    return spec.b * np.sqrt(3.0) * spec.R


def chamber_wall_area(spec: EngineSpec, phi_deg) -> np.ndarray:
    """Wetted area of a chamber: flank + bore arc + two side walls [m^2]."""
    phi = np.asarray(phi_deg, dtype=float)
    t_trail = np.radians(phi / 3.0 + 30.0)
    arc = housing_arclength(spec, t_trail + THIRD) - housing_arclength(spec, t_trail)
    return spec.b * (flank_length(spec) + arc) + 2.0 * chamber_volume(spec, phi) / spec.b


# --------------------------------------------------------------------------- ports
@dataclass(frozen=True)
class Ports:
    """Port outlines (engine xy-plane) and geometric open areas against cycle angle."""

    intake_primary: Polygon
    intake_secondary: Polygon
    exhaust_t: tuple[float, float]       # bore parameter range covered by the exhaust port
    exhaust_height: float                # arc length of that range
    phi_deg: np.ndarray
    area_primary: np.ndarray             # exposed to one chamber, before runner/Cd limits
    area_secondary: np.ndarray
    area_exhaust: np.ndarray
    events_deg: dict


def _chamber_poly(spec: EngineSpec, phi_deg: float, n: int = 81) -> Polygon:
    return Polygon(chamber_outline(spec, np.radians(phi_deg), 0, 0, n))


def _side_port_region(spec: EngineSpec, phi_open: float, phi_close: float, span_deg, depth: float,
                      step: float = 1.5) -> Polygon:
    """Side-wall region that a chamber uncovers only between phi_open and phi_close.

    A point of the side wall may belong to the port only if it is never exposed to a
    chamber whose cycle angle lies outside the window.  The largest such region is
    bounded on its outer side by two "timing edges": the rotor flank at phi_open (the
    edge nearest the bore, uncovered first) and the flank at phi_close (covered last).
    Those edges are kept; ``depth`` and ``span_deg`` only trim the region from the inside
    and at its ends, which is the freedom a real port casting has too.
    (The flank edge is taken as the covering line; the real rotor covers with its side
    seals a few mm further in.)
    """
    forbidden = np.unique(np.concatenate([np.arange(phi_close, phi_open + 1080.0, step), [phi_open + 1080.0]]))
    allowed = np.unique(np.concatenate([np.arange(phi_open, phi_close, step), [phi_close]]))
    bad = shapely.union_all([_chamber_poly(spec, p) for p in forbidden])
    good = shapely.union_all([_chamber_poly(spec, p) for p in allowed])
    region = good.difference(bad)

    def flank_line(phi):
        c, alpha = rotor_pose(spec, np.radians(phi), 0)
        return LineString(c + flank_profile(spec, 161, 0) @ rot2(alpha).T)

    edges = shapely.union_all([flank_line(phi_open), flank_line(phi_close)])
    a0, a1 = np.radians(span_deg)
    wedge = Polygon([(0.0, 0.0)] + [tuple(0.3 * cis(a)) for a in np.linspace(a0, a1, 24)])
    region = region.intersection(wedge).intersection(edges.buffer(depth, 32))
    # round the corners the way a cast port is (an "opening" never grows the region)
    r = 0.003
    region = region.buffer(-r, 32).buffer(r, 32)
    if region.geom_type == "MultiPolygon":
        region = max(region.geoms, key=lambda g: g.area)
    return shapely.simplify(region, 2e-5)


def exhaust_port_edges(spec: EngineSpec) -> tuple[float, float]:
    """Bore-parameter range of the peripheral exhaust port implied by EO / EC.

    The port opens when the chamber's leading apex reaches its first edge and
    closes when the trailing apex passes its last edge.
    """
    phi_eo = 270.0 - spec.exhaust_open_deg
    phi_ec = 540.0 + spec.exhaust_close_deg
    t_a = np.radians(phi_eo / 3.0 + 150.0)      # leading apex at EO
    t_b = np.radians(phi_ec / 3.0 + 30.0)       # trailing apex at EC
    return float(t_a), float(t_b)


@lru_cache(maxsize=4)
def build_ports(spec: EngineSpec, dphi: float = 1.0) -> Ports:
    io_p = -540.0 + spec.intake_primary_open_deg
    io_s = -540.0 + spec.intake_secondary_open_deg
    ic = -270.0 + spec.intake_close_deg
    eo = 270.0 - spec.exhaust_open_deg
    ec = wrap_phi(540.0 + spec.exhaust_close_deg)

    prim = _side_port_region(spec, io_p, ic, spec.intake_primary_span_deg, spec.intake_primary_depth)
    sec = _side_port_region(spec, io_s, ic, spec.intake_secondary_span_deg, spec.intake_secondary_depth)

    phi = np.arange(-540.0, 540.0 + 0.5 * dphi, dphi)
    a_p = np.zeros_like(phi)
    a_s = np.zeros_like(phi)
    for i, p in enumerate(phi):
        if io_s - 1 <= p <= ic + 1:
            ch = _chamber_poly(spec, p)
            a_p[i] = prim.intersection(ch).area
            a_s[i] = sec.intersection(ch).area

    t_a, t_b = exhaust_port_edges(spec)
    s_a, s_b = housing_arclength(spec, t_a), housing_arclength(spec, t_b)
    t_trail = np.radians(phi / 3.0 + 30.0)
    exposed = np.zeros_like(phi)
    for k in (-1, 0, 1, 2):
        lo = housing_arclength(spec, t_trail + k * TWO_PI)
        hi = housing_arclength(spec, t_trail + THIRD + k * TWO_PI)
        exposed += np.clip(np.minimum(hi, s_b) - np.maximum(lo, s_a), 0.0, None)
    a_e = exposed * spec.exhaust_port_width

    events = dict(io_primary=io_p, io_secondary=io_s, ic=ic, eo=eo, ec=float(ec))
    return Ports(prim, sec, (t_a, t_b), float(s_b - s_a), phi, a_p, a_s, a_e, events)


def exhaust_port_outline(spec: EngineSpec, n: int = 12):
    """Bore points along the exhaust port and its axial half-width (for meshing)."""
    t_a, t_b = exhaust_port_edges(spec)
    return np.linspace(t_a, t_b, n), 0.5 * spec.exhaust_port_width


def plug_bore_parameters(spec: EngineSpec) -> dict[str, float]:
    """Bore parameter ``t`` of the trailing and leading spark plugs.

    Plugs sit on the +y side of the minor axis (t = 90 deg); the leading plug is
    further round in the direction of rotation ("below" the axis), the trailing one before it.
    """
    s0 = housing_arclength(spec, 0.5 * np.pi)
    return {
        "leading": float(housing_t_at_arclength(spec, s0 + spec.plug_leading_offset)),
        "trailing": float(housing_t_at_arclength(spec, s0 - spec.plug_trailing_offset)),
    }
