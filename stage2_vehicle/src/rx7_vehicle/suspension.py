"""Double-wishbone kinematics: hard points, an analytic solver, and the derived curves.

All four corners use the same topology (as on the real FD, whose rear "multi-link" is a double
wishbone with a toe-control link):

* lower A-arm     hinged to the body on the line through ``lower_front`` and ``lower_rear``
* upper A-arm     the upper ball joint is tied to ``upper_front`` and ``upper_rear``
* upright         between the lower and upper ball joints, carrying the wheel
* tie rod / toe link   from ``tie_inner`` (steering rack at the front, body at the rear) to
                  ``tie_outer`` on the upright

The hard points are **estimates**: Mazda does not publish them.  They are chosen to give
plausible roll-centre heights, camber gain, kingpin geometry and little bump steer, and the
resulting curves are reported so that the assumption is visible.

Frame: x forward, y left, z up, origin on the ground under the middle of the wheelbase,
car at design ride height.  Points are given for the left side.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .specs import CarSpec

POINT_NAMES = ("wheel_centre", "lower_front", "lower_rear", "lower_ball", "upper_front", "upper_rear", "upper_ball",
               "tie_inner", "tie_outer")


@dataclass(frozen=True)
class CornerPoints:
    """Hard points of one corner [m] (``wheel_centre`` is at the loaded radius) and its static
    alignment [rad]: negative camber = top in, positive toe = toe-in."""

    wheel_centre: tuple[float, float, float]
    lower_front: tuple[float, float, float]
    lower_rear: tuple[float, float, float]
    lower_ball: tuple[float, float, float]
    upper_front: tuple[float, float, float]
    upper_rear: tuple[float, float, float]
    upper_ball: tuple[float, float, float]
    tie_inner: tuple[float, float, float]
    tie_outer: tuple[float, float, float]
    static_camber: float = 0.0
    static_toe: float = 0.0

    def arrays(self) -> dict[str, np.ndarray]:
        return {k: np.array(getattr(self, k), dtype=float) for k in POINT_NAMES}

    def mirrored(self) -> "CornerPoints":
        pts = {k: (getattr(self, k)[0], -getattr(self, k)[1], getattr(self, k)[2]) for k in POINT_NAMES}
        return CornerPoints(**pts, static_camber=self.static_camber, static_toe=self.static_toe)

    @property
    def left(self) -> bool:
        return self.wheel_centre[1] > 0

    def static_axis(self) -> np.ndarray:
        """Wheel spin axis (body y of the wheel, pointing to the car's left) in the upright at design."""
        side = 1.0 if self.left else -1.0
        ax, az = -self.static_camber * side, -self.static_toe * side
        return np.array([-np.sin(az) * np.cos(ax), np.cos(az) * np.cos(ax), np.sin(ax)])


def design_points(x_axle: float, track: float, wheel_z: float, *, lower_ball=(0.0, -0.050, -0.140),
                  upper_ball=(-0.033, -0.116, 0.170), lower_len=0.360, upper_len=0.235, lower_rise=-0.005,
                  upper_drop=0.042, lower_span=0.30, upper_span=0.22, tie_outer=(-0.120, -0.075, -0.100),
                  tie_inner_dz=0.0, static_camber=0.0, static_toe=0.0) -> CornerPoints:
    """Build a corner from a few design numbers (all relative to the wheel centre).

    ``lower_ball`` / ``upper_ball``  ball joints: (dx, dy, dz) from the wheel centre
    ``lower_len`` / ``upper_len``    arm length in front view
    ``lower_rise``                   height of the lower inner pivot above the lower ball joint
    ``upper_drop``                   height of the upper inner pivot below the upper ball joint
    ``tie_outer``                    outer tie-rod joint on the upright
    ``tie_inner_dz``                 raise the inner joint from its zero-bump-steer position

    The tie rod's inner joint is placed by the classic construction for no bump steer: on the
    line from the outer joint to the front-view instant centre, where it crosses the line through
    the two arms' inner pivots.
    """
    wc = np.array([x_axle, 0.5 * track, wheel_z])
    lb = wc + lower_ball
    ub = wc + upper_ball
    li = np.array([lb[0], lb[1] - lower_len, lb[2] + lower_rise])
    ui = np.array([ub[0], ub[1] - upper_len, ub[2] - upper_drop])
    to = wc + np.array(tie_outer)
    t = lambda v: tuple(float(c) for c in v)
    pts = dict(
        wheel_centre=t(wc), lower_ball=t(lb), upper_ball=t(ub),
        lower_front=t(li + [0.5 * lower_span, 0, 0]), lower_rear=t(li - [0.5 * lower_span, 0, 0]),
        upper_front=t(ui + [0.5 * upper_span, 0, 0]), upper_rear=t(ui - [0.5 * upper_span, 0, 0]))
    ic = front_view_ic(CornerPoints(**pts, tie_inner=t(to), tie_outer=t(to)))
    # line to->ic meets line li->ui (front view)
    A = np.array([[ic[0] - to[1], -(ui[1] - li[1])], [ic[1] - to[2], -(ui[2] - li[2])]])
    k = np.linalg.solve(A, np.array([li[1] - to[1], li[2] - to[2]]))[0]
    ti = np.array([to[0], to[1] + k * (ic[0] - to[1]), to[2] + k * (ic[1] - to[2]) + tie_inner_dz])
    return CornerPoints(**pts, tie_inner=t(ti), tie_outer=t(to), static_camber=static_camber, static_toe=static_toe)


def corner_points(spec: CarSpec) -> dict[str, CornerPoints]:
    """Hard points of the car's four corners in the design frame (estimates, see the module text).

    Two things at the front are not free choices: the ball joints are placed so that the kingpin
    axis has the published inclination and caster, and the steering arm is the one that gives the
    published lock angles (36 deg inner, 32 deg outer) at the published rack stroke (+-80 mm).
    """
    wz = spec.loaded_radius
    a = 0.5 * spec.wheelbase
    lower, kz = (0.0, -0.050, -0.140), 0.310         # lower ball joint; height between the ball joints
    upper = (lower[0] - kz * np.tan(spec.caster), lower[1] - kz * np.tan(spec.kingpin_inclination), lower[2] + kz)
    front = design_points(a, spec.track_front, wz, lower_ball=lower, upper_ball=upper,
                             tie_outer=(-0.1489, -0.0784, -0.100), static_camber=spec.static_camber_front,
                             static_toe=spec.static_toe_front)
    rear = design_points(-a, spec.track_rear, wz, lower_ball=(0.0, -0.050, -0.140), upper_ball=(0.0, -0.100, 0.170),
                            lower_rise=0.022, upper_drop=0.028, tie_outer=(-0.150, -0.060, -0.100),
                            tie_inner_dz=0.002, static_camber=spec.static_camber_rear, static_toe=spec.static_toe_rear)
    return {"FL": front, "FR": front.mirrored(), "RL": rear, "RR": rear.mirrored()}


# --------------------------------------------------------------------------- solver
def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction a to direction b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if np.linalg.norm(v) < 1e-14:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _root(f, lo: float, hi: float, n: int = 70) -> float:
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _circle_sphere(p1, p2, r1, r2, centre, radius, guess):
    """Point at distance r1 from p1, r2 from p2 and ``radius`` from ``centre``, nearest to ``guess``."""
    ex = (p2 - p1) / np.linalg.norm(p2 - p1)
    d = np.linalg.norm(p2 - p1)
    x = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    rc = np.sqrt(max(r1 * r1 - x * x, 0.0))
    c = p1 + x * ex                                   # centre of the circle on which the point lies
    u = guess - c
    u -= (u @ ex) * ex
    u /= np.linalg.norm(u)
    w = np.cross(ex, u)
    f = lambda a: np.linalg.norm(c + rc * (np.cos(a) * u + np.sin(a) * w) - centre) - radius
    a = _root(f, -0.9, 0.9) if f(-0.9) * f(0.9) < 0 else 0.0
    return c + rc * (np.cos(a) * u + np.sin(a) * w)


def solve(points: CornerPoints, theta: float, rack: float = 0.0) -> dict:
    """Pose of the corner with the lower arm turned by ``theta`` (positive = bump) and the
    tie rod's inner end moved by ``rack`` along +y.

    Returns the wheel centre, spin axis (unit, pointing outboard on the left side), camber and
    toe [rad] with the usual signs (negative camber = top in, positive toe = toe-in), and the
    moved ball joints.
    """
    P = points.arrays()
    axis = P["lower_front"] - P["lower_rear"]         # +x: positive rotation lifts the left wheel
    pivot = P["lower_rear"]
    side = 1.0 if P["lower_ball"][1] > pivot[1] else -1.0      # left: +x rotation lifts the wheel
    lb = pivot + _rot(axis, side * theta) @ (P["lower_ball"] - pivot)
    r_up = np.linalg.norm(P["upper_ball"] - P["lower_ball"])
    ub = _circle_sphere(P["upper_front"], P["upper_rear"], np.linalg.norm(P["upper_ball"] - P["upper_front"]),
                        np.linalg.norm(P["upper_ball"] - P["upper_rear"]), lb, r_up, P["upper_ball"])
    R0 = _align(P["upper_ball"] - P["lower_ball"], ub - lb)
    ti = P["tie_inner"] + np.array([0.0, rack, 0.0])
    l_tie = np.linalg.norm(P["tie_outer"] - P["tie_inner"])
    k = ub - lb
    f = lambda psi: np.linalg.norm(lb + _rot(k, psi) @ R0 @ (P["tie_outer"] - P["lower_ball"]) - ti) - l_tie
    psi = _root(f, -0.9, 0.9)
    R = _rot(k, psi) @ R0
    wc = lb + R @ (P["wheel_centre"] - P["lower_ball"])
    a = R @ points.static_axis()                      # spin axis, pointing to the car's left
    side = 1.0 if points.left else -1.0
    camber = -side * np.arcsin(a[2])                  # top leaning in = negative
    toe = side * np.arctan2(a[0], a[1])               # front of the wheel towards the centreline = positive
    return dict(wheel_centre=wc, axis=a, camber=camber, toe=toe, lower_ball=lb, upper_ball=ub, R=R,
                tie_outer=lb + R @ (P["tie_outer"] - P["lower_ball"]), tie_inner=ti)


def front_view_ic(points: CornerPoints, pose: dict | None = None) -> np.ndarray:
    """Instant centre of the upright in front view (y, z) from the two arms."""
    P = points.arrays()
    lb = P["lower_ball"] if pose is None else pose["lower_ball"]
    ub = P["upper_ball"] if pose is None else pose["upper_ball"]
    li = 0.5 * (P["lower_front"] + P["lower_rear"])
    ui = 0.5 * (P["upper_front"] + P["upper_rear"])
    # intersect lines li->lb and ui->ub in the y-z plane
    A = np.array([[lb[1] - li[1], -(ub[1] - ui[1])], [lb[2] - li[2], -(ub[2] - ui[2])]])
    s = np.linalg.solve(A, np.array([ui[1] - li[1], ui[2] - li[2]]))
    return np.array([li[1] + s[0] * (lb[1] - li[1]), li[2] + s[0] * (lb[2] - li[2])])


def roll_centre_height(points: CornerPoints, pose: dict | None = None, contact_y: float | None = None) -> float:
    """Height of the kinematic roll centre: where the contact-patch-to-instant-centre line crosses
    the centreline."""
    ic = front_view_ic(points, pose)
    wc = np.array(points.wheel_centre) if pose is None else pose["wheel_centre"]
    yc = wc[1] if contact_y is None else contact_y
    return float(ic[1] * yc / (yc - ic[0]))


def static_geometry(points: CornerPoints, tyre_radius_loaded: float | None = None) -> dict:
    """Kingpin inclination, caster, scrub radius and mechanical trail at design height."""
    P = points.arrays()
    k = P["upper_ball"] - P["lower_ball"]
    kpi = np.arctan2(-k[1], k[2])                     # top in = positive
    caster = np.arctan2(-k[0], k[2])                  # top back = positive
    s = -P["lower_ball"][2] / k[2]                    # extend the axis to the ground
    ground = P["lower_ball"] + s * k
    wc = P["wheel_centre"]
    return dict(kpi=float(kpi), caster=float(caster), scrub_radius=float(wc[1] - ground[1]),
                mechanical_trail=float(ground[0] - wc[0]), roll_centre=roll_centre_height(points))


def sweep(points: CornerPoints, travel=(-0.06, 0.06), n: int = 25, rack: float = 0.0) -> dict:
    """Curves against wheel travel [m]: camber, toe, roll-centre height, half-track change, and
    the lower-arm angle that gives each travel."""
    lever = abs(points.wheel_centre[1] - 0.5 * (points.lower_front[1] + points.lower_rear[1]))
    thetas = np.linspace(1.25 * travel[0] / lever, 1.25 * travel[1] / lever, 81)
    poses = [solve(points, th, rack) for th in thetas]
    z = np.array([p["wheel_centre"][2] for p in poses]) - points.wheel_centre[2]
    zq = np.linspace(travel[0], travel[1], n)
    q = lambda vals: np.interp(zq, z, np.array(vals))
    out = dict(travel=zq, theta=q(thetas), camber=q([p["camber"] for p in poses]), toe=q([p["toe"] for p in poses]),
               half_track=q([p["wheel_centre"][1] for p in poses]),
               roll_centre=q([roll_centre_height(points, p) for p in poses]))
    i0 = n // 2
    out["dz_dtheta"] = float(np.gradient(z, thetas)[len(thetas) // 2])
    out["camber_gain_deg_per_25mm"] = float(np.degrees(np.gradient(out["camber"], zq)[i0]) * 0.025)
    out["bump_steer_deg_per_25mm"] = float(np.degrees(np.gradient(out["toe"], zq)[i0]) * 0.025)
    return out


def steer_curve(points: CornerPoints, rack_travel: float, n: int = 21) -> dict:
    """Road-wheel steer angle of the left wheel against rack travel (positive rack = towards +y)."""
    racks = np.linspace(-rack_travel, rack_travel, n)
    poses = [solve(points, 0.0, r) for r in racks]
    toe0 = solve(points, 0.0, 0.0)["toe"]
    # toe-in of the left wheel is a turn to the right: steer (left positive) = -(toe - toe0)
    return dict(rack=racks, steer=-(np.array([p["toe"] for p in poses]) - toe0),
                camber=np.array([p["camber"] for p in poses]))
