"""Scripted test drivers.  They only see telemetry and only produce ``Controls``.

None of this is part of the car, and none of it is learned.  The drivers are deliberately
simple: the validation numbers should say something about the car, not about a clever
controller.
"""

from __future__ import annotations

import math

import numpy as np

from .vehicle import Controls


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TractionThrottle:
    """Full throttle, eased back in proportion to how far the driven wheels are past the grip peak.

    The way a test driver feathers the pedal: lift quickly when the tyres let go, come back to
    full throttle a little more slowly once they hook up.
    """

    def __init__(self, slip_target: float = 0.12, gain: float = 5.0, lift_rate: float = 20.0, apply_rate: float = 6.0,
                 floor: float = 0.0):
        self.target, self.gain, self.lift, self.apply, self.floor = slip_target, gain, lift_rate, apply_rate, floor
        self.thr = 1.0

    def __call__(self, tel: dict, dt: float) -> float:
        slip = float(max(tel["kappa"][2], tel["kappa"][3]))
        want = min(max(1.0 - self.gain * (slip - self.target), self.floor), 1.0)
        self.thr += min(max(want - self.thr, -self.lift * dt), self.apply * dt)
        return self.thr


class LaunchDriver:
    """Standing start the way a road tester does it.

    Hold the engine at ``launch_rpm`` with the clutch down, then feed the clutch in so that the
    rear tyres work at ``slip_target`` while the throttle keeps the engine speed up.  Once the
    clutch has stopped slipping it is released completely and the throttle is feathered for
    traction.  ``ratio`` is the overall first-gear ratio (the driver knows the car).
    """

    def __init__(self, ratio: float, launch_rpm: float = 5000.0, slip_target: float = 0.12,
                 bite: tuple[float, float] = (0.25, 0.75), k_clutch: float = 6.0, kp_clutch: float = 1.0,
                 kp_rpm: float = 0.0015, ki_rpm: float = 0.004):
        self.ratio, self.launch_rpm, self.target, self.bite = ratio, launch_rpm, slip_target, bite
        self.k_c, self.kp_c, self.kp, self.ki = k_clutch, kp_clutch, kp_rpm, ki_rpm
        self.c, self.i, self.locked, self.go = 0.0, 0.0, False, False
        self.traction = TractionThrottle(slip_target)

    def pedal(self, capacity_fraction: float) -> float:
        return self.bite[1] - min(max(capacity_fraction, 0.0), 1.0) * (self.bite[1] - self.bite[0])

    def __call__(self, tel: dict, dt: float, go: bool = True) -> tuple[float, float]:
        """(throttle, clutch pedal).  With ``go`` false the driver just holds the launch speed."""
        rpm = tel["rpm"]
        if not self.locked:
            e = self.launch_rpm - rpm
            self.i = min(max(self.i + self.ki * e * dt, 0.0), 1.0)
            thr = min(max(0.15 + self.kp * e + self.i, 0.0), 1.0)
            if not go:
                return thr, 1.0
            slip = float(max(tel["kappa"][2], tel["kappa"][3]))
            self.c = min(max(self.c + self.k_c * (self.target - slip) * dt, 0.0), 1.0)
            c = self.c + self.kp_c * (self.target - slip)
            wheel_side = 0.5 * (tel["wheel_omega"][2] + tel["wheel_omega"][3]) * self.ratio * 30.0 / math.pi
            if wheel_side > rpm - 100.0:
                self.locked = True
                self.traction.thr = thr
            return thr, self.pedal(c)
        return self.traction(tel, dt), 0.0


class HeadingHold:
    """Keep the car on a straight line: steer against lateral offset, heading and yaw rate."""

    def __init__(self, heading: float = 0.0, y0: float = 0.0, k_y: float = 0.08, k_psi: float = 1.6, k_r: float = 0.25):
        self.heading, self.y0, self.k_y, self.k_psi, self.k_r = heading, y0, k_y, k_psi, k_r

    def __call__(self, tel: dict) -> float:
        c, s = math.cos(self.heading), math.sin(self.heading)
        lateral = -s * tel["x"] + c * (tel["y"] - self.y0)
        course = wrap(tel["yaw"] + tel["beta"] - self.heading)
        steer = -self.k_y * lateral - self.k_psi * course - self.k_r * tel["yaw_rate"]
        return min(max(steer, -1.0), 1.0)


class SpeedPI:
    def __init__(self, kp: float = 0.35, ki: float = 0.10):
        self.kp, self.ki, self.i = kp, ki, 0.0

    def __call__(self, v: float, v_ref: float, dt: float) -> tuple[float, float]:
        e = v_ref - v
        self.i = min(max(self.i + e * dt, -3.0), 8.0)
        u = self.kp * e + self.ki * self.i
        return min(max(u, 0.0), 1.0), min(max(-u, 0.0), 1.0)          # throttle, brake


def pure_pursuit_circle(tel: dict, centre, radius: float, wheelbase: float, direction: int = 1,
                        lookahead: float = 6.0) -> float:
    """Road-wheel angle [rad] to follow a circle; ``direction`` +1 = counter-clockwise."""
    x, y, yaw = tel["x"], tel["y"], tel["yaw"]
    ang = math.atan2(y - centre[1], x - centre[0]) + direction * lookahead / radius
    tx, ty = centre[0] + radius * math.cos(ang), centre[1] + radius * math.sin(ang)
    eta = wrap(math.atan2(ty - y, tx - x) - yaw)
    return math.atan2(2.0 * wheelbase * math.sin(eta), math.hypot(tx - x, ty - y))


class CircleDriver:
    """Hold a circle: pure pursuit plus a slow correction on the radius error, so that the car stays
    on the line as understeer builds (pure pursuit alone runs wide)."""

    def __init__(self, centre, radius: float, wheelbase: float, direction: int = 1, kp: float = 0.02, ki: float = 0.03,
                 limit: float = 0.30):
        self.centre, self.R, self.L, self.s = centre, radius, wheelbase, direction
        self.kp, self.ki, self.limit, self.i = kp, ki, limit, 0.0

    def error(self, tel: dict) -> float:
        """Distance outside the line [m]."""
        return math.hypot(tel["x"] - self.centre[0], tel["y"] - self.centre[1]) - self.R

    def __call__(self, tel: dict, dt: float) -> float:
        """Road-wheel angle [rad], left positive."""
        e = self.error(tel)
        self.i = min(max(self.i + self.ki * e * dt, -self.limit), self.limit)
        base = pure_pursuit_circle(tel, self.centre, self.R, self.L, self.s, lookahead=max(4.0, 0.35 * tel["speed"]))
        return base + self.s * (self.kp * e + self.i)


class DriftController:
    """Hand-written steady-state drift on a circle (adapted from the rx7sim prototype).

    Initiation: turn in, part throttle and a short handbrake pull.  Then the steering puts the
    front tyres at a small slip angle relative to where the front axle is actually going
    (countersteer appears by itself), with yaw-rate, heading and path feedback; the throttle
    holds the sideslip angle by controlling rear wheelspin, and trims speed to stay on the line.

    The circle has its centre at (0, direction * radius); the car starts at the origin heading +x.
    """

    # Gains for a 30 degree drift on a 15 m circle in second gear.  Started from the prototype's values
    # and refined by a random search (two rounds, about 300 trials) that scored time held, distance
    # from the line and steadiness of the slip angle at tyre grip 0.9, 1.0 and 1.1 times nominal.
    # They are plain numbers for a hand-written control law, not a learned policy.
    DEFAULTS = dict(t_init=0.40, steer_init=0.36, thr_init=0.30, t_handbrake=0.30, alpha_front=0.095, k_path=-0.0055,
                    k_path_i=-0.009, k_heading=1.2, k_yaw=0.84, thr_ff=0.10, k_beta=2.2, beta_ref=math.radians(30.0),
                    k_v=0.27, v_ref=11.6, k_v_path=0.0)

    def __init__(self, radius: float, steer_for_angle, a_front: float, direction: int = 1, **gains):
        """``steer_for_angle`` maps a road-wheel angle [rad] to a steer command (``Vehicle.steer_for_angle``);
        ``a_front`` is the distance from the CG to the front axle."""
        self.R, self.s, self.a, self.steer_for_angle = radius, direction, a_front, steer_for_angle
        self.P = {**self.DEFAULTS, **gains}
        self.t0 = self.t_prev = None
        self.ie = 0.0

    def errors(self, tel: dict) -> tuple[float, float]:
        """(distance outside the circle, heading error of the velocity vector)."""
        s, R = self.s, self.R
        x, y = tel["x"], s * tel["y"]
        e = math.hypot(x, y - R) - R
        tangent = math.atan2(y - R, x) + math.pi / 2
        return e, wrap(s * (tel["yaw"] + tel["beta"]) - tangent)

    def __call__(self, tel: dict) -> Controls:
        P, s, R = self.P, self.s, self.R
        if self.t0 is None:
            self.t0 = self.t_prev = tel["t"]
        t, dt = tel["t"] - self.t0, tel["t"] - self.t_prev
        self.t_prev = tel["t"]
        if t < P["t_init"]:
            return Controls(steer=s * P["steer_init"], throttle=P["thr_init"],
                            handbrake=1.0 if t < P["t_handbrake"] else 0.0)
        # mirror into the counter-clockwise frame
        vx, vy, wz, beta, v = tel["vx"], s * tel["vy"], s * tel["yaw_rate"], s * tel["beta"], tel["speed"]
        e, he = self.errors(tel)
        self.ie = min(max(self.ie + e * dt, -6.0), 6.0)
        front_dir = math.atan2(vy + self.a * wz, max(vx, 1.0))        # where the front axle is heading
        # (the path gains are negative: outside the line, turn in more)
        delta = (front_dir + P["alpha_front"] - P["k_path"] * e - P["k_path_i"] * self.ie - P["k_heading"] * he
                 + P["k_yaw"] * (v / R - wz))
        # outside the line: slow down a little, which tightens the circle at the same yaw rate
        v_ref = P["v_ref"] - P["k_v_path"] * e
        thr = P["thr_ff"] + P["k_beta"] * (P["beta_ref"] - abs(beta)) + P["k_v"] * (v_ref - v)
        return Controls(steer=s * self.steer_for_angle(delta), throttle=min(max(thr, 0.0), 1.0))


def log_row(tel: dict, u: Controls) -> list[float]:
    return [tel["t"], tel["x"], tel["y"], tel["yaw"], tel["speed"], tel["beta"], tel["yaw_rate"], tel["ay"], tel["rpm"],
            tel["gear"], tel["boost"], u.steer, u.throttle, u.brake, u.handbrake, tel["roll"], tel["ax"]]


LOG_COLUMNS = ("t", "x", "y", "yaw", "speed", "beta", "yaw_rate", "ay", "rpm", "gear", "boost", "steer", "throttle",
               "brake", "handbrake", "roll", "ax")


def as_columns(rows) -> dict[str, np.ndarray]:
    a = np.asarray(rows, dtype=float)
    return {k: a[:, i] for i, k in enumerate(LOG_COLUMNS)}
