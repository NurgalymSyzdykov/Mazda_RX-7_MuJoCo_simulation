"""Whole-car checks: statics, suspension in the MuJoCo model, driveline, brakes, handling."""

import math
from dataclasses import replace

import mujoco
import numpy as np
import pytest

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is used)
from rx7_vehicle import maneuvers as mv
from rx7_vehicle import mjcf, tyre
from rx7_vehicle import suspension as su
from rx7_vehicle import vehicle as vh
from rx7_vehicle.specs import G, RHO_AIR, CarSpec
from rx7_vehicle.vehicle import Controls, Vehicle

RPM = 30.0 / math.pi


@pytest.fixture(scope="module")
def car():
    return Vehicle(opts=mjcf.BuildOptions(body="procedural", offscreen=(64, 64)))


# ---------------------------------------------------------------------------------- statics
def test_mass_distribution_and_cg(car):
    sp = car.spec
    st = mv.static(car)
    assert st["curb_mass_kg"] == pytest.approx(sp.curb_mass, abs=0.01)
    assert st["total_mass_kg"] == pytest.approx(sp.curb_mass + sp.driver_mass, abs=0.01)
    assert st["cg_height_curb_m"] == pytest.approx(sp.cg_height, abs=0.002)
    # tyre loads carry the weight and reproduce the distribution the mass model predicts
    assert sum(st["corner_loads_n"]) == pytest.approx(st["total_mass_kg"] * G, rel=2e-3)
    loads = mjcf.mass_model(sp).corner_loads
    assert st["front_weight_pct"] == pytest.approx(100 * loads[:2].sum() / loads.sum(), abs=0.3)
    assert abs(st["ride_height_error_mm"]) < 0.5


def test_whole_car_inertia_matches_the_target(car):
    m, d = car.model, car.data
    car.reset()
    driver = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "driver")
    ids = [i for i in range(1, m.nbody) if i != driver]
    mass = m.body_mass[ids].sum()
    com = (m.body_mass[ids, None] * d.xipos[ids]).sum(0) / mass
    total = np.zeros((3, 3))
    for i in ids:
        R = d.ximat[i].reshape(3, 3)
        r = d.xipos[i] - com
        total += R @ np.diag(m.body_inertia[i]) @ R.T + m.body_mass[i] * (r @ r * np.eye(3) - np.outer(r, r))
    assert mass == pytest.approx(car.spec.curb_mass, abs=1e-6)
    assert np.diag(total) == pytest.approx(mjcf.mass_model(car.spec).total_inertia, rel=1e-3)


def test_static_alignment(car):
    sp = car.spec
    car.reset()
    car.step(Controls(brake=0.3), 1.0)
    al = car.wheel_alignment()
    want_camber = [sp.static_camber_front] * 2 + [sp.static_camber_rear] * 2
    want_toe = [sp.static_toe_front] * 2 + [sp.static_toe_rear] * 2
    assert np.degrees(al["camber"]) == pytest.approx(np.degrees(want_camber), abs=0.05)
    assert np.degrees(al["toe"]) == pytest.approx(np.degrees(want_toe), abs=0.05)


def test_parked_car_does_not_creep_or_jitter(car):
    """No inputs, brakes off, 20 s: the car stays where it is.  (Camber thrust used to act on wheels
    that were not rolling and pushed it along at 0.25 mm/s.)"""
    car.reset()
    car.step(Controls(), 5.0)                                    # settle on the springs
    p0, z = car.data.qpos[:2].copy(), []
    for _ in range(150):
        car.step(Controls(), 0.1)
        z.append(car.data.qpos[2])
    moved = float(np.linalg.norm(car.data.qpos[:2] - p0))
    assert moved < 0.2e-3                                        # under 0.2 mm in 15 s
    assert car.speed < 2e-5
    assert np.abs(car.data.qvel[car.spin_dofs]).max() < 1e-3     # wheels are not turning
    assert np.std(z) < 1e-6                                      # no ride-height jitter
    assert car.rpm == pytest.approx(car.engine_spec.idle_rpm, abs=30.0)


# ------------------------------------------------------------------------------ suspension
def test_mujoco_linkage_follows_the_kinematic_solver(car):
    """Load the body down and compare camber and toe at the wheels with the analytic solver."""
    pts = mjcf.corner_points(car.spec)
    car.reset()
    car.external[2] = -4000.0
    try:
        car.step(Controls(brake=0.3), 3.0)
    finally:
        car.external[:] = 0.0
    al = car.wheel_alignment()
    assert al["travel"].min() > 0.02                            # the car really did sink
    for i, c in enumerate(vh.CORNERS):
        sw = su.sweep(pts[c[0] + "L"], travel=(-0.08, 0.08), n=81)
        camber = np.interp(al["travel"][i], sw["travel"], sw["camber"])
        toe = np.interp(al["travel"][i], sw["travel"], sw["toe"])
        assert math.degrees(al["camber"][i]) == pytest.approx(math.degrees(camber), abs=0.05), c
        assert math.degrees(al["toe"][i]) == pytest.approx(math.degrees(toe), abs=0.06), c


def test_car_steers_to_the_published_lock_angles(car):
    car.reset()
    car.step(Controls(steer=1.0, brake=0.3), 1.5)
    toe = np.degrees(car.wheel_alignment()["toe"])
    assert -toe[0] == pytest.approx(36.0, abs=0.8)             # left wheel, turning left = toe-out: the inner wheel
    assert toe[1] == pytest.approx(32.0, abs=0.8)              # the outer wheel


# ------------------------------------------------------------------------------- road loads
def test_coast_down_matches_the_road_load_equation(car):
    """Neutral, 40 m/s: deceleration = (aero drag + rolling resistance + driveline drag) / effective mass."""
    sp, t, a, d = car.spec, car.spec.tyre, car.spec.aero, car.spec.driveline
    car.auto = False
    try:
        car.reset(speed=40.0, gear=0)
        car.step(Controls(gear=0), 1.0)
        v0, t0 = car.speed, car.data.time
        car.step(Controls(gear=0), 2.0)
        v1, t1 = car.speed, car.data.time
    finally:
        car.auto = True
    v = 0.5 * (v0 + v1)
    m = sp.test_mass
    r = sp.loaded_radius
    lift = 0.5 * RHO_AIR * a.frontal_area * (a.cl_front + a.cl_rear) * v * v
    force = (0.5 * RHO_AIR * a.cd * a.frontal_area * v * v + (t.rr0 + t.rr2 * v * v) * (m * G - lift)
             + (d.drag_torque + d.drag_speed * v / r) / r)
    m_eff = m + 4 * sp.wheel_spin_inertia / r**2
    assert (v0 - v1) / (t1 - t0) == pytest.approx(force / m_eff, rel=0.03)


def test_in_gear_acceleration_matches_torque_and_inertia(car):
    """Third gear, full throttle: F = T G eta / r - losses, on the car's mass plus rotating parts.
    The radius is the tyre's effective rolling radius (the same one that sets engine speed for a road speed)."""
    sp, d = car.spec, car.spec.driveline
    G3 = d.gears[2] * d.final_drive
    car.auto = False
    try:
        car.reset(speed=30.0, gear=3, boost=car.turbo_spec.boost_target)
        car.step(Controls(gear=3, throttle=1.0), 1.0)
        v0, t0 = car.speed, car.data.time
        torque = []
        for _ in range(500):
            car.substep(Controls(gear=3, throttle=1.0))
            torque.append(car.telemetry()["engine_torque"])
        v1, t1 = car.speed, car.data.time
    finally:
        car.auto = True
    a, t = sp.aero, sp.tyre
    v, m, te = 0.5 * (v0 + v1), sp.test_mass, float(np.mean(torque))
    r = t.radius - (m * G / 4 / t.k_vert) / 3.0
    resist = (0.5 * RHO_AIR * a.cd * a.frontal_area * v * v + (t.rr0 + t.rr2 * v * v) * m * G
              + (d.drag_torque + d.drag_speed * v / r) / r)
    i_drive = car.inertia["engine_side"] + car.inertia["gearbox_input"]
    m_eff = m + 4 * sp.wheel_spin_inertia / r**2 + i_drive * G3**2 / r**2
    expect = (te * G3 * d.eff_gear * d.eff_final / r - resist) / m_eff
    assert (v1 - v0) / (t1 - t0) == pytest.approx(expect, rel=0.02)
    # no slip between engine and wheels with the clutch up
    wheel = 0.5 * (car.data.qvel[car.spin_dofs[2]] + car.data.qvel[car.spin_dofs[3]])
    assert car.rpm == pytest.approx(wheel * G3 * RPM, rel=5e-4)


# -------------------------------------------------------------------------------- driveline
def test_every_gear_has_its_ratio(car):
    d = car.spec.driveline
    car.auto = False
    try:
        for g, ratio in enumerate(d.gears, start=1):
            car.reset(speed=14.0 + 5.0 * g, gear=g)
            car.step(Controls(gear=g, throttle=0.3), 0.6)
            wheel = 0.5 * (car.data.qvel[car.spin_dofs[2]] + car.data.qvel[car.spin_dofs[3]])
            assert car.rpm / (wheel * RPM) == pytest.approx(ratio * d.final_drive, rel=2e-3), g
    finally:
        car.auto = True


def test_clutch_pedal_frees_the_engine_and_capacity_limits_torque(car):
    d = car.spec.driveline
    car.auto = False
    try:
        car.reset(speed=15.0, gear=3)
        car.step(Controls(gear=3, clutch=1.0, throttle=0.0), 0.3)
        v0 = car.speed
        car.step(Controls(gear=3, clutch=1.0, throttle=1.0), 0.5)      # pedal down: revs rise, car does not push on
        assert car.rpm > 5000.0
        assert car.speed < v0
        # dump the clutch at high revs: it slips, and never passes more than its capacity
        peak = 0.0
        slipped = False
        for _ in range(400):
            car.substep(Controls(gear=3, clutch=0.0, throttle=1.0))
            peak = max(peak, abs(car.ds[vh.T_CLUTCH]))
            wheel = 0.5 * (car.data.qvel[car.spin_dofs[2]] + car.data.qvel[car.spin_dofs[3]])
            slipped |= abs(car.rpm - wheel * d.gears[2] * d.final_drive * RPM) > 300.0
        assert slipped
        assert peak <= d.clutch_capacity * 1.02
        assert peak > 0.8 * d.clutch_capacity
    finally:
        car.auto = True


def test_gear_change_takes_time_and_passes_through_neutral(car):
    d = car.spec.driveline
    car.auto = False
    try:
        car.reset(speed=20.0, gear=2)
        car.step(Controls(gear=2, throttle=0.5), 0.3)
        car.step(Controls(gear=3, throttle=0.5), 0.5 * d.shift_time)
        assert car.telemetry()["gear_engaged"] == 0
        car.step(Controls(gear=3, throttle=0.5), 0.6 * d.shift_time + 0.01)
        assert car.telemetry()["gear_engaged"] == 3
    finally:
        car.auto = True


def test_automatic_mode_pulls_away_and_shifts_up(car):
    car.reset()
    gears = set()
    for _ in range(600):
        car.step(Controls(throttle=0.7), 0.01)
        gears.add(car.gear)
    assert car.speed > 20.0
    assert {1, 2}.issubset(gears)
    assert car.rpm > 900.0                                       # never stalled


def test_rev_limiter_holds_the_engine_below_the_cut(car):
    car.auto = False
    try:
        car.reset(gear=0)
        top = 0.0
        for _ in range(300):
            car.step(Controls(gear=0, throttle=1.0), 0.01)
            top = max(top, car.rpm)
    finally:
        car.auto = True
    assert car.engine_spec.rev_limit_rpm - 300 < top < car.engine_spec.rev_limit_rpm + 250


def _split_mu(car, welded: bool) -> tuple[float, float, float]:
    """Full throttle in 2nd with the left rear wheel on a slippery strip.

    Returns (torque to the wheel with grip / torque to the spinning wheel, thrust ratio of the two
    tyres, slip of the spinning wheel).  The shaft torques come from the solver: the clutch puts
    half the axle torque on each wheel, the differential's friction adds to one and takes from the other.
    """
    d = car.spec.driveline
    ratio = d.gears[1] * d.final_drive
    car.prm[vh.P_WELDED] = float(welded)
    car.set_grip([1.0, 1.0, 0.25, 1.0])
    car.hold_gear(2)
    try:
        car.reset(speed=12.0, gear=2, boost=0.4e5)
        car.step(Controls(throttle=1.0), 0.6)
        torque, fx, slip = [], [], []
        for _ in range(300):
            car.substep(Controls(throttle=1.0))
            # the gear-mesh loss is applied to the two wheels equally, outside the solver
            loss = car.ds[vh.T_CLUTCH] * ratio - car.ds[vh.T_AXLE]
            torque.append(car.data.qfrc_constraint[car.spin_dofs[2:4]] - 0.5 * loss)
            fx.append(car.tyre_out[tyre.FX, 2:4].copy())
            slip.append(car.tyre_out[tyre.KAPPA, 2])
    finally:
        car.prm[vh.P_WELDED] = 0.0
        car.set_grip(1.0)
        car.hold_gear(None)
    torque, fx = np.mean(torque, axis=0), np.mean(fx, axis=0)
    return float(torque[1] / torque[0]), float(fx[1] / fx[0]), float(np.mean(slip))


def test_torsen_sends_torque_to_the_wheel_with_grip_up_to_its_bias_ratio(car):
    tbr = car.spec.driveline.tbr_drive
    torque_ratio, thrust_ratio, slip = _split_mu(car, welded=False)
    assert slip > 0.2                                            # the wheel on the slippery strip spins
    assert tbr * 0.95 < torque_ratio < tbr * 1.25                # TBR, plus a little from the preload
    assert thrust_ratio > 2.0                                    # an open differential would give 1
    locked_torque_ratio, _, _ = _split_mu(car, welded=True)
    assert locked_torque_ratio > 1.3 * torque_ratio              # a locked axle sends more still


# ----------------------------------------------------------------------------------- brakes
def test_abs_stops_shorter_than_locked_wheels_and_keeps_them_turning(car):
    with_abs = mv.braking(car)
    car.prm[vh.P_ABS_ON] = 0.0
    try:
        locked = mv.braking(car)
    finally:
        car.prm[vh.P_ABS_ON] = 1.0
    assert with_abs["distance_m"] < locked["distance_m"] - 1.5
    log = with_abs["log"]
    later = (log["t"] > 0.4) & (log["speed"] > 3.0)
    assert np.mean(log["slip_min"][later] < -0.5) < 0.05         # hardly ever near lock after the first cycle
    assert locked["log"]["slip_min"].min() < -0.9
    assert with_abs["mean_decel_g"] > 0.9


def test_front_wheels_lock_before_the_rears_without_abs(car):
    """The proportioning valve keeps the rear line pressure down, so the fronts go first."""
    car.prm[vh.P_ABS_ON] = 0.0
    try:
        car.reset(speed=30.0, gear=4)
        first = None
        for k in range(300):
            car.step(Controls(brake=min(0.2 + 0.004 * k, 1.0), clutch=1.0), 0.01)
            slip = car.tyre_out[tyre.KAPPA]
            if first is None and slip.min() < -0.5:
                first = int(np.argmin(slip))
                break
    finally:
        car.prm[vh.P_ABS_ON] = 1.0
    assert first in (0, 1)


def test_brake_torques_follow_the_hydraulics(car):
    b = car.spec.brakes
    front, rear = b.torques(1.0)
    area_f = 2 * math.pi / 4 * b.piston_d_front**2
    assert front == pytest.approx(2 * b.pad_mu * area_f * b.max_pressure * b.eff_radius)
    assert rear < 0.35 * front
    f_low, r_low = b.torques(0.2)                                # below the knee the lines carry the same pressure
    assert r_low / f_low == pytest.approx(b.torque_per_pa_rear / b.torque_per_pa_front)


def test_handbrake_locks_the_rear_wheels_only(car):
    car.reset(speed=15.0, gear=2)
    car.step(Controls(handbrake=1.0, clutch=1.0), 0.4)
    w = car.data.qvel[car.spin_dofs]
    assert abs(w[2]) < 1.0 and abs(w[3]) < 1.0
    assert w[0] > 30.0 and w[1] > 30.0


# ------------------------------------------------------------------------------------ tyres
def test_grip_scale_changes_cornering_power(car):
    base = mv.skidpad(car, radius=30.48)["max_lateral_g"]
    car.set_grip(0.6)
    try:
        wet = mv.skidpad(car, radius=30.48)["max_lateral_g"]
    finally:
        car.set_grip(1.0)
    assert 0.5 * base < wet < 0.72 * base


def test_understeers_at_the_limit_and_in_the_linear_range(car):
    r = mv.skidpad(car, radius=30.48)
    assert r["understeer_gradient_deg_per_g"] > 0.0
    log = r["log"]
    assert log["steer_deg"][-1] > 1.5 * log["steer_deg"][len(log["steer_deg"]) // 2]     # ran out of front grip


def test_tyre_change_alters_the_car():
    """A second car with stickier tyres brakes shorter: the spec really reaches the kernels."""
    base = CarSpec()
    grippy = Vehicle(replace(base, tyre=replace(base.tyre, mu_x=1.4)), opts=mjcf.BuildOptions(body="procedural", offscreen=(64, 64)))
    normal = Vehicle(base, opts=mjcf.BuildOptions(body="procedural", offscreen=(64, 64)))
    assert mv.braking(grippy)["distance_m"] < mv.braking(normal)["distance_m"] - 1.0
