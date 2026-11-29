"""Standard test manoeuvres, driven by the scripted drivers.  Each returns numbers plus a log.

These are the road tests a magazine or a proving ground would run: standing-start
acceleration, braking, steady-state circle, step steer, top speed, in-gear dyno pull.
"""

from __future__ import annotations

import math

import numpy as np

from . import drivers as dr
from .specs import G
from .vehicle import Controls, Vehicle

DT = 0.01               # driver update interval [s]
MPH = 0.44704
ROLLOUT = 0.3048        # one-foot rollout used by US magazines


def static(car: Vehicle) -> dict:
    """Mass, weight distribution and CG height from the model at rest."""
    car.reset()
    car.step(Controls(brake=0.4), 1.5)
    tel = car.telemetry()
    fz = tel["fz"]
    m, d = car.model, car.data
    com = d.subtree_com[car.chassis_bid]
    return dict(total_mass_kg=car.total_mass(), curb_mass_kg=car.total_mass() - car.spec.driver_mass,
                front_weight_pct=float(100 * fz[:2].sum() / fz.sum()), left_weight_pct=float(100 * (fz[0] + fz[2]) / fz.sum()),
                corner_loads_n=[float(f) for f in fz], cg_height_m=float(com[2]),
                cg_height_curb_m=float((com[2] * car.total_mass() - car.spec.driver_mass * car.spec.driver_pos[2])
                                       / (car.total_mass() - car.spec.driver_mass)),
                ride_height_error_mm=float(1e3 * (tel["z"] - car.spec.cg_height)))


def acceleration(car: Vehicle, t_end: float = 40.0, launch_rpm: float | None = None, slip_target: float = 0.12) -> dict:
    """Standing start through the gears at full throttle.

    The driver holds the clutch down at ``launch_rpm``, slips the clutch so that the rear tyres
    work near their grip peak, and feathers the throttle once the clutch has locked up.  Times
    are from first movement and, separately, with the one-foot rollout US magazines use.
    """
    car.reset()
    d = car.spec.driveline
    drv = dr.LaunchDriver(d.gears[0] * d.final_drive, launch_rpm or d.launch_rpm, slip_target, d.clutch_bite)
    hold = dr.HeadingHold()
    for _ in range(int(2.0 / DT)):                 # rev up against the open clutch
        thr, clutch = drv(car.telemetry(), DT, go=False)
        car.step(Controls(clutch=clutch, throttle=thr), DT)
    t0 = t_roll = None
    dist, marks, rows = 0.0, {}, []
    x0 = car.data.qpos[0]
    while True:
        tel = car.telemetry()
        thr, clutch = drv(tel, DT)
        u = Controls(throttle=thr, clutch=clutch, steer=hold(tel))
        car.step(u, DT)
        tel = car.telemetry()
        dist = tel["x"] - x0
        if t0 is None and dist > 0.01:
            t0 = tel["t"]
        if t0 is None:
            continue
        if t_roll is None and dist >= ROLLOUT:
            t_roll = tel["t"] - t0
        t = tel["t"] - t0
        v = tel["speed"]
        rows.append(dr.log_row(tel, u) + [dist, float(max(tel["kappa"][2:])), tel["clutch"]])
        for name, target in (("0-60 km/h", 60 / 3.6), ("0-100 km/h", 100 / 3.6), ("0-60 mph", 60 * MPH),
                             ("0-100 mph", 100 * MPH), ("0-160 km/h", 160 / 3.6), ("0-200 km/h", 200 / 3.6)):
            if v >= target and name not in marks:
                marks[name] = t
        if dist >= 402.336 and "quarter_mile_s" not in marks:
            marks["quarter_mile_s"] = t
            marks["quarter_mile_kmh"] = v * 3.6
        if t >= t_end:
            break
    out = {k: float(v) for k, v in marks.items()}
    out["rollout_s"] = float(t_roll)
    for k in ("0-60 mph", "0-100 mph", "quarter_mile_s"):
        if k in out:
            out[k + " (1 ft rollout)"] = out[k] - out["rollout_s"]
    cols = dr.LOG_COLUMNS + ("dist", "slip", "clutch")
    a = np.asarray(rows, dtype=float)
    out["log"] = {k: a[:, i] for i, k in enumerate(cols)}
    out["log"]["t"] = out["log"]["t"] - t0
    return out


def top_speed(car: Vehicle, t_max: float = 150.0) -> dict:
    """Full throttle in the higher gears until the speed stops rising."""
    car.reset(speed=55.0, gear=4, boost=car.turbo_spec.boost_target)
    hold = dr.HeadingHold()
    best, best_rpm, best_gear, last = 0.0, 0.0, 4, 0.0
    t_mark = 0.0
    while car.data.time < t_max:
        tel = car.telemetry()
        car.step(Controls(throttle=1.0, steer=hold(tel)), 0.05)
        if car.speed > best:
            best, best_rpm, best_gear = car.speed, car.rpm, car.gear
        if car.data.time - t_mark >= 10.0:
            if car.speed - last < 0.05:          # under 0.2 km/h gained in 10 s
                break
            last, t_mark = car.speed, car.data.time
    tel = car.telemetry()
    return dict(top_speed_kmh=best * 3.6, rpm=best_rpm, gear=best_gear, time_s=float(car.data.time),
                boost_bar=tel["boost"] / 1e5, front_load_n=float(tel["fz"][:2].sum()), rear_load_n=float(tel["fz"][2:].sum()))


def braking(car: Vehicle, v0_kmh: float = 96.56, pedal: float = 1.0) -> dict:
    """Full-pedal stop from ``v0_kmh`` on the ABS; distance from the instant the pedal goes down."""
    v0 = v0_kmh / 3.6
    car.reset(speed=v0 + 1.0, gear=4)
    hold = dr.HeadingHold()
    while car.speed > v0:                          # coast down to the target speed, clutch in
        tel = car.telemetry()
        car.step(Controls(clutch=1.0, steer=hold(tel)), DT)
    tel = car.telemetry()
    x0, t0, v_start = tel["x"], tel["t"], tel["speed"]
    rows, peak = [], 0.0
    while car.speed > 0.15:
        tel = car.telemetry()
        u = Controls(brake=pedal, clutch=1.0, steer=hold(tel))
        car.step(u, DT)
        tel = car.telemetry()
        rows.append(dr.log_row(tel, u) + [float(tel["kappa"].min()), *tel["abs"]])
        peak = max(peak, -tel["ax"] / G)
    a = np.asarray(rows, dtype=float)
    d = tel["x"] - x0
    return dict(start_kmh=v_start * 3.6, distance_m=float(d), time_s=float(tel["t"] - t0),
                mean_decel_g=float(v_start**2 / (2 * d) / G), peak_decel_g=float(peak),
                log={"t": a[:, 0] - t0, "speed": a[:, 4], "ax": a[:, 16], "slip_min": a[:, 17], "abs": a[:, 18:22]})


def skidpad(car: Vehicle, radius: float = 30.48, direction: int = 1, v_start: float = 8.0, rate: float = 0.15,
            gear: int = 2) -> dict:
    """Constant-radius circle with slowly rising speed until the car can no longer hold the line.

    Returns the highest lateral acceleration held on the line (two-second average of v^2/r while
    within 0.75 m of it), the understeer gradient (road-wheel angle against lateral acceleration
    over the linear range) and the roll gradient.  Driven in one gear, like a skidpad lap.
    """
    sp = car.spec
    centre = (0.0, direction * radius)
    drv = dr.CircleDriver(centre, radius, sp.wheelbase, direction)
    pi = dr.SpeedPI()
    auto, car.auto = car.auto, False
    try:
        car.reset(pos=(0.0, 0.0), speed=v_start, gear=gear)
        v_ref, rows = v_start, []
        while v_ref < 45.0:
            tel = car.telemetry()
            steer = car.steer_for_angle(drv(tel, DT))
            thr, brk = pi(tel["speed"], v_ref, DT)
            u = Controls(steer=steer, throttle=thr, brake=brk, gear=gear)
            car.step(u, DT)
            v_ref += rate * DT
            tel = car.telemetry()
            e = drv.error(tel)
            rows.append(dr.log_row(tel, u) + [e, tel["speed"] ** 2 / (radius + e) / G, tel["road_wheel_angle"],
                                              tel["handwheel_angle"]])
            if (abs(e) > 3.0 or abs(tel["beta"]) > 0.6) and tel["t"] > 6.0:
                break
    finally:
        car.auto = auto
    a = np.asarray(rows, dtype=float)
    t, err, ay = a[:, 0], a[:, 17], a[:, 18]
    delta, hand = np.degrees(np.abs(a[:, 19])), np.degrees(np.abs(a[:, 20]))
    n = int(2.0 / DT)
    ay_avg = np.convolve(ay, np.ones(n) / n, mode="same")
    err_max = np.array([np.abs(err[max(i - n // 2, 0):i + n // 2 + 1]).max() for i in range(len(err))])
    ok = (err_max < 0.75) & (t > 6.0) & (t < t[-1] - 1.0)
    best = float(ay_avg[ok].max()) if ok.any() else float("nan")
    sel = (ay > 0.15) & (ay < 0.50) & (t > 6.0)
    fit = lambda y: float(np.polyfit(ay[sel], y[sel], 1)[0]) if sel.sum() > 20 else float("nan")
    return dict(radius_m=radius, max_lateral_g=best, speed_at_limit_kmh=float(3.6 * math.sqrt(best * G * radius)),
                understeer_gradient_deg_per_g=fit(delta), understeer_gradient_handwheel_deg_per_g=fit(hand),
                roll_gradient_deg_per_g=fit(np.degrees(np.abs(a[:, 15]))),
                log={"t": t, "speed": a[:, 4], "ay": ay, "steer_deg": delta, "handwheel_deg": hand,
                     "beta_deg": np.degrees(a[:, 5]), "roll_deg": np.degrees(a[:, 15]), "path_error": err,
                     "x": a[:, 1], "y": a[:, 2], "throttle": a[:, 12]})


def step_steer(car: Vehicle, v_kmh: float = 100.0, ay_target: float = 0.4, k_us_deg_per_g: float = 2.5) -> dict:
    """Step in steering at constant speed (ISO 7401 style): yaw-rate and lateral-acceleration response.

    The step size is chosen from the wheelbase and a first guess at the understeer gradient to land
    near ``ay_target``; what the car actually reached is in the result.
    """
    sp = car.spec
    v = v_kmh / 3.6
    gear = 4 if v_kmh > 80 else 3
    delta = ay_target * G * sp.wheelbase / v**2 + math.radians(k_us_deg_per_g) * ay_target
    steer = car.steer_for_angle(delta)
    pi = dr.SpeedPI()
    rows = []
    t_step = 2.0
    auto, car.auto = car.auto, False
    try:
        car.reset(speed=v, gear=gear, boost=0.2e5)
        while car.data.time < t_step + 4.0:
            tel = car.telemetry()
            thr, brk = pi(tel["speed"], v, DT)
            s = steer if tel["t"] >= t_step else 0.0
            u = Controls(steer=s, throttle=thr, brake=brk, gear=gear)
            car.step(u, DT)
            tel = car.telemetry()
            rows.append(dr.log_row(tel, u))
    finally:
        car.auto = auto
    c = dr.as_columns(rows)
    t = c["t"] - t_step
    after = t >= 0
    ss = t > 3.0
    r_ss, ay_ss = float(np.mean(c["yaw_rate"][ss])), float(np.mean(c["speed"][ss] * c["yaw_rate"][ss])) / G
    r = c["yaw_rate"][after]
    ta = t[after]
    t90 = float(ta[np.argmax(r >= 0.9 * r_ss)])
    t_in = float(ta[np.argmax(np.abs(c["steer"][after]) >= 0.5 * abs(steer))])
    ay = c["speed"] * c["yaw_rate"] / G
    t90_ay = float(ta[np.argmax(ay[after] >= 0.9 * ay_ss)])
    return dict(speed_kmh=v_kmh, road_wheel_deg=float(np.degrees(delta)),
                handwheel_deg=float(np.degrees(steer * sp.steering_turns * math.pi)),
                yaw_rate_ss_deg_s=float(np.degrees(r_ss)), lateral_g_ss=ay_ss, yaw_rate_rise_time_s=t90 - t_in,
                lateral_accel_rise_time_s=t90_ay - t_in,
                yaw_rate_overshoot_pct=float(100 * (r.max() / r_ss - 1.0)),
                yaw_gain_per_s=float(r_ss / delta), beta_ss_deg=float(np.degrees(np.mean(c["beta"][ss]))),
                roll_ss_deg=float(np.degrees(np.mean(c["roll"][ss]))),
                understeer_gradient_deg_per_g=float(np.degrees(delta - sp.wheelbase * r_ss / v) / ay_ss),
                log={"t": t, "yaw_rate_deg_s": np.degrees(c["yaw_rate"]), "ay_g": ay,
                     "steer": c["steer"], "roll_deg": np.degrees(c["roll"]), "beta_deg": np.degrees(c["beta"])})


def drift(car: Vehicle, radius: float = 15.0, duration: float = 30.0, direction: int = 1, v0: float = 10.0,
          gear: int = 2, settle: float = 4.0, **gains) -> dict:
    """Scripted steady drift round a circle whose centre is at (0, direction * radius).

    The car starts on the circle at ``v0`` in ``gear`` (held).  ``held`` says whether it was still
    drifting on the line at the end; the statistics are taken after the first ``settle`` seconds.
    """
    sp = car.spec
    a_front = (1.0 - sp.front_weight_frac) * sp.wheelbase
    ctrl = dr.DriftController(radius, car.steer_for_angle, a_front, direction, **gains)
    car.hold_gear(gear)
    try:
        car.reset(pos=(0.0, 0.0), speed=v0, gear=gear)
        rows, reason = [], ""
        while car.data.time < duration:
            tel = car.telemetry()
            u = ctrl(tel)
            car.step(u, DT)
            tel = car.telemetry()
            e, he = ctrl.errors(tel)
            rows.append(dr.log_row(tel, u) + [e, he, float(tel["kappa"][2]), float(tel["kappa"][3])])
            if abs(tel["beta"]) > 1.6:
                reason = "spun"
            elif abs(e) > 8.0:
                reason = "left the circle"
            elif tel["speed"] < 2.0 and tel["t"] > 2.0:
                reason = "stopped"
            if reason:
                break
    finally:
        car.hold_gear(None)
    a = np.asarray(rows, dtype=float)
    t, beta, e = a[:, 0], -direction * np.degrees(a[:, 5]), a[:, 17]
    st = t >= settle
    held = (not reason) and bool(st.any())
    stat = lambda x: float(np.mean(x[st])) if st.any() else float("nan")
    return dict(held=held, ended=reason or "completed", duration_s=float(t[-1]), radius_m=radius,
                mean_slip_angle_deg=stat(beta), slip_angle_std_deg=float(np.std(beta[st])) if st.any() else float("nan"),
                min_slip_angle_deg=float(beta[st].min()) if st.any() else float("nan"),
                mean_abs_line_error_m=stat(np.abs(e)), max_abs_line_error_m=float(np.abs(e[st]).max()) if st.any() else float("nan"),
                mean_speed_kmh=stat(a[:, 4]) * 3.6, mean_rpm=stat(a[:, 8]), mean_throttle=stat(a[:, 12]),
                laps=float(abs(np.unwrap(a[:, 3])[-1] - a[0, 3]) / (2 * math.pi)),
                log={"t": t, "x": a[:, 1], "y": a[:, 2], "yaw": a[:, 3], "speed": a[:, 4], "beta_deg": beta, "line_error": e,
                     "steer": a[:, 11], "throttle": a[:, 12], "rpm": a[:, 8], "boost": a[:, 10],
                     "slip_rl": a[:, 19], "slip_rr": a[:, 20]})


def dyno_pull(car: Vehicle, gear: int = 4, rpm_from: float = 1800.0, rpm_to: float = 7900.0) -> dict:
    """Full-throttle pull in one gear on the road, as a chassis dynamometer would see it.

    Wheel torque is the measured axle torque after driveline losses; engine torque is at the
    flywheel.  Boost is whatever the turbos deliver during the pull, lag and hand-over included.
    """
    d = car.spec.driveline
    ratio = d.gears[gear - 1] * d.final_drive
    v0 = rpm_from / (ratio * 30 / math.pi) * car.spec.loaded_radius
    car.auto = False
    try:
        car.reset(speed=v0, gear=gear)
        hold = dr.HeadingHold()
        car.step(Controls(gear=gear, throttle=0.0), 0.5)
        rows = []
        while car.rpm < rpm_to and car.data.time < 120.0:
            tel = car.telemetry()
            car.step(Controls(gear=gear, throttle=1.0, steer=hold(tel)), DT)
            tel = car.telemetry()
            rows.append((tel["rpm"], tel["engine_torque"], tel["axle_torque"], tel["boost"], tel["speed"],
                         float(tel["twin"]), tel["t"]))
    finally:
        car.auto = True
    a = np.array(rows)
    wheel_rpm = a[:, 0] / ratio
    return dict(gear=gear, rpm=a[:, 0], engine_torque=a[:, 1], wheel_torque=a[:, 2], boost=a[:, 3], speed=a[:, 4],
                twin=a[:, 5], t=a[:, 6], engine_power_kw=a[:, 1] * a[:, 0] * math.pi / 30 / 1e3,
                wheel_power_kw=a[:, 2] * wheel_rpm * math.pi / 30 / 1e3,
                # what a chassis dyno reports: wheel torque referred to engine speed
                wheel_torque_at_engine=a[:, 2] / ratio)
