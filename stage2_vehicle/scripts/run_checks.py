"""Acceptance checks and validation runs for stage 2.

    uv run python stage2_vehicle/scripts/run_checks.py            # everything (about five minutes)
    uv run python stage2_vehicle/scripts/run_checks.py --quick    # skip sensitivities and the half-timestep run

Writes ``outputs/data/checks.json`` (every number quoted in the README) and the time histories
the plots are drawn from (``outputs/data/logs/*.npz``).  Two configurations are run:

* ``calibrated``    the car as shipped: tyre grip factor and turbo pre-spin bleed calibrated,
                    engine power held at the published peak above 6500 rpm
* ``uncalibrated``  the same car with the values I started from: tyre priors, no pre-spin
                    calibration, raw stage-1 torque map
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is imported)
import mujoco
from rx7_vehicle import maneuvers as mv
from rx7_vehicle import mjcf, published
from rx7_vehicle import powertrain as pt
from rx7_vehicle import suspension as su
from rx7_vehicle import turbo as tb
from rx7_vehicle.specs import G, RHO_AIR, CarSpec
from rx7_vehicle.vehicle import Controls, Vehicle

OUT = Path(__file__).resolve().parents[1] / "outputs" / "data"
LOGS = OUT / "logs"
QUIET = mjcf.BuildOptions(body="procedural", offscreen=(64, 64))
MPH, FT, PSI = 0.44704, 0.3048, 6894.76


# ---------------------------------------------------------------------------------- helpers
def clean(x):
    """Make a result JSON-serialisable, dropping the logs."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k != "log"}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return [clean(v) for v in x.tolist()]
    if isinstance(x, (np.floating, np.integer)):
        return clean(float(x))
    if isinstance(x, float):
        return round(x, 6) if math.isfinite(x) else None
    return x


def save_log(name: str, log: dict) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LOGS / f"{name}.npz", **{k: np.asarray(v) for k, v in log.items()})


def configs() -> dict:
    spec = CarSpec()
    t, turbo = spec.tyre, tb.TurboSpec()
    return {
        "calibrated": dict(spec=spec, engine=pt.EngineSpec(), turbo=turbo),
        "uncalibrated": dict(spec=replace(spec, tyre=replace(t, grip_cal=1.0, mu_y=t.mu_y_prior, mu_x=t.mu_x_prior)),
                             engine=pt.EngineSpec(rated_power_cap=False),
                             turbo=replace(turbo, precontrol_area=turbo.precontrol_area_prior)),
    }


def build(cfg: dict, **kw) -> Vehicle:
    return Vehicle(cfg["spec"], engine=cfg["engine"], turbo=cfg["turbo"], opts=QUIET, **kw)


# ---------------------------------------------------------------------------- 1. mass, inertia
def static_checks(car: Vehicle) -> dict:
    sp = car.spec
    st = mv.static(car)
    mm = mjcf.mass_model(sp)
    al = car.wheel_alignment()
    springs = mjcf.spring_setup(sp)
    roll = mjcf.roll_stiffness(sp)
    return dict(
        **{k: st[k] for k in ("total_mass_kg", "curb_mass_kg", "front_weight_pct", "left_weight_pct", "corner_loads_n",
                               "cg_height_m", "cg_height_curb_m", "ride_height_error_mm")},
        front_weight_pct_curb=100.0 * sp.front_weight_frac,
        driver_mass_kg=sp.driver_mass, unsprung_per_corner_kg=sp.unsprung_corner,
        inertia_roll_pitch_yaw_curb=mm.total_inertia, chassis_body_mass_kg=mm.sprung_mass,
        static_camber_deg=np.degrees(al["camber"]), static_toe_deg=np.degrees(al["toe"]),
        ride_frequency_hz=[springs[c]["ride_freq"] for c in mjcf.CORNERS],
        wheel_rate_n_per_mm=[springs[c]["k_wheel"] / 1e3 for c in mjcf.CORNERS],
        damper_at_wheel_ns_per_m=[springs[c]["c_wheel"] for c in mjcf.CORNERS],
        motion_ratios_spring_over_wheel=sp.motion_ratios,
        roll_stiffness_front_nm_per_deg=roll["front"] * math.pi / 180, roll_stiffness_rear_nm_per_deg=roll["rear"] * math.pi / 180,
        roll_stiffness_front_share=roll["front_share"],
        arb_front_nm_per_deg=sp.arb_roll_front * math.pi / 180, arb_rear_nm_per_deg=sp.arb_roll_rear * math.pi / 180,
    )


def inertia_checks() -> dict:
    inert = pt.engine_inertia()
    e = pt.EngineSpec()
    out = {k: float(v) for k, v in inert.items()}
    out["clutch_cover_plus_disc_kg"] = e.clutch_cover_mass + e.clutch_disc_mass
    out["note"] = ("stage 1's effective_inertia (eccentric shaft, counterweights, flywheel and the rotors reflected to the "
                   "shaft, from the stage-1 geometry and masses) plus the clutch cover and pressure plate")
    return out


# ------------------------------------------------------------------------------- 2. turbo
def turbo_checks(car: Vehicle) -> dict:
    bench = pt.EngineBench()
    out = {"step": {}}
    for rpm in (2500.0, 5000.0):
        bench.reset(rpm)
        bench.settle(0.0, rpm, 3.0)                    # closed throttle: turbos at rest
        target = float(tb.boost_target(bench.prm, rpm))
        t, boost, torque = [], [], []
        for i in range(4000):
            tq = bench.step(1.0, rpm_hold=rpm)
            t.append((i + 1) * bench.dt)
            boost.append(bench.boost)
            torque.append(tq)
        t, boost, torque = np.array(t), np.array(boost), np.array(torque)
        first = lambda frac: float(t[np.argmax(boost >= frac * target)]) if (boost >= frac * target).any() else float("nan")
        out["step"][f"{rpm:.0f}"] = dict(target_bar=target / 1e5, t50_s=first(0.5), t90_s=first(0.9), final_bar=float(boost[-1] / 1e5),
                                         boost_at_0p5s_bar=float(np.interp(0.5, t, boost) / 1e5),
                                         torque_at_0p1s_nm=float(np.interp(0.1, t, torque)), torque_final_nm=float(torque[-1]),
                                         t90_torque_s=float(t[np.argmax(torque >= 0.9 * torque[-1])]))
        save_log(f"turbo_step_{rpm:.0f}", dict(t=t, boost=boost, torque=torque, target=target))
    # steady state at full throttle
    rpms = np.arange(1000.0, 8001.0, 250.0)
    boost, torque, twin = [], [], []
    for r in rpms:
        bench.reset(r)
        torque.append(bench.settle(1.0, r, 5.0))
        boost.append(bench.boost)
        twin.append(bench.st[tb.TWIN])
    boost, torque = np.array(boost), np.array(torque)
    full = rpms[np.argmax(boost >= 0.98 * 0.69e5)]
    out["steady"] = dict(full_boost_from_rpm=float(full), boost_bar_at={f"{r:.0f}": float(b / 1e5) for r, b in zip(rpms, boost)})
    save_log("turbo_steady", dict(rpm=rpms, boost=boost, torque=torque, twin=np.array(twin),
                                  target=np.array([tb.boost_target(bench.prm, r) for r in rpms])))
    # in-gear pulls: the hand-over as the driver feels it
    out["pull"] = {}
    for gear in (2, 3, 4):
        r = mv.dyno_pull(car, gear=gear)
        sel = (r["rpm"] > 4300) & (r["rpm"] < 5200)
        i = int(np.argmin(r["boost"][sel]))
        t_min = r["t"][sel][i]
        back = (r["t"] > t_min) & (r["boost"] > 0.69e5 - 0.5 * PSI)
        out["pull"][str(gear)] = dict(
            boost_at_3000_psi=float(np.interp(3000, r["rpm"], r["boost"]) / PSI),
            dip_psi=float(r["boost"][sel][i] / PSI), dip_rpm=float(r["rpm"][sel][i]),
            recovery_s=float(r["t"][back][0] - t_min) if back.any() else float("nan"),
            torque_drop_nm=float(np.interp(4400, r["rpm"], r["engine_torque"]) - r["engine_torque"][sel].min()),
            boost_at_6500_bar=float(np.interp(6500, r["rpm"], r["boost"]) / 1e5),
            boost_at_7500_psi=float(np.interp(7500, r["rpm"], r["boost"]) / PSI),
            time_2000_to_7500_s=float(np.interp(7500, r["rpm"], r["t"]) - np.interp(2000, r["rpm"], r["t"])))
        save_log(f"pull_gear{gear}", {k: r[k] for k in ("rpm", "boost", "engine_torque", "wheel_torque", "speed", "t", "twin",
                                                         "engine_power_kw", "wheel_power_kw", "wheel_torque_at_engine")})
    return out


def engine_curve() -> dict:
    """Full-throttle flywheel torque and power with the turbos settled, with and without the power cap."""
    out = {}
    rpms = np.arange(1000.0, 8001.0, 250.0)
    for label, cap in (("capped", True), ("raw_map", False)):
        bench = pt.EngineBench(engine=pt.EngineSpec(rated_power_cap=cap))
        tq = []
        for r in rpms:
            bench.reset(r)
            tq.append(bench.settle(1.0, r, 5.0))
        tq = np.array(tq)
        kw = tq * rpms * math.pi / 30 / 1e3
        out[label] = dict(peak_torque_nm=float(tq.max()), peak_torque_rpm=float(rpms[tq.argmax()]), peak_power_kw=float(kw.max()),
                          peak_power_rpm=float(rpms[np.argmax(kw >= 0.999 * kw.max())]), torque_at_5000=float(np.interp(5000, rpms, tq)),
                          power_at_6500_kw=float(np.interp(6500, rpms, kw)), power_at_8000_kw=float(np.interp(8000, rpms, kw)))
        save_log(f"engine_curve_{label}", dict(rpm=rpms, torque=tq, power_kw=kw))
    return out


def wheel_torque_per_gear(car: Vehicle) -> dict:
    """Full-throttle pull in every gear: thrust at the wheels against road speed."""
    out = {}
    for gear in range(1, 6):
        r = mv.dyno_pull(car, gear=gear, rpm_from=1500.0, rpm_to=7900.0 if gear < 5 else 6600.0)
        save_log(f"gear_{gear}", dict(speed=r["speed"], rpm=r["rpm"], wheel_torque=r["wheel_torque"], engine_torque=r["engine_torque"],
                                      boost=r["boost"]))
        i = int(np.argmax(r["wheel_torque"]))
        out[str(gear)] = dict(peak_wheel_torque_nm=float(r["wheel_torque"][i]), at_kmh=float(r["speed"][i] * 3.6),
                              at_rpm=float(r["rpm"][i]), speed_at_7800_kmh=float(np.interp(7800, r["rpm"], r["speed"]) * 3.6)
                              if r["rpm"].max() >= 7800 else None)
    r4 = mv.dyno_pull(car, gear=4)
    kw = r4["wheel_power_kw"]
    out["chassis_dyno_4th"] = dict(peak_wheel_power_kw=float(kw.max()), peak_wheel_power_hp=float(kw.max() / 0.7457),
                                   at_rpm=float(r4["rpm"][kw.argmax()]),
                                   peak_wheel_torque_at_engine_nm=float(r4["wheel_torque_at_engine"].max()),
                                   driveline_loss_pct_at_peak=float(100 * (1 - kw.max() / r4["engine_power_kw"][kw.argmax()])))
    return out


# -------------------------------------------------------------------------- 3. road tests
def road_tests(car: Vehicle, tag: str) -> dict:
    out = {}
    acc = mv.acceleration(car, t_end=22.0)
    save_log(f"accel_{tag}", acc["log"])
    out.update({k: v for k, v in acc.items() if k != "log"})
    for mph in (60, 65, 70, 80):
        b = mv.braking(car, v0_kmh=mph * MPH * 3.6)
        out[f"brake_{mph}_m"] = b["distance_m"]
        out[f"brake_{mph}_mean_g"] = b["mean_decel_g"]
        if mph == 60:
            out["brake_60_peak_g"] = b["peak_decel_g"]
            save_log(f"brake60_{tag}", b["log"])
    for name, radius in (("200ft", 100 * FT), ("300ft", 150 * FT)):
        s = mv.skidpad(car, radius=radius)
        out[f"skidpad_{name}_g"] = s["max_lateral_g"]
        out[f"skidpad_{name}_kmh"] = s["speed_at_limit_kmh"]
        if name == "200ft":
            out["understeer_gradient_deg_per_g"] = s["understeer_gradient_deg_per_g"]
            out["understeer_gradient_handwheel_deg_per_g"] = s["understeer_gradient_handwheel_deg_per_g"]
            out["roll_gradient_deg_per_g"] = s["roll_gradient_deg_per_g"]
            save_log(f"skidpad_{tag}", s["log"])
    st = mv.step_steer(car)
    save_log(f"step_{tag}", st["log"])
    out["step_steer"] = {k: v for k, v in st.items() if k != "log"}
    top = mv.top_speed(car)
    out.update(top_speed_kmh=top["top_speed_kmh"], top_speed_rpm=top["rpm"], top_speed_gear=top["gear"],
               top_speed_front_load_n=top["front_load_n"], top_speed_rear_load_n=top["rear_load_n"])
    return out


def top_speed_budget(car: Vehicle, v_kmh: float) -> dict:
    """Where the engine's power goes at a road speed in 5th gear [kW]."""
    sp, d, a, t = car.spec, car.spec.driveline, car.spec.aero, car.spec.tyre
    v = v_kmh / 3.6
    r_eff = t.radius - (sp.test_mass * G / 4 / t.k_vert) / 3.0
    w_wheel = v / r_eff
    rpm = w_wheel * d.gears[4] * d.final_drive * 30 / math.pi
    bench = pt.EngineBench(engine=car.engine_spec, turbo=car.turbo_spec)
    bench.reset(rpm)
    p_engine = bench.settle(1.0, rpm, 5.0) * rpm * math.pi / 30
    mesh = p_engine * (1.0 - d.eff_gear * d.eff_final)
    drag = (d.drag_torque + d.drag_speed * w_wheel) * w_wheel
    aero = 0.5 * RHO_AIR * a.cd * a.frontal_area * v**3
    lift = 0.5 * RHO_AIR * a.frontal_area * (a.cl_front + a.cl_rear) * v * v
    rolling = (t.rr0 + t.rr2 * v * v) * (sp.test_mass * G - lift) * v
    at_wheels = p_engine - mesh - drag
    return dict(speed_kmh=v_kmh, rpm=rpm, engine_kw=p_engine / 1e3, gear_mesh_loss_kw=mesh / 1e3, driveline_drag_kw=drag / 1e3,
                at_wheels_kw=at_wheels / 1e3, aero_kw=aero / 1e3, rolling_kw=rolling / 1e3, rolling_coefficient=t.rr0 + t.rr2 * v * v,
                surplus_kw=(at_wheels - aero - rolling) / 1e3, lift_n=lift)


def sensitivities(base: dict) -> list[dict]:
    """One change at a time from the calibrated car: what moves top speed and the quarter mile."""
    spec, eng, turbo = base["spec"], base["engine"], base["turbo"]
    d, a, t = spec.driveline, spec.aero, spec.tyre
    cases = [
        ("baseline", dict(), None),
        ("raw stage-1 map (no cap at the published power peak)", dict(engine=replace(eng, rated_power_cap=False)), None),
        ("final-drive efficiency 0.95 -> 0.92 (total gear loss 8 % -> 11 %)", dict(spec=replace(spec, driveline=replace(d, eff_final=0.92))), None),
        ("frontal area 1.79 -> 1.88 m2 (+5 %)", dict(spec=replace(spec, aero=replace(a, frontal_area=1.88))), None),
        ("Cd 0.31 -> 0.33", dict(spec=replace(spec, aero=replace(a, cd=0.33))), None),
        ("rolling resistance: Wong's fit (what the prototype used; 0.016 at 256 km/h)",
         dict(spec=replace(spec, tyre=replace(t, rr_override=t.rr_alt))), None),
        ("rolling resistance: Stuttgart formula as quoted by Gillespie (0.063 at 256 km/h)",
         dict(spec=replace(spec, tyre=replace(t, rr_override=t.rr_stuttgart))), None),
        ("upshift at 7000 instead of 7800 rpm", dict(spec=replace(spec, driveline=replace(d, auto_upshift_rpm=7000.0))), None),
        ("gear change 0.25 -> 0.40 s in neutral", dict(spec=replace(spec, driveline=replace(d, shift_time=0.40))), None),
        ("test weight +50 kg", dict(spec=replace(spec, driver_mass=spec.driver_mass + 50.0)), None),
        ("what if: engine torque 10 % lower everywhere (not applied)", dict(), 0.90),
        ("what if: power falls from 190 kW at 6500 rpm to 150 kW at 8000 rpm, upshift at 7400 (not applied)",
         dict(spec=replace(spec, driveline=replace(d, auto_upshift_rpm=7400.0))), "fall-off"),
    ]
    rows = []
    for label, change, torque_scale in cases:
        car = build({**base, **change})
        if torque_scale == "fall-off":
            # scale each speed row above the peak so that full-throttle power follows the assumed line
            tq, rpm_axis = car.tables.torque.copy(), car.tables.rpm
            for i, r in enumerate(rpm_axis):
                if r > 6500.0:
                    target = (190.0e3 - 40.0e3 * (r - 6500.0) / 1500.0) / (r * math.pi / 30.0)
                    wot = tq[i, -1, :].max()
                    tq[i] = np.where(tq[i] > 0, tq[i] * min(target / wot, 1.0), tq[i])
            car.tables.torque = tq
        elif torque_scale is not None:
            car.tables.torque = np.where(car.tables.torque > 0, car.tables.torque * torque_scale, car.tables.torque)
        acc = mv.acceleration(car, t_end=18.0)
        top = mv.top_speed(car)
        rows.append({"change": label, "top_speed_kmh": top["top_speed_kmh"], "top_speed_rpm": top["rpm"],
                     "0-100 km/h": acc["0-100 km/h"], "quarter_mile_s": acc["quarter_mile_s"],
                     "quarter_mile_kmh": acc["quarter_mile_kmh"]})
        print(f"   {label:100s} top {top['top_speed_kmh']:6.1f} km/h   1/4 mile {acc['quarter_mile_s']:.2f} s @ {acc['quarter_mile_kmh']:.1f} km/h",
              flush=True)
    return rows


# ---------------------------------------------------------------------------- 4. suspension
def suspension_checks(car: Vehicle) -> dict:
    sp = car.spec
    pts = su.corner_points(sp)
    out = {}
    for axle, key in (("front", "FL"), ("rear", "RL")):
        sw = su.sweep(pts[key], travel=(-0.07, 0.07), n=57)
        geo = su.static_geometry(pts[key])
        i0 = len(sw["travel"]) // 2
        at = lambda z, arr: float(np.interp(z, sw["travel"], arr))
        out[axle] = dict(
            camber_gain_deg_per_25mm=sw["camber_gain_deg_per_25mm"], bump_steer_deg_per_25mm=sw["bump_steer_deg_per_25mm"],
            roll_centre_height_mm=1e3 * geo["roll_centre"],
            roll_centre_height_mm_at_25mm_bump=1e3 * at(0.025, sw["roll_centre"]),
            roll_centre_height_mm_at_25mm_droop=1e3 * at(-0.025, sw["roll_centre"]),
            camber_deg_at_50mm_bump=math.degrees(at(0.05, sw["camber"])), camber_deg_at_50mm_droop=math.degrees(at(-0.05, sw["camber"])),
            toe_deg_at_50mm_bump=math.degrees(at(0.05, sw["toe"])), toe_deg_at_50mm_droop=math.degrees(at(-0.05, sw["toe"])),
            half_track_change_mm_at_50mm_bump=1e3 * (at(0.05, sw["half_track"]) - sw["half_track"][i0]),
            kingpin_inclination_deg=math.degrees(geo["kpi"]), caster_deg=math.degrees(geo["caster"]),
            scrub_radius_mm=1e3 * geo["scrub_radius"], mechanical_trail_mm=1e3 * geo["mechanical_trail"],
            hard_points_m={k: [round(float(c), 4) for c in getattr(pts[key], k)] for k in su.POINT_NAMES})
        save_log(f"kinematics_{axle}", {k: sw[k] for k in ("travel", "camber", "toe", "roll_centre", "half_track")})
    sc = su.steer_curve(pts["FL"], sp.rack_travel, n=41)
    save_log("steer_curve", dict(rack=sc["rack"], steer=sc["steer"]))
    out["steering"] = dict(lock_inner_deg=float(np.degrees(sc["steer"]).max()), lock_outer_deg=float(-np.degrees(sc["steer"]).min()),
                           on_centre_ratio=float(sp.steering_turns * 180.0 / math.degrees(car.steer_gain)),
                           overall_ratio_published=sp.steering_ratio,
                           mean_ratio_lock_to_lock=float(sp.steering_turns * 180.0 / math.degrees(car.road_wheel_angle(1.0))))
    # the same in the MuJoCo model: push the body down 4 kN and compare with the solver
    car.reset()
    car.external[2] = -4000.0
    car.step(Controls(brake=0.3), 3.0)
    car.external[:] = 0.0
    al = car.wheel_alignment()
    worst_c = worst_t = 0.0
    for i, c in enumerate(mjcf.CORNERS):
        sw = su.sweep(pts[c[0] + "L"], travel=(-0.08, 0.08), n=81)
        worst_c = max(worst_c, abs(math.degrees(al["camber"][i] - np.interp(al["travel"][i], sw["travel"], sw["camber"]))))
        worst_t = max(worst_t, abs(math.degrees(al["toe"][i] - np.interp(al["travel"][i], sw["travel"], sw["toe"]))))
    out["mujoco_vs_solver"] = dict(travel_mm=1e3 * al["travel"], worst_camber_difference_deg=worst_c, worst_toe_difference_deg=worst_t)
    # turning circle: full lock at walking pace, circle through the outer front wheel
    car.reset(speed=2.0, gear=1)
    xy = []
    for k in range(1500):
        car.step(Controls(steer=1.0, throttle=0.06), 0.01)
        if k > 300:
            xy.append(car.data.xpos[car.wheel_bids[1], :2].copy())
    xy = np.array(xy)
    A = np.column_stack([2 * xy, np.ones(len(xy))])
    cx, cy, c0 = np.linalg.lstsq(A, (xy**2).sum(1), rcond=None)[0]
    radius = math.sqrt(c0 + cx * cx + cy * cy)
    out["steering"]["turning_circle_kerb_to_kerb_m"] = 2 * radius + sp.tyre.width
    return out


# --------------------------------------------------------------------------------- 5. drift
def drift_checks(cfg: dict) -> dict:
    car = build(cfg, declutch_on_handbrake=True)
    out = {}
    for name, direction in (("counter_clockwise", 1), ("clockwise", -1)):
        r = mv.drift(car, radius=15.0, duration=30.0, direction=direction)
        save_log(f"drift_{name}", r["log"])
        out[name] = {k: v for k, v in r.items() if k != "log"}
    for grip in (0.85, 0.9, 0.95, 1.05, 1.1, 1.15):          # how much the gains tolerate a different surface
        car.set_grip(grip)
        r = mv.drift(car, radius=15.0, duration=30.0)
        out[f"grip_{grip:.2f}"] = {k: r[k] for k in ("held", "ended", "duration_s", "mean_slip_angle_deg", "mean_abs_line_error_m")}
    car.set_grip(1.0)
    return out


# ----------------------------------------------------------------------- 6. speed, env
def speed_checks(car: Vehicle) -> dict:
    car.reset(speed=20.0, gear=3)
    u = Controls(throttle=0.6, steer=0.05).array()
    car.step(u, 0.5)
    n = 20000
    t0 = time.perf_counter()
    for _ in range(n):
        car.substep(u)
    wall = time.perf_counter() - t0
    out = dict(timestep_s=car.dt, microseconds_per_step=1e6 * wall / n, realtime_factor=n * car.dt / wall, steps_timed=n,
               nv=int(car.model.nv), mujoco_version=mujoco.__version__)
    # the same through the driver loop (telemetry + Python controller at 100 Hz), as the tests are run
    car.reset(speed=20.0, gear=3)
    t0 = time.perf_counter()
    for _ in range(1000):
        car.telemetry()
        car.step(u, 0.01)
    out["realtime_factor_with_100hz_python_driver"] = 10.0 / (time.perf_counter() - t0)
    return out


def env_checks() -> dict:
    from gymnasium.utils.env_checker import check_env
    from rx7_vehicle.env import DriftCircleEnv

    env = DriftCircleEnv()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    steps = episodes = 0
    total = 0.0
    lo, hi = obs.copy(), obs.copy()
    t0 = time.perf_counter()
    while steps < 2000:
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        steps += 1
        total += r
        lo, hi = np.minimum(lo, obs), np.maximum(hi, obs)
        if term or trunc:
            episodes += 1
            obs, _ = env.reset()
    wall = time.perf_counter() - t0
    env.close()
    return dict(env_checker="passed", random_steps=steps, episodes_finished=episodes, mean_reward_per_step=total / steps,
                observation_min=float(lo.min()), observation_max=float(hi.max()), finite=bool(np.isfinite(lo).all() and np.isfinite(hi).all()),
                realtime_factor=steps * env.control_dt / wall, observations=len(obs), actions=int(env.action_space.shape[0]))


def timestep_check(cfg: dict, ref: dict) -> dict:
    """Halve the timestep: the results should not move much."""
    car = build({**cfg, "spec": replace(cfg["spec"], timestep=0.5e-3)})
    acc = mv.acceleration(car, t_end=16.0)
    brake = mv.braking(car)
    skid = mv.skidpad(car, radius=100 * FT)
    half = {"0-100 km/h": acc["0-100 km/h"], "quarter_mile_s": acc["quarter_mile_s"], "quarter_mile_kmh": acc["quarter_mile_kmh"],
            "brake_60_m": brake["distance_m"], "skidpad_200ft_g": skid["max_lateral_g"]}
    return {k: dict(dt_1ms=ref[k], dt_0p5ms=v, change_pct=100 * (v / ref[k] - 1)) for k, v in half.items()}


# ----------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="skip the sensitivity study and the half-timestep run")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    cfg = configs()
    res: dict = {"meta": dict(mujoco_version=mujoco.__version__, timestep_s=cfg["calibrated"]["spec"].timestep,
                              variant="1993 US-spec RX-7 R1 (FD3S), 5-speed manual")}
    say = lambda s: print(f"[{time.time() - t_start:5.0f} s] {s}", flush=True)

    say("building the car")
    car = build(cfg["calibrated"])
    say("statics, inertia, suspension")
    res["static"] = static_checks(car)
    res["engine_inertia"] = inertia_checks()
    res["suspension"] = suspension_checks(car)
    say("turbo and engine curves")
    res["turbo"] = turbo_checks(car)
    res["engine_curve"] = engine_curve()
    res["wheel_torque"] = wheel_torque_per_gear(car)
    say("road tests, calibrated")
    res["road_tests"] = {"calibrated": road_tests(car, "calibrated")}
    res["top_speed_budget"] = {"at_simulated_top_speed": top_speed_budget(car, res["road_tests"]["calibrated"]["top_speed_kmh"]),
                               "at_published_top_speed": top_speed_budget(car, 159 * MPH * 3.6)}
    say("road tests, uncalibrated")
    raw = build(cfg["uncalibrated"])
    res["road_tests"]["uncalibrated"] = road_tests(raw, "uncalibrated")
    res["turbo"]["pull_uncalibrated"] = {}
    for gear in (2, 3, 4):
        r = mv.dyno_pull(raw, gear=gear)
        sel = (r["rpm"] > 4300) & (r["rpm"] < 5200)
        res["turbo"]["pull_uncalibrated"][str(gear)] = dict(dip_psi=float(r["boost"][sel].min() / PSI))
        if gear == 3:
            save_log("pull_gear3_uncalibrated", {k: r[k] for k in ("rpm", "boost", "engine_torque", "t")})
    say("drift")
    res["drift"] = drift_checks(cfg["calibrated"])
    say("simulation speed and the drift environment")
    res["speed"] = speed_checks(car)
    res["env"] = env_checks()
    if not args.quick:
        say("half timestep")
        res["timestep"] = timestep_check(cfg["calibrated"], res["road_tests"]["calibrated"])
        say("sensitivities")
        res["sensitivity"] = sensitivities(cfg["calibrated"])
    else:
        old = json.loads((OUT / "checks.json").read_text()) if (OUT / "checks.json").exists() else {}
        for k in ("timestep", "sensitivity"):
            if k in old:
                res[k] = old[k]
    res["published"] = [f.__dict__ for f in published.FIGURES]
    (OUT / "checks.json").write_text(json.dumps(clean(res), indent=1))
    say(f"wrote {OUT / 'checks.json'}")

    c, u = res["road_tests"]["calibrated"], res["road_tests"]["uncalibrated"]
    print("\n                                 calibrated   uncalibrated")
    for k in ("0-60 mph", "0-60 mph (1 ft rollout)", "0-100 km/h", "0-100 mph", "quarter_mile_s", "quarter_mile_s (1 ft rollout)",
              "quarter_mile_kmh", "top_speed_kmh", "brake_60_m", "brake_70_m", "brake_80_m", "skidpad_200ft_g", "skidpad_300ft_g",
              "understeer_gradient_deg_per_g", "roll_gradient_deg_per_g"):
        print(f"  {k:30s} {c[k]:10.2f}   {u[k]:10.2f}")
    d = res["drift"]["counter_clockwise"]
    print(f"\n  drift: held {d['held']} for {d['duration_s']:.0f} s, slip angle {d['mean_slip_angle_deg']:.1f} deg, "
          f"line error {d['mean_abs_line_error_m']:.2f} m mean / {d['max_abs_line_error_m']:.2f} m max")
    print(f"  speed: {res['speed']['realtime_factor']:.1f} x real time at dt = {1e3 * res['speed']['timestep_s']:.1f} ms; "
          f"env checker {res['env']['env_checker']}")


if __name__ == "__main__":
    main()
