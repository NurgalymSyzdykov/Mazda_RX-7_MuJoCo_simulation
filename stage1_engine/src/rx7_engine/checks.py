"""Acceptance checks, measured from the running simulation.

``run_all`` returns a dict of numbers; ``scripts/run_checks.py`` prints them and writes
``outputs/data/acceptance.json`` for the README.
"""

from __future__ import annotations

import time

import mujoco
import numpy as np

from . import geometry as g
from . import mjcf
from . import thermo as th
from .engine import Engine
from .specs import EngineSpec


def _sensor(model, data, name):
    i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return data.sensordata[model.sensor_adr[i]:model.sensor_adr[i] + model.sensor_dim[i]]


def geometry_checks(spec: EngineSpec) -> dict:
    """Displacement and compression ratio from the chamber outlines (no simulation)."""
    theta = np.radians(np.arange(0.0, 1080.0, 1.5))
    recess = g.recess_volume(spec)
    vol = np.array([[g.chamber_volume_geometric(spec, t, r, j, 241) for t in theta]
                    for r in range(2) for j in range(3)]) + recess
    analytic = np.array([g.chamber_volume(spec, g.chamber_phi_deg(theta, r, j)) for r in range(2) for j in range(3)])
    # brute-force inner envelope of the bore against the closed-form flank
    t = np.linspace(0, g.TWO_PI, 4001)[:-1]
    H = g.housing_point(spec, t)
    ray = np.linspace(0, g.THIRD, 97)
    rmin = np.full(ray.shape, np.inf)
    for al in np.linspace(0, g.TWO_PI, 3601)[:-1]:
        Q = (H - spec.e * g.cis(3 * al)) @ g.rot2(-al).T
        a = np.arctan2(Q[:, 1], Q[:, 0]) % g.TWO_PI
        o = np.argsort(a)
        rmin = np.minimum(rmin, np.interp(ray, a[o], np.hypot(Q[:, 0], Q[:, 1])[o], period=g.TWO_PI))
    ideal = g.flank_profile(spec, 4001, clearance=0.0)
    flank_err = np.abs(np.interp(ray, np.arctan2(ideal[:, 1], ideal[:, 0]), np.hypot(ideal[:, 0], ideal[:, 1])) - rmin)
    v_ideal_min = g.polygon_area(np.concatenate([
        g.housing_point(spec, np.linspace(np.pi / 6, 5 * np.pi / 6, 2001)),
        (spec.e * g.cis(np.pi / 2) + ideal[::8] @ g.rot2(np.pi / 6).T)[::-1]])) * spec.b
    return dict(
        displacement_formula_cc=spec.displacement * 1e6,
        displacement_measured_cc=[float((v.max() - v.min()) * 1e6) for v in vol],
        v_min_cc=float(vol.min() * 1e6), v_max_cc=float(vol.max() * 1e6),
        compression_ratio_modelled=float(vol[0].max() / vol[0].min()),
        compression_ratio_no_recess=float((vol[0].max() - recess) / (vol[0].min() - recess)),
        compression_ratio_ideal_trochoid=float((v_ideal_min + spec.displacement) / v_ideal_min),
        recess_volume_cc=float(recess * 1e6),
        volume_vs_sinusoid_max_err_cc=float(np.abs(vol - analytic).max() * 1e6),
        flank_vs_bruteforce_envelope_max_err_mm=float(flank_err.max() * 1e3),
    )


def mechanism_checks(engine: Engine, rpm: float = 5000.0, throttle: float = 1.0, boost: float = 0.69e5,
                     revs: float = 9.0, settle_revs: float = 6.0) -> dict:
    """Run on the brake and measure gearing, apex tracking, torque consistency and firing."""
    sp, m, d = engine.spec, engine.model, engine.data
    w_ref = rpm / th.RPM
    engine.reset(rpm)
    integ, gain = 0.0, 20.0
    ki = gain / (2.0 * g.TWO_PI / w_ref)
    dev, ratio, gear_err, tq_err, tq_mag = [], [], [], [], []
    peaks = {}                                   # (rotor, chamber) -> list of shaft angles of peak pressure
    prev_P = engine.thermo.P.copy()
    rising = np.zeros(6, dtype=bool)
    t_settle, t_end = settle_revs * g.TWO_PI, (settle_revs + revs) * g.TWO_PI
    step = 0
    while engine.theta < t_end:
        err = engine.omega - w_ref
        integ += ki * err * engine.h
        engine.substep(throttle, boost, gain * err + integ)
        step += 1
        if engine.theta < t_settle:
            prev_P = engine.thermo.P.copy()
            continue
        P = engine.thermo.P
        for i in range(6):                       # pressure maxima above 20 bar = one power stroke
            if rising[i] and P[i] < prev_P[i] and prev_P[i] > 20e5:
                peaks.setdefault(i, []).append(np.degrees(engine.thermo.theta))
            rising[i] = P[i] > prev_P[i]
        prev_P = P.copy()
        if step % 5 == 0:
            mujoco.mj_forward(m, d)              # sensors and kinematics at the current state
            pts = np.array([_sensor(m, d, f"apex_{r}{k}")[:2] for r in mjcf.ROTORS for k in range(3)])
            dev.append(g.distance_to_housing(sp, pts))
            ratio.append([_sensor(m, d, f"rotor_{r}_angvel")[2] / engine.omega for r in mjcf.ROTORS])
            gear_err.append([d.qpos[q] + 2.0 / 3.0 * d.qpos[engine.q_shaft] for q in engine.q_rotor])
            # torque of the gas forces through MuJoCo's Jacobian vs p*dV/dtheta at the same angle
            engine.thermo.advance(d.qpos[engine.q_shaft], engine.omega, throttle, boost)
            engine.apply_gas_forces()
            tq = float(engine.thermo.gas_torque())
            tq_err.append(engine.jacobian_torque() - tq)
            tq_mag.append(abs(tq))
    dev, ratio = np.array(dev), np.array(ratio)
    all_peaks = sorted((a, i) for i, lst in peaks.items() for a in lst)
    ang = np.array([a for a, _ in all_peaks])
    who = np.array([i // 3 for _, i in all_peaks])
    per_rotor = [np.diff(ang[who == r]) for r in range(2)]
    # phase of rear-rotor firings relative to the front rotor's, modulo one revolution
    lag = np.mod(ang[who == 1][:, None] - ang[who == 0][None, :], 360.0)
    return dict(
        rpm=rpm,
        rotor_to_shaft_speed_ratio_mean=[float(x) for x in ratio.mean(0)],
        rotor_to_shaft_speed_ratio_min=float(ratio.min()), rotor_to_shaft_speed_ratio_max=float(ratio.max()),
        gear_constraint_error_max_rad=float(np.abs(gear_err).max()),
        apex_deviation_max_mm=float(np.abs(dev).max() * 1e3),
        apex_deviation_rms_mm=float(np.sqrt(np.mean(dev**2)) * 1e3),
        apex_samples=int(dev.size),
        torque_jacobian_vs_pdv_max_err_nm=float(np.abs(tq_err).max()),
        torque_peak_nm=float(np.max(tq_mag)),
        power_strokes_per_rev_per_rotor=[float(len(ang[who == r]) / revs) for r in range(2)],
        firing_interval_deg_per_rotor=[float(np.mean(x)) for x in per_rotor],
        firing_interval_deg_engine=float(np.mean(np.diff(ang))),
        firing_interval_deg_engine_std=float(np.std(np.diff(ang))),
        rear_minus_front_firing_phase_deg=float(np.mean(lag)),
        peak_pressure_angles_deg=[round(float(a - ang[0]), 1) for a in ang[:8]],
        peak_pressure_rotor_sequence=["FR"[w] for w in who[:8]],
    )


def performance_checks(engine: Engine, points=None) -> list[dict]:
    """Mean brake torque and power on the simulated brake, against the cycle solver."""
    sp = engine.spec
    points = points or [(2000.0, 1.0, 0.0), (3000.0, 1.0, sp.pub_boost_torque_pa),
                        (sp.pub_torque_rpm, 1.0, sp.pub_boost_torque_pa),
                        (sp.pub_power_rpm, 1.0, sp.pub_boost_power_pa), (4000.0, 1.0, 0.0), (3000.0, 0.15, 0.0)]
    out = []
    for rpm, thr, boost in points:
        r = engine.run_dyno(rpm, thr, boost)
        s = th.run_steady(sp, engine.params, rpm, thr, boost)
        out.append(dict(rpm=rpm, throttle=thr, boost_bar=boost / 1e5, torque_nm=r["torque_brake"],
                        power_kw=r["power_kw"], rpm_held=r["rpm"], torque_cycle_solver_nm=float(s.torque_brake),
                        bsfc_g_kwh=float(s.bsfc), vol_eff=float(s.vol_eff), p_peak_bar=float(s.p_peak / 1e5),
                        friction_nm=r["torque_friction"]))
    return out


def speed_check(engine: Engine, steps: int = 20000) -> dict:
    engine.reset(4000.0)
    t0 = time.perf_counter()
    for _ in range(steps):
        engine.substep(1.0, 0.5e5, 200.0)
    el = time.perf_counter() - t0
    d = mujoco.MjData(engine.model)
    d.qvel[engine.v_shaft] = 400.0
    t1 = time.perf_counter()
    for _ in range(steps):
        mujoco.mj_step(engine.model, d)
    el_mj = time.perf_counter() - t1
    return dict(timestep_s=engine.h, steps_per_s=steps / el, real_time_factor=steps * engine.h / el,
                mujoco_only_steps_per_s=steps / el_mj, deg_per_step_at_6500rpm=6500 * 6 * engine.h)
