"""Two checks of the stage-2 car that have to pass before any training.

    uv run python stage3_rl/scripts/precheck.py

(a) Standstill: the car sits at 0 km/h for 30 s with no inputs, without creep or jitter, at the
    1 ms timestep.  Run in the automatic mode the drift environment uses, with and without the
    second-gear hold, and in neutral.
(b) Slow launch: from rest, a gentle throttle pulls the car away without stalling, clutch judder,
    engine-speed hunting or wheelspin.  Run in first gear and in the held second gear.  The one
    transient a launch has, the moment the clutch stops slipping, is reported on its own.

Writes ``outputs/data/precheck.json`` and prints a verdict for each.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is imported)
from rx7_vehicle import mjcf, tyre
from rx7_vehicle.vehicle import Controls, Vehicle

OUT = Path(__file__).resolve().parents[1] / "outputs" / "data"
QUIET = mjcf.BuildOptions(body="procedural", offscreen=(64, 64))


def standstill(car: Vehicle, seconds: float = 30.0, **controls) -> dict:
    car.reset()
    u = Controls(**controls)
    rows = []
    x0 = car.data.qpos[:3].copy()
    n = int(seconds / car.dt)
    for k in range(n):
        car.substep(u)
        if k % 10 == 0:
            d = car.data
            rows.append((d.qpos[0] - x0[0], d.qpos[1] - x0[1], d.qpos[2], math.hypot(d.qvel[0], d.qvel[1]),
                         *d.qvel[car.spin_dofs], car.rpm, *car.tyre_out[tyre.FX], *car.tyre_out[tyre.FZ],
                         d.qvel[5], *d.qpos[car.susp_qadr]))
    a = np.array(rows)
    late = a[len(a) // 6:]                                   # after the first 5 s (initial settle on the springs)
    tel = car.telemetry()
    return dict(
        seconds=seconds,
        drift_x_mm=float(1e3 * a[-1, 0]), drift_y_mm=float(1e3 * a[-1, 1]),
        creep_mm_per_s=float(1e3 * math.hypot(a[-1, 0] - late[0, 0], a[-1, 1] - late[0, 1]) / (seconds * 5 / 6)),
        peak_speed_mm_per_s_after_5s=float(1e3 * late[:, 3].max()),
        ride_height_jitter_um=float(1e6 * late[:, 2].std()), ride_height_drift_um=float(1e6 * (late[-1, 2] - late[0, 2])),
        suspension_jitter_urad=float(1e6 * late[:, 18:22].std(axis=0).max()),
        peak_wheel_speed_rad_per_s_after_5s=float(np.abs(late[:, 4:8]).max()),
        yaw_change_deg=float(math.degrees(tel["yaw"])), peak_yaw_rate_deg_per_s_after_5s=float(np.degrees(np.abs(late[:, 17]).max())),
        engine_rpm_mean=float(late[:, 8].mean()), engine_rpm_peak_to_peak=float(np.ptp(late[:, 8])),
        tyre_fx_peak_n_after_5s=float(np.abs(late[:, 9:13]).max()), tyre_fz_jitter_n=float(late[:, 13:17].std(axis=0).max()),
        clutch_fraction=float(tel["clutch"]), gear=int(tel["gear"]))


def launch(car: Vehicle, throttle: float, seconds: float = 4.0) -> dict:
    car.reset()
    car.step(Controls(), 1.0)
    t0 = car.data.time
    rows = []
    for k in range(int(seconds / car.dt)):
        thr = throttle * min(k * car.dt / 0.5, 1.0)          # pedal eased in over half a second
        car.substep(Controls(throttle=thr))
        tel = car.telemetry()
        rows.append((tel["t"] - t0, tel["speed"], tel["ax"], tel["rpm"], tel["clutch"], float(np.max(tel["kappa"][2:])), tel["gear"]))
    a = np.array(rows)
    t, v, ax, rpm, clutch, slip = (a[:, i] for i in range(6))
    g = 9.80665
    locked = clutch >= 0.999
    i_lock = int(np.argmax(locked)) if locked.any() else len(t) - 1
    t_lock = float(t[i_lock]) if locked.any() else float("nan")
    n = 300
    ripple = ax - np.convolve(ax, np.ones(n) / n, mode="same")           # what a 0.3 s average leaves over
    near_lock = np.abs(t - t[i_lock]) < 0.15
    steady = (t > 0.6) & ~near_lock & (t < seconds - 0.2)
    slipping = (t > 0.6) & (np.arange(len(t)) < i_lock - 150)
    return dict(
        throttle=throttle, seconds=seconds, speed_end_kmh=float(3.6 * v[-1]), gear_end=int(a[-1, 6]),
        min_rpm=float(rpm.min()), stalled=bool(rpm.min() < 400.0), slowed_down=bool((np.diff(v[t > 0.6][::50]) < 0).any()),
        clutch_locked_after_s=t_lock, clutch_reopened_after_lock=bool((clutch[i_lock:] < 0.5).any()) if locked.any() else False,
        rpm_spread_while_slipping=float(np.ptp(rpm[slipping])) if slipping.sum() > 100 else 0.0,
        peak_rear_slip=float(slip.max()), peak_accel_g=float(ax.max() / g),
        accel_ripple_rms_g=float(ripple[steady].std() / g), accel_ripple_peak_g=float(np.abs(ripple[steady]).max() / g),
        lockup_transient_g=float(np.abs(ripple[near_lock]).max() / g) if locked.any() else 0.0)


def main() -> None:
    res: dict = {"timestep_s": None, "standstill": {}, "launch": {}}
    car = Vehicle(opts=QUIET)
    res["timestep_s"] = car.dt
    res["standstill"]["automatic, no inputs"] = standstill(car)
    res["standstill"]["automatic, handbrake on"] = standstill(car, handbrake=1.0)
    car.hold_gear(2)
    res["standstill"]["automatic, second gear held (as in the drift environment)"] = standstill(car)
    car.hold_gear(None)
    car.auto = False
    res["standstill"]["manual, neutral"] = standstill(car, gear=0)
    res["standstill"]["manual, first gear, clutch pedal down"] = standstill(car, gear=1, clutch=1.0)
    car.auto = True
    for thr in (0.10, 0.20):
        res["launch"][f"first gear, throttle {thr:.2f}"] = launch(car, thr)
    car.hold_gear(2)
    for thr in (0.20, 0.35):
        res["launch"][f"second gear held, throttle {thr:.2f}"] = launch(car, thr)
    car.hold_gear(None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "precheck.json").write_text(json.dumps(res, indent=1))

    print(f"timestep {1e3 * car.dt:.1f} ms\n(a) standstill, 30 s")
    ok_a = True
    for name, r in res["standstill"].items():
        good = (r["creep_mm_per_s"] < 0.1 and r["peak_speed_mm_per_s_after_5s"] < 1.0 and r["ride_height_jitter_um"] < 50.0
                and r["peak_wheel_speed_rad_per_s_after_5s"] < 0.01)
        ok_a &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name}: moved {r['drift_x_mm']:+.3f} / {r['drift_y_mm']:+.3f} mm (x / y), creep "
              f"{r['creep_mm_per_s']:.4f} mm/s, peak speed {r['peak_speed_mm_per_s_after_5s']:.4f} mm/s, ride-height jitter "
              f"{r['ride_height_jitter_um']:.2f} um, wheels {r['peak_wheel_speed_rad_per_s_after_5s']:.5f} rad/s, yaw "
              f"{r['yaw_change_deg']:+.4f} deg, idle {r['engine_rpm_mean']:.0f} rpm +-{r['engine_rpm_peak_to_peak'] / 2:.1f}")
    print("(b) slow launch")
    ok_b = True
    for name, r in res["launch"].items():
        good = (not r["stalled"] and not r["clutch_reopened_after_lock"] and not r["slowed_down"] and r["peak_rear_slip"] < 0.1
                and r["accel_ripple_peak_g"] < 0.02 and r["lockup_transient_g"] < 0.1 and r["rpm_spread_while_slipping"] < 150.0)
        ok_b &= good
        print(f"  {'ok  ' if good else 'FAIL'} {name}: {r['speed_end_kmh']:.1f} km/h after {r['seconds']:.0f} s, lowest {r['min_rpm']:.0f} rpm, clutch "
              f"locked at {r['clutch_locked_after_s']:.2f} s (engine within {r['rpm_spread_while_slipping']:.0f} rpm while it slipped), peak slip "
              f"{r['peak_rear_slip']:.3f}, ripple {r['accel_ripple_rms_g']:.4f} g rms / {r['accel_ripple_peak_g']:.3f} g peak, "
              f"lock-up transient {r['lockup_transient_g']:.3f} g")
    print("standstill:", "PASS" if ok_a else "FAIL", "| slow launch:", "PASS" if ok_b else "FAIL")


if __name__ == "__main__":
    main()
