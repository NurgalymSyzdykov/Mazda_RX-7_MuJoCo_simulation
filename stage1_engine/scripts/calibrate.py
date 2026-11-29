"""Calibrate the intake charging gain against the two published operating points.

    uv run stage1_engine/scripts/calibrate.py

Two published numbers, two calibrated parameters:

    294 Nm at 5000 rpm, 0.69 bar boost   ->  ram_gain at 5000 rpm
    190 kW at 6500 rpm, 0.627 bar boost  ->  ram_gain at 6500 rpm

Everything else in ``ThermoParams`` stays at its literature or estimated value, except the
idle-bypass area, which is set so the engine idles at the published speed.  The result
is printed; paste it into ``ThermoParams.ram_gain`` if the model or its estimates change.
This is calibration, not prediction: the model is made to pass through these two points.
"""

from dataclasses import replace

import numpy as np

from rx7_engine import thermo as th
from rx7_engine.specs import EngineSpec


def calibrate(spec: EngineSpec, params: th.ThermoParams, verbose: bool = True):
    rpm = np.array([spec.pub_torque_rpm, spec.pub_power_rpm])
    boost = np.array([spec.pub_boost_torque_pa, spec.pub_boost_power_pa])
    target = np.array([spec.pub_torque_nm, spec.pub_power_kw * 1e3 / (spec.pub_power_rpm / th.RPM)])
    gains = np.array(params.ram_gain[1:], dtype=float)

    def run(gv):
        p = replace(params, ram_rpm=(params.ram_rpm[0], *rpm), ram_gain=(0.0, *gv))
        return th.run_steady(spec, p, rpm, 1.0, boost)

    r0 = run(gains)
    e0 = r0.torque_brake - target
    g1 = gains + 0.02
    for it in range(8):                     # secant on each point independently
        r1 = run(g1)
        e1 = r1.torque_brake - target
        if verbose:
            print(f"  iter {it}: gain {g1.round(4)}  torque error {e1.round(3)} Nm")
        if np.abs(e1).max() < 0.02:
            break
        step = -e1 * (g1 - gains) / (e1 - e0)
        gains, e0, g1 = g1, e1, g1 + step
    return g1, r1, target


def calibrate_idle(spec: EngineSpec, params: th.ThermoParams, verbose: bool = True) -> float:
    """Idle-bypass area at which the engine makes zero brake torque at the published idle speed."""
    def torque(area):
        return float(th.run_steady(spec, replace(params, throttle_idle_area=area), spec.idle_rpm, 0.0, 0.0,
                                   max_cycles=60).torque_brake)

    a0, a1 = params.throttle_idle_area, params.throttle_idle_area * 0.8
    t0 = torque(a0)
    for it in range(10):
        t1 = torque(a1)
        if verbose:
            print(f"  iter {it}: idle area {a1 * 1e6:.2f} mm2  brake torque at {spec.idle_rpm:.0f} rpm {t1:+.2f} Nm")
        if abs(t1) < 0.05:
            break
        a0, t0, a1 = a1, t1, a1 - t1 * (a1 - a0) / (t1 - t0)
    return a1


if __name__ == "__main__":
    spec, params = EngineSpec(), th.ThermoParams()
    print("targets: %.0f Nm at %.0f rpm (%.3f bar), %.1f Nm at %.0f rpm (%.3f bar, = %.0f kW)" % (
        spec.pub_torque_nm, spec.pub_torque_rpm, spec.pub_boost_torque_pa / 1e5,
        spec.pub_power_kw * 1e3 / (spec.pub_power_rpm / th.RPM), spec.pub_power_rpm, spec.pub_boost_power_pa / 1e5,
        spec.pub_power_kw))
    gains, r, target = calibrate(spec, params)
    print(f"\nram_gain = (0.0, {gains[0]:.4f}, {gains[1]:.4f})   currently {params.ram_gain}")
    print("\nresulting cycle at the two points:")
    for i in range(2):
        print("  %4.0f rpm: brake %.1f Nm (%.1f kW), friction %.1f Nm, vol. eff. %.3f, BSFC %.0f g/kWh, "
              "peak %.1f bar at %.0f deg ATDC, wall heat %.0f %%, exhaust %.0f K" % (
                  r.rpm[i], r.torque_brake[i], r.power_kw[i], r.torque_friction[i], r.vol_eff[i], r.bsfc[i],
                  r.p_peak[i] / 1e5, r.phi_peak[i], 100 * r.heat_loss_frac[i], r.t_exhaust[i]))

    print("\nidle bypass:")
    area = calibrate_idle(spec, params)
    print(f"throttle_idle_area = {area:.3e}   currently {params.throttle_idle_area:.3e}")
