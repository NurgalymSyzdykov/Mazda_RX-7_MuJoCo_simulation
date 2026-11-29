"""Sweep rpm x throttle x boost and save a torque map for stage 2.

    uv run stage1_engine/scripts/sweep_torque_map.py

Each grid point is a converged steady cycle of the thermodynamic model (no MuJoCo needed:
at fixed speed the mechanism only fixes the shaft angle).  Outputs

    outputs/data/torque_map.npz   arrays on the grid, shape [rpm, throttle, boost]
    outputs/data/torque_map.csv   the same in long form

``rx7_engine.engine.MapEngine`` reads the .npz and offers the same ``step`` interface as
the full engine.  Boost is the gauge pressure available upstream of the throttle; what the
turbochargers can actually deliver at each speed is stage 2's business.
"""

import csv
import json
import time
from pathlib import Path

import numpy as np

from rx7_engine import mjcf
from rx7_engine import thermo as th
from rx7_engine.engine import MapEngine
from rx7_engine.specs import EngineSpec

OUT = Path(__file__).resolve().parents[1] / "outputs" / "data"

RPM = np.array([500, 750, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500,
                8000, 8500], dtype=float)
THROTTLE = np.array([0.0, 0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.45, 0.65, 1.0])
BOOST = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0]) * 1e5
FIELDS = ("torque_brake", "torque_indicated", "torque_friction", "power_kw", "p_manifold", "air_flow", "fuel_flow",
          "bsfc", "vol_eff", "p_peak", "t_exhaust", "converged")


def main():
    spec, params = EngineSpec(), th.ThermoParams()
    R, T, B = np.meshgrid(RPM, THROTTLE, BOOST, indexing="ij")
    t0 = time.time()
    res = th.run_steady(spec, params, R, T, B, max_cycles=60)
    print(f"{R.size} operating points in {time.time() - t0:.0f} s; converged: {int(res.converged.sum())}/{R.size}")
    data = {f: np.asarray(getattr(res, f)) for f in FIELDS}
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(units=dict(rpm="rev/min", throttle="0..1", boost="Pa gauge upstream of the throttle", torque="Nm",
                           power="kW", p_manifold="Pa", flow="kg/s", bsfc="g/kWh", p_peak="Pa", t_exhaust="K"),
                axes_order=["rpm", "throttle", "boost"], spec=repr(spec), params=repr(params))
    np.savez_compressed(OUT / "torque_map.npz", rpm=RPM, throttle=THROTTLE, boost=BOOST,
                        inertia=mjcf.effective_inertia(spec), meta=json.dumps(meta), **data)
    with open(OUT / "torque_map.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rpm", "throttle", "boost_pa", *FIELDS])
        for idx in np.ndindex(R.shape):
            w.writerow([R[idx], T[idx], B[idx], *(f"{data[f][idx]:.6g}" for f in FIELDS)])
    print("wrote", OUT / "torque_map.npz", "and torque_map.csv")

    print("\nbrake torque [Nm] at full throttle (rows: rpm, columns: boost in bar)")
    print("   rpm " + "".join(f"{b / 1e5:8.1f}" for b in BOOST))
    for i, r in enumerate(RPM):
        print(f"{r:6.0f} " + "".join(f"{data['torque_brake'][i, -1, j]:8.1f}" for j in range(len(BOOST))))
    print("\nbrake torque [Nm] without boost (rows: rpm, columns: throttle)")
    print("   rpm " + "".join(f"{t:8.2f}" for t in THROTTLE))
    for i, r in enumerate(RPM):
        print(f"{r:6.0f} " + "".join(f"{data['torque_brake'][i, j, 0]:8.1f}" for j in range(len(THROTTLE))))

    # the fast engine built on the map: free acceleration in neutral as a smoke test
    eng = MapEngine(OUT / "torque_map.npz", rpm=1000.0)
    n = 0
    while eng.rpm < 7000.0 and n < 100000:
        eng.step(1.0, 0.0, 0.0, 1e-3)
        n += 1
    print(f"\nMapEngine: 1000 -> 7000 rpm in neutral at full throttle, no boost: {n * 1e-3:.2f} s simulated")
    t0 = time.perf_counter()
    for _ in range(50000):
        eng.step(0.5, 0.3e5, 150.0, 1e-3)
    print(f"MapEngine speed: {50000 / (time.perf_counter() - t0):.0f} steps/s")


if __name__ == "__main__":
    main()
