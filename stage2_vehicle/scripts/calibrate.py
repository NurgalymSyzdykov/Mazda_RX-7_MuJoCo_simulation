"""Reproduce the two calibrations of stage 2 and print the values to put in the specs.

    uv run python stage2_vehicle/scripts/calibrate.py

Calibrated parameter        target                                              source
tyre.grip_cal               0.95 g on a 200 ft skidpad                          Road & Track (R1)
  (scales mu_y and mu_x together from their priors)
turbo.precontrol_area       boost dips to 8 psi at the hand-over in a           owners' boost logs
                            full-throttle 3rd-gear pull                         (low confidence)

Each is a one-parameter bisection on a simulated test.  Nothing here is run by the validation:
the results are written into ``specs.py`` / ``turbo.py`` by hand, with the starting ("prior")
values kept next to them.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

import rx7_vehicle  # noqa: F401
from rx7_vehicle import maneuvers as mv
from rx7_vehicle import mjcf, tyre
from rx7_vehicle import powertrain as pt
from rx7_vehicle import turbo as tb
from rx7_vehicle.vehicle import Vehicle

PSI = 6894.76
QUIET = mjcf.BuildOptions(body="procedural", offscreen=(64, 64))


def bisect(f, lo: float, hi: float, target: float, n: int = 9) -> float:
    """Root of f(x) = target for monotonic f."""
    rising = f(hi) > f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        if (f(mid) < target) == rising:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> None:
    car = Vehicle(opts=QUIET)
    spec = car.spec

    def with_tyre(**kw) -> None:
        car.tyre_prm[:] = tyre.pack(replace(spec.tyre, **kw))

    t = spec.tyre

    def skidpad(grip: float) -> float:
        with_tyre(mu_y=t.mu_y_prior * grip, mu_x=t.mu_x_prior * grip)
        return mv.skidpad(car, radius=30.48)["max_lateral_g"]

    grip = bisect(skidpad, 0.95, 1.30, 0.95)
    print(f"tyre.grip_cal = {grip:.3f}   -> mu_y = {t.mu_y_prior * grip:.3f}, mu_x = {t.mu_x_prior * grip:.3f}")
    print(f"   200 ft skidpad: {skidpad(1.0):.3f} g with the priors, {skidpad(grip):.3f} g calibrated")
    with_tyre()

    def dip(area: float) -> float:
        car.eprm[:] = pt.pack_params(car.engine_spec, replace(car.turbo_spec, precontrol_area=area))
        r = mv.dyno_pull(car, gear=3)
        sel = (r["rpm"] > 4300) & (r["rpm"] < 5200)
        return float(r["boost"][sel].min() / PSI)

    prior = tb.TurboSpec().precontrol_area_prior
    area = bisect(dip, 0.10e-4, 0.60e-4, 8.0)
    print(f"turbo.precontrol_area = {area:.3e} m^2   (prior {prior:.2e}: dip to {dip(prior):.2f} psi; "
          f"calibrated: {dip(area):.2f} psi)")


if __name__ == "__main__":
    main()
