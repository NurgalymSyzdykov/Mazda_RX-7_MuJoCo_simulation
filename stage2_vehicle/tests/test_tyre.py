"""The tyre model on its own: steady-state curves, combined slip, relaxation."""

import math

import numpy as np
import pytest

from rx7_vehicle import tyre
from rx7_vehicle.specs import TyreSpec


def test_tyre_peaks_and_load_sensitivity():
    t = TyreSpec()
    ref = tyre.pure_slip_curves(t, t.fz0)
    assert ref["fy"].max() == pytest.approx(t.mu_y * t.fz0, rel=5e-3)
    assert ref["fx"].max() == pytest.approx(t.mu_x * t.fz0, rel=5e-3)
    heavy = tyre.pure_slip_curves(t, 2 * t.fz0)
    assert heavy["fy"].max() / (2 * t.fz0) == pytest.approx(t.mu_y * (1 - t.load_sens), rel=5e-3)
    assert ref["cornering_stiffness"] > 0 and ref["slip_stiffness"] == pytest.approx(t.kx * t.fz0, rel=0.02)
    assert ref["mz"][np.argmax(ref["fy"])] == pytest.approx(0.0, abs=2.0)    # trail has gone at the peak


def test_combined_slip_stays_inside_the_friction_ellipse():
    t = TyreSpec()
    prm = tyre.pack(t)
    worst = 0.0
    for kappa in np.linspace(-1, 1, 41):
        for alpha in np.radians(np.linspace(-25, 25, 41)):
            fx, fy, _ = tyre.slip_forces(prm, t.fz0, kappa, math.tan(alpha), 0.0, 1.0)
            worst = max(worst, math.hypot(fx / (t.mu_x * t.fz0), fy / (t.mu_y * t.fz0)))
    assert worst <= 1.0 + 1e-6
    fx0 = tyre.slip_forces(prm, t.fz0, 0.08, 0.0, 0.0, 1.0)[0]
    fx1 = tyre.slip_forces(prm, t.fz0, 0.08, math.tan(math.radians(8.0)), 0.0, 1.0)[0]
    assert fx1 < fx0                                             # cornering takes away drive force


def test_camber_gives_thrust_towards_the_lean():
    t = TyreSpec()
    prm = tyre.pack(t)
    lean = math.radians(3.0)                                    # top towards +y
    _, fy, _ = tyre.slip_forces(prm, t.fz0, 0.0, 0.0, lean, 1.0)
    assert fy == pytest.approx(t.camber_stiffness * t.fz0 * lean, rel=0.05)


def test_rolling_resistance_follows_the_pressure_formula():
    t = TyreSpec()
    v = 100.0 / 3.6
    assert t.rr0 + t.rr2 * v * v == pytest.approx(0.005 + (0.01 + 0.0095) / t.pressure_bar)
    assert t.rr0 == pytest.approx(0.005 + 0.01 / t.pressure_bar)


def test_surface_grip_scales_the_peak():
    t = TyreSpec()
    prm = tyre.pack(t)
    alphas = np.radians(np.linspace(0.0, 20.0, 201))
    dry = max(abs(tyre.slip_forces(prm, t.fz0, 0.0, math.tan(a), 0.0, 1.0)[1]) for a in alphas)
    wet = max(abs(tyre.slip_forces(prm, t.fz0, 0.0, math.tan(a), 0.0, 0.6)[1]) for a in alphas)
    assert wet / dry == pytest.approx(0.6, rel=1e-3)
