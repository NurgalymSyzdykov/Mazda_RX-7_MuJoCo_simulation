"""Engine + turbo checks (no MuJoCo model needed)."""

import numpy as np
import pytest

from rx7_engine import mjcf as engine_mjcf
from rx7_engine.specs import EngineSpec as Stage1Spec
from rx7_vehicle import powertrain as pt
from rx7_vehicle import turbo as tb


@pytest.fixture(scope="module")
def bench():
    return pt.EngineBench()


def test_kernel_lookup_is_stage1_map_engine(bench):
    """The torque the car uses is exactly what stage 1's MapEngine returns."""
    t, me = bench.tables, bench.tables.map_engine
    rng = np.random.default_rng(1)
    for _ in range(500):
        r, th, b = rng.uniform(200, 9000), rng.uniform(0, 1), rng.uniform(-2e4, 1.3e5)
        assert pt.interp3(t.rpm, t.throttle, t.boost, t.torque, r, th, b) == pytest.approx(me.torque(r, th, b), abs=1e-9)


def test_inertia_comes_from_stage1():
    inert = pt.engine_inertia()
    assert inert["stage1_total"] == pytest.approx(engine_mjcf.effective_inertia(Stage1Spec()))
    assert inert["engine_side"] == pytest.approx(inert["stage1_total"] + inert["clutch_cover"])
    assert 0.03 < inert["clutch_cover"] < 0.08 and 0.004 < inert["gearbox_input"] < 0.02


def test_steady_boost_and_published_points(bench):
    """With the turbos in the loop the engine still passes through the two published points."""
    s1 = Stage1Spec()
    bench.reset(5000)
    tq = bench.settle(1.0, s1.pub_torque_rpm)
    assert bench.boost == pytest.approx(bench.turbo.boost_target, rel=0.01)
    assert tq == pytest.approx(s1.pub_torque_nm, abs=2.0)
    bench.reset(6500)
    tq = bench.settle(1.0, s1.pub_power_rpm)
    assert bench.boost == pytest.approx(bench.turbo.boost_target_high, rel=0.01)
    assert tq * s1.pub_power_rpm / pt.RPM / 1e3 == pytest.approx(s1.pub_power_kw, abs=1.5)


def test_boost_builds_with_lag_and_faster_at_high_speed(bench):
    def t90(rpm):
        bench.reset(rpm)
        bench.settle(0.0, rpm, 3.0)
        assert bench.boost < 0.05e5                      # nothing to speak of off the throttle
        target = tb.boost_target(bench.prm, rpm)
        for i in range(5000):
            bench.step(1.0, rpm_hold=rpm)
            if bench.boost >= 0.9 * target:
                return (i + 1) * bench.dt
        return float("inf")

    slow, fast = t90(2500.0), t90(5000.0)
    assert 0.3 < slow < 2.5
    assert fast < slow


def test_low_speed_makes_little_boost_and_wastegate_caps_it(bench):
    bench.reset(1500)
    bench.settle(1.0, 1500.0)
    assert bench.boost < 0.3e5
    for rpm in (3000.0, 4000.0, 6000.0, 7500.0):
        bench.reset(rpm)
        bench.settle(1.0, rpm)
        assert bench.boost <= tb.boost_target(bench.prm, rpm) * 1.02


def test_sequential_handover_has_hysteresis(bench):
    bench.reset(4000)
    bench.settle(1.0, 4000.0)
    assert bench.st[tb.TWIN] == 0.0
    bench.settle(1.0, 4700.0, 1.0)
    assert bench.st[tb.TWIN] == 1.0
    bench.settle(1.0, 3800.0, 1.0)                       # still on both turbos between the two thresholds
    assert bench.st[tb.TWIN] == 1.0
    bench.settle(1.0, 2500.0, 1.0)
    assert bench.st[tb.TWIN] == 0.0


def test_idle_holds_and_fuel_cut_limits_revs(bench):
    bench.reset(1500)
    for _ in range(6000):
        bench.step(0.0)
    assert bench.rpm == pytest.approx(bench.engine.idle_rpm, abs=60)
    bench.reset(7000)
    peak = 0.0
    for _ in range(4000):
        bench.step(1.0)
        peak = max(peak, bench.rpm)
    assert bench.engine.rev_limit_rpm <= peak < bench.engine.rev_limit_rpm + 250


def test_engine_braking_on_overrun(bench):
    bench.reset(5000)
    assert bench.settle(0.0, 5000.0, 1.0) < -20.0


def test_pulsation_flag_adds_ripple_without_changing_the_mean():
    smooth, pulsing = pt.EngineBench(), pt.EngineBench(pulsation=True)
    for b in (smooth, pulsing):
        b.reset(5000)
        b.settle(1.0, 5000.0, 3.0)
    a = np.array([smooth.step(1.0, rpm_hold=5000.0) for _ in range(600)])
    p = np.array([pulsing.step(1.0, rpm_hold=5000.0) for _ in range(600)])
    assert np.ptp(a) < 0.5                                   # off by default: steady torque
    assert np.ptp(p) > 50.0                                  # on: the firing pulses show
    assert p.mean() == pytest.approx(a.mean(), rel=0.03)


def test_rated_power_cap_only_acts_above_the_power_peak():
    capped, raw = pt.EngineBench(), pt.EngineBench(engine=pt.EngineSpec(rated_power_cap=False))
    for rpm in (3000.0, 5000.0, 6400.0):
        assert capped.settle(1.0, rpm, 4.0) == pytest.approx(raw.settle(1.0, rpm, 4.0), abs=1e-6)
    t_cap, t_raw = capped.settle(1.0, 7500.0, 4.0), raw.settle(1.0, 7500.0, 4.0)
    assert t_cap * 7500.0 / pt.RPM == pytest.approx(190.0e3, rel=2e-3)
    assert t_raw > t_cap + 10.0
