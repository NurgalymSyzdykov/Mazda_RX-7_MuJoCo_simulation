"""The drift environment for stage 3, the scripted drift, and simulation speed."""

import time

import numpy as np
import pytest

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is used)
from rx7_vehicle import maneuvers as mv
from rx7_vehicle import mjcf
from rx7_vehicle.env import OBSERVATIONS, DriftCircleEnv
from rx7_vehicle.vehicle import Controls, Vehicle


@pytest.fixture(scope="module")
def env():
    e = DriftCircleEnv()
    yield e
    e.close()


def test_env_passes_the_gymnasium_checker(env):
    from gymnasium.utils.env_checker import check_env

    check_env(env, skip_render_check=True)


def test_random_rollout_is_finite_and_resets(env):
    obs, info = env.reset(seed=3)
    assert obs.shape == (len(OBSERVATIONS),) and obs.dtype == np.float32
    episodes = 0
    for _ in range(600):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(reward)
        assert env.observation_space.contains(obs)
        if terminated or truncated:
            episodes += 1
            obs, info = env.reset()
    assert episodes >= 1                                     # random driving ends episodes; reset works


def test_same_seed_same_episode(env):
    def run():
        env.reset(seed=11)
        rng = np.random.default_rng(5)
        return np.array([env.step(rng.uniform(-1, 1, 3).astype(np.float32))[0] for _ in range(40)])

    assert run() == pytest.approx(run(), abs=1e-6)


def test_clockwise_circle_mirrors_the_counter_clockwise_one():
    """Same actions on the mirrored circle give the same observations.

    Only nearly: the car is not symmetric.  The driver sits on the left (moved to the centreline
    here) and the engine turns one way, so its gyroscopic moment loads the front axle a little
    more in right turns than in left ones.  That matters at the limit; a gentle turn keeps it small.
    """
    from dataclasses import replace

    from rx7_vehicle.specs import CarSpec

    spec = replace(CarSpec(), driver_pos=(-0.45, 0.0, 0.40))
    a, b = DriftCircleEnv(direction=1, randomize=False, spec=spec), DriftCircleEnv(direction=-1, randomize=False, spec=spec)
    oa, _ = a.reset(seed=0)
    ob, _ = b.reset(seed=0)
    assert oa == pytest.approx(ob, abs=1e-5)
    for _ in range(40):
        act = np.array([0.12, -0.6, -1.0], dtype=np.float32)
        oa, ob = a.step(act)[0], b.step(act)[0]
    a.close()
    b.close()
    assert oa[2] > 0.1                                        # turning, towards the inside in both
    assert oa[7] != pytest.approx(oa[8], abs=1e-4)            # inside and outside wheels do differ
    assert oa == pytest.approx(ob, abs=0.01)


def test_scripted_drift_holds_thirty_seconds():
    car = Vehicle(opts=mjcf.BuildOptions(body="procedural", offscreen=(64, 64)), declutch_on_handbrake=True)
    r = mv.drift(car, radius=15.0, duration=30.0)
    assert r["held"], r["ended"]
    assert 24.0 < r["mean_slip_angle_deg"] < 36.0
    assert r["mean_abs_line_error_m"] < 0.6
    assert r["laps"] > 3.0


def test_runs_faster_than_five_times_real_time():
    car = Vehicle(opts=mjcf.BuildOptions(body="procedural", offscreen=(64, 64)))
    car.reset(speed=20.0, gear=3)
    u = Controls(throttle=0.6, steer=0.05).array()
    car.step(u, 0.2)
    n = 5000
    best = 0.0
    for _ in range(3):                                       # best of three, so a busy machine does not fail the test
        t0 = time.perf_counter()
        for _ in range(n):
            car.substep(u)
        best = max(best, n * car.dt / (time.perf_counter() - t0))
    assert best > 5.0
