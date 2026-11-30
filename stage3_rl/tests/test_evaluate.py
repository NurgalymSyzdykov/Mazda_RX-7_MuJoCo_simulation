"""The evaluation metrics, on made-up episodes where the right answer is known."""

import numpy as np
import pytest

from rx7_rl.evaluate import NumpyPolicy, rollout, summarize


class FakeEnv:
    """Plays back a prepared episode: slip angle, line error and events per step."""

    control_dt, max_steps = 0.05, 600

    def __init__(self, slip, line, end=None, switches=()):
        self.slip, self.line, self.end, self.switches = np.asarray(slip, float), np.asarray(line, float), end, set(switches)
        self.k = 0

    def reset(self, seed=None):
        self.k = 0
        return np.zeros(3, dtype=np.float32), dict(direction=1, radius=15.0, target_slip_deg=30.0)

    def step(self, action):
        k = self.k
        self.k += 1
        last = self.k >= len(self.slip)
        term = last and self.end is not None
        info = dict(beta_deg=self.slip[k], path_error=self.line[k], speed_kmh=40.0, target_slip_deg=30.0, switched=k in self.switches,
                    spun=term and self.end == "spun", lost=term and self.end == "lost", stalled=False, rolled=False)
        return np.zeros(3, dtype=np.float32), 1.0, term, last and not term, info


policy = lambda obs: np.zeros(3, dtype=np.float32)


def test_a_clean_drift_counts_fully():
    r = rollout(FakeEnv(np.full(600, 31.0), np.full(600, 0.4)), policy, 0)
    assert r["success"] and r["ended"] == "completed"
    assert r["drift_time"] == pytest.approx(1.0)
    assert r["slip_mean"] == pytest.approx(31.0) and r["slip_error"] == pytest.approx(1.0)
    assert r["line_mean"] == pytest.approx(0.4) and r["line_max"] == pytest.approx(0.4)


def test_driving_round_without_drifting_is_success_but_no_drift_time():
    r = rollout(FakeEnv(np.full(600, 3.0), np.full(600, 0.2)), policy, 0)
    assert r["success"] and r["drift_time"] == 0.0


def test_drift_time_needs_both_the_angle_and_the_line():
    slip = np.r_[np.full(200, 30.0), np.full(200, 45.0), np.full(200, 30.0)]        # middle third: too much angle
    line = np.r_[np.full(400, 0.0), np.full(100, 3.0), np.full(100, 0.0)]           # then 5 s too far out
    r = rollout(FakeEnv(slip, line), policy, 0)
    assert r["drift_time"] == pytest.approx(300 / 600)


def test_an_early_end_is_a_failure_and_the_missing_time_is_not_drifting():
    r = rollout(FakeEnv(np.full(150, 30.0), np.zeros(150), end="spun"), policy, 0)
    assert not r["success"] and r["ended"] == "spun" and r["duration_s"] == pytest.approx(7.5)
    assert r["drift_time"] == pytest.approx(150 / 600)


def test_direction_changes_count_only_when_the_drift_is_picked_up_again():
    slip = np.full(600, 30.0)
    slip[200:230] = -20.0            # after the first crossing: 1.5 s of transition, then drifting again
    slip[400:600] = 5.0              # after the second: never gets back into the drift
    r = rollout(FakeEnv(slip, np.zeros(600), switches=(200, 400)), policy, 0)
    assert r["switches"] == 2 and r["changes_completed"] == 1
    assert r["reentry_s"] == pytest.approx(1.5)


def test_summary_averages_over_episodes():
    good = rollout(FakeEnv(np.full(600, 30.0), np.zeros(600)), policy, 0)
    bad = rollout(FakeEnv(np.full(100, 30.0), np.zeros(100), end="lost"), policy, 1)
    s = summarize([good, good, good, bad])
    assert s["success_rate"] == 0.75 and s["ended"]["lost"] == 1 and s["episodes"] == 4
    assert s["drift_time"] == pytest.approx((3 + 100 / 600) / 4)


def test_numpy_policy_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    p = NumpyPolicy([(rng.normal(size=(8, 5)), rng.normal(size=8)), (rng.normal(size=(3, 8)), rng.normal(size=3))])
    p.save(tmp_path / "p.npz")
    q = NumpyPolicy.load(tmp_path / "p.npz")
    obs = rng.normal(size=5)
    assert q(obs) == pytest.approx(p(obs), abs=1e-6) and q.n_obs == 5
    assert np.all(np.abs(p(obs)) <= 1.0)
