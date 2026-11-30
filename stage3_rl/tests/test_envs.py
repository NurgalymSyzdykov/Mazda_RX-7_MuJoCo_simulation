"""The stage-3 environment: same car and reward as stage 2, plus randomization, goals and the figure-eight."""

import math

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rx7_rl import envs
from rx7_rl.envs import FULL, NOMINAL, STAGE2, DriftEnv, GoalRange, Noise
from rx7_vehicle.env import DriftCircleEnv


@pytest.fixture(scope="module")
def env():
    e = DriftEnv(task="circle", randomization=FULL)
    yield e
    e.close()


def test_reproduces_the_stage2_environment_step_for_step():
    """Same seed, same actions: same observations, rewards and endings as stage 2's DriftCircleEnv."""
    for direction in (1, -1):
        old = DriftCircleEnv(direction=direction)
        new = DriftEnv(task="circle", direction=direction, randomization=STAGE2, extended=False)
        rng = np.random.default_rng(4)
        o1, _ = old.reset(seed=21)
        o2, _ = new.reset(seed=21)
        assert o2 == pytest.approx(o1, abs=1e-6)
        for k in range(160):
            a = rng.uniform(-1, 1, 3).astype(np.float32) * (0.5 if k > 5 else 1.0)
            r1, r2 = old.step(a), new.step(a)
            assert r2[0] == pytest.approx(r1[0], abs=1e-5), k
            assert r2[1] == pytest.approx(r1[1], abs=1e-6)
            assert (r2[2], r2[3]) == (r1[2], r1[3])
            if r1[2] or r1[3]:
                break
        old.close()
        new.close()


@pytest.mark.parametrize("task", ["circle", "goal", "eight"])
def test_passes_the_gymnasium_checker(task):
    e = DriftEnv(task=task, randomization=FULL, noise=Noise(), delay_steps=(1, 2))
    check_env(e, skip_render_check=True)
    obs, info = e.reset(seed=1)
    assert obs.shape == (len(envs.OBSERVATIONS),)
    for _ in range(40):
        obs, r, term, trunc, info = e.step(e.action_space.sample())
        assert np.isfinite(obs).all() and np.isfinite(r)
    e.close()


def test_randomization_reaches_the_car_and_is_reported(env):
    seen = []
    for seed in range(6):
        _, info = env.reset(seed=seed)
        p = info["car"]
        seen.append(p)
        car, m = env.car, env.car.model
        for k, (lo, hi) in ((k, getattr(FULL, k)) for k in p):
            assert lo <= p[k] <= hi, k
        assert car.total_mass() == pytest.approx(car.spec.curb_mass + max(p["payload_kg"], 0.5), abs=1e-6)
        assert car.grip == pytest.approx(p["grip"])
        assert car.eprm[envs.I_TURBINE_AREA] == p["turbine_area"] and car.eprm[envs.I_PRECONTROL_AREA] == p["precontrol_area"]
        assert car.tables.torque.max() == pytest.approx(env.modifier.base["torque"].max() * p["torque"])
        assert car.tyre_prm[envs.I_RELAX_Y] == pytest.approx(car.spec.tyre.relax_y * p["relaxation"])
        assert m.actuator_gainprm[0, 0] == pytest.approx(6.0e5 * p["steer_stiffness"])
        assert car.prm[envs.vh.P_HANDBRAKE] == pytest.approx(car.spec.brakes.handbrake_torque * p["handbrake"])
    assert len({round(p["grip"], 6) for p in seen}) == 6           # a new car every episode


def test_cg_height_and_payload_move_the_centre_of_gravity(env):
    def cg(car_params):
        env.force(car=car_params, start=dict(offset=0.0, yaw=0.0), direction=1)
        env.reset(seed=0)
        return env.car.data.subtree_com[env.car.chassis_bid].copy(), env.car.total_mass()

    base, m0 = cg(dict(envs.NOMINAL_CAR))
    high, _ = cg({**envs.NOMINAL_CAR, "cg_dz": 0.03})
    m_car = env.car.spec.curb_mass
    assert (high[2] - base[2]) * m0 / m_car == pytest.approx(0.03, abs=1e-4)      # the car itself is 3 cm higher
    two_up, m2 = cg({**envs.NOMINAL_CAR, "payload_kg": 150.0})
    assert m2 - m0 == pytest.approx(75.0)
    assert abs(two_up[1]) < 1e-3 < abs(base[1])                    # driver alone sits off-centre, two people do not
    env.force()


def test_nominal_parameters_restore_the_stage2_car(env):
    m = env.car.model
    env.force(car={**envs.NOMINAL_CAR, "payload_kg": 150.0, "torque": 0.9, "grip": 0.8, "cg_dz": -0.03})
    env.reset(seed=0)
    env.force(car=dict(envs.NOMINAL_CAR))
    env.reset(seed=0)
    b = env.modifier.base
    assert m.body_mass[env.modifier.driver] == b["driver_mass"]
    assert np.array_equal(m.body_ipos[env.car.chassis_bid], b["chassis_ipos"])
    assert np.array_equal(env.car.eprm, b["eprm"]) and np.array_equal(env.car.tables.torque, b["torque"])
    assert np.array_equal(env.car.tyre_prm, b["tyre_prm"])
    env.force()


def test_action_delay_holds_commands_back_by_whole_steps():
    def steer_trace(delay):
        e = DriftEnv(task="circle", direction=1, randomization=NOMINAL, delay_steps=(delay, delay))
        e.reset(seed=0)
        out = []
        for k in range(10):
            e.step(np.array([1.0 if k < 4 else 0.0, -0.5, -1.0], dtype=np.float32))     # four steps of full steering
            out.append(e.car.telemetry()["steer"])
        e.close()
        return np.array(out)

    now, late = steer_trace(0), steer_trace(2)
    assert now[0] > 0.04 and now[3] > 0.25                          # the wheel is turning at once ...
    assert abs(late[0]) < 0.005 and abs(late[1]) < 0.005            # ... or not at all for two steps,
    assert late[2:8] == pytest.approx(now[0:6], abs=0.02)           # and then just the same


def test_observation_noise_has_the_stated_size():
    quiet = DriftEnv(task="circle", direction=1, randomization=NOMINAL)
    noisy = DriftEnv(task="circle", direction=1, randomization=NOMINAL, noise=Noise())
    quiet.reset(seed=3)
    noisy.reset(seed=3)
    a = np.array([0.1, -0.2, -1.0], dtype=np.float32)
    diff = np.array([noisy.step(a)[0] - quiet.step(a)[0] for _ in range(120)])      # 6 s: still near the circle
    std = Noise().vector(len(envs.OBSERVATIONS))
    for i in (0, 2, 3, 11):
        assert diff[:, i].std() == pytest.approx(std[i], rel=0.3)
    assert np.abs(diff[:, 14:17]).max() == 0.0 and np.abs(diff[:, 18:20]).max() == 0.0     # own actions and the goal are exact
    quiet.close()
    noisy.close()


def test_goal_task_draws_goals_and_can_change_them_on_the_way():
    e = DriftEnv(task="goal", randomization=NOMINAL, goals=GoalRange(change_probability=1.0, change_window=(1.0, 1.0)))
    goals = set()
    for seed in range(5):
        obs, info = e.reset(seed=seed)
        assert 10.0 <= info["radius"] <= 25.0 and 20.0 <= info["target_slip_deg"] <= 40.0
        assert obs[18] == pytest.approx(info["radius"] / 15.0) and obs[19] == pytest.approx(math.radians(info["target_slip_deg"]))
        goals.add(round(info["radius"], 3))
    assert len(goals) == 5
    e0, _ = e.path_errors(e.car.telemetry())
    r0 = e.radius
    for _ in range(25):
        obs, *_, info = e.step(np.array([0.0, -1.0, -1.0], dtype=np.float32))
    assert info["radius"] != r0                                       # changed after one second
    e.close()


def test_new_goal_circle_touches_the_old_one_where_the_car_is():
    e = DriftEnv(task="goal", randomization=NOMINAL)
    e.reset(seed=0)
    for _ in range(10):
        e.step(np.array([0.3, -0.2, -1.0], dtype=np.float32))
    tel = e.car.telemetry()
    err, heading = e.path_errors(tel)
    e.set_goal(22.0, 35.0)
    err2, heading2 = e.path_errors(tel)
    assert err2 == pytest.approx(err, abs=1e-9) and heading2 == pytest.approx(heading, abs=1e-9)
    e.close()


def test_figure_eight_switches_circle_and_side_every_lap():
    e = DriftEnv(task="eight", randomization=NOMINAL)
    e.force(start=dict(phase=0.0), direction=1)
    e.reset(seed=0)
    R = e.radius
    assert e.s == 1 and e.centre[1] == R
    # walk a point round the upper circle counter-clockwise, then the lower one clockwise
    for k in range(1, 201):
        ang = -math.pi / 2 + 2 * math.pi * k / 200 * 1.02
        e._advance_lap(dict(x=R * math.cos(ang), y=R + R * math.sin(ang)))
        if k < 190:
            assert e.switches == 0
    assert e.switches == 1 and e.s == -1 and e.centre[1] == -R
    assert 0.0 <= e.lap_angle < 0.3                                   # just past the crossing on the new circle
    for k in range(1, 201):
        ang = math.pi / 2 - 0.1 - 2 * math.pi * k / 200
        e._advance_lap(dict(x=R * math.cos(ang), y=-R + R * math.sin(ang)))
    assert e.switches == 2 and e.s == 1
    e.close()


def test_scripted_driver_runs_through_the_same_environment():
    from rx7_rl.evaluate import scripted_controller

    e = DriftEnv(task="circle", direction=1, randomization=NOMINAL)
    e.reset(seed=0)
    ctrl = scripted_controller(e)
    e.use_scripted_delay()
    done = False
    while not done:
        obs, r, term, trunc, info = e.step_controls(ctrl)
        done = term or trunc
    assert trunc and not term                                         # holds the full 30 s on the nominal car
    assert abs(info["beta_deg"] - 30.0) < 6.0 and abs(info["path_error"]) < 1.0
    e.close()


def test_figure_eight_starts_anywhere_on_either_circle():
    e = DriftEnv(task="eight", randomization=NOMINAL)
    sides, phases = set(), []
    for seed in range(8):
        _, info = e.reset(seed=seed)
        sides.add(info["direction"])
        phases.append(info["start"]["phase"])
        tel = e.car.telemetry()
        err, heading = e.path_errors(tel)
        assert abs(err) < 1e-6 and abs(heading) < 1e-6           # on the line, pointing along it
        assert e.lap_angle == pytest.approx(info["start"]["phase"])
    assert sides == {1, -1} and max(phases) - min(phases) > 2.0
    e.close()
