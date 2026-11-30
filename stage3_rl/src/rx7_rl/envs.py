"""Drift environments for stage 3, built on the stage-2 car.

``DriftEnv`` covers the tasks of this stage:

* ``task="circle"``   a circle of fixed radius and target slip angle.  With the stage-2 randomization
                      and the 18 stage-2 observations it reproduces ``rx7_vehicle.env.DriftCircleEnv``
                      step for step (there is a test for that), so everything else is an extension
                      of the environment stage 2 shipped, not a different one.
* ``task="goal"``     radius and target slip angle are drawn per episode and given to the policy;
                      in some episodes they change once on the way.
* ``task="eight"``    two tangent circles driven in opposite directions; the active circle switches
                      every time a lap is completed, so the drift has to change direction.  Episodes
                      start anywhere on either circle.

Reward and termination are those of stage 2 for every task; nothing is added for the new ones.

Observations (``extended=True``): the 18 of stage 2, then

    18  circle radius / 15 m            20  sin(lap angle)   ) figure-eight only,
    19  target slip angle [rad]         21  cos(lap angle)   ) zero otherwise
    22  1 on the figure-eight           23-25  the action before the previous one

All of them are mirrored for clockwise driving, as in stage 2.

Randomization changes the built car in place at every reset (``Randomization``, ``apply_car``);
the values drawn are returned in ``info["car"]``.  Observation noise and action delay are options.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, field, replace

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from rx7_vehicle import mjcf, tyre
from rx7_vehicle import powertrain as pt
from rx7_vehicle import turbo as tb
from rx7_vehicle import vehicle as vh
from rx7_vehicle.env import OBSERVATIONS as STAGE2_OBSERVATIONS
from rx7_vehicle.env import circle_markers
from rx7_vehicle.specs import CarSpec
from rx7_vehicle.vehicle import Controls, Vehicle

EXTRA_OBSERVATIONS = (
    "circle radius / 15 m", "target slip angle [rad]", "sin(lap angle) on the figure-eight", "cos(lap angle) on the figure-eight",
    "1 on the figure-eight", "steer before last", "throttle before last", "handbrake before last",
)
OBSERVATIONS = STAGE2_OBSERVATIONS + EXTRA_OBSERVATIONS
I_TURBINE_AREA, I_PRECONTROL_AREA = 12, 13          # positions in the turbo parameter vector (turbo.TurboSpec.pack)
I_RELAX_X, I_RELAX_Y = 15, 16                       # positions in the tyre parameter vector (tyre.pack)
NEUTRAL_ACTION = np.array([0.0, 0.0, -1.0], dtype=np.float32)    # straight, half throttle, no handbrake


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


# ------------------------------------------------------------------------------ randomization
@dataclass(frozen=True)
class Randomization:
    """Ranges drawn uniformly at every reset.  (lo, hi); equal values switch a range off."""

    grip: tuple[float, float] = (1.0, 1.0)                # tyre friction, times nominal
    payload_kg: tuple[float, float] = (75.0, 75.0)        # occupants and ballast (the nominal car has a 75 kg driver)
    cg_dz: tuple[float, float] = (0.0, 0.0)               # CG height change of the car without payload [m]
    precontrol_area: tuple[float, float] = (0.213e-4, 0.213e-4)   # turbo pre-spin bleed [m^2]
    turbine_area: tuple[float, float] = (4.3e-4, 4.3e-4)  # effective area of one turbine [m^2]
    torque: tuple[float, float] = (1.0, 1.0)              # engine torque, times nominal
    relaxation: tuple[float, float] = (1.0, 1.0)          # both tyre relaxation lengths, times nominal
    steer_stiffness: tuple[float, float] = (1.0, 1.0)     # steering (rack servo) stiffness, times nominal
    handbrake: tuple[float, float] = (1.0, 1.0)           # handbrake torque, times nominal
    # start of the episode (as in stage 2)
    speed: tuple[float, float] = (8.0, 13.0)              # [m/s]
    offset_std: float = 0.5                               # lateral offset from the line [m]
    yaw_std: float = 0.05                                 # heading error [rad]

    def sample(self, rng: np.random.Generator) -> dict:
        """Draw one car and one start.  Grip and the start come first, in stage 2's order, so that with
        only those switched on the stream of random numbers is the same as in the stage-2 environment."""
        u = lambda r: float(rng.uniform(r[0], r[1]))
        car = dict(grip=u(self.grip))
        start = dict(speed=u(self.speed), offset=float(rng.normal(0.0, self.offset_std)), yaw=float(rng.normal(0.0, self.yaw_std)))
        for k in ("payload_kg", "cg_dz", "precontrol_area", "turbine_area", "torque", "relaxation", "steer_stiffness", "handbrake"):
            car[k] = u(getattr(self, k))
        return dict(car=car, start=start)


NOMINAL = Randomization(speed=(10.0, 10.0), offset_std=0.0, yaw_std=0.0)
STAGE2 = Randomization(grip=(0.9, 1.1))
FULL = Randomization(grip=(0.8, 1.2), payload_kg=(0.0, 150.0), cg_dz=(-0.03, 0.03), precontrol_area=(0.15e-4, 0.55e-4),
                     turbine_area=(3.7e-4, 4.9e-4), torque=(0.9, 1.1), relaxation=(0.8, 1.2), steer_stiffness=(0.8, 1.2),
                     handbrake=(0.75, 1.25))
PRESETS = {"nominal": NOMINAL, "stage2": STAGE2, "full": FULL}
NOMINAL_CAR = NOMINAL.sample(np.random.default_rng(0))["car"]


class CarModifier:
    """Applies one drawn set of car parameters to a built ``Vehicle``, in place."""

    def __init__(self, car: Vehicle):
        self.car = car
        m = car.model
        self.driver = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "driver")
        self.base = dict(driver_mass=float(m.body_mass[self.driver]), driver_ipos=m.body_ipos[self.driver].copy(),
                         chassis_ipos=m.body_ipos[car.chassis_bid].copy(), eprm=car.eprm.copy(), tyre_prm=car.tyre_prm.copy(),
                         torque=car.tables.torque.copy(), gain=m.actuator_gainprm[0].copy(), bias=m.actuator_biasprm[0].copy(),
                         handbrake=float(car.prm[vh.P_HANDBRAKE]), seat_y=float(car.spec.driver_pos[1]))
        self.curb_mass = car.spec.curb_mass
        self.chassis_mass = float(m.body_mass[car.chassis_bid])

    def apply(self, p: dict) -> None:
        car, m, b = self.car, self.car.model, self.base
        car.set_grip(p["grip"])
        # occupants and ballast: the first 75 kg sit in the driver's seat, the next 75 kg in the passenger's
        # (so 150 kg is centred); anything beyond that is on the centreline
        mass = max(p["payload_kg"], 0.5)
        y = b["seat_y"] if mass <= 75.0 else b["seat_y"] * max(150.0 - mass, 0.0) / mass
        m.body_mass[self.driver] = mass
        m.body_ipos[self.driver] = b["driver_ipos"] + np.array([0.0, y - b["seat_y"], 0.0])
        # CG height of the car itself: move the chassis body's mass centre so that the whole car's moves by cg_dz
        m.body_ipos[car.chassis_bid] = b["chassis_ipos"] + np.array([0.0, 0.0, p["cg_dz"] * self.curb_mass / self.chassis_mass])
        # Re-derive the model's constants for the new masses.  They are derived as at build time, i.e. with
        # the driveline in first gear, so that the nominal car comes out bit-for-bit as stage 2 built it
        # (``Vehicle.reset`` selects the real gear right after this).
        w = car.idx[vh.I_WRAP]
        m.wrap_prm[w + 1] = m.wrap_prm[w + 2] = -0.5 * car.gears[0] * car.prm[vh.P_FINAL]
        m.dof_armature[car.spin_dofs[2:]] = car.prm[vh.P_ARM_BASE]
        mujoco.mj_setConst(m, car.data)
        # engine and turbos
        car.eprm[:] = b["eprm"]
        car.eprm[I_TURBINE_AREA], car.eprm[I_PRECONTROL_AREA] = p["turbine_area"], p["precontrol_area"]
        car.eprm[pt.P_CAP_POWER] = b["eprm"][pt.P_CAP_POWER] * p["torque"]
        car.tables.torque = np.where(b["torque"] > 0.0, b["torque"] * p["torque"], b["torque"])
        # tyres, steering, handbrake
        car.tyre_prm[:] = b["tyre_prm"]
        car.tyre_prm[I_RELAX_X] *= p["relaxation"]
        car.tyre_prm[I_RELAX_Y] *= p["relaxation"]
        m.actuator_gainprm[0, 0] = b["gain"][0] * p["steer_stiffness"]
        m.actuator_biasprm[0, 1] = b["bias"][1] * p["steer_stiffness"]
        car.prm[vh.P_HANDBRAKE] = b["handbrake"] * p["handbrake"]


# -------------------------------------------------------------------------- noise and goals
@dataclass(frozen=True)
class Noise:
    """Standard deviations of the Gaussian noise added to the observations (physical units)."""

    speed: float = 0.2                    # m/s, on forward and lateral speed
    yaw_rate: float = math.radians(1.0)   # rad/s
    angle: float = math.radians(1.0)      # sideslip and heading error
    steer: float = 0.01                   # fraction of lock
    rpm: float = 50.0
    wheel_slip: float = 0.02
    slip_angle: float = math.radians(0.5)
    position: float = 0.15                # m, distance from the line

    def vector(self, n: int) -> np.ndarray:
        s = np.zeros(n)
        s[0], s[1], s[2] = self.speed / 20.0, self.speed / 10.0, self.yaw_rate / 2.0
        s[3] = s[4] = self.angle
        s[5], s[6] = self.steer, self.rpm / 8000.0
        s[7] = s[8] = self.wheel_slip / 2.0
        s[9] = s[10] = self.slip_angle
        s[11] = self.position / 5.0
        s[12] = s[13] = self.angle
        s[17] = self.speed / 20.0
        return s


@dataclass(frozen=True)
class GoalRange:
    radius: tuple[float, float] = (10.0, 25.0)
    slip_deg: tuple[float, float] = (20.0, 40.0)
    change_probability: float = 0.5       # share of episodes in which the goal changes once
    change_window: tuple[float, float] = (8.0, 20.0)     # when [s]


# -------------------------------------------------------------------------------- the env
class DriftEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, task: str = "circle", radius: float = 15.0, slip_deg: float = 30.0, direction: int = 0,
                 randomization: Randomization | str = STAGE2, extended: bool = True, noise: Noise | None = None,
                 delay_steps: tuple[int, int] = (0, 0), goals: GoalRange | None = None, control_dt: float = 0.05,
                 episode_s: float = 30.0, spec: CarSpec | None = None, body: str = "procedural", markers: bool = False,
                 render_mode: str | None = None, width: int = 640, height: int = 360):
        """``direction`` +1 counter-clockwise, -1 clockwise, 0 = drawn per episode.  ``delay_steps`` = range of
        whole control steps by which actions are delayed, drawn per episode."""
        assert task in ("circle", "goal", "eight"), task
        self.task, self.radius0, self.slip0 = task, float(radius), math.radians(slip_deg)
        self.direction0 = int(direction)
        self.rand = PRESETS[randomization] if isinstance(randomization, str) else randomization
        self.extended, self.noise, self.delay_range = extended, noise, tuple(delay_steps)
        self.goals = goals or GoalRange()
        self.control_dt, self.episode_s = control_dt, episode_s
        self.max_steps = int(round(episode_s / control_dt))
        self.render_mode = render_mode
        world = circle_markers(radius, direction or 1) if markers else ""
        opts = mjcf.BuildOptions(body=body, extra_world=world, offscreen=(width, height), show_suspension=False)
        self.car = Vehicle(spec, opts=opts, auto=True, declutch_on_handbrake=True)
        self.car.hold_gear(2)
        self.modifier = CarModifier(self.car)
        n = len(OBSERVATIONS) if extended else len(STAGE2_OBSERVATIONS)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(n,), dtype=np.float32)
        self._noise_std = noise.vector(n) if noise else None
        self._renderer, self._size = None, (width, height)
        self._forced: dict | None = None
        # episode state
        self.s, self.radius, self.target = 1, self.radius0, self.slip0
        self.centre = np.array([0.0, self.radius0])
        self.steps, self.lap_angle, self.switches, self._theta = 0, 0.0, 0, 0.0
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.prev2_action = np.zeros(3, dtype=np.float32)
        self._queue: deque = deque()
        self._goal_change: tuple[float, float, float] | None = None
        self.car_params: dict = dict(NOMINAL_CAR)
        self.applied = NEUTRAL_ACTION.copy()        # the action that reached the car in the last step (after the delay)

    # ------------------------------------------------------------------ what a test can pin down
    def force(self, car: dict | None = None, start: dict | None = None, direction: int | None = None,
              goal: tuple[float, float] | None = None, delay: int | None = None) -> None:
        """Fix parts of what the next resets would otherwise draw (evaluation conditions).  ``car`` and
        ``start`` override single entries; None clears everything."""
        if car is None and start is None and direction is None and goal is None and delay is None:
            self._forced = None
        else:
            self._forced = dict(car=car or {}, start=start or {}, direction=direction, goal=goal, delay=delay)

    # ------------------------------------------------------------------ path
    def path_errors(self, tel: dict) -> tuple[float, float]:
        """(distance outside the active circle, heading error of the velocity vector)."""
        dx, dy = tel["x"] - self.centre[0], tel["y"] - self.centre[1]
        tangent = math.atan2(dy, dx) + self.s * math.pi / 2
        return math.hypot(dx, dy) - self.radius, wrap(tel["yaw"] + tel["beta"] - tangent)

    def set_goal(self, radius: float, slip_deg: float) -> None:
        """Change the goal on the way: the new circle touches the old one at the point nearest to the car."""
        tel = self.car.telemetry()
        n = self.centre - np.array([tel["x"], tel["y"]])
        n /= max(np.linalg.norm(n), 1e-6)
        self.centre = self.centre + n * (radius - self.radius)
        self.radius, self.target = float(radius), math.radians(slip_deg)

    def _advance_lap(self, tel: dict) -> None:
        """Figure-eight: follow the car round the active circle and switch circles when the lap is done."""
        theta = math.atan2(tel["y"] - self.centre[1], tel["x"] - self.centre[0])
        self.lap_angle += self.s * wrap(theta - self._theta)
        self._theta = theta
        if self.lap_angle >= 2 * math.pi:
            self.s = -self.s
            self.centre = np.array([0.0, self.s * self.radius])
            self._theta = math.atan2(tel["y"] - self.centre[1], tel["x"] - self.centre[0])
            self.lap_angle = self.s * wrap(self._theta - (-self.s * math.pi / 2))      # angle past the crossing on the new circle
            self.switches += 1

    # ------------------------------------------------------------------ observation
    def _obs(self, tel: dict) -> np.ndarray:
        s = self.s
        e, he = self.path_errors(tel)
        o = self.car.tyre_out
        fi, fo, ri, ro = (0, 1, 2, 3) if s > 0 else (1, 0, 3, 2)
        base = [tel["vx"] / 20.0, s * tel["vy"] / 10.0, s * tel["yaw_rate"] / 2.0, math.sin(s * tel["beta"]), math.cos(tel["beta"]),
                s * tel["steer"], tel["rpm"] / 8000.0, np.clip(o[tyre.KAPPA, ri], -2, 2) / 2.0, np.clip(o[tyre.KAPPA, ro], -2, 2) / 2.0,
                s * o[tyre.ALPHA, fi], s * o[tyre.ALPHA, fo], e / 5.0, math.sin(s * he), math.cos(he), *self.prev_action,
                tel["speed"] / 20.0]
        if self.extended:
            eight = self.task == "eight"
            base += [self.radius / 15.0, self.target, math.sin(self.lap_angle) if eight else 0.0,
                     math.cos(self.lap_angle) if eight else 0.0, 1.0 if eight else 0.0, *self.prev2_action]
        obs = np.array(base, dtype=np.float32)
        if self._noise_std is not None:
            obs = obs + (self.np_random.normal(0.0, 1.0, obs.shape) * self._noise_std).astype(np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        draw = self.rand.sample(rng)
        car, start = draw["car"], draw["start"]
        s = self.direction0 or (1 if rng.random() < 0.5 else -1)
        radius, target, change = self.radius0, self.slip0, None
        if self.task == "goal":
            g = self.goals
            radius, target = float(rng.uniform(*g.radius)), math.radians(rng.uniform(*g.slip_deg))
            if rng.random() < g.change_probability:
                change = (float(rng.uniform(*g.change_window)), float(rng.uniform(*g.radius)), float(rng.uniform(*g.slip_deg)))
        delay = int(rng.integers(self.delay_range[0], self.delay_range[1] + 1))
        # figure-eight: start anywhere on the first circle, so that crossings come at all times of an episode
        start["phase"] = float(rng.uniform(0.0, 2 * math.pi)) if self.task == "eight" else 0.0
        if self._forced:
            f = self._forced
            car, start = {**car, **f["car"]}, {**start, **f["start"]}
            s = f["direction"] or s
            if f["goal"]:
                radius, target, change = float(f["goal"][0]), math.radians(f["goal"][1]), None
            delay = delay if f["delay"] is None else f["delay"]
        self.s, self.radius, self.target, self._goal_change = s, radius, target, change
        self.centre = np.array([0.0, s * radius])
        self.car_params = car
        self.modifier.apply(car)
        phase = start["phase"]
        if phase == 0.0:                                       # at the origin, heading +x (exactly as stage 2 places the car)
            pos, yaw = (0.0, -s * start["offset"]), start["yaw"]
            self._theta = math.atan2(-self.centre[1], -self.centre[0])
        else:                                                  # ``phase`` radians further round the circle
            self._theta = -s * math.pi / 2 + s * phase
            r = radius + start["offset"]
            pos = (self.centre[0] + r * math.cos(self._theta), self.centre[1] + r * math.sin(self._theta))
            yaw = self._theta + s * math.pi / 2 + start["yaw"]
        self.car.reset(pos=pos, yaw=yaw, speed=start["speed"], gear=2)
        self.steps, self.switches = 0, 0
        self.lap_angle = phase
        self.prev_action = np.zeros(3, dtype=np.float32)
        self.prev2_action = np.zeros(3, dtype=np.float32)
        self._queue = deque([NEUTRAL_ACTION.copy() for _ in range(delay)])
        info = dict(car=dict(car), start=dict(start), direction=s, radius=radius, target_slip_deg=math.degrees(target), delay_steps=delay)
        return self._obs(self.car.telemetry()), info

    def _apply(self, a: np.ndarray, frames: int = 1, on_frame=None) -> None:
        self.applied = a
        u = Controls(steer=self.s * float(a[0]), throttle=0.5 * (float(a[1]) + 1.0), handbrake=max(float(a[2]), 0.0))
        for _ in range(frames):
            self.car.step(u, self.control_dt / frames)
            if on_frame:
                on_frame()

    def step(self, action, frames: int = 1, on_frame=None):
        """``frames`` > 1 with ``on_frame`` splits the control step into equal parts and calls back after each
        (for video); the physics is the same."""
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._queue.append(a)
        self._apply(self._queue.popleft(), frames, on_frame)    # with no delay this is the action just given
        return self._finish(a)

    def step_controls(self, controller, substeps: int = 5, on_frame=None, frame_at: tuple = ()):
        """Advance one control step with a scripted driver: ``controller(telemetry) -> Controls`` is called
        ``substeps`` times.  Same bookkeeping, reward and termination as ``step``; the action delay applies.
        ``on_frame`` is called after the sub-steps listed in ``frame_at`` (counted from 1)."""
        dt = self.control_dt / substeps
        u = Controls()
        for k in range(substeps):
            u = controller(self.car.telemetry())
            self._queue.append(u)
            self.car.step(self._queue.popleft(), dt)
            if on_frame and (k + 1) in frame_at:
                on_frame()
        a = np.array([self.s * u.steer, 2.0 * u.throttle - 1.0, 1.0 if u.handbrake > 0 else -1.0], dtype=np.float32)
        return self._finish(a)

    def use_scripted_delay(self, substeps: int = 5) -> None:
        """Re-fill the delay queue for a scripted driver (its commands are ``Controls`` at the finer rate)."""
        self._queue = deque([Controls(throttle=0.5) for _ in range(len(self._queue) * substeps)])

    def _finish(self, a: np.ndarray):
        self.steps += 1
        t = self.steps * self.control_dt
        tel = self.car.telemetry()
        da = a - self.prev_action                # change of the commands, before any change of side
        if self.task == "eight":
            switches = self.switches
            self._advance_lap(tel)
            switched = self.switches > switches
            if switched:                         # steering is stored as "towards the inside": the inside has changed
                a = a * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
                self.prev_action = self.prev_action * np.array([-1.0, 1.0, 1.0], dtype=np.float32)
        else:
            switched = False
            if self._goal_change and t >= self._goal_change[0]:
                self.set_goal(self._goal_change[1], self._goal_change[2])
                self._goal_change = None
        s = self.s
        e, he = self.path_errors(tel)
        slide = -s * tel["beta"]                 # drifting the right way: the nose points inside the path
        speed = tel["speed"]
        drift = math.exp(-((slide - self.target) / 0.18) ** 2) if slide > 0 else 0.0
        on_line = math.exp(-(e / 2.5) ** 2)
        moving = min(speed / 8.0, 1.0)
        reward = drift * on_line * moving + 0.1 * on_line * moving - 0.02 * float(da @ da)
        self.prev2_action = self.prev_action
        self.prev_action = a

        rolled = abs(tel["roll"]) > 1.0
        spun = abs(tel["beta"]) > 1.6
        lost = abs(e) > 8.0
        stalled = speed < 2.0 and t > 2.0
        terminated = bool(rolled or spun or lost or stalled)
        if terminated:
            reward -= 5.0
        truncated = self.steps >= self.max_steps
        info = dict(beta_deg=math.degrees(slide), path_error=e, speed_kmh=speed * 3.6, drift=drift, spun=spun, lost=lost,
                    stalled=stalled, rolled=rolled, target_slip_deg=math.degrees(self.target), radius=self.radius, direction=s,
                    switches=self.switches, switched=switched, rpm=tel["rpm"])
        return self._obs(tel), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ rendering
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.car.model, self._size[1], self._size[0])
        self._renderer.update_scene(self.car.data, camera="chase")
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


def describe(r: Randomization) -> dict:
    """The ranges of a randomization as plain data (for logs and configs)."""
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(r).items()}


def with_grip(r: Randomization, lo: float, hi: float) -> Randomization:
    return replace(r, grip=(lo, hi))
