"""Gymnasium environment for stage 3: hold a drift around a circle.

Ported from the rx7sim prototype to the stage-2 car.  Nothing is trained here.

Task          drift round a circle of ``radius`` for ``episode_s`` seconds
Actions       Box(-1, 1, (3,)): steer (+ = towards the inside of the circle), throttle
              (-1..1 mapped to 0..1), handbrake (below 0 = off)
Gearbox       2nd gear, automatic clutch; the clutch opens while the handbrake is pulled hard
Observations  18 numbers, all scaled to about +-1 and mirrored so that a clockwise circle looks
              the same as a counter-clockwise one (see ``OBSERVATIONS``)
Reward        sideslip near the target x on the line x moving, a small bonus for staying on the
              line, a penalty on jerky actions; -5 and termination for spinning, leaving the
              circle, stalling or rolling over
Randomised    tyre grip +-10 %, start speed, small position and heading offsets
"""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from . import mjcf, tyre
from .specs import CarSpec
from .vehicle import Controls, Vehicle

OBSERVATIONS = (
    "forward speed / 20 m/s", "lateral speed / 10 m/s (+ = towards the inside)", "yaw rate / 2 rad/s",
    "sin(sideslip)", "cos(sideslip)", "steering position (-1..1)", "engine speed / 8000 rpm",
    "inside rear wheel slip / 2", "outside rear wheel slip / 2", "inside front slip angle [rad]",
    "outside front slip angle [rad]",
    "distance outside the circle / 5 m", "sin(heading error)", "cos(heading error)",
    "previous steer", "previous throttle", "previous handbrake", "speed / 20 m/s",
)


def circle_markers(radius: float, direction: int = 1, n: int = 28, width: float = 4.0) -> str:
    """Cones inside and outside the drift circle, whose centre is at (0, direction * radius); visual only."""
    geoms = []
    cy = direction * radius
    for k in range(n):
        th = 2 * math.pi * k / n
        for rr, rgba in ((radius - width, "1 0.45 0.05 1"), (radius + width, "0.95 0.95 0.95 1")):
            geoms.append(f'<geom type="cylinder" size="0.14 0.24" pos="{rr * math.cos(th):.3f} '
                         f'{cy + rr * math.sin(th):.3f} 0.24" rgba="{rgba}"/>')
    return "\n    ".join(geoms)


class DriftCircleEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, radius: float = 15.0, beta_target_deg: float = 30.0, control_dt: float = 0.05,
                 episode_s: float = 30.0, direction: int = 1, randomize: bool = True, render_mode: str | None = None,
                 spec: CarSpec | None = None, width: int = 640, height: int = 360, camera: str = "chase"):
        self.radius = radius
        self.beta_target = math.radians(beta_target_deg)
        self.control_dt = control_dt
        self.max_steps = int(round(episode_s / control_dt))
        self.direction = direction          # +1 counter-clockwise (left-hand drift), -1 clockwise
        self.randomize = randomize
        self.render_mode = render_mode
        opts = mjcf.BuildOptions(extra_world=circle_markers(radius, direction), offscreen=(width, height))
        self.car = Vehicle(spec, opts=opts, auto=True, declutch_on_handbrake=True)
        self.car.hold_gear(2)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(len(OBSERVATIONS),), dtype=np.float32)
        self._renderer = None
        self._size, self._camera = (width, height), camera
        self.steps = 0
        self.prev_action = np.zeros(3, dtype=np.float32)

    # ------------------------------------------------------------------ geometry of the task
    def path_errors(self, tel: dict) -> tuple[float, float]:
        """(distance outside the circle, heading error of the velocity vector)."""
        s = self.direction
        dx, dy = tel["x"], tel["y"] - s * self.radius
        r = math.hypot(dx, dy)
        tangent = math.atan2(dy, dx) + s * math.pi / 2
        he = (tel["yaw"] + tel["beta"] - tangent + math.pi) % (2 * math.pi) - math.pi
        return r - self.radius, he

    def _obs(self, tel: dict) -> np.ndarray:
        s = self.direction
        e, he = self.path_errors(tel)
        o = self.car.tyre_out
        fi, fo, ri, ro = (0, 1, 2, 3) if s > 0 else (1, 0, 3, 2)     # inside / outside wheels of the circle
        obs = np.array([
            tel["vx"] / 20.0, s * tel["vy"] / 10.0, s * tel["yaw_rate"] / 2.0,
            math.sin(s * tel["beta"]), math.cos(tel["beta"]),
            s * tel["steer"], tel["rpm"] / 8000.0,
            np.clip(o[tyre.KAPPA, ri], -2, 2) / 2.0, np.clip(o[tyre.KAPPA, ro], -2, 2) / 2.0,
            s * o[tyre.ALPHA, fi], s * o[tyre.ALPHA, fo],
            e / 5.0, math.sin(s * he), math.cos(he),
            *self.prev_action, tel["speed"] / 20.0,
        ], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.randomize:
            self.car.set_grip(float(rng.uniform(0.9, 1.1)))
            speed, off, yaw = float(rng.uniform(8.0, 13.0)), float(rng.normal(0.0, 0.5)), float(rng.normal(0.0, 0.05))
        else:
            self.car.set_grip(1.0)
            speed, off, yaw = 10.0, 0.0, 0.0
        self.car.reset(pos=(0.0, -self.direction * off), yaw=yaw, speed=speed, gear=2)
        self.steps = 0
        self.prev_action = np.zeros(3, dtype=np.float32)
        return self._obs(self.car.telemetry()), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        s = self.direction
        u = Controls(steer=s * float(a[0]), throttle=0.5 * (float(a[1]) + 1.0), handbrake=max(float(a[2]), 0.0))
        self.car.step(u, self.control_dt)
        self.steps += 1
        tel = self.car.telemetry()
        e, he = self.path_errors(tel)
        slide = -s * tel["beta"]                 # drifting the right way: the nose points inside the path
        speed = tel["speed"]
        drift = math.exp(-((slide - self.beta_target) / 0.18) ** 2) if slide > 0 else 0.0
        on_line = math.exp(-(e / 2.5) ** 2)
        moving = min(speed / 8.0, 1.0)
        da = a - self.prev_action
        reward = drift * on_line * moving + 0.1 * on_line * moving - 0.02 * float(da @ da)
        self.prev_action = a

        rolled = abs(tel["roll"]) > 1.0
        spun = abs(tel["beta"]) > 1.6
        lost = abs(e) > 8.0
        stalled = speed < 2.0 and self.steps * self.control_dt > 2.0
        terminated = bool(rolled or spun or lost or stalled)
        if terminated:
            reward -= 5.0
        truncated = self.steps >= self.max_steps
        info = dict(beta_deg=math.degrees(slide), path_error=e, speed_kmh=speed * 3.6, drift=drift, spun=spun,
                    lost=lost, stalled=stalled, rolled=rolled)
        return self._obs(tel), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.car.model, self._size[1], self._size[0])
        self._renderer.update_scene(self.car.data, camera=self._camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
