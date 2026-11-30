"""Building environments from a task configuration.  Imports no PyTorch, so worker processes stay light."""

from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import gymnasium as gym

from rx7_rl import envs
from rx7_rl.evaluate import NumpyPolicy, rollout

ROOT = Path(__file__).resolve().parents[2]
CONFIGS, OUTPUTS = ROOT / "configs", ROOT / "outputs"
VALIDATION_SEED0 = 2_000_000        # seeds for the checks made during training (the final evaluation uses others)


def load_config(name_or_path: str | Path) -> dict:
    p = Path(name_or_path)
    if not p.exists():
        p = CONFIGS / f"{name_or_path}.toml"
    cfg = tomllib.loads(p.read_text())
    cfg.setdefault("name", p.stem)
    return cfg


def env_kwargs(cfg: dict, **override) -> dict:
    """Arguments of ``DriftEnv`` for a task configuration (the ``[env]`` table)."""
    e = dict(cfg["env"])
    e.pop("kind", None)
    kw: dict = dict(task=e.pop("task", "circle"))
    rand = envs.PRESETS[e.pop("randomization", "stage2")]
    if "grip" in e:
        rand = replace(rand, grip=tuple(e.pop("grip")))
    kw["randomization"] = rand
    if e.pop("noise", False):
        kw["noise"] = envs.Noise()
    if "delay_steps" in e:
        kw["delay_steps"] = tuple(e.pop("delay_steps"))
    if "goal_radius" in e or "goal_slip_deg" in e or "goal_change_probability" in e:
        g = envs.GoalRange()
        kw["goals"] = replace(g, radius=tuple(e.pop("goal_radius", g.radius)), slip_deg=tuple(e.pop("goal_slip_deg", g.slip_deg)),
                              change_probability=e.pop("goal_change_probability", g.change_probability))
    kw.update(e)                         # radius, slip_deg, direction, extended, episode_s ...
    kw.update(override)
    return kw


class Worker(gym.Wrapper):
    """One training environment, which can also run whole evaluation episodes when asked to."""

    def __init__(self, env: gym.Env, rank: int):
        super().__init__(env)
        self.rank = rank

    def eval_episodes(self, layers: list, seeds: list[list[int]], group: int = 0) -> list[dict]:
        """Deterministic episodes on this worker's seeds.  ``layers`` is one network, or with ``group`` > 0 a
        list of networks of which this worker takes number ``rank // group`` (several agents trained side by
        side, ``group`` workers each).  Leaves the environment needing a reset."""
        policy = NumpyPolicy(layers[self.rank // group] if group else layers)
        return [rollout(self.env, policy, s) for s in seeds[self.rank]]


def make_env(cfg: dict, rank: int):
    """A function that builds worker ``rank`` (what SubprocVecEnv wants)."""
    def build():
        if cfg["env"].get("kind", "drift") == "stage2":
            # the stage-2 environment as it is; half of the workers drive each way round
            from rx7_vehicle.env import DriftCircleEnv

            env = DriftCircleEnv(direction=1 if rank % 2 == 0 else -1, radius=cfg["env"].get("radius", 15.0),
                                 beta_target_deg=cfg["env"].get("slip_deg", 30.0))
        else:
            env = envs.DriftEnv(**env_kwargs(cfg))
        return Worker(env, rank)
    return build
