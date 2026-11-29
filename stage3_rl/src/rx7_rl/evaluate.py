"""Evaluation that does not look at the reward.

One episode gives these numbers (``rollout``):

* ``success``        the episode ran its full length: no spin (sideslip beyond 92 deg), never more than
                     8 m from the line, no stall, no rollover
* ``drift_time``     share of the nominal episode length spent drifting, i.e. with the slip angle within
                     10 deg of the target and within 2.5 m of the line (time after an early end counts as
                     not drifting)
* ``slip_mean``, ``slip_std``, ``line_mean``, ``line_max``, ``speed_kmh``
                     slip angle [deg], distance from the line [m] and speed after the first 4 s (the entry)
* figure-eight: ``switches`` (crossings reached) and ``changes_completed`` (crossings after which the car
  was drifting the new way, for a full second, within 5 s)

Policies are evaluated as plain NumPy networks (``NumpyPolicy``), so the worker processes need no
PyTorch.  ``scripted_controller`` wraps stage 2's hand-written ``DriftController`` so that it drives
the same cars, from the same starts, through the same environment code, at its own 100 Hz.
"""

from __future__ import annotations

import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from rx7_vehicle.drivers import DriftController

EVAL_SEED0 = 1_000_000          # held-out seeds: 1_000_000, 1_000_001, ...  (training never seeds a reset with these)
SETTLE_S = 4.0
DRIFT_SLIP_DEG, DRIFT_LINE_M = 10.0, 2.5


# ---------------------------------------------------------------------------------- policies
class NumpyPolicy:
    """The deterministic part of an SB3 SAC actor: tanh(mu(relu(relu(obs))))."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = [(np.asarray(w, dtype=np.float64), np.asarray(b, dtype=np.float64)) for w, b in layers]

    @classmethod
    def from_sb3(cls, model) -> "NumpyPolicy":
        sd = {k: v.detach().cpu().numpy() for k, v in model.actor.state_dict().items()}
        hidden = sorted({int(k.split(".")[1]) for k in sd if k.startswith("latent_pi.")})
        layers = [(sd[f"latent_pi.{i}.weight"], sd[f"latent_pi.{i}.bias"]) for i in hidden]
        return cls(layers + [(sd["mu.weight"], sd["mu.bias"])])

    def save(self, path: str | Path) -> None:
        arrays = {}
        for i, (w, b) in enumerate(self.layers):
            arrays[f"w{i}"], arrays[f"b{i}"] = w.astype(np.float32), b.astype(np.float32)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "NumpyPolicy":
        with np.load(path) as z:
            n = len(z.files) // 2
            return cls([(z[f"w{i}"], z[f"b{i}"]) for i in range(n)])

    @property
    def n_obs(self) -> int:
        return self.layers[0][0].shape[1]

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        for w, b in self.layers[:-1]:
            x = np.maximum(w @ x + b, 0.0)
        w, b = self.layers[-1]
        return np.tanh(w @ x + b).astype(np.float32)


class _EnvDriftController(DriftController):
    """``DriftController`` reading its path errors from the environment, so that it follows whatever circle
    is active (moved by a goal change, or the other half of the figure-eight)."""

    def __init__(self, env, **gains):
        sp = env.car.spec
        super().__init__(env.radius, env.car.steer_for_angle, (1.0 - sp.front_weight_frac) * sp.wheelbase, env.s, **gains)
        self.env = env
        self.v_ref_15 = self.P["v_ref"]

    def errors(self, tel: dict) -> tuple[float, float]:
        e, he = self.env.path_errors(tel)
        return e, self.s * he

    def __call__(self, tel: dict):
        env = self.env
        if env.s != self.s:
            self.s, self.ie = env.s, 0.0                     # other side of the figure-eight: start the path integral again
        self.R = env.radius
        self.P["beta_ref"] = env.target
        self.P["v_ref"] = self.v_ref_15 * math.sqrt(env.radius / 15.0)       # same lateral acceleration on other radii
        return super().__call__(tel)


def scripted_controller(env, **gains):
    """Stage 2's hand-tuned drift controller for the environment's present episode."""
    return _EnvDriftController(env, **gains)


# ------------------------------------------------------------------------------- one episode
def rollout(env, policy, seed: int | None, trace: bool = False, goals: list[tuple[float, float, float]] | None = None,
            step_kwargs: dict | None = None) -> dict:
    """Run one episode.  ``policy`` maps an observation to an action, or is the string "scripted".
    ``goals`` = [(time, radius, slip angle in degrees), ...] changes the goal on the way (``DriftEnv`` only);
    ``step_kwargs`` are passed on to the environment's step (frame callbacks for video)."""
    obs, info0 = env.reset(seed=seed)
    goals = sorted(goals or [])
    step_kwargs = step_kwargs or {}
    scripted = isinstance(policy, str)
    if scripted:
        ctrl = scripted_controller(env)
        env.use_scripted_delay()
    dt, episode_s = env.control_dt, env.max_steps * env.control_dt
    slip, target, err, speed, switched, rewards, acts = [], [], [], [], [], [], []
    ended = "completed"
    while True:
        while goals and env.steps * dt >= goals[0][0]:
            env.set_goal(goals[0][1], goals[0][2])
            obs[18], obs[19] = env.radius / 15.0, env.target      # the policy sees the new goal at once
            goals.pop(0)
        if scripted:
            obs, r, term, trunc, info = env.step_controls(ctrl, **step_kwargs)
        else:
            a = policy(obs)
            obs, r, term, trunc, info = env.step(a, **step_kwargs)
            acts.append(a)
        slip.append(info["beta_deg"])
        target.append(info.get("target_slip_deg", 30.0))
        err.append(info["path_error"])
        speed.append(info["speed_kmh"])
        switched.append(bool(info.get("switched", False)))
        rewards.append(r)
        if term:
            ended = next(k for k in ("spun", "lost", "stalled", "rolled") if info[k])
        if term or trunc:
            break
    slip, target, err, speed = np.array(slip), np.array(target), np.array(err), np.array(speed)
    t = dt * np.arange(1, len(slip) + 1)
    drifting = (np.abs(slip - target) <= DRIFT_SLIP_DEG) & (np.abs(err) <= DRIFT_LINE_M)
    late = t > SETTLE_S
    stat = lambda x, f: float(f(x[late])) if late.any() else float("nan")
    # figure-eight: after each crossing, did the car get into the drift on the new side?
    crossings = np.flatnonzero(switched)
    completed, reentry = 0, []
    need = int(round(1.0 / dt))
    for k in crossings:
        window = drifting[k:k + int(round(5.0 / dt)) + need]
        run = 0
        for j, d in enumerate(window):
            run = run + 1 if d else 0
            if run >= need:
                completed += 1
                reentry.append((j + 1 - need) * dt)
                break
    out = dict(
        seed=seed, success=bool(ended == "completed"), ended=ended, duration_s=float(t[-1]),
        drift_time=float(drifting.sum() * dt / episode_s), slip_mean=stat(slip, np.mean), slip_std=stat(slip, np.std),
        slip_error=stat(slip - target, np.mean), slip_abs_error=stat(np.abs(slip - target), np.mean),
        line_mean=stat(np.abs(err), np.mean), line_max=stat(np.abs(err), np.max),
        speed_kmh=stat(speed, np.mean), reward=float(np.sum(rewards)), switches=int(len(crossings)), changes_completed=int(completed),
        reentry_s=float(np.mean(reentry)) if reentry else float("nan"),
        direction=int(info0.get("direction", getattr(env, "direction", 0))), radius=float(info0.get("radius", 15.0)),
        target_slip_deg=float(info0.get("target_slip_deg", 30.0)), delay_steps=int(info0.get("delay_steps", 0)),
        **{f"car_{k}": float(v) for k, v in info0.get("car", {}).items()})
    if trace:
        out["trace"] = dict(t=t, slip=slip, target=target, line_error=err, speed_kmh=speed, switched=np.array(switched),
                            reward=np.array(rewards), action=np.array(acts) if acts else np.zeros((0, 3)))
    return out


# ---------------------------------------------------------------------------------- many episodes
def summarize(results: list[dict]) -> dict:
    """Success rate and averages over episodes (averages of the per-episode numbers; NaNs left out)."""
    n = len(results)
    mean = lambda k: float(np.nanmean([r[k] for r in results])) if n else float("nan")
    ok = [r for r in results if r["success"]]
    return dict(
        episodes=n, success_rate=mean("success"), drift_time=mean("drift_time"), slip_mean=mean("slip_mean"),
        slip_spread=mean("slip_std"), slip_error=mean("slip_error"), slip_abs_error=mean("slip_abs_error"),
        line_mean=mean("line_mean"), line_max=mean("line_max"), line_max_worst=float(np.nanmax([r["line_max"] for r in results])) if n else float("nan"),
        speed_kmh=mean("speed_kmh"), reward=mean("reward"), switches=mean("switches"), changes_completed=mean("changes_completed"),
        reentry_s=mean("reentry_s") if any(r["reentry_s"] == r["reentry_s"] for r in results) else float("nan"),
        ended={k: sum(r["ended"] == k for r in results) for k in ("completed", "spun", "lost", "stalled", "rolled")},
        successes=len(ok))


_worker: dict = {}


def _init_worker(env_kwargs: dict, policy_spec) -> None:
    from rx7_rl.envs import DriftEnv

    _worker["env"] = DriftEnv(**env_kwargs)
    _worker["policy"] = policy_spec if isinstance(policy_spec, str) and policy_spec == "scripted" else NumpyPolicy.load(policy_spec)


def _run_job(job: tuple) -> dict:
    name, force, seed, trace = job
    env = _worker["env"]
    env.force(**force) if force else env.force()
    r = rollout(env, _worker["policy"], seed, trace=trace)
    r["condition"] = name
    return r


def evaluate(env_kwargs: dict, policy, conditions: dict[str, dict], episodes: int = 50, processes: int | None = None,
             seed0: int = EVAL_SEED0, trace: bool = False) -> list[dict]:
    """Every condition on the same ``episodes`` held-out seeds.

    ``policy`` is the path of a saved ``NumpyPolicy`` or "scripted".  ``conditions`` maps a name to the
    arguments of ``DriftEnv.force`` (empty = the environment's own randomization).
    """
    jobs = [(name, force, seed0 + i, trace) for name, force in conditions.items() for i in range(episodes)]
    processes = processes or min(mp.cpu_count(), len(jobs))
    with mp.get_context("forkserver").Pool(processes, initializer=_init_worker, initargs=(env_kwargs, str(policy))) as pool:
        return pool.map(_run_job, jobs, chunksize=1)


def by_condition(results: list[dict]) -> dict[str, dict]:
    names = list(dict.fromkeys(r["condition"] for r in results))
    return {n: summarize([r for r in results if r["condition"] == n]) for n in names}


# conditions asked for by the brief
def standard_conditions(base_car: dict | None = None) -> dict[str, dict]:
    from rx7_rl.envs import FULL

    return {
        "in-distribution": {},
        "grip 0.8": dict(car={"grip": 0.8}),
        "grip 1.2": dict(car={"grip": 1.2}),
        "+150 kg": dict(car={"payload_kg": 225.0}),
        "turbo: slow to spool, deep dip": dict(car={"turbine_area": FULL.turbine_area[1], "precontrol_area": FULL.precontrol_area[0]}),
        "turbo: quick to spool, no dip": dict(car={"turbine_area": FULL.turbine_area[0], "precontrol_area": FULL.precontrol_area[1]}),
    }


def grip_sweep(levels=(0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30)) -> dict[str, dict]:
    return {f"grip {g:.2f}": dict(car={"grip": g}) for g in levels}
