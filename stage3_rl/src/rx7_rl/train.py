"""SAC training on parallel environments, with periodic evaluation and checkpoints.

    from rx7_rl.train import train
    train("a_circle", seed=0)

One run writes to ``outputs/runs/<task>/seed<k>/``: ``progress.csv`` (one row per evaluation),
``best.zip`` / ``best_policy.npz`` (the checkpoint that did best in those evaluations), ``final.zip``,
numbered checkpoints, and ``summary.json`` (steps, wall-clock time, hardware).
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import platform
import threading
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")          # worker processes are single-threaded simulators

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from rx7_rl.evaluate import NumpyPolicy, summarize
from rx7_rl.factory import OUTPUTS, VALIDATION_SEED0, load_config, make_env

DEFAULTS = dict(total_steps=300_000, n_envs=8, gradient_steps=2, batch_size=256, buffer_size=500_000, learning_starts=5_000,
                learning_rate=3e-4, gamma=0.99, tau=0.005, net_arch=[256, 256], eval_every=20_000, eval_episodes=16,
                checkpoint_every=100_000, device="auto", min_free_mb=1500.0)


class DriftSAC(SAC):
    """SAC that, when continuing from a trained policy, fills its new replay buffer by acting with that
    policy instead of at random."""

    act_with_policy_from_start = False

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        return super()._sample_action(0 if self.act_with_policy_from_start else learning_starts, action_noise, n_envs)


def available_mb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024.0
    return float("inf")


def tree_rss_mb(pid: int | None = None) -> float:
    """Resident memory of this process and everything it started [MB] (shared pages counted once per process)."""
    pid = pid or os.getpid()
    kids: dict[int, list[int]] = {}
    rss: dict[int, float] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                stat = (d / "stat").read_text().rsplit(")", 1)[1].split()
                kids.setdefault(int(stat[1]), []).append(int(d.name))
                rss[int(d.name)] = int((d / "statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20
            except (OSError, IndexError, ValueError):
                pass
    total, todo = 0.0, [pid]
    while todo:
        q = todo.pop()
        total += rss.get(q, 0.0)
        todo += kids.get(q, [])
    return total


class MemoryGuard(threading.Thread):
    """Stops the run before the machine runs out of memory: if less than ``min_free_mb`` is available the
    process exits (the simulators follow when their pipes close).  Also records the peak memory of the run."""

    def __init__(self, min_free_mb: float = 1500.0, period_s: float = 2.0):
        super().__init__(daemon=True)
        self.min_free_mb, self.period_s = min_free_mb, period_s
        self.peak_rss_mb, self.lowest_free_mb = 0.0, float("inf")

    def run(self) -> None:
        while True:
            free = available_mb()
            self.lowest_free_mb = min(self.lowest_free_mb, free)
            self.peak_rss_mb = max(self.peak_rss_mb, tree_rss_mb())
            if free < self.min_free_mb:
                print(f"MEMORY GUARD: only {free:.0f} MB available (limit {self.min_free_mb:.0f} MB); stopping this run.", flush=True)
                os._exit(3)
            time.sleep(self.period_s)


def hardware() -> dict:
    cpu = platform.processor() or "unknown"
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines() if l.startswith("model name"))
    except Exception:
        pass
    return dict(cpu=cpu, logical_cpus=mp.cpu_count(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                torch=torch.__version__, python=platform.python_version())


class Progress(BaseCallback):
    """Statistics of the training episodes, and every so often a deterministic evaluation on the workers."""

    FIELDS = ("steps", "wall_s", "updates", "steps_per_s", "train_episodes", "train_reward", "train_success", "train_length_s",
              "eval_success", "eval_drift_time", "eval_slip_mean", "eval_slip_abs_error", "eval_line_mean", "eval_line_max",
              "eval_speed_kmh", "eval_reward", "eval_changes_completed", "ent_coef")

    def __init__(self, out: Path, cfg: dict, control_dt: float = 0.05):
        super().__init__()
        self.out, self.cfg, self.control_dt = out, cfg, control_dt
        self.recent: deque = deque(maxlen=100)
        self.episodes = 0
        self.best = (-1.0, -1.0)
        self.t0 = time.time()
        self.eval_time = 0.0
        self.next_eval = cfg["eval_every"]
        self.next_ckpt = cfg["checkpoint_every"]
        self.rows: list[dict] = []
        self._ret = self._len = None

    def _on_training_start(self) -> None:
        n = self.training_env.num_envs
        self._ret, self._len = np.zeros(n), np.zeros(n, dtype=int)
        with open(self.out / "progress.csv", "w", newline="") as f:
            csv.writer(f).writerow(self.FIELDS)

    def _on_step(self) -> bool:
        self._ret += self.locals["rewards"]
        self._len += 1
        for i, done in enumerate(self.locals["dones"]):
            if done:
                truncated = bool(self.locals["infos"][i].get("TimeLimit.truncated", False))
                self.recent.append((self._ret[i], truncated, self._len[i] * self.control_dt))
                self.episodes += 1
                self._ret[i], self._len[i] = 0.0, 0
        return True

    def _on_rollout_end(self) -> None:
        if self.num_timesteps >= self.next_ckpt:
            self.model.save(self.out / f"step_{self.num_timesteps:08d}.zip")
            self.next_ckpt += self.cfg["checkpoint_every"]
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.cfg["eval_every"]
            self.evaluate()

    def evaluate(self) -> dict:
        t = time.time()
        env, n = self.training_env, self.training_env.num_envs
        policy = NumpyPolicy.from_sb3(self.model)
        per = max(self.cfg["eval_episodes"] // n, 1)
        seeds = [[VALIDATION_SEED0 + r * per + j for j in range(per)] for r in range(n)]       # the same seeds every time
        results = [r for worker in env.env_method("eval_episodes", policy.layers, seeds) for r in worker]
        s = summarize(results)
        # the workers' episodes were interrupted: start them again
        self.model._last_obs = env.reset()
        self.model._last_episode_starts = np.ones(n, dtype=bool)
        self._ret[:], self._len[:] = 0.0, 0
        self.eval_time += time.time() - t
        wall = time.time() - self.t0
        rec = np.array(self.recent) if self.recent else np.zeros((1, 3))
        row = dict(steps=self.num_timesteps, wall_s=round(wall, 1), updates=self.model._n_updates,
                   steps_per_s=round(self.num_timesteps / max(wall - self.eval_time, 1e-9), 1), train_episodes=self.episodes,
                   train_reward=round(float(rec[:, 0].mean()), 2), train_success=round(float(rec[:, 1].mean()), 3),
                   train_length_s=round(float(rec[:, 2].mean()), 2), eval_success=round(s["success_rate"], 3),
                   eval_drift_time=round(s["drift_time"], 3), eval_slip_mean=round(s["slip_mean"], 2),
                   eval_slip_abs_error=round(s["slip_abs_error"], 2), eval_line_mean=round(s["line_mean"], 3),
                   eval_line_max=round(s["line_max"], 3), eval_speed_kmh=round(s["speed_kmh"], 1), eval_reward=round(s["reward"], 1),
                   eval_changes_completed=round(s["changes_completed"], 2),
                   ent_coef=round(float(torch.exp(self.model.log_ent_coef.detach()).item()), 4))
        self.rows.append(row)
        with open(self.out / "progress.csv", "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in self.FIELDS])
        score = (s["success_rate"], s["drift_time"])
        if score > self.best:
            self.best = score
            self.model.save(self.out / "best.zip")
            policy.save(self.out / "best_policy.npz")
            (self.out / "best.json").write_text(json.dumps(dict(row, validation=s), indent=1))
        print(f"  [{self.cfg['name']} seed {self.cfg['seed']}] {self.num_timesteps:8d} steps {wall / 60:5.1f} min | train reward "
              f"{row['train_reward']:7.1f} success {row['train_success']:.2f} | eval success {row['eval_success']:.2f} drifting "
              f"{row['eval_drift_time']:.2f} slip {row['eval_slip_mean']:5.1f} line {row['eval_line_mean']:.2f} m | {row['steps_per_s']:.0f} steps/s",
              flush=True)
        return row


def train(config: str | Path | dict, seed: int = 0, init: str | Path | None = None, total_steps: int | None = None,
          out: Path | None = None, **override) -> dict:
    """Train one seed of one task.  ``init`` = a saved SAC model to continue from."""
    cfg_file = config if isinstance(config, dict) else load_config(config)
    cfg = {**DEFAULTS, **cfg_file.get("train", {}), **override, "name": cfg_file["name"], "seed": seed}
    if total_steps:
        cfg["total_steps"] = total_steps
    out = Path(out) if out else OUTPUTS / "runs" / cfg["name"] / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if available_mb() < cfg["min_free_mb"] + 2500.0:
        raise MemoryError(f"only {available_mb():.0f} MB of memory available; a run needs about 2.5 GB above the "
                          f"{cfg['min_free_mb']:.0f} MB safety margin")
    guard = MemoryGuard(cfg["min_free_mb"])
    guard.start()
    n = cfg["n_envs"]
    mp.set_forkserver_preload(["rx7_rl.factory", "stable_baselines3.common.vec_env.subproc_vec_env"])
    env = SubprocVecEnv([make_env(cfg_file, r) for r in range(n)], start_method="forkserver")
    env.seed(seed * 1000 + 17)
    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    common = dict(learning_rate=cfg["learning_rate"], buffer_size=cfg["buffer_size"], batch_size=cfg["batch_size"], tau=cfg["tau"],
                  gamma=cfg["gamma"], train_freq=1, gradient_steps=cfg["gradient_steps"], learning_starts=cfg["learning_starts"])
    if init:
        model = DriftSAC.load(init, env=env, device=device, custom_objects=dict(learning_starts=cfg["learning_starts"]), **common)
        model.act_with_policy_from_start = True
        model.set_random_seed(seed)
    else:
        model = DriftSAC("MlpPolicy", env, policy_kwargs=dict(net_arch=list(cfg["net_arch"])), seed=seed, device=device, verbose=0, **common)
    progress = Progress(out, cfg)
    (out / "config.json").write_text(json.dumps(dict(config=cfg_file, train=cfg, init=str(init) if init else None), indent=1, default=str))
    t0 = time.time()
    model.learn(total_timesteps=cfg["total_steps"], callback=progress, reset_num_timesteps=True, progress_bar=False)
    last = progress.evaluate()
    wall = time.time() - t0
    model.save(out / "final.zip")
    NumpyPolicy.from_sb3(model).save(out / "final_policy.npz")
    summary = dict(task=cfg["name"], seed=seed, init=str(init) if init else None, total_steps=int(model.num_timesteps),
                   updates=int(model._n_updates), wall_clock_s=round(wall, 1), evaluation_s=round(progress.eval_time, 1),
                   steps_per_s=round(model.num_timesteps / max(wall - progress.eval_time, 1e-9), 1), n_envs=n, device=device,
                   hardware=hardware(), peak_memory_mb=round(guard.peak_rss_mb), lowest_free_memory_mb=round(guard.lowest_free_mb),
                   best_validation=dict(success=progress.best[0], drift_time=progress.best[1]), final=last)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    env.close()
    return summary
