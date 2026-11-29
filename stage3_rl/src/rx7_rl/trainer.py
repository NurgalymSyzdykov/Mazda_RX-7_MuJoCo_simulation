"""Training loop for ``bsac.BatchedSAC``: several seeds in one process, on parallel simulators.

    from rx7_rl.trainer import train
    train("a_circle", seeds=(0, 1, 2))

The simulators (``envs_per_seed`` worker processes for each seed) step while the GPU does the gradient
updates.  Every ``eval_every`` steps per seed the workers run deterministic validation episodes with
each seed's current policy; the best policy by (success rate, time drifting) is kept per seed.

Written to ``outputs/runs/<task>/``:

    seed<k>/progress.csv        one row per validation: steps, wall time, training and validation metrics
    seed<k>/best_policy.npz     the best policy as plain arrays (``evaluate.NumpyPolicy``), best.json, best.pt
    seed<k>/final_policy.npz
    checkpoint.pt               all seeds' networks at the end (and every ``checkpoint_every`` steps)
    summary.json                steps, updates, wall-clock time, steps per second, hardware, memory
"""

from __future__ import annotations

import csv
import json
import multiprocessing as mp
import os
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")          # worker processes are single-threaded simulators

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from rx7_rl.bsac import BatchedSAC
from rx7_rl.evaluate import NumpyPolicy, summarize
from rx7_rl.factory import OUTPUTS, VALIDATION_SEED0, load_config, make_env
from rx7_rl.train import MemoryGuard, available_mb, hardware

DEFAULTS = dict(total_steps=300_000, envs_per_seed=2, updates_per_step=2, batch_size=256, buffer_size=500_000, learning_starts=5_000,
                learning_rate=3e-4, gamma=0.99, tau=0.005, net_arch=[256, 256], eval_every=25_000, eval_episodes=12,
                checkpoint_every=100_000, device="auto", min_free_mb=1500.0)
FIELDS = ("steps", "wall_s", "updates", "steps_per_s", "train_episodes", "train_reward", "train_success", "train_length_s",
          "eval_success", "eval_drift_time", "eval_slip_mean", "eval_slip_abs_error", "eval_line_mean", "eval_line_max",
          "eval_speed_kmh", "eval_reward", "eval_changes_completed", "ent_coef")


def seed_state(agent: BatchedSAC, s: int) -> dict:
    """Networks of one seed, cut out of the batched ones."""
    cut = lambda sd, a, b: {k: v[a:b].clone() for k, v in sd.items()}
    return dict(actor=cut(agent.actor.state_dict(), s, s + 1), critic=cut(agent.critic.state_dict(), 2 * s, 2 * s + 2),
                target=cut(agent.target.state_dict(), 2 * s, 2 * s + 2), log_alpha=agent.log_alpha.detach()[s:s + 1].clone())


def load_seed_states(agent: BatchedSAC, states: list[dict]) -> None:
    """Put one saved seed state into each slot (the optimizer starts afresh)."""
    cat = lambda key: {k: torch.cat([st[key][k] for st in states]) for k in states[0][key]}
    agent.actor.load_state_dict(cat("actor"))
    agent.critic.load_state_dict(cat("critic"))
    agent.target.load_state_dict(cat("target"))
    with torch.no_grad():
        agent.log_alpha.copy_(torch.cat([st["log_alpha"] for st in states]).to(agent.device))


def train(config: str | Path | dict, seeds=(0, 1, 2), init_from: str | None = None, total_steps: int | None = None,
          tag: str | None = None, **override) -> dict:
    """Train all ``seeds`` of one task together.  ``init_from`` = name of a finished task whose best networks
    (seed by seed) to continue from."""
    cfg_file = config if isinstance(config, dict) else load_config(config)
    name = cfg_file["name"] + (f"_{tag}" if tag else "")
    cfg = {**DEFAULTS, **cfg_file.get("train", {}), **override}
    if total_steps:
        cfg["total_steps"] = total_steps
    seeds = list(seeds)
    S, per = len(seeds), cfg["envs_per_seed"]
    n = S * per
    root = OUTPUTS / "runs" / name
    dirs = [root / f"seed{k}" for k in seeds]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    if available_mb() < cfg["min_free_mb"] + 2500.0:
        raise MemoryError(f"only {available_mb():.0f} MB of memory available; not starting")
    guard = MemoryGuard(cfg["min_free_mb"])
    guard.start()

    mp.set_forkserver_preload(["rx7_rl.factory", "stable_baselines3.common.vec_env.subproc_vec_env"])
    env = SubprocVecEnv([make_env(cfg_file, r) for r in range(n)], start_method="forkserver")
    for r in range(n):                                    # worker r belongs to seed r // per
        env.env_method("reset", seed=1000 * seeds[r // per] + 17 + r, indices=[r])
    obs = env.reset()
    n_obs = obs.shape[1]
    device = cfg["device"] if cfg["device"] != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(1)
    agent = BatchedSAC(S, n_obs, 3, hidden=cfg["net_arch"], lr=cfg["learning_rate"], gamma=cfg["gamma"], tau=cfg["tau"],
                       batch_size=cfg["batch_size"], buffer_size=cfg["buffer_size"], device=device, seed=seeds[0])
    rng = np.random.default_rng(seeds[0])
    if init_from:
        load_seed_states(agent, [torch.load(OUTPUTS / "runs" / init_from / f"seed{k}" / "best.pt", map_location=device) for k in seeds])
    (root / "config.json").write_text(json.dumps(dict(config=cfg_file, train=cfg, seeds=seeds, init_from=init_from), indent=1, default=str))
    for d in dirs:
        with open(d / "progress.csv", "w", newline="") as f:
            csv.writer(f).writerow(FIELDS)

    control_dt = 0.05
    ret, length = np.zeros(n), np.zeros(n, dtype=int)
    recent = [deque(maxlen=100) for _ in range(S)]
    episodes = [0] * S
    best = [(-1.0, -1.0)] * S
    rows: list[list[dict]] = [[] for _ in range(S)]
    steps, eval_time, t0 = 0, 0.0, time.time()            # steps = environment steps per seed
    next_eval, next_ckpt = cfg["eval_every"], cfg["checkpoint_every"]
    warm = 2_000 if init_from else cfg["learning_starts"]  # steps per seed before the first update

    def validate() -> None:
        nonlocal obs, eval_time
        t = time.time()
        k = max(cfg["eval_episodes"] // per, 1)
        seed_lists = [[VALIDATION_SEED0 + (r % per) * k + j for j in range(k)] for r in range(n)]      # same seeds for every agent, every time
        out = env.env_method("eval_episodes", [agent.policy_layers(s) for s in range(S)], seed_lists, per)
        obs = env.reset()                                    # the workers' training episodes were interrupted
        ret[:], length[:] = 0.0, 0
        eval_time += time.time() - t
        wall = time.time() - t0
        alpha = agent.log_alpha.detach().exp().cpu().numpy()
        line = []
        for s in range(S):
            sm = summarize([r for w in out[s * per:(s + 1) * per] for r in w])
            rec = np.array(recent[s]) if recent[s] else np.zeros((1, 3))
            row = dict(steps=steps, wall_s=round(wall, 1), updates=agent.updates,
                       steps_per_s=round(S * steps / max(wall - eval_time, 1e-9), 1), train_episodes=episodes[s],
                       train_reward=round(float(rec[:, 0].mean()), 2), train_success=round(float(rec[:, 1].mean()), 3),
                       train_length_s=round(float(rec[:, 2].mean()), 2), eval_success=round(sm["success_rate"], 3),
                       eval_drift_time=round(sm["drift_time"], 3), eval_slip_mean=round(sm["slip_mean"], 2),
                       eval_slip_abs_error=round(sm["slip_abs_error"], 2), eval_line_mean=round(sm["line_mean"], 3),
                       eval_line_max=round(sm["line_max"], 3), eval_speed_kmh=round(sm["speed_kmh"], 1), eval_reward=round(sm["reward"], 1),
                       eval_changes_completed=round(sm["changes_completed"], 2), ent_coef=round(float(alpha[s]), 4))
            rows[s].append(row)
            with open(dirs[s] / "progress.csv", "a", newline="") as f:
                csv.writer(f).writerow([row[c] for c in FIELDS])
            score = (sm["success_rate"], sm["drift_time"])
            if score > best[s]:
                best[s] = score
                NumpyPolicy(agent.policy_layers(s)).save(dirs[s] / "best_policy.npz")
                torch.save(seed_state(agent, s), dirs[s] / "best.pt")
                (dirs[s] / "best.json").write_text(json.dumps(dict(row, validation=sm), indent=1))
            line.append(f"{row['eval_success']:.2f}/{row['eval_drift_time']:.2f}/{row['eval_slip_mean']:.0f}/{row['eval_line_mean']:.1f}")
        print(f"  [{name}] {steps:8d} steps/seed {wall / 60:5.1f} min, {rows[0][-1]['steps_per_s']:.0f} steps/s, {agent.updates} updates | "
              f"validation success/drifting/slip/line per seed: {'  '.join(line)} | train reward "
              f"{' '.join(f'{r[-1]['train_reward']:.0f}' for r in rows)}", flush=True)

    while steps < cfg["total_steps"]:
        if steps < warm and not init_from:
            actions = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
        else:
            actions = agent.act(obs.reshape(S, per, n_obs)).reshape(n, 3)
        env.step_async(actions)
        if steps >= warm:                                   # the GPU learns while the simulators run
            for _ in range(cfg["updates_per_step"]):
                agent.update()
        new_obs, rew, dones, infos = env.step_wait()
        nxt, ended = new_obs.copy(), np.zeros(n, dtype=np.float32)
        ret += rew
        length += 1
        for i in np.flatnonzero(dones):
            nxt[i] = infos[i]["terminal_observation"]
            timed_out = bool(infos[i].get("TimeLimit.truncated", False))
            ended[i] = 0.0 if timed_out else 1.0
            recent[i // per].append((ret[i], timed_out, length[i] * control_dt))
            episodes[i // per] += 1
            ret[i], length[i] = 0.0, 0
        shape = lambda x: x.reshape(S, per, *x.shape[1:])
        agent.add(shape(obs), shape(nxt), shape(actions), shape(rew), shape(ended))
        obs = new_obs
        steps += per
        if steps >= next_ckpt:
            torch.save(agent.state(), root / "checkpoint.pt")
            next_ckpt += cfg["checkpoint_every"]
        if steps >= next_eval:
            next_eval += cfg["eval_every"]
            validate()
    if not rows[0] or rows[0][-1]["steps"] != steps:
        validate()
    wall = time.time() - t0
    torch.save(agent.state(), root / "checkpoint.pt")
    for s in range(S):
        NumpyPolicy(agent.policy_layers(s)).save(dirs[s] / "final_policy.npz")
    env.close()
    summary = dict(task=name, seeds=seeds, init_from=init_from, steps_per_seed=steps, total_steps=S * steps, updates=agent.updates,
                   wall_clock_s=round(wall, 1), validation_s=round(eval_time, 1), steps_per_s=round(S * steps / max(wall - eval_time, 1e-9), 1),
                   updates_per_s=round(agent.updates / max(wall - eval_time, 1e-9), 1), simulators=n, device=device, hardware=hardware(),
                   peak_memory_mb=round(guard.peak_rss_mb), lowest_free_memory_mb=round(guard.lowest_free_mb),
                   best_validation={str(k): dict(success=b[0], drift_time=b[1]) for k, b in zip(seeds, best)},
                   final_validation={str(k): r[-1] for k, r in zip(seeds, rows)})
    (root / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary
