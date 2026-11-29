"""How fast things run on this machine: environment steps per second with 1..N worker processes
(random actions, no learning), and SAC gradient updates per second on the GPU and on the CPU.

    uv run python stage3_rl/scripts/bench.py [--config b_random]

Writes ``outputs/data/bench.json``.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rx7_rl.factory import OUTPUTS, load_config, make_env
from rx7_rl.train import hardware


def env_speed(cfg: dict, n: int, vec_steps: int = 400) -> float:
    mp.set_forkserver_preload(["rx7_rl.factory", "stable_baselines3.common.vec_env.subproc_vec_env"])
    env = SubprocVecEnv([make_env(cfg, r) for r in range(n)], start_method="forkserver")
    env.seed(0)
    env.reset()
    rng = np.random.default_rng(0)
    for _ in range(20):
        env.step(rng.uniform(-1, 1, (n, 3)).astype(np.float32))
    t = time.perf_counter()
    for _ in range(vec_steps):
        env.step(rng.uniform(-1, 1, (n, 3)).astype(np.float32))
    dt = time.perf_counter() - t
    env.close()
    return n * vec_steps / dt


def update_speed(cfg: dict, device: str, updates: int = 300, batch: int = 256) -> float:
    env = DummyVecEnv([make_env(cfg, 0)])
    model = SAC("MlpPolicy", env, policy_kwargs=dict(net_arch=[256, 256]), device=device, buffer_size=20_000, batch_size=batch,
                learning_starts=0)
    obs = env.reset()
    for _ in range(600):                                     # some data to sample from
        a = np.array([env.action_space.sample()])
        new, r, d, info = env.step(a)
        model.replay_buffer.add(obs, new, a, r, d, info)
        obs = new
    model._setup_learn(1000)
    model.train(gradient_steps=30, batch_size=batch)
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    model.train(gradient_steps=updates, batch_size=batch)
    if device == "cuda":
        torch.cuda.synchronize()
    env.close()
    return updates / (time.perf_counter() - t)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="a_circle")
    args = ap.parse_args()
    cfg = load_config(args.config)
    torch.set_num_threads(2)
    res = dict(config=cfg["name"], hardware=hardware(), env_steps_per_s={}, sac_updates_per_s={})
    for n in (1, 2, 4, 6, 8):
        res["env_steps_per_s"][str(n)] = round(env_speed(cfg, n), 1)
        print(f"{n} worker(s): {res['env_steps_per_s'][str(n)]:.0f} environment steps/s", flush=True)
    for device in (["cuda"] if torch.cuda.is_available() else []) + ["cpu"]:
        res["sac_updates_per_s"][device] = round(update_speed(cfg, device), 1)
        print(f"SAC updates on {device}: {res['sac_updates_per_s'][device]:.0f} per s (batch 256, two hidden layers of 256)", flush=True)
    (OUTPUTS / "data").mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "data" / "bench.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
