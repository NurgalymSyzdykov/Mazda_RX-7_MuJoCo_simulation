"""The batched SAC on a standard problem, and its bookkeeping."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from rx7_rl.bsac import BatchedMLP, BatchedSAC
from rx7_rl.evaluate import NumpyPolicy

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def test_batched_networks_are_independent():
    net = BatchedMLP(3, [4, 8, 2])
    x = torch.randn(3, 5, 4)
    y = net(x)
    with torch.no_grad():
        net.weights[0][1] += 1.0                                  # disturb the middle network only
    y2 = net(x)
    assert torch.equal(y[0], y2[0]) and torch.equal(y[2], y2[2]) and not torch.equal(y[1], y2[1])


def test_exported_policy_matches_the_network():
    agent = BatchedSAC(2, 6, 3, device=DEVICE, buffer_size=100)
    obs = np.random.default_rng(0).normal(size=(2, 4, 6)).astype(np.float32)
    want = agent.act(obs, deterministic=True)
    for s in range(2):
        policy = NumpyPolicy(agent.policy_layers(s))
        for j in range(4):
            assert policy(obs[s, j]) == pytest.approx(want[s, j], abs=1e-5)


def test_learns_the_pendulum():
    """Three seeds at once on Pendulum-v1: all three should swing it up within 12 000 steps."""
    S = 3
    envs = [gym.make("Pendulum-v1") for _ in range(S)]
    agent = BatchedSAC(S, 3, 1, device=DEVICE, buffer_size=20_000, seed=0)
    obs = np.array([e.reset(seed=i)[0] for i, e in enumerate(envs)], dtype=np.float32)
    rng = np.random.default_rng(0)
    returns, ret = [[] for _ in range(S)], np.zeros(S)
    for step in range(12_000):
        act = rng.uniform(-1, 1, (S, 1, 1)).astype(np.float32) if step < 1000 else agent.act(obs[:, None, :])
        nxt, rew, ended = np.zeros_like(obs), np.zeros(S, dtype=np.float32), np.zeros(S, dtype=np.float32)
        for i, e in enumerate(envs):
            nxt[i], r, term, trunc, _ = e.step(2.0 * act[i, 0])
            rew[i], ended[i] = r, float(term)
            ret[i] += r
        agent.add(obs[:, None, :], nxt[:, None, :], act, rew[:, None], ended[:, None])
        obs = nxt
        if step >= 1000:
            agent.update()
        if (step + 1) % 200 == 0:                               # Pendulum episodes are 200 steps
            for i, e in enumerate(envs):
                returns[i].append(ret[i])
                obs[i] = e.reset()[0]
            ret[:] = 0.0
    last = [float(np.mean(r[-10:])) for r in returns]
    first = [float(np.mean(r[:5])) for r in returns]
    assert all(f < -900 for f in first)
    assert all(l > -350 for l in last), last
