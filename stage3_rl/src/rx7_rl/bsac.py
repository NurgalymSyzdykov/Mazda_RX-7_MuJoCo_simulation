"""Soft Actor-Critic for several seeds at once.

Why not Stable-Baselines3's SAC, which the brief names first: on this machine (4-core laptop CPU,
GTX 1650) one SB3 gradient update takes about 10 ms, almost all of it per-call overhead of PyTorch on
tiny networks, not arithmetic.  ``scripts/bench.py`` measures about 100 updates per second against
about 1000 simulated control steps per second, so learning, not simulation, is the bottleneck, and
three seeds one after another triple it.

This module is the same algorithm (SAC with twin critics, target networks and automatic entropy
tuning, same network sizes and hyperparameters as SB3's defaults) written so that the per-call
overhead is paid once for all seeds:

* the networks of all seeds are one batched network (weights of shape [seeds, in, out]); the seeds
  share nothing, each has its own parameters, replay data and entropy coefficient;
* the replay buffers live on the GPU;
* critic, actor and entropy losses are back-propagated together and applied with one optimizer step
  (the actor's loss sees the critic's weights detached, so each loss still only moves its own network).

``train.py`` keeps an SB3 trainer for the same environments, used for a cross-check on task a.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


class BatchedMLP(nn.Module):
    """``n`` independent MLPs evaluated together: [n, batch, in] -> [n, batch, out].  ReLU between layers."""

    def __init__(self, n: int, sizes: list[int]):
        super().__init__()
        self.n, self.sizes = n, list(sizes)
        self.weights, self.biases = nn.ParameterList(), nn.ParameterList()
        for i, o in zip(sizes[:-1], sizes[1:]):
            bound = 1.0 / math.sqrt(i)                       # the default of torch.nn.Linear
            self.weights.append(nn.Parameter(torch.empty(n, i, o).uniform_(-bound, bound)))
            self.biases.append(nn.Parameter(torch.empty(n, 1, o).uniform_(-bound, bound)))

    def forward(self, x: torch.Tensor, detach: bool = False) -> torch.Tensor:
        last = len(self.weights) - 1
        for k, (w, b) in enumerate(zip(self.weights, self.biases)):
            x = torch.baddbmm(b.detach() if detach else b, x, w.detach() if detach else w)
            if k < last:
                x = torch.relu(x)
        return x


class BatchedSAC:
    """SAC for ``seeds`` independent agents on observations of size ``n_obs`` and actions in [-1, 1]^n_act."""

    def __init__(self, seeds: int, n_obs: int, n_act: int, hidden=(256, 256), lr: float = 3e-4, gamma: float = 0.99,
                 tau: float = 0.005, batch_size: int = 256, buffer_size: int = 500_000, device: str = "cuda", seed: int = 0):
        self.S, self.n_obs, self.n_act = seeds, n_obs, n_act
        self.gamma, self.tau, self.batch_size, self.capacity = gamma, tau, batch_size, buffer_size
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.gen = torch.Generator(device=self.device).manual_seed(seed + 1)
        h = list(hidden)
        self.actor = BatchedMLP(seeds, [n_obs, *h, 2 * n_act]).to(self.device)
        self.critic = BatchedMLP(2 * seeds, [n_obs + n_act, *h, 1]).to(self.device)        # two critics per seed
        self.target = BatchedMLP(2 * seeds, [n_obs + n_act, *h, 1]).to(self.device)
        self.target.load_state_dict(self.critic.state_dict())
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.zeros(seeds, device=self.device))             # entropy coefficient starts at 1
        self.target_entropy = -float(n_act)
        params = [*self.actor.parameters(), *self.critic.parameters(), self.log_alpha]
        self.opt = torch.optim.Adam(params, lr=lr, fused=self.device.type == "cuda")
        # replay, one ring per seed
        z = lambda *shape: torch.zeros(seeds, buffer_size, *shape, device=self.device)
        self.b_obs, self.b_next, self.b_act, self.b_rew, self.b_done = z(n_obs), z(n_obs), z(n_act), z(), z()
        self.pos, self.size, self.updates = 0, 0, 0
        self._rows = torch.arange(seeds, device=self.device)[:, None]

    # ------------------------------------------------------------------ acting
    def _pi(self, obs: torch.Tensor, detach: bool = False):
        """Sampled action and its log-probability for [S, B, n_obs]."""
        out = self.actor(obs, detach)
        mean, log_std = out[..., :self.n_act], out[..., self.n_act:].clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        u = mean + std * torch.randn(mean.shape, device=self.device, generator=self.gen)
        a = torch.tanh(u)
        logp = (-0.5 * ((u - mean) / std) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2.0 * (math.log(2.0) - u - torch.nn.functional.softplus(-2.0 * u))).sum(-1)     # tanh correction
        return a, logp

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Actions for observations [S, n_per_seed, n_obs]."""
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        if deterministic:
            return torch.tanh(self.actor(o)[..., :self.n_act]).cpu().numpy()
        return self._pi(o)[0].cpu().numpy()

    # ------------------------------------------------------------------ data
    def add(self, obs, next_obs, act, rew, done) -> None:
        """Store one transition per environment: arrays [S, n_per_seed, ...]; ``done`` = really ended (not timed out)."""
        n = obs.shape[1]
        idx = (self.pos + torch.arange(n, device=self.device)) % self.capacity
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.device)
        self.b_obs[:, idx], self.b_next[:, idx], self.b_act[:, idx] = t(obs), t(next_obs), t(act)
        self.b_rew[:, idx], self.b_done[:, idx] = t(rew), t(done)
        self.pos = (self.pos + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    # ------------------------------------------------------------------ learning
    def _q(self, net: BatchedMLP, obs: torch.Tensor, act: torch.Tensor, detach: bool = False) -> torch.Tensor:
        """Both critics of every seed: [S, 2, B]."""
        x = torch.cat([obs, act], dim=-1).repeat_interleave(2, dim=0)
        return net(x, detach).view(self.S, 2, -1)

    def update(self) -> dict:
        S, B = self.S, self.batch_size
        idx = torch.randint(0, self.size, (S, B), device=self.device, generator=self.gen)
        obs, nxt, act = self.b_obs[self._rows, idx], self.b_next[self._rows, idx], self.b_act[self._rows, idx]
        rew, done = self.b_rew[self._rows, idx], self.b_done[self._rows, idx]
        alpha = self.log_alpha.detach().exp()[:, None]
        with torch.no_grad():
            a2, logp2 = self._pi(nxt)
            q_next = self._q(self.target, nxt, a2).min(dim=1).values - alpha * logp2
            y = rew + self.gamma * (1.0 - done) * q_next
        q = self._q(self.critic, obs, act)
        critic_loss = 0.5 * ((q - y[:, None, :]) ** 2).mean(dim=2).sum(dim=1)              # per seed, as in SB3 (0.5 * sum of two MSEs)
        a_pi, logp = self._pi(obs)
        q_pi = self._q(self.critic, obs, a_pi, detach=True).min(dim=1).values             # critic weights fixed for the actor's loss
        actor_loss = (alpha * logp - q_pi).mean(dim=1)
        alpha_loss = -(self.log_alpha[:, None] * (logp.detach() + self.target_entropy)).mean(dim=1)
        self.opt.zero_grad(set_to_none=True)
        (critic_loss.sum() + actor_loss.sum() + alpha_loss.sum()).backward()              # seeds share no parameters: sums keep them apart
        self.opt.step()
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target.parameters()):
                tp.lerp_(p, self.tau)
        self.updates += 1
        return dict(critic_loss=critic_loss.detach(), actor_loss=actor_loss.detach(), alpha=alpha[:, 0])

    # ------------------------------------------------------------------ in and out
    def policy_layers(self, s: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """The deterministic policy of seed ``s`` as plain arrays, for ``evaluate.NumpyPolicy``."""
        ws = [w[s].detach().cpu().numpy().T for w in self.actor.weights]
        bs = [b[s, 0].detach().cpu().numpy() for b in self.actor.biases]
        ws[-1], bs[-1] = ws[-1][:self.n_act], bs[-1][:self.n_act]                         # mean head only
        return list(zip(ws, bs))

    def state(self) -> dict:
        return dict(actor=self.actor.state_dict(), critic=self.critic.state_dict(), target=self.target.state_dict(),
                    log_alpha=self.log_alpha.detach().clone(), opt=self.opt.state_dict(), updates=self.updates,
                    shape=dict(seeds=self.S, n_obs=self.n_obs, n_act=self.n_act, hidden=self.actor.sizes[1:-1]))

    def load_state(self, state: dict, optimizer: bool = True) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target.load_state_dict(state["target"])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"].to(self.device))
        if optimizer:
            self.opt.load_state_dict(state["opt"])
