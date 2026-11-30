"""One recorded episode per task (and the scripted controller on the same car), for the trace plot.

    uv run python stage3_rl/scripts/make_traces.py

Writes ``outputs/data/traces.npz``.  Uses the best seed of each task and held-out seed 1000000.
"""

from __future__ import annotations

import json

import numpy as np

from rx7_rl import evaluate as ev
from rx7_rl.envs import NOMINAL_CAR, DriftEnv
from rx7_rl.factory import OUTPUTS, env_kwargs, load_config

GOAL_SCHEDULE = [(10.0, 22.0, 22.0), (20.0, 11.0, 38.0)]       # (time, radius, slip): after a start at 15 m / 30 deg


def best_policy(task: str):
    e = OUTPUTS / "data" / f"eval_{task}.json"
    runs = OUTPUTS / "runs" / task
    if e.exists():
        seed = json.loads(e.read_text())["best_seed"]
    else:
        scores = {d.name: json.loads((d / "best.json").read_text()) for d in runs.glob("seed*") if (d / "best.json").exists()}
        if not scores:
            return None
        seed = max(scores, key=lambda k: (scores[k]["eval_success"], scores[k]["eval_drift_time"]))
    return ev.NumpyPolicy.load(runs / seed / "best_policy.npz")


def episode(kwargs: dict, policy, force: dict, goals=None, scripted: bool = True) -> dict:
    env = DriftEnv(**kwargs)
    out = {}
    for who, pol in (("agent", policy), ("scripted", "scripted")):
        if who == "scripted" and not scripted:
            continue
        env.force(**force)
        out[who] = ev.rollout(env, pol, ev.EVAL_SEED0, trace=True, goals=list(goals) if goals else None)["trace"]
    env.close()
    return out


def main() -> None:
    nominal = dict(NOMINAL_CAR)
    traces = {}
    if (p := best_policy("a_circle")) is not None:
        traces["a_circle"] = episode(dict(task="circle", randomization="stage2", extended=False), p, dict(car=nominal, direction=1))
    if (p := best_policy("b_random")) is not None:
        traces["b_random low grip"] = episode(env_kwargs(load_config("b_random")), p, dict(car={**nominal, "grip": 0.8}, direction=1))
    if (p := best_policy("c_goal")) is not None:
        traces["c_goal goal change"] = episode(env_kwargs(load_config("c_goal")), p, dict(car=nominal, direction=1, goal=(15.0, 30.0)),
                                               goals=GOAL_SCHEDULE)
    if (p := best_policy("d_eight")) is not None:
        traces["d_eight"] = episode(env_kwargs(load_config("d_eight")), p, dict(car=nominal))
    (OUTPUTS / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTPUTS / "data" / "traces.npz", **{k: np.array(v, dtype=object) for k, v in traces.items()})
    for k, v in traces.items():
        print(k, {who: f"{len(t['t']) * 0.05:.0f} s" for who, t in v.items()})


if __name__ == "__main__":
    main()
