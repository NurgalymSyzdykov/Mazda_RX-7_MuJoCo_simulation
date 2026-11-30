"""Final evaluation of a trained task on held-out seeds, with the scripted controller alongside.

    uv run python stage3_rl/scripts/evaluate.py a_circle
    uv run python stage3_rl/scripts/evaluate.py b_random --episodes 50 --parts conditions sweep

Every seed's best policy (by the validation during training) and stage 2's ``DriftController`` drive
the same 50 episodes per condition (seeds 1000000..1000049, never used in training):

* ``conditions``  the training distribution (both directions separately where the direction is fixed per
                  episode), then one thing pushed out of or to the edge of it: grip 0.8x and 1.2x, 150 kg
                  more than the nominal car, the two corners of the turbo ranges
* ``sweep``       success against tyre grip from 0.7x to 1.3x, for the best seed and the scripted controller
* ``grid``        (goal task) radius x target slip angle

Results go to ``outputs/data/eval_<task>.json``; parts already there are kept unless ``--redo``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from rx7_rl import evaluate as ev
from rx7_rl.envs import NOMINAL_CAR
from rx7_rl.factory import OUTPUTS, env_kwargs, load_config

KEEP = ("seed", "success", "ended", "duration_s", "drift_time", "slip_mean", "slip_std", "line_mean", "line_max", "speed_kmh",
        "switches", "changes_completed", "reentry_s", "direction", "radius", "target_slip_deg")
GRID_RADII, GRID_SLIPS = (10.0, 15.0, 20.0, 25.0), (20.0, 30.0, 40.0)


def eval_env_kwargs(cfg: dict) -> dict:
    """The environment a task's policies are evaluated in: the training one."""
    if cfg["env"].get("kind") == "stage2":
        # stage 2's environment, through DriftEnv (identical, see tests) so that conditions can be imposed
        return dict(task="circle", radius=cfg["env"].get("radius", 15.0), slip_deg=cfg["env"].get("slip_deg", 30.0),
                    randomization="stage2", extended=False)
    return env_kwargs(cfg)


def conditions_for(cfg: dict) -> dict[str, dict]:
    task = cfg["env"].get("task", "circle")
    std = ev.standard_conditions()
    out: dict[str, dict] = {}
    if task == "circle":
        out["in-distribution, counter-clockwise"] = dict(direction=1)
        out["in-distribution, clockwise"] = dict(direction=-1)
    else:
        out["in-distribution"] = {}
    out.update({k: v for k, v in std.items() if k != "in-distribution"})
    return out


def grid_conditions() -> dict[str, dict]:
    return {f"R{r:.0f} slip{b:.0f}": dict(goal=(r, b)) for r in GRID_RADII for b in GRID_SLIPS}


def run(kwargs: dict, policy, conditions: dict, episodes: int, processes: int) -> dict:
    t = time.time()
    results = ev.evaluate(kwargs, policy, conditions, episodes=episodes, processes=processes)
    out = {}
    for name, s in ev.by_condition(results).items():
        s["per_episode"] = [{k: r[k] for k in KEEP} for r in results if r["condition"] == name]
        out[name] = s
    print(f"    {len(results)} episodes in {time.time() - t:.0f} s", flush=True)
    return out


def across_seeds(per_seed: list[dict]) -> dict:
    """Mean and spread (standard deviation and range) over seeds of each condition summary."""
    keys = ("success_rate", "drift_time", "slip_mean", "slip_spread", "slip_abs_error", "line_mean", "line_max", "speed_kmh",
            "changes_completed", "switches")
    out = {}
    for k in keys:
        v = np.array([s[k] for s in per_seed], dtype=float)
        out[k] = dict(mean=float(np.nanmean(v)), std=float(np.nanstd(v)), min=float(np.nanmin(v)), max=float(np.nanmax(v)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--processes", type=int, default=6)
    ap.add_argument("--parts", nargs="+", default=None, help="conditions, sweep, grid (default: what suits the task)")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.task)
    task = cfg["env"].get("task", "circle")
    parts = args.parts or (["conditions", "sweep"] if task == "circle" else ["conditions", "grid"] if task == "goal" else ["conditions"])
    runs = OUTPUTS / "runs" / cfg["name"]
    path = OUTPUTS / "data" / f"eval_{cfg['name']}.json"
    res = json.loads(path.read_text()) if path.exists() and not args.redo else {}
    kwargs = eval_env_kwargs(cfg)
    policies = {f"seed{k}": runs / f"seed{k}" / "best_policy.npz" for k in args.seeds}
    validation = {f"seed{k}": json.loads((runs / f"seed{k}" / "best.json").read_text()) for k in args.seeds}
    best = max(policies, key=lambda k: (validation[k]["eval_success"], validation[k]["eval_drift_time"], -validation[k]["eval_line_mean"]))
    res.update(task=cfg["name"], episodes=args.episodes, seed0=ev.EVAL_SEED0, best_seed=best,
               validation={k: {f: v[f] for f in ("steps", "eval_success", "eval_drift_time", "eval_slip_mean", "eval_line_mean")}
                           for k, v in validation.items()}, env=json.loads(json.dumps(kwargs, default=str)))
    save = lambda: path.write_text(json.dumps(res, indent=1))

    if "conditions" in parts:
        conds = conditions_for(cfg)
        table = res.setdefault("conditions", {})
        for who, policy in [*policies.items(), ("scripted", "scripted")]:
            if who in table:
                continue
            print(f"  conditions: {who}", flush=True)
            table[who] = run(kwargs, policy, conds, args.episodes, args.processes)
            save()
        res["conditions_across_seeds"] = {c: across_seeds([table[k][c] for k in policies]) for c in conds}
    if "sweep" in parts:
        sweep = res.setdefault("sweep", {})
        # everything but grip at its nominal value, so that the curve shows grip alone
        fixed = {k: v for k, v in NOMINAL_CAR.items() if k != "grip"}
        conds = {name: dict(car={**fixed, **c["car"]}) for name, c in ev.grip_sweep().items()}
        for who, policy in ((best, policies[best]), ("scripted", "scripted")):
            if who in sweep:
                continue
            print(f"  grip sweep: {who}", flush=True)
            sweep[who] = run(kwargs, policy, conds, args.episodes, args.processes)
            save()
    if "grid" in parts:
        grid = res.setdefault("grid", {})
        conds = grid_conditions()
        for who, policy in [*policies.items(), ("scripted", "scripted")]:
            if who in grid:
                continue
            print(f"  goal grid: {who}", flush=True)
            grid[who] = run(kwargs, policy, conds, max(args.episodes // 2, 10), args.processes)
            save()
        res["grid_across_seeds"] = {c: across_seeds([grid[k][c] for k in policies]) for c in conds}
        res["grid_axes"] = dict(radius=GRID_RADII, slip_deg=GRID_SLIPS, episodes_per_cell=max(args.episodes // 2, 10))
    save()

    print(f"\n{cfg['name']}: best seed by validation: {best}")
    for c, row in res.get("conditions_across_seeds", {}).items():
        sc = res["conditions"]["scripted"][c]
        print(f"  {c:38s} success {100 * row['success_rate']['mean']:5.1f} % (seeds {100 * row['success_rate']['min']:.0f}-"
              f"{100 * row['success_rate']['max']:.0f}), drifting {row['drift_time']['mean']:.2f}, slip {row['slip_mean']['mean']:.1f}, line "
              f"{row['line_mean']['mean']:.2f} m | scripted: success {100 * sc['success_rate']:.0f} %, drifting {sc['drift_time']:.2f}")


if __name__ == "__main__":
    main()
