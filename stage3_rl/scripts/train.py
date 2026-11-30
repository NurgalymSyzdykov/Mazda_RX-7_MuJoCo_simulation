"""Train one task, all seeds together.

    uv run python stage3_rl/scripts/train.py a_circle                          # seeds 0 1 2
    uv run python stage3_rl/scripts/train.py c_goal --init-from b_random        # continue from that task's best networks, seed by seed
    uv run python stage3_rl/scripts/train.py a_circle --sb3 --seeds 0           # the same task with Stable-Baselines3's SAC, one seed

Configurations are in ``stage3_rl/configs/``; results go to ``stage3_rl/outputs/runs/<task>/``.
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=None, help="environment steps per seed (overrides the configuration)")
    ap.add_argument("--init-from", default=None, help="finished task to continue from")
    ap.add_argument("--tag", default=None, help="write to outputs/runs/<task>_<tag>/ (trial runs)")
    ap.add_argument("--sb3", action="store_true", help="use Stable-Baselines3's SAC (one seed after another)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override training settings, e.g. updates_per_step=1")
    args = ap.parse_args()
    extra = {k: json.loads(v) for k, v in (kv.split("=", 1) for kv in args.set)}
    if args.sb3:
        from rx7_rl.factory import load_config
        from rx7_rl.train import train as train_sb3

        cfg = load_config(args.config)
        cfg["name"] += "_" + (args.tag or "sb3")
        sb3_keys = ("n_envs", "gradient_steps", "batch_size", "buffer_size", "learning_starts", "learning_rate", "gamma", "tau",
                    "net_arch", "eval_every", "eval_episodes", "checkpoint_every", "device", "min_free_mb")
        cfg["train"] = {k: v for k, v in cfg.get("train", {}).items() if k in sb3_keys}
        for seed in args.seeds:
            s = train_sb3(cfg, seed=seed, total_steps=args.steps, **extra)
            print(json.dumps({k: s[k] for k in ("task", "seed", "total_steps", "updates", "wall_clock_s", "steps_per_s", "best_validation")}))
        return
    from rx7_rl.trainer import train

    s = train(args.config, seeds=args.seeds, init_from=args.init_from, total_steps=args.steps, tag=args.tag, **extra)
    print(json.dumps({k: s[k] for k in ("task", "seeds", "steps_per_seed", "total_steps", "updates", "wall_clock_s", "steps_per_s",
                                        "updates_per_s", "peak_memory_mb", "lowest_free_memory_mb", "best_validation")}))


if __name__ == "__main__":
    main()
