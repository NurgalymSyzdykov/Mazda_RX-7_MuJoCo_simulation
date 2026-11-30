"""Copy the best seed's policy of every finished task to ``outputs/policies/`` with a short description.

    uv run python stage3_rl/scripts/export_policies.py

A policy file holds the weights of the deterministic actor as plain arrays (``evaluate.NumpyPolicy``):
observation in, tanh(mean action) out.  ``policies.json`` says which seed and checkpoint each one is and
what it scored.
"""

from __future__ import annotations

import json
import shutil

from rx7_rl import envs
from rx7_rl.factory import OUTPUTS

TASKS = ("a_circle", "b_random", "c_goal", "d_eight")


def main() -> None:
    out = OUTPUTS / "policies"
    out.mkdir(parents=True, exist_ok=True)
    cards = {}
    for task in TASKS:
        e = OUTPUTS / "data" / f"eval_{task}.json"
        if not e.exists():
            continue
        ev = json.loads(e.read_text())
        seed = ev["best_seed"]
        shutil.copyfile(OUTPUTS / "runs" / task / seed / "best_policy.npz", out / f"{task}.npz")
        first = next(iter(ev["conditions"][seed]))
        held = {c: {k: round(v[k], 3) for k in ("success_rate", "drift_time", "slip_mean", "line_mean")} for c, v in ev["conditions"][seed].items()}
        cards[task] = dict(file=f"{task}.npz", seed=seed, chosen_by="validation during training (success, then time drifting)",
                           checkpoint_steps_per_seed=ev["validation"][seed]["steps"], validation=ev["validation"][seed],
                           observations=len(envs.STAGE2_OBSERVATIONS) if task == "a_circle" else len(envs.OBSERVATIONS),
                           environment="rx7_vehicle.env.DriftCircleEnv" if task == "a_circle" else "rx7_rl.envs.DriftEnv, see configs/" + task + ".toml",
                           held_out=held, in_distribution_condition=first)
    (out / "policies.json").write_text(json.dumps(cards, indent=1))
    print("exported", ", ".join(cards))


if __name__ == "__main__":
    main()
