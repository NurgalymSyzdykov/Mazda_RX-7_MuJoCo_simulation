"""Print the results of stage 3 as Markdown tables, for the README.

    uv run python stage3_rl/scripts/report_tables.py [task ...]
"""

from __future__ import annotations

import json
import sys

from rx7_rl.factory import OUTPUTS

DATA, RUNS = OUTPUTS / "data", OUTPUTS / "runs"
TASKS = ("a_circle", "b_random", "c_goal", "d_eight")


def load(task: str):
    e, s = DATA / f"eval_{task}.json", RUNS / task / "summary.json"
    return (json.loads(e.read_text()) if e.exists() else None, json.loads(s.read_text()) if s.exists() else None)


def pct(x: float) -> str:
    return f"{100 * x:.0f}"


def conditions_table(e: dict) -> None:
    seeds = [k for k in e["conditions"] if k.startswith("seed")]
    eight = e["task"].startswith("d_")
    print("| Condition | Success, %: mean (each seed) | Time drifting, % | Slip angle, deg: mean ± spread within an episode | "
          "Line error, m: mean / largest | Speed, km/h |" + (" Direction changes completed / reached |" if eight else "")
          + " Scripted controller: success, % / drifting, % |")
    print("|---|---|---|---|---|---|---|" + ("---|" if eight else ""))
    for c, row in e["conditions_across_seeds"].items():
        per = e["conditions"]
        each = ", ".join(pct(per[s][c]["success_rate"]) for s in seeds)
        sc = per["scripted"][c]
        extra = f" {row['changes_completed']['mean']:.2f} / {row['switches']['mean']:.2f} |" if eight else ""
        print(f"| {c} | **{pct(row['success_rate']['mean'])}** ({each}) | {pct(row['drift_time']['mean'])} | "
              f"{row['slip_mean']['mean']:.1f} ± {row['slip_spread']['mean']:.1f} | {row['line_mean']['mean']:.2f} / {row['line_max']['mean']:.2f} | "
              f"{row['speed_kmh']['mean']:.0f} |{extra} {pct(sc['success_rate'])} / {pct(sc['drift_time'])} |")


def seed_table(e: dict, condition: str) -> None:
    seeds = [k for k in e["conditions"] if k.startswith("seed")]
    print(f"\nSeed by seed, {condition}:\n")
    print("| Seed | Success, % | Time drifting, % | Slip angle, deg | Line error, m | Ended early (spun / left the line / stalled) |")
    print("|---|---|---|---|---|---|")
    for s in [*seeds, "scripted"]:
        r = e["conditions"][s][condition]
        print(f"| {s.replace('seed', '') if s != 'scripted' else 'scripted controller'} | {pct(r['success_rate'])} | {pct(r['drift_time'])} | "
              f"{r['slip_mean']:.1f} | {r['line_mean']:.2f} | {r['ended']['spun']} / {r['ended']['lost']} / {r['ended']['stalled']} |")


def sweep_table(e: dict) -> None:
    best = e["best_seed"]
    names = list(e["sweep"][best])
    print(f"\nSuccess against grip, % ({best} and the scripted controller):\n")
    print("| Grip | " + " | ".join(n.split()[1] for n in names) + " |")
    print("|---|" + "---|" * len(names))
    for who, label in ((best, "RL agent"), ("scripted", "Scripted")):
        print(f"| {label} | " + " | ".join(pct(e["sweep"][who][n]["success_rate"]) for n in names) + " |")
    print("| RL agent, time drifting | " + " | ".join(pct(e["sweep"][best][n]["drift_time"]) for n in names) + " |")
    print("| Scripted, time drifting | " + " | ".join(pct(e["sweep"]["scripted"][n]["drift_time"]) for n in names) + " |")


def grid_table(e: dict) -> None:
    ax = e["grid_axes"]
    for title, f in (("Success, % (mean of seeds; lowest seed)", lambda c: f"{pct(c['success_rate']['mean'])} ({pct(c['success_rate']['min'])})"),
                     ("Time drifting, %", lambda c: pct(c["drift_time"]["mean"])),
                     ("Slip angle off target, deg", lambda c: f"{c['slip_abs_error']['mean']:.1f}"),
                     ("Line error, m", lambda c: f"{c['line_mean']['mean']:.2f}")):
        print(f"\n{title}:\n\n| Target slip \\ radius | " + " | ".join(f"{r:.0f} m" for r in ax["radius"]) + " |")
        print("|---|" + "---|" * len(ax["radius"]))
        for b in ax["slip_deg"]:
            print(f"| {b:.0f}° | " + " | ".join(f(e["grid_across_seeds"][f"R{r:.0f} slip{b:.0f}"]) for r in ax["radius"]) + " |")
    print("\nScripted controller, success % / time drifting %:\n\n| Target slip \\ radius | " + " | ".join(f"{r:.0f} m" for r in ax["radius"]) + " |")
    print("|---|" + "---|" * len(ax["radius"]))
    for b in ax["slip_deg"]:
        cells = (e["grid"]["scripted"][f"R{r:.0f} slip{b:.0f}"] for r in ax["radius"])
        print(f"| {b:.0f}° | " + " | ".join(f"{pct(c['success_rate'])} / {pct(c['drift_time'])}" for c in cells) + " |")


def training_table() -> None:
    print("| Task | Starts from | Steps per seed | Steps, all seeds | Gradient updates (each updates all three seeds) | Wall-clock, three seeds "
          "together | Steps/s while training | Least free memory on the machine |")
    print("|---|---|---|---|---|---|---|---|")
    for t in TASKS:
        _, s = load(t)
        if s:
            print(f"| {t} | {s['init_from'] or 'scratch'} | {s['steps_per_seed']:,} | {s['total_steps']:,} | {s['updates']:,} | "
                  f"{s['wall_clock_s'] / 60:.0f} min | {s['steps_per_s']:.0f} | {s['lowest_free_memory_mb'] / 1024:.1f} GB |")


def main() -> None:
    tasks = sys.argv[1:] or TASKS
    training_table()
    for t in tasks:
        e, _ = load(t)
        if not e:
            continue
        print(f"\n## {t} (best seed by validation: {e['best_seed']}, {e['episodes']} held-out episodes per condition)\n")
        if "conditions" in e:
            conditions_table(e)
            seed_table(e, next(iter(e["conditions_across_seeds"])))
        if "sweep" in e:
            sweep_table(e)
        if "grid" in e:
            grid_table(e)


if __name__ == "__main__":
    main()
