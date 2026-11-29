"""Print the results in ``outputs/data/checks.json`` and the data tables as Markdown, for the README.

    uv run python stage2_vehicle/scripts/report_tables.py [validation | sensitivity | data | all]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rx7_vehicle import powertrain as pt
from rx7_vehicle import published
from rx7_vehicle import turbo as tb
from rx7_vehicle.specs import CarSpec, provenance_table

DATA = Path(__file__).resolve().parents[1] / "outputs" / "data"

# (key in the results, label, unit, digits)
TESTS = [
    ("0-60 mph (1 ft rollout)", "0–60 mph, 1 ft rollout", "s", 2),
    ("0-60 mph", "0–60 mph, from rest", "s", 2),
    ("0-100 km/h", "0–100 km/h, from rest", "s", 2),
    ("0-100 mph", "0–100 mph, from rest", "s", 1),
    ("quarter_mile_s (1 ft rollout)", "Quarter mile, 1 ft rollout", "s", 2),
    ("quarter_mile_s", "Quarter mile, from rest", "s", 2),
    ("quarter_mile_kmh", "Quarter-mile trap speed", "km/h", 0),
    ("top_speed_kmh", "Top speed", "km/h", 0),
    ("brake_60_m", "Braking 60–0 mph", "m", 1),
    ("brake_65_m", "Braking 65–0 mph", "m", 1),
    ("brake_70_m", "Braking 70–0 mph", "m", 1),
    ("brake_80_m", "Braking 80–0 mph", "m", 1),
    ("skidpad_200ft_g", "Skidpad, 200 ft", "g", 2),
    ("skidpad_300ft_g", "Skidpad, 300 ft", "g", 2),
]


def validation(res: dict) -> None:
    cal, raw = res["road_tests"]["calibrated"], res["road_tests"]["uncalibrated"]
    print("| Test | Simulation | Before calibration | Published | Source |\n|---|---|---|---|---|")
    for key, label, unit, nd in TESTS:
        figs = published.figures(key)
        pub = "<br>".join(f"{f.value:.{nd}f}" for f in figs)
        src = "<br>".join(f.source + (f", {f.car}" if f.car != "R1" else "") + (f" ({f.note})" if f.note else "") for f in figs)
        print(f"| {label}, {unit} | **{cal[key]:.{nd}f}** | {raw[key]:.{nd}f} | {pub} | {src} |")
    for key, label in (("understeer_gradient_deg_per_g", "Understeer gradient at the road wheels, deg/g"),
                       ("understeer_gradient_handwheel_deg_per_g", "Understeer gradient at the steering wheel, deg/g"),
                       ("roll_gradient_deg_per_g", "Roll gradient, deg/g")):
        print(f"| {label} | **{cal[key]:.2f}** | {raw[key]:.2f} | not found | |")


def sensitivity(res: dict) -> None:
    rows = res.get("sensitivity", [])
    if not rows:
        print("(run run_checks.py without --quick first)")
        return
    base = rows[0]
    print("| One change from the car as shipped | Top speed, km/h | 0–100 km/h, s | Quarter mile | Trap speed, km/h |\n|---|---|---|---|---|")
    for r in rows:
        d = "" if r is base else f" ({r['top_speed_kmh'] - base['top_speed_kmh']:+.1f})"
        d2 = "" if r is base else f" ({r['quarter_mile_kmh'] - base['quarter_mile_kmh']:+.1f})"
        print(f"| {r['change']} | {r['top_speed_kmh']:.1f}{d} | {r['0-100 km/h']:.2f} | {r['quarter_mile_s']:.2f} s | "
              f"{r['quarter_mile_kmh']:.1f}{d2} |")


def _fmt(v) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, tuple):
        return ", ".join(_fmt(x) for x in v)
    return str(v)


def data() -> None:
    print("| Field | Value (SI) | Kind | Source or reasoning |\n|---|---|---|---|")
    for name, v, kind, note in provenance_table(CarSpec()):
        print(f"| `{name}` | {_fmt(v)} | {kind} | {note} |")
    print("\n| Engine field | Value | Kind |\n|---|---|---|")
    e = pt.EngineSpec()
    kinds = {"idle_rpm": "published", "rev_limit_rpm": "published", "clutch_disc_od": "published", "clutch_disc_id": "published",
             "rated_power": "published", "rated_rpm": "published", "rated_power_cap": "calibrated",
             "clutch_cover_mass": "derived", "clutch_disc_mass": "derived"}
    for f in e.__dataclass_fields__:
        print(f"| `{f}` | {_fmt(getattr(e, f))} | {kinds.get(f, 'estimate')} |")
    print("\n| Turbo field | Value | Kind |\n|---|---|---|")
    for name, v, kind in tb.describe(tb.TurboSpec()):
        print(f"| `{name}` | {_fmt(v)} | {kind} |")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = json.loads((DATA / "checks.json").read_text())
    if what in ("validation", "all"):
        validation(res)
        print()
    if what in ("sensitivity", "all"):
        sensitivity(res)
        print()
    if what in ("data", "all"):
        data()
