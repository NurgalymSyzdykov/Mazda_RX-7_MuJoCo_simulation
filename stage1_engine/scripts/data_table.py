"""Print every model input with its provenance as Markdown tables (pasted into the README).

    uv run stage1_engine/scripts/data_table.py
"""

from dataclasses import fields

from rx7_engine import thermo as th
from rx7_engine.specs import EngineSpec, provenance_table


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


if __name__ == "__main__":
    print("| Field | Value (SI) | Kind | Source or note |\n|---|---|---|---|")
    for name, value, kind, note in provenance_table(EngineSpec()):
        print(f"| `{name}` | {fmt(value)} | {kind} | {note} |")
    print("\n| Field | Value (SI) | Kind | Source or note |\n|---|---|---|---|")
    p = th.ThermoParams()
    for f in fields(p):
        kind = th.provenance(f.name)
        note = th.THERMO_SOURCES.get(f.name, "")
        print(f"| `{f.name}` | {fmt(getattr(p, f.name))} | {kind} | {note} |")
