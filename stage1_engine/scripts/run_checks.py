"""Run the acceptance checks and write outputs/data/acceptance.json.

    uv run stage1_engine/scripts/run_checks.py
"""

import json
from pathlib import Path

from rx7_engine import checks, mjcf
from rx7_engine.engine import Engine
from rx7_engine.specs import EngineSpec

OUT = Path(__file__).resolve().parents[1] / "outputs" / "data"


def main():
    spec = EngineSpec()
    engine = Engine(xml=mjcf.build_engine(spec))
    res = {"geometry": checks.geometry_checks(spec)}
    print("geometry"); [print(f"  {k}: {v}") for k, v in res["geometry"].items()]
    res["mechanism"] = checks.mechanism_checks(engine)
    print("mechanism (5000 rpm, full throttle, 0.69 bar)"); [print(f"  {k}: {v}") for k, v in res["mechanism"].items()]
    res["performance"] = checks.performance_checks(engine)
    print("performance (MuJoCo brake vs cycle solver)")
    for p in res["performance"]:
        print("  %5.0f rpm thr %.2f boost %.2f bar: %6.1f Nm %6.1f kW   (cycle solver %6.1f Nm)" % (
            p["rpm"], p["throttle"], p["boost_bar"], p["torque_nm"], p["power_kw"], p["torque_cycle_solver_nm"]))
    res["speed"] = checks.speed_check(engine)
    print("speed"); [print(f"  {k}: {v}") for k, v in res["speed"].items()]
    res["inertia"] = dict(effective_at_shaft_kgm2=mjcf.effective_inertia(spec),
                          rotating_assembly_kgm2=mjcf.rotating_assembly(spec).izz,
                          rotor_izz_kgm2=mjcf.rotor_inertia(spec)[0])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "acceptance.json").write_text(json.dumps(res, indent=2))
    print("wrote", OUT / "acceptance.json")


if __name__ == "__main__":
    main()
