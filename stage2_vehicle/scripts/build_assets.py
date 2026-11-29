"""Write the car's MuJoCo model and its suspension hard points to ``assets/``.

    uv run python stage2_vehicle/scripts/build_assets.py

``assets/rx7_fd3s.xml`` is the model the simulation builds in memory, with the procedural body
so that the file stands on its own (open it with ``python -m mujoco.viewer``).  On its own it
is a rolling chassis with no tyre forces: tyres, engine, driveline, brakes and aero are applied
by ``rx7_vehicle.vehicle.Vehicle``.  ``assets/hard_points.json`` lists the suspension points.
"""

from __future__ import annotations

import json

import rx7_vehicle  # noqa: F401
from rx7_vehicle import mjcf
from rx7_vehicle import suspension as su
from rx7_vehicle.vehicle import Vehicle


def main() -> None:
    mjcf.ASSETS.mkdir(parents=True, exist_ok=True)
    car = Vehicle(opts=mjcf.BuildOptions(body="procedural", offscreen=(1280, 720)))
    (mjcf.ASSETS / "rx7_fd3s.xml").write_text(car.xml(car.spring_refs, car.opts))
    pts = su.corner_points(car.spec)
    doc = {"frame": "x forward, y left, z up; origin on the ground under the middle of the wheelbase; metres; design ride height",
           "status": "estimates (Mazda does not publish them); see the README",
           "corners": {c: {k: [round(v, 4) for v in getattr(p, k)] for k in su.POINT_NAMES} for c, p in pts.items()}}
    (mjcf.ASSETS / "hard_points.json").write_text(json.dumps(doc, indent=1))
    m = car.model
    print(f"wrote {mjcf.ASSETS / 'rx7_fd3s.xml'}: {m.nbody} bodies, {m.nv} degrees of freedom, {m.ntendon} tendons, "
          f"{m.neq} equality constraints, total mass {car.total_mass():.1f} kg")
    print(f"wrote {mjcf.ASSETS / 'hard_points.json'}")


if __name__ == "__main__":
    main()
