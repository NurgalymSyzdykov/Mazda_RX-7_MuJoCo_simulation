"""Generate the part meshes and the three MJCF models into assets/.

    uv run stage1_engine/scripts/build_assets.py

    engine_13b_rew.xml           the model used for dynamics and most renders
    engine_13b_rew_cut.xml       a quarter of every housing removed (cutaway renders)
    engine_13b_rew_exploded.xml  extra slide joints along the shaft (exploded-view animation only)

To look at a model interactively:  uv run python -m mujoco.viewer --mjcf=<path>
"""

import mujoco

from rx7_engine import mjcf
from rx7_engine.specs import EngineSpec

if __name__ == "__main__":
    spec = EngineSpec()
    for name, path in mjcf.build_all(spec).items():
        m = mujoco.MjModel.from_xml_path(str(path))
        print(f"{path}: {m.nbody} bodies, {m.njnt} joints, {m.ngeom} geoms, {m.nmesh} meshes, "
              f"{m.nmeshface} triangles")
    ra = mjcf.rotating_assembly(spec)
    print(f"\nrotating assembly: {ra.mass:.2f} kg, Izz {ra.izz:.4f} kg m^2")
    for name, m, z0, z1, r in ra.parts:
        print(f"  {name:20s} {m:5.2f} kg   z {z0 * 1e3:7.1f} .. {z1 * 1e3:6.1f} mm   r {r * 1e3:5.1f} mm")
    izz, _ = mjcf.rotor_inertia(spec)
    print(f"rotor: {spec.rotor_mass:.3f} kg, Izz {izz:.4f} kg m^2")
    print(f"inertia of the whole mechanism reflected to the shaft: {mjcf.effective_inertia(spec):.4f} kg m^2")
