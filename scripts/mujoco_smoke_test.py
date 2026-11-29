"""Minimal MuJoCo smoke test: a ball dropped onto a plane.

    uv run scripts/mujoco_smoke_test.py            # headless, prints the ball height
    uv run scripts/mujoco_smoke_test.py --view     # opens the interactive viewer
"""

import sys
import time

import mujoco
import mujoco.viewer

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3"/>
    <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="sphere" size="0.1" rgba="0.2 0.4 0.9 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    if "--view" in sys.argv:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                start = time.time()
                mujoco.mj_step(model, data)
                viewer.sync()
                time.sleep(max(0.0, model.opt.timestep - (time.time() - start)))
        return

    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    print(f"mujoco {mujoco.__version__}: ball z after 1 s = {data.qpos[2]:.3f} m")


if __name__ == "__main__":
    main()
