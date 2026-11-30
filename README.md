# RX-7 FD3S in MuJoCo

A three-stage project. Each stage lives in its own directory and is a member of one
[uv](https://docs.astral.sh/uv/) workspace.

| Stage | Directory | Status |
|---|---|---|
| 1. The 13B-REW twin-rotor Wankel engine, simulated and visualised | [stage1_engine/](stage1_engine/) | done |
| 2. That engine in a full RX-7 vehicle simulation | [stage2_vehicle/](stage2_vehicle/) | done |
| 3. RL agents that drift the car | [stage3_rl/](stage3_rl/) | done |

## Setup

```bash
uv sync                                    # Python 3.12, MuJoCo 4, and the stage packages
uv run scripts/mujoco_smoke_test.py        # checks that MuJoCo works
```

Then read [stage1_engine/README.md](stage1_engine/README.md), [stage2_vehicle/README.md](stage2_vehicle/README.md) and
[stage3_rl/README.md](stage3_rl/README.md).
`uv run pytest` runs the tests of all three stages.

## Layout

```
pyproject.toml          workspace root
scripts/                project-wide helpers
stage1_engine/
  src/rx7_engine/       the Python package
  scripts/              build, check, plot and render entry points
  assets/               generated meshes and MJCF models
  outputs/              videos, plots, data
  tests/
stage2_vehicle/
  src/rx7_vehicle/      the car: turbos, driveline, chassis, tyres, drivers, drift environment
  scripts/, assets/, outputs/, tests/     as in stage 1
stage3_rl/
  src/rx7_rl/           drift environments, SAC training, evaluation
  configs/              one file per task
  scripts/, outputs/, tests/              outputs holds the trained policies, results, plots and videos
```

Stage 2 imports `rx7_engine` from stage 1 and uses its torque map; stage 3 imports the car and the
drift environment from stage 2.

## Third-party material

The RX-7 body drawn in stage 2 is based on
["2002 Mazda RX-7 Spirit-R"](https://sketchfab.com/3d-models/2002-mazda-rx-7-spirit-r-277e2569280d4c9fa3bc3a85bbc627f1)
by [OUTPISTON](https://sketchfab.com/outpiston), in the version prepared for the
[rx7sim](https://www.aaroncendan.me/rx7sim) project, licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The model, the meshes converted
from it (`stage2_vehicle/assets/rx7_body/`) and the videos that show it
(`stage2_vehicle/outputs/videos_body_model/`, `stage3_rl/outputs/videos/`) are shared under that licence: credit, no commercial
use, same licence for anything made from them. Each directory has a `LICENSE.md` with the details.
