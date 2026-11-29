# RX-7 FD3S in MuJoCo

A three-stage project. Each stage lives in its own directory and is a member of one
[uv](https://docs.astral.sh/uv/) workspace.

| Stage | Directory | Status |
|---|---|---|
| 1. The 13B-REW twin-rotor Wankel engine, simulated and visualised | [stage1_engine/](stage1_engine/) | done |
| 2. That engine in a full RX-7 vehicle simulation | `stage2_vehicle/` | not started |
| 3. An RL agent that drifts the car | `stage3_drift/` | not started |

## Setup

```bash
uv sync                                    # Python 3.12, MuJoCo 4, and the stage packages
uv run scripts/mujoco_smoke_test.py        # checks that MuJoCo works
```

Start with [stage1_engine/README.md](stage1_engine/README.md).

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
```

Later stages get the same shape and import `rx7_engine` from stage 1.
