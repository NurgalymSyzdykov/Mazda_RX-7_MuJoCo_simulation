"""Mazda 13B-REW twin-rotor Wankel engine: geometry, MJCF, thermodynamics, demos."""

import os

# Offscreen rendering backend.  EGL works headless on a GPU; override with MUJOCO_GL=osmesa or glfw.
# Has to be set before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")
