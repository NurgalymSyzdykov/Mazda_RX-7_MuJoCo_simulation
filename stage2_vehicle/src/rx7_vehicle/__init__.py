"""Mazda RX-7 (FD3S) vehicle simulation built around the stage-1 13B-REW engine."""

import os

# Offscreen rendering backend (same default as stage 1); must be set before mujoco is imported.
os.environ.setdefault("MUJOCO_GL", "egl")
