"""Video: the scripted drift round a 15 m circle, 30 s.

    uv run python stage2_vehicle/scripts/render_drift.py [--width 1920 --height 1080]

Writes ``c_drift.mp4`` and a still to ``outputs/videos`` (placeholder body) or ``outputs/videos_body_model``.  No learning anywhere: ``drivers.DriftController``.
"""

from __future__ import annotations

import argparse
import math

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is imported)
from PIL import Image
from rx7_vehicle import drivers as dr
from rx7_vehicle import mjcf, viz
from rx7_vehicle.env import circle_markers
from rx7_vehicle.vehicle import Vehicle

FPS, SUB = 50, 2
RADIUS = 15.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--body", choices=("auto", "mesh", "procedural"), default="auto",
                    help="auto = the converted body model if it is there, else the placeholder")
    ap.add_argument("--seconds", type=float, default=30.0)
    args = ap.parse_args()

    world = viz.painted_circle(RADIUS, (0.0, RADIUS)) + "\n    " + circle_markers(RADIUS, 1, n=20, width=5.0)
    car = Vehicle(opts=mjcf.BuildOptions(body=args.body, extra_world=world, offscreen=(args.width, args.height), show_suspension=False),
                  declutch_on_handbrake=True)
    sp = car.spec
    ctrl = dr.DriftController(RADIUS, car.steer_for_angle, (1.0 - sp.front_weight_frac) * sp.wheelbase, 1)
    rend = viz.CarRenderer(car, args.width, args.height, marks=True)
    cam = viz.CarCamera(distance=8.5, elevation=-22.0, azimuth_offset=-50.0, follow=1.6)
    out = viz.video_dir(args.body)
    out.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / (FPS * SUB)
    car.hold_gear(2)
    car.reset(speed=10.0, gear=2)
    still = int(FPS * 12.0)
    with viz.VideoWriter(out / "c_drift.mp4", args.width, args.height, fps=FPS) as vw:
        for k in range(int(FPS * args.seconds)):
            for _ in range(SUB):
                u = ctrl(car.telemetry())
                car.step(u, dt)
                rend.marks.update()
            tel = car.telemetry()
            e, _ = ctrl.errors(tel)
            c = viz.Canvas(rend.render(cam.update(tel, 1.0 / FPS)))
            viz.header(c, "Mazda RX-7 (FD3S): scripted drift on a 15 m circle",
                       "Hand-written controller: steering holds the front tyres' slip, throttle holds the slip angle")
            lock = "opposite lock" if u.steer < 0 else "into the turn"
            extra = [("slip angle", f"{math.degrees(-tel['beta']):.0f}°"), ("off the line", f"{e:+.2f} m"),
                     ("steering", f"{abs(u.steer) * 100:.0f} % {lock}"), ("time", f"{tel['t']:.1f} s")]
            viz.gauges(c, tel, extra=extra)
            frame = c.array()
            vw.write(frame)
            if k == still:
                Image.fromarray(frame).save(out / "c_drift_still.png")
    rend.close()
    print("wrote", out / "c_drift.mp4")


if __name__ == "__main__":
    main()
