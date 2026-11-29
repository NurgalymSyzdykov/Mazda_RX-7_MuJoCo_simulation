"""Video: 200 ft skidpad, speed raised until the front tyres give up, then held just under the limit.

    uv run python stage2_vehicle/scripts/render_handling.py [--width 1920 --height 1080]

Writes ``b_skidpad.mp4`` and a still to ``outputs/videos`` (placeholder body) or ``outputs/videos_body_model``.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is imported)
from PIL import Image
from rx7_vehicle import drivers as dr
from rx7_vehicle import mjcf, viz
from rx7_vehicle.specs import G
from rx7_vehicle.vehicle import Controls, Vehicle

FPS, SUB = 50, 2
RADIUS = 100 * 0.3048


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--body", choices=("auto", "mesh", "procedural"), default="auto",
                    help="auto = the converted body model if it is there, else the placeholder")
    ap.add_argument("--seconds", type=float, default=42.0)
    args = ap.parse_args()

    centre = (0.0, RADIUS)
    car = Vehicle(opts=mjcf.BuildOptions(body=args.body, extra_world=viz.painted_circle(RADIUS, centre), offscreen=(args.width, args.height),
                                         show_suspension=False), auto=False)
    sp = car.spec
    drv = dr.CircleDriver(centre, RADIUS, sp.wheelbase, 1)
    pi = dr.SpeedPI()
    rend = viz.CarRenderer(car, args.width, args.height, marks=True)
    cam = viz.CarCamera(distance=7.5, elevation=-17.0, azimuth_offset=-38.0, follow=2.0)
    out = viz.video_dir(args.body)
    out.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / (FPS * SUB)
    car.reset(speed=10.0, gear=2)
    v_ref, limit, phase = 10.0, None, "building speed"
    recent: list[float] = []
    still = int(FPS * 27.0)
    with viz.VideoWriter(out / "b_skidpad.mp4", args.width, args.height, fps=FPS) as vw:
        for k in range(int(FPS * args.seconds)):
            for _ in range(SUB):
                tel = car.telemetry()
                steer = car.steer_for_angle(drv(tel, dt))
                thr, brk = pi(tel["speed"], v_ref, dt)
                car.step(Controls(steer=steer, throttle=thr, brake=brk, gear=2), dt)
                rend.marks.update()
                if limit is None:
                    if tel["t"] > 3.0:                       # quickly up to 0.8 g, then slowly, as in the test
                        v_ref += (0.35 if v_ref**2 / RADIUS < 0.8 * G else 0.12) * dt
                    if drv.error(tel) > 0.75:                # run wide: that was the limit
                        limit = float(np.mean(recent))
                        v_ref, phase = 0.96 * math.sqrt(limit * G * RADIUS), "held just under the limit"
            tel = car.telemetry()
            ay = tel["speed"] ** 2 / (RADIUS + drv.error(tel)) / G
            recent = (recent + [ay])[-2 * FPS:]                # two seconds, as the test averages
            c = viz.Canvas(rend.render(cam.update(tel, 1.0 / FPS)))
            viz.header(c, "Mazda RX-7 (FD3S): 200 ft skidpad",
                       "Second gear, speed raised slowly until the car can no longer hold the line")
            extra = [("lateral acceleration", f"{ay:.2f} g"), ("steering wheel", f"{math.degrees(abs(tel['handwheel_angle'])):.0f}°"),
                     ("body roll", f"{math.degrees(abs(tel['roll'])):.1f}°"), ("off the line", f"{drv.error(tel):+.2f} m"),
                     (phase, f"limit {limit:.2f} g" if limit else "")]
            viz.gauges(c, tel, extra=extra, brake=brk)
            frame = c.array()
            vw.write(frame)
            if k == still:
                Image.fromarray(frame).save(out / "b_skidpad_still.png")
    rend.close()
    print("wrote", out / "b_skidpad.mp4", "| limit", limit)


if __name__ == "__main__":
    main()
