"""Video: standing start and full-throttle run through the gears, with gauges.

    uv run python stage2_vehicle/scripts/render_launch.py [--width 1920 --height 1080 --seconds 19]

Writes ``a_launch.mp4`` and two stills to ``outputs/videos`` (placeholder body) or ``outputs/videos_body_model``.
"""

from __future__ import annotations

import argparse

import rx7_vehicle  # noqa: F401  (sets the GL backend before mujoco is imported)
from PIL import Image
from rx7_vehicle import drivers as dr
from rx7_vehicle import mjcf, viz
from rx7_vehicle.vehicle import Controls, Vehicle

FPS, SUB = 50, 2
QUARTER = 402.336


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--body", choices=("auto", "mesh", "procedural"), default="auto",
                    help="auto = the converted body model if it is there, else the placeholder")
    ap.add_argument("--seconds", type=float, default=19.0, help="length of the run after the launch")
    ap.add_argument("--launch-rpm", type=float, default=5000.0)
    args = ap.parse_args()

    car = Vehicle(opts=mjcf.BuildOptions(body=args.body, extra_world=viz.drag_strip(), offscreen=(args.width, args.height),
                                         show_suspension=False))
    d = car.spec.driveline
    drv = dr.LaunchDriver(d.gears[0] * d.final_drive, args.launch_rpm, 0.12, d.clutch_bite)
    hold = dr.HeadingHold()
    rend = viz.CarRenderer(car, args.width, args.height, marks=True)
    cam = viz.CarCamera(distance=6.6, elevation=-11.0, azimuth_offset=28.0, follow=2.5)
    out = viz.video_dir(args.body)
    out.mkdir(parents=True, exist_ok=True)
    dt = 1.0 / (FPS * SUB)
    car.reset()
    t_go = x_go = None
    marks: dict[str, str] = {}
    stills = {int(FPS * 3.0): "a_launch_still_start.png", int(FPS * 11.0): "a_launch_still_third_gear.png"}
    n_frames = int(FPS * (2.4 + args.seconds))
    with viz.VideoWriter(out / "a_launch.mp4", args.width, args.height, fps=FPS) as vw:
        for k in range(n_frames):
            go = k >= int(FPS * 2.4)                       # 2.4 s holding the launch speed, then away
            for _ in range(SUB):
                tel = car.telemetry()
                thr, clutch = drv(tel, dt, go=go)
                u = Controls(throttle=thr, clutch=clutch, steer=hold(tel) if go else 0.0)
                car.step(u, dt)
                rend.marks.update()
            tel = car.telemetry()
            if go and t_go is None and tel["x"] > 0.01:
                t_go, x_go = tel["t"], tel["x"]
            extra = []
            if t_go is not None:
                t, dist, kmh = tel["t"] - t_go, tel["x"] - x_go, tel["speed"] * 3.6
                for name, done in (("0–100 km/h", kmh >= 100.0), ("0–160 km/h", kmh >= 160.0), ("quarter mile", dist >= QUARTER)):
                    if done and name not in marks:
                        marks[name] = f"{t:.2f} s" + (f" at {kmh:.0f} km/h" if name == "quarter mile" else "")
                extra = [("time", f"{t:.2f} s"), ("distance", f"{dist:.0f} m")] + list(marks.items())
            else:
                extra = [("holding", f"{args.launch_rpm:.0f} rpm, clutch down")]
            c = viz.Canvas(rend.render(cam.update(tel, 1.0 / FPS)))
            viz.header(c, "Mazda RX-7 (FD3S): standing start",
                       "Clutch slipped off the line, throttle feathered for traction, shifts at 7800 rpm")
            viz.gauges(c, tel, extra=extra)
            frame = c.array()
            vw.write(frame)
            if k in stills:
                Image.fromarray(frame).save(out / stills[k])
    rend.close()
    print("wrote", out / "a_launch.mp4", "|", marks)


if __name__ == "__main__":
    main()
