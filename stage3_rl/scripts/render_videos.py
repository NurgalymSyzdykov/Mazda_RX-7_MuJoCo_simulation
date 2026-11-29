"""Videos of the trained agents, with the RX-7 body model.

    uv run python stage3_rl/scripts/render_videos.py [name ...]      # default: all that have a trained policy

    a_circle_ccw, a_circle_cw     task a, counter-clockwise and clockwise
    b_low_grip                    the randomized agent on a car with 0.8 x grip
    c_goal_changes                the goal-conditioned agent: radius and target slip change twice
    d_figure_eight                the figure-eight
    e_scripted_vs_rl              hand-written controller and RL agent side by side on the same low-grip car

The body model is third-party work under CC BY-NC-SA 4.0 (see ``outputs/videos/LICENSE.md``), so these
videos carry that licence: non-commercial, with credit, same licence.
"""

from __future__ import annotations

import math
import sys

import rx7_rl  # noqa: F401  (selects the EGL renderer; has to come before mujoco)
import mujoco
import numpy as np
from PIL import Image

from rx7_rl import evaluate as ev
from rx7_rl.envs import NOMINAL_CAR, DriftEnv
from rx7_rl.factory import OUTPUTS, env_kwargs, load_config
from rx7_vehicle import viz

sys.path.insert(0, str(OUTPUTS.parent / "scripts"))
from make_traces import GOAL_SCHEDULE, best_policy  # noqa: E402

OUT = OUTPUTS / "videos"
FPS = 40                                   # two frames per 50 ms control step
W, H = 1920, 1080


def draw_circle(scene: mujoco.MjvScene, centre, radius: float, rgba=(0.95, 0.95, 0.95, 1.0), n: int = 96, width: float = 0.12) -> None:
    """Paint a circle on the ground (flat boxes added to the scene for this frame)."""
    seg = 2 * math.pi * radius / n
    for k in range(n):
        if scene.ngeom >= scene.maxgeom:
            return
        a = 2 * math.pi * (k + 0.5) / n
        c, s = math.cos(a + math.pi / 2), math.sin(a + math.pi / 2)
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX, np.array([0.52 * seg, 0.5 * width, 0.002]),
                            np.array([centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a), 0.003]),
                            np.array([c, -s, 0, s, c, 0, 0, 0, 1], dtype=np.float64), np.array(rgba, dtype=np.float32))
        scene.ngeom += 1


class Shot:
    """One environment being filmed: renders a frame whenever the simulation hands it one."""

    def __init__(self, env: DriftEnv, width: int, height: int, camera: viz.CarCamera):
        self.env, self.size = env, (width, height)
        self.rend = viz.CarRenderer(env.car, width, height, marks=True)
        self.cam = camera
        self.frames: list[np.ndarray] = []
        self.circles = None                      # function returning [(centre, radius, rgba), ...]

    def frame(self) -> None:
        env, r = self.env, self.rend
        r.marks.update()
        tel = env.car.telemetry()
        r.renderer.update_scene(env.car.data, self.cam.update(tel, 1.0 / FPS), r.opt)
        scene = r.renderer.scene
        scene.flags[mujoco.mjtRndFlag.mjRND_CULL_FACE] = 0
        for centre, radius, rgba in (self.circles() if self.circles else [(env.centre, env.radius, (0.95, 0.95, 0.95, 1.0))]):
            draw_circle(scene, centre, radius, rgba)
        r.marks.draw(scene)
        self.frames.append(r.renderer.render().copy())


def overlay(frame: np.ndarray, env: DriftEnv, title: str, subtitle: str, rows: list[tuple[str, str]]) -> np.ndarray:
    c = viz.Canvas(frame)
    viz.header(c, title, subtitle)
    viz.gauges(c, env.car.telemetry(), extra=rows)
    return c.array()


def film(name: str, title: str, subtitle: str, kwargs: dict, policy, force: dict, seconds: float, goals=None, circles=None,
         still_at: float = 12.0) -> None:
    env = DriftEnv(**{**kwargs, "body": "auto", "width": W, "height": H, "episode_s": seconds})
    env.force(**force)
    shot = Shot(env, W, H, viz.CarCamera(distance=9.0, elevation=-24.0, azimuth_offset=-50.0, follow=1.6))
    if circles:
        shot.circles = lambda: circles(env)
    OUT.mkdir(parents=True, exist_ok=True)
    obs, info = env.reset(seed=ev.EVAL_SEED0)
    goals = list(goals or [])
    with viz.VideoWriter(OUT / f"{name}.mp4", W, H, fps=FPS, crf=24) as vw:
        done, k = False, 0
        while not done:
            while goals and env.steps * env.control_dt >= goals[0][0]:
                env.set_goal(goals[0][1], goals[0][2])
                obs[18], obs[19] = env.radius / 15.0, env.target
                goals.pop(0)
            obs, r, term, trunc, step = env.step(policy(obs), frames=2, on_frame=shot.frame)
            done = term or trunc
            rows = [("slip angle", f"{step['beta_deg']:.0f}°  (target {step['target_slip_deg']:.0f}°)"),
                    ("off the line", f"{step['path_error']:+.2f} m"), ("circle radius", f"{step['radius']:.0f} m"),
                    ("tyre grip", f"{env.car_params['grip']:.2f} × nominal"), ("time", f"{env.steps * env.control_dt:.1f} s")]
            if env.task == "eight":
                rows[2] = ("direction changes", str(step["switches"]))
            for f in shot.frames:
                img = overlay(f, env, title, subtitle, rows)
                vw.write(img)
                if k == int(still_at * FPS):
                    Image.fromarray(img).save(OUT / f"{name}_still.png")
                k += 1
            shot.frames.clear()
    ended = "held to the end" if trunc and not term else "ended early: " + next(x for x in ("spun", "lost", "stalled", "rolled") if step[x])
    print(f"wrote {OUT / (name + '.mp4')}: {env.steps * env.control_dt:.0f} s, {ended}", flush=True)
    shot.rend.close()
    env.close()


def film_comparison(name: str, kwargs: dict, policy, grip: float, seconds: float = 25.0) -> None:
    """Hand-written controller (left) and RL agent (right) on the same car from the same start."""
    w, h = W // 2, 810
    sides = []
    for who in ("scripted", "agent"):
        env = DriftEnv(**{**kwargs, "body": "auto", "width": w, "height": h, "episode_s": seconds})
        env.force(car={**NOMINAL_CAR, "grip": grip}, direction=1)
        shot = Shot(env, w, h, viz.CarCamera(distance=10.0, elevation=-26.0, azimuth_offset=-50.0, follow=1.6))
        obs, _ = env.reset(seed=ev.EVAL_SEED0)
        ctrl = None
        if who == "scripted":
            ctrl = ev.scripted_controller(env)
            env.use_scripted_delay()
        sides.append(dict(who=who, env=env, shot=shot, obs=obs, ctrl=ctrl, done=False, note="", last=None, info=None))
    labels = {"scripted": "Hand-written controller (stage 2)", "agent": "RL agent (task b)"}
    OUT.mkdir(parents=True, exist_ok=True)
    with viz.VideoWriter(OUT / f"{name}.mp4", W, h, fps=FPS, crf=24) as vw:
        for step_i in range(int(seconds / 0.05)):
            for s in sides:
                env = s["env"]
                if not s["done"]:
                    if s["ctrl"] is not None:
                        s["obs"], r, term, trunc, s["info"] = env.step_controls(s["ctrl"], on_frame=s["shot"].frame, frame_at=(2, 5))
                    else:
                        s["obs"], r, term, trunc, s["info"] = env.step(policy(s["obs"]), frames=2, on_frame=s["shot"].frame)
                    if term:
                        s["done"] = True
                        s["note"] = f"{next(x for x in ('spun', 'lost', 'stalled', 'rolled') if s['info'][x])} after {env.steps * 0.05:.1f} s"
            for j in range(2):
                halves = []
                for s in sides:
                    fr = s["shot"].frames
                    if len(fr) > j:
                        s["last"] = fr[j]
                    c = viz.Canvas(s["last"])
                    info = s["info"]
                    c.panel([20, 16, 20 + 620, 16 + 150], fill=(255, 255, 255, 222))
                    c.text((38, 26), labels[s["who"]], 30, bold=True)
                    c.text((38, 70), f"slip {info['beta_deg']:.0f}° (target 30°)   off the line {info['path_error']:+.1f} m", 22, color=viz.INK_2)
                    c.text((38, 108), s["note"] or f"{s['env'].steps * 0.05:.1f} s   {info['speed_kmh']:.0f} km/h", 24,
                           color="#dc3c3d" if s["note"] else viz.INK, bold=bool(s["note"]))
                    halves.append(c.array())
                frame = np.concatenate(halves, axis=1)
                c = viz.Canvas(frame)
                c.panel([W // 2 - 330, h - 64, W // 2 + 330, h - 16], fill=(255, 255, 255, 222))
                c.text((W // 2, h - 40), f"Same car, same start: tyre grip {grip:.2f} × nominal, 15 m circle", 24, anchor="mm")
                frame = c.array()
                vw.write(frame)
                if step_i == int(6.0 / 0.05) and j == 0:
                    Image.fromarray(frame).save(OUT / f"{name}_still.png")
            for s in sides:
                s["shot"].frames.clear()
    print(f"wrote {OUT / (name + '.mp4')}: " + "; ".join(f"{labels[s['who']]}: {s['note'] or 'held to the end'}" for s in sides), flush=True)
    for s in sides:
        s["shot"].rend.close()
        s["env"].close()


def eight_circles(env: DriftEnv):
    R = env.radius
    return [((0.0, R), R, (0.95, 0.95, 0.95, 1.0)), ((0.0, -R), R, (0.95, 0.95, 0.95, 1.0))]


def main() -> None:
    want = sys.argv[1:]
    nominal = dict(NOMINAL_CAR)
    a, b, c, d = (best_policy(t) for t in ("a_circle", "b_random", "c_goal", "d_eight"))
    stage2 = dict(task="circle", randomization="stage2", extended=False)
    jobs = {}
    if a is not None:
        for tag, direction, word in (("ccw", 1, "counter-clockwise"), ("cw", -1, "clockwise")):
            jobs[f"a_circle_{tag}"] = lambda direction=direction, word=word, tag=tag: film(
                f"a_circle_{tag}", f"RL agent, task a: 15 m circle, {word}", "SAC policy trained on the stage-2 environment (grip ±10 %); 30° target",
                stage2, a, dict(car=nominal, direction=direction), 30.0)
    if b is not None:
        kb = env_kwargs(load_config("b_random"))
        jobs["b_low_grip"] = lambda: film("b_low_grip", "RL agent, task b: a car with 20 % less grip",
                                          "Trained with randomized grip, mass, turbo, torque, tyres and steering, sensor noise and delayed actions",
                                          kb, b, dict(car={**nominal, "grip": 0.8}, direction=1), 30.0)
        jobs["e_scripted_vs_rl"] = lambda: film_comparison("e_scripted_vs_rl", kb, b, grip=0.85)
    if c is not None:
        kc = env_kwargs(load_config("c_goal"))
        jobs["c_goal_changes"] = lambda: film("c_goal_changes", "RL agent, task c: radius and slip angle on request",
                                              "One policy: 15 m at 30°, then 22 m at 22° after 10 s, then 11 m at 38° after 20 s",
                                              kc, c, dict(car=nominal, direction=1, goal=(15.0, 30.0)), 30.0, goals=GOAL_SCHEDULE, still_at=24.0)
    if d is not None:
        kd = env_kwargs(load_config("d_eight"))
        jobs["d_figure_eight"] = lambda: film("d_figure_eight", "RL agent, task d: figure-eight",
                                              "Two 15 m circles; the drift changes direction each time the car passes the crossing",
                                              kd, d, dict(car=nominal), 40.0, circles=eight_circles, still_at=10.0)
    for name, job in jobs.items():
        if not want or name in want:
            job()
    (OUT / "LICENSE.md").write_text(LICENCE)


LICENCE = """# Licence of the videos and stills in this directory

These renders show a third-party body model on the simulated car: "2002 Mazda RX-7 Spirit-R"
(https://sketchfab.com/3d-models/2002-mazda-rx-7-spirit-r-277e2569280d4c9fa3bc3a85bbc627f1) by OUTPISTON
(https://sketchfab.com/outpiston), in the version prepared for the rx7sim project
(https://www.aaroncendan.me/rx7sim), both licensed under CC BY-NC-SA 4.0. The model was converted for
MuJoCo as described in `stage2_vehicle/assets/rx7_body/LICENSE.md`.

Because they show that model, these videos and stills are shared under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/):
credit the authors as above, no commercial use, and share anything made from them under the same licence.
"""


if __name__ == "__main__":
    main()
