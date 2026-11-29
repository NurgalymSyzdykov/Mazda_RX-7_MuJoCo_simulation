"""Video (c): exploded view.  Parts slide apart along the shaft, are named, slide back, and the engine runs.

    uv run stage1_engine/scripts/render_exploded.py

The explosion is a kinematic animation of a model variant that has slide joints along the
shaft (``BuildOptions(exploded=True)``).  The running part plays back the coupled simulation.
"""

import numpy as np

from rx7_engine import mjcf, viz
from rx7_engine.specs import EngineSpec

RPM, THROTTLE = 3000.0, 1.0
FPS, DEG_PER_FRAME = 60, 6.0
W, H = 1920, 1080
# seconds: still, explode, hold (labels), reassemble, housings turn to glass, run
T_STILL, T_OUT, T_HOLD, T_IN, T_GLASS, T_RUN = 1.0, 3.5, 5.0, 3.5, 1.2, 6.5

# slide of each sub-assembly along the shaft when fully exploded [m] (engine z: + = towards the flywheel)
SLIDES = dict(front_pulley=-0.50, front_housing=-0.385, rotor_f=-0.215, rotor_housing_f=-0.095,
              intermediate_housing=0.0, rotor_housing_r=0.095, rotor_r=0.215, rear_housing=0.385, flywheel=0.52)
HOUSINGS = ("rotor_housing", "front_housing", "intermediate_housing", "rear_housing")


def main():
    spec = EngineSpec()
    boost = spec.pub_boost_torque_pa
    rec = viz.recording(RPM, THROTTLE, boost, revs=20.0, sample_deg=DEG_PER_FRAME)
    slow = RPM * 6.0 / (DEG_PER_FRAME * FPS)
    view = viz.EngineView(mjcf.build_all(spec)["engine_13b_rew_exploded"], spec, W, H)
    zf, zr = spec.rotor_z
    ra = mjcf.rotating_assembly(spec)
    top = spec.R + spec.e + spec.housing_wall                 # top of the housings (engine +x is up)

    # (label, engine-frame anchor when assembled, slide key, row: +1 above / -1 below, level within the row)
    # Labels sit on fixed rows so they cannot collide while the camera orbits.
    parts = [
        ("Front pulley and counterweight", (0.066, 0, np.mean(ra.layout["pulley"])), "front_pulley", +1, 1),
        ("Front housing with stationary gear (34 teeth)", (-top, 0, spec.z_front_face + 0.02), "front_housing", -1, 1),
        ("Front rotor, internal gear (51 teeth)", (spec.R, 0, zf), "rotor_f", +1, 0),
        ("Rotor housings (two, identical)", (-top, 0, zf), "rotor_housing_f", -1, 0),
        ("Intermediate housing", (top, 0, 0.0), "intermediate_housing", +1, 1),
        ("Rear rotor", (spec.R, 0, zr), "rotor_r", +1, 0),
        ("Rear housing with stationary gear", (-top, 0, spec.z_rear_face - 0.03), "rear_housing", -1, 1),
        ("Flywheel", (spec.flywheel_radius, 0, ra.layout["fly_z0"] + 0.014), "flywheel", +1, 1),
        ("Eccentric shaft, two journals 180° apart", (-0.5 * spec.main_journal_d, 0, zr + 0.105), None, -1, 2),
    ]
    ROW_Y = {+1: (188, 250), -1: (800, 862, 924)}

    n = {k: int(v * FPS) for k, v in dict(still=T_STILL, out=T_OUT, hold=T_HOLD, back=T_IN, glass=T_GLASS, run=T_RUN).items()}
    total = sum(n.values())
    t0 = np.cumsum([0, *n.values()])
    theta0 = float(rec["theta"][0])

    def explode_amount(f):
        if f < t0[1]:
            return 0.0
        if f < t0[2]:
            return viz.ease((f - t0[1]) / n["out"])
        if f < t0[3]:
            return 1.0
        if f < t0[4]:
            return 1.0 - viz.ease((f - t0[3]) / n["back"])
        return 0.0

    with viz.VideoWriter(viz.OUTPUTS / "videos" / "c_exploded_view.mp4", W, H, FPS) as out:
        for f in range(total):
            s = explode_amount(f)
            slides = {k: v * s for k, v in SLIDES.items()}
            running = f >= t0[5]
            glass = np.clip((f - t0[4]) / n["glass"], 0.0, 1.0)
            cam = view.camera((0.0, 0.0, 0.295), 1.55 + 1.75 * s, 128.0 - 22.0 * viz.ease(f / total), -19.0 + 3.0 * s)

            if running:
                k = f - t0[5]
                viz.apply_sample(view, rec, k, gas_alpha=0.95, slides=slides)
            else:
                view.set_pose(theta0, rec["q_rotor"][0], slides)
                view.set_sparks(np.zeros(2), np.zeros(2))
            if glass > 0:
                view.set_alpha(1.0 - 0.80 * viz.ease(glass), *HOUSINGS)
                view.show_gas()
                if not running:                                   # gas fades in with the first recorded state
                    view.update_gas(theta0, viz.chamber_rgba(rec["phase"][0], rec["xb"][0], 0.95 * viz.ease(glass)))
            else:
                view.hide_gas()

            frame = view.render(cam)
            c = viz.Canvas(frame)
            if running or glass > 0:
                viz.header(c, "13B-REW assembled and running", f"{RPM:.0f} rpm, full throttle, {boost / 1e5:.2f} bar boost"
                           f"  ·  shown {slow:.0f}× slower")
                if running:
                    viz.phase_legend(c, (W - 330, 80))
            else:
                viz.header(c, "13B-REW exploded view", "Every part is generated from the trochoid geometry: R = 105 mm, "
                           "e = 15 mm, width 80 mm")
            plain = c.array()

            label_alpha = np.clip((s - 0.9) / 0.1, 0.0, 1.0) if not running else 0.0
            if label_alpha > 0:
                lab = viz.Canvas(plain)
                for text, anchor, key, row, level in parts:
                    p = np.array(anchor, dtype=float)
                    p[2] += slides[key] if key else 0.0
                    px = view.project(view.to_world([p]))[0]
                    ly = ROW_Y[row][level]
                    lab.draw.line([px[0], px[1], px[0], ly], fill=(25, 25, 25, 200), width=2)
                    lab.draw.ellipse([px[0] - 4, px[1] - 4, px[0] + 4, px[1] + 4], fill=(25, 25, 25, 255),
                                     outline=(255, 255, 255, 255), width=2)
                    w = lab.draw.textlength(text, font=viz.font(22))
                    lab.draw.rounded_rectangle([px[0] - w / 2 - 10, ly - 19, px[0] + w / 2 + 10, ly + 19], radius=8,
                                               fill=(255, 255, 255, 235))
                    lab.text((px[0], ly), text, 22, anchor="mm")
                plain = viz.fade(plain, lab.array(), float(label_alpha))
            out.write(plain)
            if f in (int(t0[2] + n["hold"] * 0.5), int(t0[5] + n["run"] * 0.6)):
                viz.Image.fromarray(plain).save(viz.OUTPUTS / "videos" / f"c_exploded_still_{f}.png")
    print("wrote", out.path, out.frames, "frames")


if __name__ == "__main__":
    main()
