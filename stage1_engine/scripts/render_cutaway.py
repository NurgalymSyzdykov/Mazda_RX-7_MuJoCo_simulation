"""Video (a): the running engine, cut open.

    uv run stage1_engine/scripts/render_cutaway.py

Shot 1  front rotor seen along the shaft with the front housing removed: chambers coloured
        by phase, spark flashes, the phasing gears meshing.
Shot 2  the whole engine with a quarter of every housing cut away, camera orbiting: both
        rotors, 180 degrees apart.

The motion and the chamber states are a playback of the coupled MuJoCo + thermodynamics run.
"""

import numpy as np

from rx7_engine import geometry as g
from rx7_engine import mjcf, viz
from rx7_engine.specs import EngineSpec

RPM, THROTTLE = 3000.0, 1.0
FPS, DEG_PER_FRAME = 60, 6.0                    # 360 deg/s on screen
SHOT1, SHOT2, XFADE = 10.0, 9.0, 0.6            # seconds
W, H = 1920, 1080


def main():
    spec = EngineSpec()
    boost = spec.pub_boost_torque_pa
    n1, n2, nx = int(SHOT1 * FPS), int(SHOT2 * FPS), int(XFADE * FPS)
    rec = viz.recording(RPM, THROTTLE, boost, revs=(n1 + n2) * DEG_PER_FRAME / 360.0 + 1, sample_deg=DEG_PER_FRAME)
    slow = RPM * 6.0 / (DEG_PER_FRAME * FPS)
    mean_tq = float(np.mean(rec["load"]))
    sub = f"{RPM:.0f} rpm, full throttle, {boost / 1e5:.2f} bar boost  ·  shown {slow:.0f}× slower"

    paths = mjcf.build_all(spec)
    a = viz.EngineView(paths["engine_13b_rew"], spec, W, H)
    a.hide("front_housing", "pulley", "counterweight_f")
    b = viz.EngineView(paths["engine_13b_rew_cut"], spec, W, H)
    zf = spec.rotor_z[0]
    cam_a = a.camera((-zf, 0.0, 0.30), 1.06, 180.0, 0.0)

    # fixed call-outs for shot 1 (engine-frame anchor, label position in pixels, text, side)
    ports = g.build_ports(spec)
    plugs = g.plug_bore_parameters(spec)
    t_ex = 0.5 * sum(ports.exhaust_t)
    ip = np.array(ports.intake_primary.representative_point().coords[0])
    eng = lambda xy, z=zf: a.to_world([[xy[0], xy[1], z]])
    notes = [
        (eng(g.housing_offset(spec, plugs["trailing"], 0.060)), (1500, 330), "Trailing spark plug", "l"),
        (eng(g.housing_offset(spec, plugs["leading"], 0.060)), (1500, 700), "Leading spark plug", "l"),
        (eng(g.housing_offset(spec, t_ex, 0.036)), (440, 900), "Exhaust port (through the housing)", "r"),
        (eng(ip, zf + 0.5 * spec.b), (440, 260), "Intake port (in the side housing)", "r"),
        (eng(0.030 * g.cis(np.radians(250.0)), zf - 0.5 * spec.b), (440, 600), "Stationary gear, 34 teeth (fixed)", "r"),
    ]

    def frame_a(k):
        viz.apply_sample(a, rec, k, gas_alpha=0.88)
        c = viz.Canvas(a.render(cam_a, shadows=False))
        for anchor, label, text, side in notes:
            c.callout(a.project(anchor)[0], label, text, 23, side)
        viz.header(c, "13B-REW front rotor, front housing removed", sub)
        viz.phase_legend(c, (W - 330, 80))
        th_deg = np.degrees(rec["theta"][k] - rec["theta"][0])
        viz.readout(c, (W - 500, H - 250), [
            ("Shaft angle", f"{th_deg % 1080:.0f}°"), ("Rotor angle", f"{(th_deg / 3) % 360:.0f}°"),
            ("Gas torque now", f"{rec['tq'][k].sum():.0f} Nm"), ("Mean brake torque", f"{mean_tq:.0f} Nm")], width=420)
        return c.array()

    def frame_b(k, i):
        viz.apply_sample(b, rec, k, gas_alpha=1.0)
        cam = b.camera((0.0, 0.0, 0.295), 1.42, 152.0 - 34.0 * viz.ease(i / n2) , -27.0)
        c = viz.Canvas(b.render(cam))
        viz.header(c, "13B-REW, a quarter of every housing cut away", sub)
        viz.phase_legend(c, (W - 330, 80))
        c.panel([W - 640, H - 150, W - 60, H - 60])
        c.text((W - 615, H - 132), "Two rotors on one eccentric shaft, 180° apart:", 23, color=viz.INK_2)
        c.text((W - 615, H - 98), "one power stroke every 180° of shaft rotation", 23)
        return c.array()

    with viz.VideoWriter(viz.OUTPUTS / "videos" / "a_cutaway_running.mp4", W, H, FPS) as out:
        for k in range(n1 + n2):
            if k < n1 - nx:
                frame = frame_a(k)
            elif k < n1:
                frame = viz.fade(frame_a(k), frame_b(k, k - n1), viz.ease((k - (n1 - nx)) / nx))
            else:
                frame = frame_b(k, k - n1)
            out.write(frame)
            if k in (150, n1 + 200):
                viz.Image.fromarray(frame).save(viz.OUTPUTS / "videos" / f"a_cutaway_still_{k}.png")
    print("wrote", out.path, out.frames, "frames")


if __name__ == "__main__":
    main()
