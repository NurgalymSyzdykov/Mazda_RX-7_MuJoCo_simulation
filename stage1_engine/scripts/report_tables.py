"""Print the acceptance results (outputs/data/acceptance.json) as Markdown, for the README.

    uv run stage1_engine/scripts/report_tables.py
"""

import json
from pathlib import Path

from rx7_engine.specs import EngineSpec

if __name__ == "__main__":
    r = json.loads((Path(__file__).resolve().parents[1] / "outputs" / "data" / "acceptance.json").read_text())
    g, m, s, sp = r["geometry"], r["mechanism"], r["speed"], EngineSpec()
    d = g["displacement_measured_cc"]
    rows = [
        ("Rotor speed / shaft speed", "1/3 = 0.333333",
         f"{m['rotor_to_shaft_speed_ratio_mean'][0]:.7f} front, {m['rotor_to_shaft_speed_ratio_mean'][1]:.7f} rear "
         f"(range {m['rotor_to_shaft_speed_ratio_min']:.7f} to {m['rotor_to_shaft_speed_ratio_max']:.7f})"),
        ("Gear constraint error", "0", f"{m['gear_constraint_error_max_rad']:.1e} rad at most"),
        ("Displacement per chamber", f"{g['displacement_formula_cc']:.1f} cc (3√3·e·R·b)",
         f"{min(d):.2f} to {max(d):.2f} cc across the six chambers"),
        ("Compression ratio as modelled", f"{sp.compression_ratio:.1f}",
         f"{g['compression_ratio_modelled']:.3f} ({g['v_max_cc']:.1f} / {g['v_min_cc']:.1f} cc)"),
        ("Apex tips follow the bore", "0 mm", f"max {m['apex_deviation_max_mm']:.1e} mm, rms {m['apex_deviation_rms_mm']:.1e} mm "
         f"over {m['apex_samples']} samples"),
        ("Power strokes per shaft revolution, per rotor", "1",
         f"{m['power_strokes_per_rev_per_rotor'][0]:.2f} front, {m['power_strokes_per_rev_per_rotor'][1]:.2f} rear"),
        ("Rear rotor fires after the front by", "180°", f"{m['rear_minus_front_firing_phase_deg']:.2f}° "
         f"(engine fires every {m['firing_interval_deg_engine']:.2f}° ± {m['firing_interval_deg_engine_std']:.2f}°)"),
        ("Torque from rotor forces vs p·dV/dθ", "equal", f"differ by at most {m['torque_jacobian_vs_pdv_max_err_nm']:.1e} Nm "
         f"(peak torque {m['torque_peak_nm']:.0f} Nm)"),
        ("Simulation speed", "", f"{s['steps_per_s']:.0f} steps/s at a {s['timestep_s'] * 1e6:.0f} µs timestep = "
         f"{s['real_time_factor']:.3f} × real time ({s['deg_per_step_at_6500rpm']:.2f}° of shaft per step at 6500 rpm); "
         f"MuJoCo alone {s['mujoco_only_steps_per_s']:.0f} steps/s"),
    ]
    print("| Check | Expected | Measured |\n|---|---|---|")
    for a, b, c in rows:
        print(f"| {a} | {b} | {c} |")
    print("\n| Operating point | MuJoCo on the brake | Cycle solver | Friction | BSFC | Filling | Peak pressure |\n|---|---|---|---|---|---|---|")
    for p in r["performance"]:
        boost = "no boost" if p["boost_bar"] == 0 else f"{p['boost_bar']:.2f} bar boost"
        thr = "full throttle" if p["throttle"] == 1 else f"{p['throttle'] * 100:.0f} % throttle"
        print(f"| {p['rpm']:.0f} rpm, {thr}, {boost} | {p['torque_nm']:.1f} Nm, {p['power_kw']:.1f} kW | "
              f"{p['torque_cycle_solver_nm']:.1f} Nm | {p['friction_nm']:.1f} Nm | {p['bsfc_g_kwh']:.0f} g/kWh | "
              f"{p['vol_eff']:.2f} | {p['p_peak_bar']:.0f} bar |")
    i = r["inertia"]
    print(f"\ninertia at the shaft {i['effective_at_shaft_kgm2']:.4f} kg m2 (rotating assembly {i['rotating_assembly_kgm2']:.4f}, "
          f"each rotor {i['rotor_izz_kgm2']:.4f} about its own axis)")
    print(f"recess {g['recess_volume_cc']:.1f} cc; CR without recess {g['compression_ratio_no_recess']:.1f}; "
          f"ideal trochoid {g['compression_ratio_ideal_trochoid']:.2f}; flank vs brute force "
          f"{g['flank_vs_bruteforce_envelope_max_err_mm']:.1e} mm; volume vs sinusoid {g['volume_vs_sinusoid_max_err_cc']:.3f} cc")
