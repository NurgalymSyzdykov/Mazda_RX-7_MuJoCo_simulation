"""Fast checks of geometry, thermodynamics and the coupled model.  Run with:  uv run pytest stage1_engine"""

import numpy as np
import pytest

from rx7_engine import geometry as g
from rx7_engine import mjcf
from rx7_engine import thermo as th
from rx7_engine.engine import Engine
from rx7_engine.specs import EngineSpec

SPEC = EngineSpec()


def test_displacement_and_compression_ratio():
    theta = np.radians(np.arange(0.0, 1080.0, 3.0))
    vol = np.array([g.chamber_volume_geometric(SPEC, t, 0, 0, 241) for t in theta]) + g.recess_volume(SPEC)
    assert (vol.max() - vol.min()) * 1e6 == pytest.approx(654.7, abs=0.1)
    assert vol.max() / vol.min() == pytest.approx(SPEC.compression_ratio, abs=0.01)
    assert np.abs(vol - g.chamber_volume(SPEC, g.chamber_phi_deg(theta, 0, 0))).max() < 5e-8      # 0.05 cc


def test_apexes_lie_on_the_bore():
    pts = np.concatenate([g.apex_positions(SPEC, t, r) for t in np.linspace(0, 6 * np.pi, 97) for r in range(2)])
    assert np.abs(g.distance_to_housing(SPEC, pts)).max() < 1e-12


def test_flank_is_inside_the_bore_at_every_angle():
    """The rotor outline (with its clearance) never crosses the bore."""
    outline = g.rotor_profile(SPEC, 61)
    worst = -np.inf
    for theta in np.radians(np.arange(0.0, 1080.0, 9.0)):
        c, alpha = g.rotor_pose(SPEC, theta, 0)
        worst = max(worst, g.distance_to_housing(SPEC, c + outline @ g.rot2(alpha).T).max())
    assert worst < 0.0
    assert worst > -2.5 * SPEC.rotor_flank_clearance - 1e-3      # and the apex corners come close to it


def test_port_timing_matches_the_published_events():
    ports = g.build_ports(SPEC)
    ev = ports.events_deg

    def open_range(a):
        on = ports.phi_deg[a > 1e-8]
        return on.min(), on.max()

    lo, hi = open_range(ports.area_secondary)
    assert lo == pytest.approx(ev["io_secondary"], abs=1.5) and hi == pytest.approx(ev["ic"], abs=1.5)
    lo, hi = open_range(ports.area_primary)
    assert lo == pytest.approx(ev["io_primary"], abs=1.5) and hi == pytest.approx(ev["ic"], abs=1.5)
    closed = ports.phi_deg[ports.area_exhaust < 1e-9]
    assert closed.min() == pytest.approx(ev["ec"], abs=1.5) and closed.max() == pytest.approx(ev["eo"], abs=1.5)


def test_gas_force_torque_equals_p_dv():
    t = th.WankelThermo(SPEC, th.ThermoParams())
    rng = np.random.default_rng(0)
    for theta in rng.uniform(0, 6 * np.pi, 20):
        t.reset(theta)
        t.P = rng.uniform(1e5, 60e5, 6)
        F = t.rotor_forces()
        centres = [g.rotor_pose(SPEC, theta, r)[0] for r in range(2)]
        tq = sum(c[0] * f[1] - c[1] * f[0] for c, f in zip(centres, F))       # eccentric arm x gas force
        assert tq == pytest.approx(float(t.gas_torque()), rel=1e-12, abs=1e-9)


def test_calibration_points():
    rpm = np.array([SPEC.pub_torque_rpm, SPEC.pub_power_rpm])
    boost = np.array([SPEC.pub_boost_torque_pa, SPEC.pub_boost_power_pa])
    r = th.run_steady(SPEC, th.ThermoParams(), rpm, 1.0, boost)
    assert r.torque_brake[0] == pytest.approx(SPEC.pub_torque_nm, abs=1.0)
    assert r.power_kw[1] == pytest.approx(SPEC.pub_power_kw, abs=1.0)


def test_coupled_engine_gearing_and_torque():
    eng = Engine(xml=mjcf.build_engine(SPEC))
    out = eng.run_dyno(4000.0, 1.0, 0.0, settle_revs=6.0, measure_revs=3.0)
    cyc = th.run_steady(SPEC, eng.params, 4000.0, 1.0, 0.0)
    assert out["torque_brake"] == pytest.approx(float(cyc.torque_brake), rel=0.02)
    d = eng.data
    for q in eng.q_rotor:                                   # rotor joint = -2/3 of the shaft joint
        assert d.qpos[q] + 2.0 / 3.0 * d.qpos[eng.q_shaft] == pytest.approx(0.0, abs=1e-6)


def test_engine_inside_a_larger_free_floating_model():
    """Stage 2 use: the block is free to move, so gas forces and their reactions must cancel.

    With gravity off, a running engine floating in space may not gain linear momentum.
    """
    import mujoco

    xml = mjcf.build_engine(SPEC).read_text()
    xml = xml.replace('<body name="engine" pos="0 0 0.3" quat="0.70710678 0 -0.70710678 0">',
                      '<body name="engine" pos="0 0 0.3" quat="0.70710678 0 -0.70710678 0">'
                      '<freejoint name="block"/><inertial pos="0 0 0" mass="80" diaginertia="2 2 2"/>')
    assert "freejoint" in xml
    xml = xml.replace('meshdir="../meshes"', f'meshdir="{mjcf.ASSETS / "meshes"}"')
    model = mujoco.MjModel.from_xml_string(xml)
    model.opt.gravity[:] = 0.0
    eng = Engine(model=model, rpm=3000.0)
    assert eng.block_moves
    for _ in range(4000):                                   # 0.1 s, five revolutions
        eng.substep(1.0, 0.5e5, 0.0)
    mass = model.body_subtreemass[eng.b_engine]
    mujoco.mj_subtreeVel(model, eng.data)
    v_com = eng.data.subtree_linvel[eng.b_engine]
    assert eng.rpm > 3000.0                                 # it accelerated under its own gas forces
    assert np.linalg.norm(v_com) * mass < 1e-2              # ... without pushing itself anywhere [kg m/s]
