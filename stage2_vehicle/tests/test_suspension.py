"""Double-wishbone kinematics: the analytic solver and the hard points chosen for the car."""

import math

import numpy as np
import pytest

from rx7_vehicle import suspension as su
from rx7_vehicle.specs import CarSpec


@pytest.fixture(scope="module")
def pts():
    return su.corner_points(CarSpec())


def test_solver_returns_the_design_pose_at_zero(pts):
    for c, p in pts.items():
        pose = su.solve(p, 0.0)
        assert pose["wheel_centre"] == pytest.approx(np.array(p.wheel_centre), abs=1e-9), c
        assert pose["camber"] == pytest.approx(p.static_camber, abs=1e-9)
        assert pose["toe"] == pytest.approx(p.static_toe, abs=1e-9)


def test_links_keep_their_length_through_the_travel(pts):
    for c in ("FL", "RR"):
        p = pts[c]
        P = p.arrays()
        for theta in np.linspace(-0.2, 0.2, 9):
            pose = su.solve(p, theta, rack=0.01 if c == "FL" else 0.0)
            for inner in ("upper_front", "upper_rear"):
                assert np.linalg.norm(pose["upper_ball"] - P[inner]) == pytest.approx(
                    np.linalg.norm(P["upper_ball"] - P[inner]), abs=1e-9)
            assert np.linalg.norm(pose["upper_ball"] - pose["lower_ball"]) == pytest.approx(
                np.linalg.norm(P["upper_ball"] - P["lower_ball"]), abs=1e-9)
            assert np.linalg.norm(pose["tie_outer"] - pose["tie_inner"]) == pytest.approx(
                np.linalg.norm(P["tie_outer"] - P["tie_inner"]), abs=1e-7)


def test_left_and_right_are_mirror_images(pts):
    for axle in "FR":
        left, right = su.sweep(pts[axle + "L"]), su.sweep(pts[axle + "R"])
        assert left["camber"] == pytest.approx(right["camber"], abs=1e-9)
        assert left["toe"] == pytest.approx(right["toe"], abs=1e-9)


def test_suspension_curves_are_sane(pts):
    for axle in ("FL", "RL"):
        sw = su.sweep(pts[axle])
        assert -1.5 < sw["camber_gain_deg_per_25mm"] < -0.3      # gains negative camber in bump
        assert abs(sw["bump_steer_deg_per_25mm"]) < 0.08
        assert 0.02 < su.roll_centre_height(pts[axle]) < 0.16
    assert su.roll_centre_height(pts["RL"]) > su.roll_centre_height(pts["FL"])


def test_front_axis_has_the_published_inclination_and_caster(pts):
    sp = CarSpec()
    geo = su.static_geometry(pts["FL"])
    assert math.degrees(geo["kpi"]) == pytest.approx(math.degrees(sp.kingpin_inclination), abs=0.05)
    assert math.degrees(geo["caster"]) == pytest.approx(math.degrees(sp.caster), abs=0.05)
    assert 0.0 < geo["scrub_radius"] < 0.03 and 0.0 < geo["mechanical_trail"] < 0.04


def test_published_lock_angles_at_the_published_rack_stroke(pts):
    sp = CarSpec()
    lock = np.degrees(su.steer_curve(pts["FL"], sp.rack_travel, n=3)["steer"])
    assert lock.max() == pytest.approx(36.0, abs=0.3)          # inner wheel
    assert -lock.min() == pytest.approx(32.0, abs=0.3)         # outer wheel
