"""Engine data for the Mazda 13B-REW, with provenance for every number.

All values are SI (m, kg, s, Pa, K) unless the field name ends in ``_deg``.
Port and ignition timings are in eccentric-shaft degrees, as Mazda publishes them.

``PROVENANCE`` tags each field as one of

* ``published``  - a figure for this engine from Mazda or a source that measured the real part
* ``literature`` - taken from published data on other Mazda rotaries or general rotary practice
* ``derived``    - computed here from published figures
* ``estimate``   - a judgement call; no reliable figure was found
* ``calibrated`` - tuned so the model reproduces published torque/power

so the README can state plainly which numbers are real and which are not.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np


@dataclass(frozen=True)
class EngineSpec:
    # ---- trochoid (published) -------------------------------------------------
    R: float = 0.105                    # generating radius (rotor centre to apex)
    e: float = 0.015                    # eccentricity
    b: float = 0.080                    # rotor / rotor-housing width
    n_rotors: int = 2
    compression_ratio: float = 9.0

    # ---- eccentric shaft and phasing gears ------------------------------------
    main_journal_d: float = 0.043
    rotor_journal_d: float = 0.074
    stationary_gear_teeth: int = 34
    rotor_gear_teeth: int = 51
    gear_face_width: float = 0.016
    gear_pressure_angle_deg: float = 20.0

    # ---- rotor ----------------------------------------------------------------
    rotor_mass: float = 4.433
    rotor_flank_clearance: float = 0.0005   # flank set back from the ideal envelope
    rotor_side_clearance: float = 0.0001    # each side, rotor face to side housing
    apex_seal_thickness: float = 0.002
    apex_seal_height: float = 0.008
    corner_seal_d: float = 0.011
    recess_length_frac: float = 0.60        # recess footprint along the flank
    recess_width_frac: float = 0.70         # recess footprint across the width
    recess_leading_bias: float = 0.35       # recess is deeper towards the leading apex

    # ---- housings -------------------------------------------------------------
    housing_wall: float = 0.034             # bore surface to outer surface
    front_housing_t: float = 0.040
    intermediate_housing_t: float = 0.050
    rear_housing_t: float = 0.060
    intermediate_bore_d: float = 0.110      # shaft pass-through in the centre housing

    # ---- ports (timing published, sizes estimated) ----------------------------
    intake_primary_open_deg: float = 45.0   # ATDC (overlap TDC)
    intake_secondary_open_deg: float = 32.0  # ATDC
    intake_close_deg: float = 50.0          # ABDC
    exhaust_open_deg: float = 75.0          # BBDC
    exhaust_close_deg: float = 48.0         # ATDC
    exhaust_port_width: float = 0.046       # axial extent of the peripheral port
    # side ports: the timing edges come from the construction; these only trim the region
    intake_primary_span_deg: tuple[float, float] = (-64.0, -16.0)    # polar extent about the shaft axis
    intake_secondary_span_deg: tuple[float, float] = (-69.0, -10.0)
    intake_primary_depth: float = 0.019      # how far the port reaches in from its timing edges
    intake_secondary_depth: float = 0.022
    intake_primary_runner_area: float = 8.5e-4
    intake_secondary_runner_area: float = 11.0e-4
    exhaust_runner_area: float = 19.6e-4
    port_pocket_depth: float = 0.022

    # ---- spark plugs ----------------------------------------------------------
    plug_leading_offset: float = 0.018      # along the bore, past the minor axis in the direction of rotation
    plug_trailing_offset: float = 0.030     # along the bore, before the minor axis
    plug_thread_d: float = 0.014

    # ---- flywheel and rotating assembly ---------------------------------------
    flywheel_mass: float = 8.6
    flywheel_radius: float = 0.140
    flywheel_thickness: float = 0.028
    front_pulley_radius: float = 0.065

    # ---- published performance (used only for comparison / calibration) -------
    pub_torque_nm: float = 294.0
    pub_torque_rpm: float = 5000.0
    pub_power_kw: float = 190.0             # 255 hp SAE, US spec
    pub_power_rpm: float = 6500.0
    pub_boost_torque_pa: float = 0.69e5     # ~10 psi gauge at the torque peak
    pub_boost_power_pa: float = 0.627e5     # 62.7 kPa at 6500 rpm
    redline_rpm: float = 8000.0
    rev_limit_rpm: float = 8100.0           # fuel cut
    idle_rpm: float = 725.0

    # ---- derived --------------------------------------------------------------
    @property
    def K(self) -> float:
        return self.R / self.e

    @property
    def displacement(self) -> float:
        """Swept volume of one chamber, V = 3*sqrt(3)*e*R*b."""
        return 3.0 * np.sqrt(3.0) * self.e * self.R * self.b

    @property
    def v_min(self) -> float:
        """Minimum chamber volume implied by the compression ratio."""
        return self.displacement / (self.compression_ratio - 1.0)

    @property
    def v_max(self) -> float:
        return self.v_min + self.displacement

    @property
    def stationary_gear_pitch_r(self) -> float:
        return 2.0 * self.e

    @property
    def rotor_gear_pitch_r(self) -> float:
        return 3.0 * self.e

    @property
    def gear_module(self) -> float:
        return 2.0 * self.rotor_gear_pitch_r / self.rotor_gear_teeth

    @property
    def rotor_z(self) -> tuple[float, float]:
        """Axial centre of the front and rear rotor (engine frame, +z to the rear)."""
        h = 0.5 * (self.b + self.intermediate_housing_t)
        return (-h, +h)

    @property
    def z_front_face(self) -> float:
        return self.rotor_z[0] - 0.5 * self.b - self.front_housing_t

    @property
    def z_rear_face(self) -> float:
        return self.rotor_z[1] + 0.5 * self.b + self.rear_housing_t


# kind, note/source
PROVENANCE: dict[str, tuple[str, str]] = {}


def _p(kind: str, note: str, *names: str) -> None:
    for n in names:
        PROVENANCE[n] = (kind, note)


FSM = "Mazda 1993 RX-7 Workshop Manual, Technical Data (foxed.ca/rx7manual)"
YAM = "K. Yamamoto, Rotary Engine, 1981"

_p("published", "Task brief; 13B trochoid R + a = 105 mm, e = 15 mm, b = 80 mm, 654 cc per chamber. " + YAM
   + " gives the production bore as a 3 mm parallel offset of an R = 102 mm trochoid; modelled here as a pure R = 105 mm epitrochoid",
   "R", "e", "b", "n_rotors")
_p("published", FSM + ": compression ratio 9.0:1", "compression_ratio")
_p("published", FSM + ": main journal 43 mm, rotor journal 74 mm", "main_journal_d", "rotor_journal_d")
_p("published", "34 / 51 teeth (automotivetechinfo.com 'Rotary Engines'; not a Mazda document)",
   "stationary_gear_teeth", "rotor_gear_teeth")
_p("published", "13B-REW port timing: MotoIQ 'Project FD RX7 Restomod pt.13', rx7club 'Limits of stock ports?'; "
   "same figures in Mazda's 1991 RX-7 technical data (the 1993 manual prints the intake values as BTDC, a misprint)",
   "intake_primary_open_deg", "intake_secondary_open_deg", "intake_close_deg", "exhaust_open_deg", "exhaust_close_deg")
_p("published", "stock rotor weighed 4433 g (MotoIQ 'Project FD RX7 Restomod pt.12')", "rotor_mass")
_p("literature", YAM + " p.19: flank clearance 'generally set at approximately 0.5 mm' (not REW-specific)",
   "rotor_flank_clearance")
_p("published", FSM + ": side clearance 0.12-0.21 mm total", "rotor_side_clearance")
_p("published", FSM + ": apex seal 2.0 mm wide, 8.0-8.5 mm high; corner seal 11.0 mm", "apex_seal_thickness",
   "apex_seal_height", "corner_seal_d")
_p("literature", YAM + " figs 4.18/4.56: leading plug ~18 mm past the minor axis, trailing ~30 mm before it "
   "(Mazda research engine, read off graphs; production REW positions not found)", "plug_leading_offset",
   "plug_trailing_offset")
_p("published", "NGK BUR7EQP / BUR9EQP, 14 mm thread", "plug_thread_d")
_p("published", "19 lb / 8.6 kg for 1993-95 (Racing Beat flywheel listing)", "flywheel_mass")
_p("published", "190 kW (255 bhp) at 6500 rpm, 294 Nm at 5000 rpm (SAE Automotive Engineering International, 1999; motorreviewer.com)",
   "pub_torque_nm", "pub_torque_rpm", "pub_power_kw", "pub_power_rpm")
_p("published", "about 10 psi from 1800 rpm (Wikipedia 'Mazda RX-7')", "pub_boost_torque_pa")
_p("published", "62.7 kPa boost at 6500 rpm on the 255 PS engine (SAE AEI, 1999)", "pub_boost_power_pa")
_p("published", FSM + " / 1993 Service Highlights: idle 700-750 rpm, fuel cut 8100 rpm", "idle_rpm", "rev_limit_rpm",
   "redline_rpm")
_p("estimate", "front/intermediate/rear thickness guessed from Racing Beat resurfacing minimums for 1971-85 housings "
   "(39.8 / 49.7 / 59.8 mm); FD values not found", "front_housing_t", "intermediate_housing_t", "rear_housing_t")
_p("estimate", "outlet of the exhaust port is about 50 mm round (forum figure); width at the bore not found",
   "exhaust_runner_area", "exhaust_port_width")
_p("estimate", YAM + ": recess is a 'bathtub', deeper on the leading side; footprint and bias are my choice, "
   "depth is solved for the compression ratio", "recess_length_frac", "recess_width_frac", "recess_leading_bias")


def provenance_table(spec: EngineSpec | None = None) -> list[tuple[str, object, str, str]]:
    """(field, value, kind, note) for every field of the spec."""
    spec = spec or EngineSpec()
    rows = []
    for f in fields(spec):
        kind, note = PROVENANCE.get(f.name, ("estimate", "no source found; engineering estimate"))
        rows.append((f.name, getattr(spec, f.name), kind, note))
    return rows


@dataclass(frozen=True)
class Frame:
    """Engine-frame conventions, shared by geometry, MJCF and thermodynamics.

    +z  eccentric-shaft axis, pointing to the rear (flywheel end)
    +x  major axis of the trochoid ("up" in the car)
    +y  minor axis, towards the spark plugs (left side of the car)

    The shaft turns positive about +z (clockwise seen from the front of the car,
    like the real engine).  ``theta = 0`` is firing TDC of the front rotor's
    chamber 0.  The eccentric of rotor ``r`` points along ``theta + ecc_phase[r]``.
    """

    ecc_phase: tuple[float, float] = (0.5 * np.pi, 1.5 * np.pi)
    fire_deg: tuple[tuple[float, float, float], tuple[float, float, float]] = field(
        default=((0.0, 720.0, 360.0), (900.0, 540.0, 180.0)))


FRAME = Frame()
