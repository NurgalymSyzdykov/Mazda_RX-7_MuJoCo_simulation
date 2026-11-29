"""Vehicle data for the 1993 US-spec Mazda RX-7 (FD3S) R1, 5-speed manual, 255 hp.

Every number is SI.  ``PROVENANCE`` tags each field:

* ``published``  - Mazda, or a measurement of the real car
* ``literature`` - published data on comparable cars or tyres, or general engineering practice
* ``derived``    - computed from published figures
* ``estimate``   - a judgement call; nothing reliable found
* ``calibrated`` - tuned so the model reproduces a published behaviour (named in the README)
* ``choice``     - a setting of the simulation or of the test driver, not a property of the car

Engine and turbo data live in ``powertrain.EngineSpec`` and ``turbo.TurboSpec``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

G = 9.80665
RHO_AIR = 1.225


@dataclass(frozen=True)
class DrivelineSpec:
    gears: tuple[float, ...] = (3.483, 2.015, 1.391, 1.000, 0.719)
    reverse: float = 3.288
    final_drive: float = 4.100
    clutch_set_load: float = 7220.0       # diaphragm clamp load [N]
    clutch_mu: float = 0.32               # organic facing on cast iron
    clutch_bite: tuple[float, float] = (0.25, 0.75)   # pedal travel over which capacity goes full -> zero
    shift_time: float = 0.25              # box is in neutral this long during a gear change [s]
    engage_time: float = 0.15             # automatic mode: time to let the clutch pedal up [s]
    # Torsen: |T_left - T_right| <= (TBR - 1) / (TBR + 1) * |input torque| + preload
    tbr_drive: float = 3.0
    tbr_coast: float = 2.5
    diff_preload: float = 10.0            # [Nm]
    # losses: proportional mesh loss per stage plus speed-dependent drag
    eff_gear: float = 0.97                # indirect gears (two meshes); 4th is direct
    eff_direct: float = 0.985
    eff_final: float = 0.95               # hypoid final drive
    drag_torque: float = 5.0              # at the wheels: bearings and seals [Nm]
    drag_speed: float = 0.040             # at the wheels: oil churning [Nm per rad/s of wheel speed]
    # automatic test driver
    auto_upshift_rpm: float = 7800.0
    auto_downshift_rpm: float = 3000.0
    launch_rpm: float = 5000.0

    @property
    def clutch_capacity(self) -> float:
        """Static torque capacity: two faces x friction x clamp load x mean radius [Nm]."""
        return 2.0 * self.clutch_mu * self.clutch_set_load * 0.25 * (0.236 + 0.160)


@dataclass(frozen=True)
class TyreSpec:
    """Bridgestone Expedia S-07 225/50ZR16, the R1's tyre, as a Magic Formula with combined slip.

    No measured data for this tyre was found.  Shapes and stiffnesses are estimates typical of a
    low-profile performance street tyre.  The grip level is calibrated: one factor (``grip_cal``)
    scales both peak friction coefficients from what I assumed at first (``mu_y_prior``,
    ``mu_x_prior``) so that the car pulls the published 0.95 g on a 200 ft skidpad.  Braking and
    acceleration are not calibrated to; the validation report shows both sets of results.
    """

    radius: float = 0.3157                # unloaded: 16 in rim + 2 x 112.5 mm sidewall
    width: float = 0.225
    k_vert: float = 250e3                 # [N/m]
    c_vert: float = 1500.0                # [N s/m]
    fz0: float = 3350.0                   # reference load [N]
    # lateral
    grip_cal: float = 1.115               # calibrated grip factor (see above); 1.0 = the priors
    mu_y: float = 1.02 * 1.115            # peak friction at the reference load
    mu_y_prior: float = 1.02
    load_sens: float = 0.12               # peak friction lost per unit (Fz/Fz0 - 1)
    cy: float = 1.45
    ey: float = -0.6
    ky_max: float = 24.0                  # peak cornering stiffness / Fz0 [1/rad]
    ky_load: float = 2.0                  # load (in Fz0) at which cornering stiffness peaks
    camber_stiffness: float = 0.9         # camber thrust / Fz [1/rad]
    # longitudinal
    mu_x: float = 1.10 * 1.115
    mu_x_prior: float = 1.10
    cx: float = 1.55
    ex: float = -0.3
    kx: float = 26.0                      # slip stiffness / Fz [-]
    # transient and moments
    relax_x: float = 0.15                 # relaxation length [m]
    relax_y: float = 0.40
    trail: float = 0.035                  # pneumatic trail at small slip [m]
    v_low: float = 2.0                    # low-speed regularisation [m/s]
    # rolling resistance f = rr0 + rr2 * v^2 (v in m/s): generic passenger-tyre formula at 2.2 bar
    pressure_bar: float = 2.2
    # two other published fits, for the sensitivity study (rr0, rr2 with v in m/s):
    rr_alt: tuple[float, float] = (0.0136, 5.18e-7)        # Wong: 0.0136 + 0.4e-7 V^2, V in km/h (meant for up to 150 km/h)
    rr_stuttgart: tuple[float, float] = (0.010, 1.04e-5)   # f0 + 3.24 fs (V / 100 mph)^2.5 with f0 = 0.010, fs = 0.005
    #                                                        (Gillespie), as a v^2 curve through its value at 256 km/h
    rr_override: tuple[float, float] | None = None    # (rr0, rr2) to use instead of the pressure formula

    @property
    def rr0(self) -> float:
        return self.rr_override[0] if self.rr_override else 0.005 + 0.01 / self.pressure_bar

    @property
    def rr2(self) -> float:
        return self.rr_override[1] if self.rr_override else 0.0095 / self.pressure_bar / (100.0 / 3.6) ** 2


@dataclass(frozen=True)
class BrakeSpec:
    """Hydraulics from Mazda's data; torque = 2 x pad friction x pressure x piston area x radius."""

    disc_d: float = 0.294                 # front and rear
    piston_d_front: float = 0.0361        # four-piston fixed caliper: two pistons each side
    piston_d_rear: float = 0.0349         # single-piston floating caliper
    pad_mu: float = 0.38
    eff_radius: float = 0.121             # centre of the pad on the disc [m]
    prop_knee: float = 3.92e6             # rear pressure follows the front up to here [Pa] ...
    prop_slope: float = 0.40              # ... and rises at this slope above it
    max_pressure: float = 12.0e6          # line pressure at full pedal [Pa]
    apply_time: float = 0.06              # line pressure follows the pedal with this lag [s]
    handbrake_torque: float = 1500.0      # per rear wheel at full lever [Nm]
    abs_enabled: bool = True
    # ABS controller: Mazda publishes the layout, not the logic.  These settings were chosen by a
    # sweep for the shortest stops on dry and on low-grip surfaces (as the real unit is tuned).
    abs_slip_on: float = 0.12             # a channel releases when its wheel slips more than this
    abs_slip_off: float = 0.06            # ... and re-applies once slip is back under this
    abs_drop: float = 0.22                # fraction of pressure released per step
    abs_hold_time: float = 0.02           # wait this long before judging the wheel again [s]
    abs_build_rate: float = 5.0           # re-apply rate, pressure fraction per second
    abs_min_speed: float = 2.0            # ABS does nothing below this [m/s]
    abs_rear_select_low: bool = True      # 3-channel: both rear brakes follow the wheel nearer to locking

    @property
    def torque_per_pa_front(self) -> float:
        return 2.0 * self.pad_mu * 2.0 * (np.pi / 4 * self.piston_d_front**2) * self.eff_radius

    @property
    def torque_per_pa_rear(self) -> float:
        return 2.0 * self.pad_mu * (np.pi / 4 * self.piston_d_rear**2) * self.eff_radius

    def torques(self, pedal: float) -> tuple[float, float]:
        """(front, rear) brake torque per wheel at a pedal position, before ABS [Nm]."""
        pf = pedal * self.max_pressure
        pr = pf if pf <= self.prop_knee else self.prop_knee + self.prop_slope * (pf - self.prop_knee)
        return self.torque_per_pa_front * pf, self.torque_per_pa_rear * pr


@dataclass(frozen=True)
class AeroSpec:
    cd: float = 0.31
    frontal_area: float = 1.79
    cl_front: float = 0.04
    cl_rear: float = 0.01


@dataclass(frozen=True)
class AntiRollBar:
    """Hollow torsion bar.  Diameters are Mazda's; the lever geometry is estimated."""

    d_outer: float
    d_inner: float
    length: float                         # twisting length [m]
    lever: float                          # arm from the bar axis to the drop link [m]
    motion_ratio: float                   # drop-link travel / wheel travel
    efficiency: float = 0.7               # bushings and arm bending lose part of the ideal stiffness

    def roll_stiffness(self, track: float) -> float:
        """Roll stiffness the bar adds at the axle [Nm/rad]."""
        j = np.pi / 32.0 * (self.d_outer**4 - self.d_inner**4)
        k_twist = 79.0e9 * j / self.length
        return self.efficiency * k_twist * (self.motion_ratio * track / self.lever) ** 2


@dataclass(frozen=True)
class CarSpec:
    """1993 US-spec RX-7 R1 (FD3S), 5-speed manual."""

    # ---- dimensions --------------------------------------------------------------
    wheelbase: float = 2.425
    track_front: float = 1.460
    track_rear: float = 1.460
    length: float = 4.280
    width: float = 1.750
    height: float = 1.230
    # ---- mass ----------------------------------------------------------------------
    curb_mass: float = 1288.0
    driver_mass: float = 75.0
    front_weight_frac: float = 0.50       # of the curb car
    cg_height: float = 0.460
    yaw_radius_factor: float = 0.97       # Izz = factor * m * a * b
    pitch_inertia_ratio: float = 0.93     # Iyy / Izz
    roll_inertia: float = 370.0           # whole car about its CG [kg m^2]
    driver_pos: tuple[float, float, float] = (-0.45, 0.36, 0.40)   # from mid-wheelbase on the ground (LHD)
    # ---- unsprung, per corner: 45 kg in total ------------------------------------------
    wheel_mass: float = 7.0               # 16x8JJ alloy
    tyre_mass: float = 10.0
    hub_rotating_mass: float = 8.0        # disc + hub flange
    wheel_spin_inertia: float = 1.10      # wheel + tyre + disc about the axle [kg m^2]
    upright_mass: float = 14.0            # knuckle + caliper + bearing
    lower_arm_mass: float = 6.0           # the arms' share that moves with the wheel
    # ---- suspension -------------------------------------------------------------------
    wheel_rate_front: float = 18.56e3     # at the wheel [N/m] (106 lb/in)
    wheel_rate_rear: float = 18.56e3
    spring_rate_front: float = 47.1e3     # at the spring [N/m]; only used to report the motion ratio
    spring_rate_rear: float = 34.2e3
    damping_ratio_front: float = 0.35
    damping_ratio_rear: float = 0.35
    arb_front: AntiRollBar = AntiRollBar(0.0286, 0.0210, 0.85, 0.28, 0.55)
    arb_rear: AntiRollBar = AntiRollBar(0.0173, 0.01219, 0.80, 0.20, 0.60)
    bump_travel: float = 0.075            # to the bump stop [m]
    droop_travel: float = 0.085
    static_camber_front: float = np.radians(5.0 / 60.0)
    static_camber_rear: float = np.radians(-(1.0 + 13.0 / 60.0))
    static_toe_front: float = np.radians(3.0 / 60.0)    # toe-in positive, per wheel
    static_toe_rear: float = np.radians(5.0 / 60.0)
    kingpin_inclination: float = np.radians(13.0 + 55.0 / 60.0)
    caster: float = np.radians(6.0 + 5.0 / 60.0)
    # ---- steering ----------------------------------------------------------------------
    steering_ratio: float = 15.0          # handwheel angle / mean road-wheel angle
    steering_turns: float = 2.9           # lock to lock
    rack_travel: float = 0.080            # each way [m] (160 mm stroke)
    handwheel_rate: float = np.radians(900.0)   # fastest the test drivers turn the wheel [rad/s]
    # ---- sub-specs -----------------------------------------------------------------------
    tyre: TyreSpec = field(default_factory=TyreSpec)
    brakes: BrakeSpec = field(default_factory=BrakeSpec)
    aero: AeroSpec = field(default_factory=AeroSpec)
    driveline: DrivelineSpec = field(default_factory=DrivelineSpec)
    timestep: float = 1.0e-3

    # ---- derived -------------------------------------------------------------------------
    @property
    def unsprung_corner(self) -> float:
        return self.wheel_mass + self.tyre_mass + self.hub_rotating_mass + self.upright_mass + self.lower_arm_mass

    @property
    def wheel_rotating_mass(self) -> float:
        return self.wheel_mass + self.tyre_mass + self.hub_rotating_mass

    @property
    def test_mass(self) -> float:
        return self.curb_mass + self.driver_mass

    @property
    def cg_x(self) -> float:
        """CG of the curb car ahead of mid-wheelbase [m]."""
        return (self.front_weight_frac - 0.5) * self.wheelbase

    @property
    def loaded_radius(self) -> float:
        return self.tyre.radius - 0.25 * self.test_mass * G / self.tyre.k_vert

    @property
    def max_road_wheel_angle(self) -> float:
        """Mean of inner and outer road-wheel angle at full lock."""
        return self.steering_turns * np.pi / self.steering_ratio

    @property
    def arb_roll_front(self) -> float:
        return self.arb_front.roll_stiffness(self.track_front)

    @property
    def arb_roll_rear(self) -> float:
        return self.arb_rear.roll_stiffness(self.track_rear)

    @property
    def motion_ratios(self) -> tuple[float, float]:
        """Spring travel / wheel travel implied by the wheel rate and the spring rate."""
        return (float(np.sqrt(self.wheel_rate_front / self.spring_rate_front)),
                float(np.sqrt(self.wheel_rate_rear / self.spring_rate_rear)))


# kind, source/note
PROVENANCE: dict[str, tuple[str, str]] = {}


def _p(kind: str, note: str, *names: str) -> None:
    for n in names:
        PROVENANCE[n] = (kind, note)


def provenance(name: str) -> tuple[str, str]:
    return PROVENANCE.get(name, ("estimate", ""))


def provenance_table(obj, prefix: str = "") -> list[tuple[str, object, str, str]]:
    rows = []
    for f in fields(obj):
        v = getattr(obj, f.name)
        if hasattr(v, "__dataclass_fields__"):
            rows += provenance_table(v, prefix + f.name + ".")
        else:
            rows.append((prefix + f.name, v, *provenance(prefix + f.name)))
    return rows


SH = "Mazda 1993 RX-7 Service Highlights"
WM = "Mazda 1993 RX-7 Workshop Manual, technical data"
UKB = "Mazda UK RX-7 brochure, 1993"
RT = "Road & Track road test, April 1992"
MT = "Motor Trend, July and August 1993"
CD = "Car and Driver comparison test, September 1993"
NHTSA = "SAE 1999-01-1336, measured vehicle inertial parameters (NHTSA)"

_p("published", f"{UKB}; Motor Trend and Road & Track data panels", "wheelbase", "track_front", "track_rear", "length",
   "width", "height")
_p("published", f"R1 weighed at 2840 lb by {CD}; Mazda's base curb weight is 2800 lb", "curb_mass")
_p("published", "50/50 (Mazda; Motor Trend, Car and Driver).  Road & Track measured 48/52 with driver", "front_weight_frac")
_p("estimate", "not published (Mazda: '25 mm lower than the previous car').  " + NHTSA + " lists 0.485-0.507 m for the "
   "MR2, 280ZX and Fiero; the FD is lower and wider", "cg_height")
_p("literature", NHTSA + ": Izz/(m a b) is 0.94-0.98 for the mid-engined MR2 and Fiero, 1.17 for the 280ZX", "yaw_radius_factor")
_p("literature", NHTSA + ": pitch/yaw inertia 0.90-0.95 for the same cars", "pitch_inertia_ratio")
_p("literature", NHTSA + ": roll inertia 329-375 kg m2 for cars of 1090-1295 kg", "roll_inertia")
_p("published", f"{UKB}: '16x8JJ alloy wheels each weigh only 7kg', tyres 'less than 10.5kg each'", "wheel_mass", "tyre_mass")
_p("derived", f"{UKB}: 'each wheel assembly now weighs only 45kg'; the split between parts is my estimate",
   "hub_rotating_mass", "upright_mass", "lower_arm_mass")
_p("estimate", "from the masses above at representative radii", "wheel_spin_inertia")
_p("published", "106 lb/in at the wheel, front and rear (Motor Sport road test, March 1993)", "wheel_rate_front", "wheel_rate_rear")
_p("derived", f"{SH}: front spring wire 12.4 mm, coil 104.9 mm, 4.27 active coils; rear 12.2 / 114.7 / 4.21.  "
   "k = G d^4 / (8 D^3 n) with G = 78.5 GPa", "spring_rate_front", "spring_rate_rear")
_p("derived", f"{SH}: 28.6 mm hollow front bar, 17.3 mm hollow rear bar; bores 21.0 and 12.2 mm from Racing Beat via "
   "robrobinette.com; lever lengths, motion ratios and a 0.7 efficiency are estimates", "arb_front", "arb_rear")
_p("published", f"{SH} alignment table (unladen)", "static_camber_front", "static_camber_rear", "static_toe_front",
   "static_toe_rear", "kingpin_inclination", "caster")
_p("published", f"{RT}: overall ratio 15.0:1; {SH}: 2.9 turns, rack stroke 160 mm", "steering_ratio", "steering_turns", "rack_travel")
_p("published", f"{WM}", "driveline.gears", "driveline.reverse")
_p("published", f"{SH}: 4.100 (41/10 teeth)", "driveline.final_drive")
_p("published", f"{SH}: diaphragm set load 7,220 N; disc 236 x 160 mm", "driveline.clutch_set_load")
_p("literature", "Torsen says its Type-1 (worm-gear) units run 2.8:1 to 4:1; Mazda gives no number for the FD",
   "driveline.tbr_drive", "driveline.tbr_coast")
_p("literature", "typical figures for a manual gearbox and a hypoid axle; chassis-dyno rules of thumb (15 %) also "
   "include tyre losses on the rollers", "driveline.eff_gear", "driveline.eff_direct", "driveline.eff_final")
_p("published", f"{SH}: 294 mm ventilated discs; four-piston front calipers, bore 36.1 mm; single-piston rear, bore 34.9 mm",
   "brakes.disc_d", "brakes.piston_d_front", "brakes.piston_d_rear")
_p("published", f"{SH}: proportioning valve switches at 3,920 kPa; slope from its two check points", "brakes.prop_knee",
   "brakes.prop_slope")
_p("published", f"{SH}: four-sensor, three-channel ABS with select-low on the rear axle", "brakes.abs_enabled",
   "brakes.abs_rear_select_low")
_p("published", f"{UKB}: Cd 0.31, front lift 0.04, rear lift 0.01 (car with front and rear spoilers, as the R1)",
   "aero.cd", "aero.cl_front", "aero.cl_rear")
_p("literature", "1.79 m2, from an AutoSpeed article seen only as a search snippet", "aero.frontal_area")
_p("published", f"225/50ZR16 Bridgestone Expedia S-07 on the R1 ({MT}; {CD}); 220 kPa ({SH})", "tyre.radius", "tyre.width",
   "tyre.pressure_bar")
_p("calibrated", "one grip factor on both friction peaks, set so that the car reaches the 0.95 g that Road & Track "
   "measured for the R1 on a 200 ft skidpad", "tyre.grip_cal", "tyre.mu_y", "tyre.mu_x")
_p("estimate", "starting values for a 1993 ultra-high-performance street tyre; the longitudinal peak is put 8 % above "
   "the lateral one, as is usual in published Magic Formula data sets", "tyre.mu_y_prior", "tyre.mu_x_prior")
_p("literature", "generic formula for passenger tyres (engineeringtoolbox.com): 0.005 + (0.01 + 0.0095 (v/100 km/h)^2) / p[bar]",
   "tyre.rr_alt")

# ---- the rest: estimates, with the reasoning, and choices
_p("choice", "one 75 kg driver, as in most road tests; no passenger, full tank assumed in the curb weight", "driver_mass")
_p("estimate", "left-hand drive: seat a little behind mid-wheelbase, 0.36 m left of the centreline, hip height 0.40 m", "driver_pos")
_p("estimate", "typical of a firm road damper; R1 dampers are stiffer than the base car's but no curves were found",
   "damping_ratio_front", "damping_ratio_rear")
_p("published", f"{SH}", "arb_front.d_outer", "arb_rear.d_outer")
_p("literature", "bore of the hollow bars, from Racing Beat via robrobinette.com", "arb_front.d_inner", "arb_rear.d_inner")
_p("estimate", "bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms",
   "arb_front.length", "arb_front.lever", "arb_front.motion_ratio", "arb_front.efficiency",
   "arb_rear.length", "arb_rear.lever", "arb_rear.motion_ratio", "arb_rear.efficiency")
_p("estimate", "typical sports-car travel to the bump and droop stops", "bump_travel", "droop_travel")
_p("choice", "how fast the scripted drivers can turn the wheel", "handwheel_rate")
_p("estimate", "typical of a 225/50R16 at 2.2 bar", "tyre.k_vert", "tyre.c_vert")
_p("choice", "reference load of the tyre data: a quarter of the test weight", "tyre.fz0")
_p("estimate", "Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data "
   "sets in Pacejka, Tyre and Vehicle Dynamics)", "tyre.load_sens", "tyre.cy", "tyre.ey", "tyre.ky_max", "tyre.ky_load",
   "tyre.camber_stiffness", "tyre.cx", "tyre.ex", "tyre.kx", "tyre.relax_x", "tyre.relax_y", "tyre.trail")
_p("choice", "numerical: slip is computed against at least this speed", "tyre.v_low")
_p("literature", "the formula Gillespie quotes (Fundamentals of Vehicle Dynamics): f0 + 3.24 fs (V/100 mph)^2.5, with "
   "f0 = 0.010 and fs = 0.005 as I remember its chart for this pressure (low confidence); used only for sensitivity",
   "tyre.rr_stuttgart")
_p("choice", "switch for the sensitivity study", "tyre.rr_override")
_p("estimate", "typical semi-metallic road pad", "brakes.pad_mu")
_p("derived", "294 mm disc less half the pad height", "brakes.eff_radius")
_p("estimate", "what a hard push gives; Mazda's check value is at least 7,750 kPa at 200 N on the pedal", "brakes.max_pressure")
_p("estimate", "", "brakes.apply_time", "brakes.handbrake_torque")
_p("estimate", "Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces",
   "brakes.abs_slip_on", "brakes.abs_slip_off", "brakes.abs_drop", "brakes.abs_hold_time", "brakes.abs_build_rate",
   "brakes.abs_min_speed")
_p("estimate", "organic facing on cast iron; with the published clamp load and disc size this gives 457 Nm capacity, "
   "1.55 times peak engine torque", "driveline.clutch_mu")
_p("estimate", "", "driveline.clutch_bite", "driveline.diff_preload")
_p("estimate", "a quick manual shift: 0.25 s out of gear plus 0.15 s letting the clutch up", "driveline.shift_time",
   "driveline.engage_time")
_p("estimate", "bearings, seals and oil churning; small next to the mesh losses", "driveline.drag_torque", "driveline.drag_speed")
_p("choice", "the test driver: shift just under the 8000 rpm red line, launch at 5000 rpm", "driveline.auto_upshift_rpm",
   "driveline.auto_downshift_rpm", "driveline.launch_rpm")
_p("choice", "1 ms; halving it changes the results by under 1 % (see the README)", "timestep")
