"""Zero-dimensional thermodynamic model of the six working chambers.

Each chamber is one well-mixed ideal-gas zone with states (mass, temperature, fresh-charge
mass).  Per step of shaft angle:

1. volume change, done exactly as an isentropic step (so compression is step-size independent)
2. flow through the intake side ports, the exhaust port, and past the apex seals
   (compressible orifice flow; port areas come from ``geometry.build_ports``)
3. Wiebe heat release, started by the leading spark
4. wall heat loss (Woschni-form coefficient)

Chamber pressure becomes a force on the rotor (``geometry.gas_force_*``); the same thing
expressed on the shaft is ``p * dV/dtheta``.

What this model is: a calibrated cycle simulation good for torque, power and pressure
traces.  What it is not: predictive.  No wave dynamics in the manifolds, no flame
geometry, no knock, no turbocharger (boost is an input).  See ``ThermoParams`` for which
numbers are estimates and which are calibrated.

All state arrays have shape ``batch + (6,)`` (front rotor chambers 0-2, rear 0-2), so the
same code runs one engine inside MuJoCo or hundreds of operating points at once for a sweep.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import geometry as g
from .specs import FRAME, EngineSpec

BAR = 1.0e5
RPM = 30.0 / np.pi      # rad/s -> rpm

PHASES = ("intake", "compression", "power", "exhaust")


@dataclass(frozen=True)
class ThermoParams:
    # ---- gas and fuel (textbook values) ---------------------------------------
    r_gas: float = 287.0
    gamma_300: float = 1.385            # ratio of specific heats at 300 K ...
    gamma_slope: float = 6.2e-5         # ... falling linearly with temperature [1/K]
    gamma_min: float = 1.23
    p_amb: float = 101325.0
    t_amb: float = 298.0
    lhv: float = 44.0e6
    afr_stoich: float = 14.7

    # ---- mixture and ignition (estimates) -------------------------------------
    lambda_part: float = 1.00           # part load: below ``lambda_part_p``
    lambda_part_p: float = 0.85e5
    lambda_wot: float = 0.84            # at ambient manifold pressure (AFR ~12.3)
    lambda_boost: float = 0.78          # at ``lambda_boost_p`` and above (AFR ~11.5)
    lambda_boost_p: float = 1.7e5
    spark_base_btdc: float = 8.0        # leading spark advance = base + rpm term + vacuum term - boost term
    spark_rpm_gain: float = 14.0        # deg added by ``spark_rpm_ref``
    spark_rpm_ref: float = 5000.0
    spark_vacuum_gain: float = 18.0     # deg per bar of manifold vacuum
    spark_boost_retard: float = 6.0     # deg per bar of boost
    trailing_split_deg: float = 15.0    # trailing plug fires this much after the leading one

    # ---- combustion (estimates) -------------------------------------------------
    comb_eff: float = 0.89              # fraction of the burnable fuel energy released
    burn_delay_deg: float = 8.0
    burn_duration_deg: float = 66.0     # at 0 rpm ...
    burn_duration_rpm_gain: float = 28.0   # ... plus this by 7000 rpm (shaft degrees)
    wiebe_a: float = 5.0
    wiebe_m: float = 2.0

    # ---- heat transfer (Woschni-form coefficient; multiplier is an estimate) ----
    t_wall: float = 450.0
    ht_scale: float = 1.0
    ht_velocity_factor: float = 2.28

    # ---- flow (estimates) ------------------------------------------------------
    cd_intake: float = 0.70
    cd_exhaust: float = 0.72
    leak_area: float = 0.5e-6           # equivalent orifice per apex seal [m^2]
    gamma_flow: float = 1.35

    # ---- tuned-intake charging (calibrated) ---------------------------------------
    # A 0-D model has no gas inertia in the runners, so it cannot produce the ram charging
    # of the real tuned intake.  The port sees manifold pressure times (1 + gain).  The gain
    # is a parabola in engine speed through three points: zero at ``ram_rpm[0]`` (no ram
    # effect at low speed) and the two values that make the model reproduce the published
    # torque at 5000 rpm and power at 6500 rpm.  Never negative.
    ram_rpm: tuple[float, float, float] = (1500.0, 5000.0, 6500.0)
    ram_gain: tuple[float, float, float] = (0.0, 0.1688, 0.1962)

    # ---- manifolds (estimates) --------------------------------------------------
    manifold_volume: float = 3.5e-3
    throttle_area: float = 5.52e-3      # wide open: 45 mm + 2 x 50 mm throats
    throttle_idle_area: float = 1.187e-5  # idle bypass, set for a 725 rpm idle
    cd_throttle: float = 0.82
    compressor_eff: float = 0.68
    intercooler_eff: float = 0.60
    charge_heating: float = 12.0        # K picked up in the manifold and ports
    exhaust_pipe_loss: float = 0.30e5   # back-pressure from pipe friction at 7000 rpm, 1 bar manifold
    exhaust_turbine_gain: float = 1.20  # back-pressure per unit of boost actually in the manifold
    t_exhaust_init: float = 1100.0

    # ---- friction: fmep [Pa] = f0 + f1*N + f2*N^2, N in 1000 rpm ------------------
    fmep0: float = 0.30e5
    fmep1: float = 0.22e5
    fmep2: float = 0.005e5


# "published" = a figure for this engine; "literature" = taken from, or fitted to, published data on
# other Mazda rotaries or common tuning practice; everything not listed is an estimate.
THERMO_PROVENANCE = {
    "textbook": ("r_gas", "gamma_300", "gamma_slope", "gamma_min", "p_amb", "t_amb", "lhv", "afr_stoich",
                 "ht_velocity_factor", "gamma_flow"),
    "published": ("throttle_area",),
    "literature": ("wiebe_a", "wiebe_m", "leak_area", "comb_eff", "lambda_wot", "lambda_boost",
                   "trailing_split_deg", "fmep0", "fmep1", "burn_duration_deg", "spark_base_btdc",
                   "exhaust_turbine_gain"),
    "calibrated": ("ram_gain", "throttle_idle_area"),
}

THERMO_SOURCES = {
    "wiebe_a": "a = 5, m = 2 'based on available published data for Wankel engines' (Univ. of Bath, SAE 2018-01-1452)",
    "wiebe_m": "same",
    "throttle_area": "throat diameters 45 mm + 2 x 50 mm (Mazda 1993 RX-7 workshop manual, technical data)",
    "leak_area": "1.5-2 mm2 per rotor (Picard's RENESIS model, via SAE 2018-01-0372); 1-2 mm2 per chamber in other "
                 "studies.  0.5 mm2 per apex = 1.5 mm2 per rotor",
    "comb_eff": "about 11 % of the fuel energy leaves unburned (Yamamoto 1981, fig 4.5)",
    "lambda_wot": "tuner targets: AFR 12.0 at 0 psi, 11.5 at 10 psi (Apexi Power FC FD3S tuning guide)",
    "lambda_boost": "same",
    "trailing_split_deg": "Power FC default split of 15 deg; NASA's turbocharged Mazda test used 10 deg (NTRS 19820013320)",
    "fmep0": "set for 0.8 bar at 2000 rpm and 1.07 bar at 2900 rpm; NASA measured 0.60-0.78 and 0.97-1.10 bar "
             "on a Mazda 12A (NTRS 19810007539)",
    "fmep1": "same",
    "fmep2": "small quadratic term; Yamamoto 1981 fig 4.1 shows friction rising faster than linearly",
    "burn_duration_deg": "90-100 deg in a 13B-size model with a = 6.9 (Energies 12, 4096); about 60 deg for 90 % burn "
                         "in NASA's rotary model (NTRS 19920011408)",
    "spark_base_btdc": "shaped like the Power FC default leading map: about 18 deg BTDC at 5000-6000 rpm near 10 psi",
    "exhaust_turbine_gain": "gives about 1.2 bar of back-pressure at rated power; SAE AEI (1999) implies roughly 1.3 bar",
    "ram_gain": "calibrated: see scripts/calibrate.py",
    "throttle_idle_area": "calibrated for a 725 rpm idle: see scripts/calibrate.py",
}


def provenance(name: str) -> str:
    for kind, names in THERMO_PROVENANCE.items():
        if name in names:
            return kind
    return "estimate"


# --------------------------------------------------------------------------- gas relations
def gamma_of(p: ThermoParams, T):
    return np.maximum(p.gamma_300 - p.gamma_slope * (np.asarray(T) - 300.0), p.gamma_min)


_FLOW_LIN = 0.985       # above this pressure ratio the flow function is made linear (smooth through zero)
_flow_consts: dict = {}


def flow_function(pr, gam: float):
    """Compressible orifice flow function Psi(p_down/p_up) for pr <= 1; linear near pr = 1 to stay smooth."""
    c = _flow_consts.get(gam)
    if c is None:
        c = _flow_consts[gam] = ((2.0 / (gam + 1.0)) ** (gam / (gam - 1.0)), 2.0 * gam / (gam - 1.0), 2.0 / gam,
                                 (gam + 1.0) / gam, 1.0 / (1.0 - _FLOW_LIN))
    crit, k, e1, e2, inv = c
    x = np.minimum(np.maximum(pr, crit), 1.0)
    xm = np.minimum(x, _FLOW_LIN)
    return np.sqrt(k * (xm ** e1 - xm ** e2)) * np.minimum((1.0 - x) * inv, 1.0)


def mass_flux(p_up, t_up, p_dn, r_gas: float, gam: float):
    """Mass flow per unit effective area from (p_up, t_up) into p_dn [kg/s/m^2] (0 if p_dn >= p_up)."""
    return p_up / np.sqrt(r_gas * t_up) * flow_function(p_dn / p_up, gam)


def flux_between(p_a, t_a, p_b, t_b, r_gas: float, gam: float):
    """Signed mass flux from reservoir a to b (negative = b to a), and the mask ``a -> b``."""
    fwd = p_a > p_b
    p_hi = np.where(fwd, p_a, p_b)
    f = p_hi / np.sqrt(r_gas * np.where(fwd, t_a, t_b)) * flow_function(np.where(fwd, p_b, p_a) / p_hi, gam)
    return np.where(fwd, f, -f), fwd


def spark_leading_deg(p: ThermoParams, rpm, p_man):
    """Cycle angle of the leading spark (negative = before TDC).  Estimated map, not Mazda's."""
    load = np.asarray(p_man) / BAR
    lim = lambda x, hi: np.minimum(np.maximum(x, 0.0), hi)
    adv = (p.spark_base_btdc + p.spark_rpm_gain * lim(np.asarray(rpm) / p.spark_rpm_ref, 1.0)
           + p.spark_vacuum_gain * lim(1.0 - load, 0.8) - p.spark_boost_retard * lim(load - 1.0, 1.5))
    return -adv


def burn_duration_deg(p: ThermoParams, rpm):
    return p.burn_duration_deg + p.burn_duration_rpm_gain * np.minimum(np.maximum(np.asarray(rpm) / 7000.0, 0.0), 1.3)


def lambda_of(p: ThermoParams, p_man):
    """Mixture strength against manifold pressure: stoichiometric at part load, rich at WOT and in boost."""
    return np.interp(np.asarray(p_man, dtype=float), [p.lambda_part_p, p.p_amb, p.lambda_boost_p],
                     [p.lambda_part, p.lambda_wot, p.lambda_boost])


def ram_gain(p: ThermoParams, rpm):
    """Intake charging gain against engine speed: the parabola through the three (rpm, gain) points."""
    (x0, x1, x2), (y0, y1, y2) = p.ram_rpm, p.ram_gain
    x = np.asarray(rpm, dtype=float)
    lagrange = (y0 * (x - x1) * (x - x2) / ((x0 - x1) * (x0 - x2)) + y1 * (x - x0) * (x - x2) / ((x1 - x0) * (x1 - x2))
                + y2 * (x - x0) * (x - x1) / ((x2 - x0) * (x2 - x1)))
    return np.where(x > x0, np.maximum(lagrange, 0.0), 0.0)


def fmep(p: ThermoParams, rpm):
    n = np.abs(np.asarray(rpm)) / 1000.0
    return p.fmep0 + p.fmep1 * n + p.fmep2 * n * n


def friction_torque(spec: EngineSpec, p: ThermoParams, rpm):
    """Friction torque magnitude [Nm]: each rotor completes one cycle per shaft revolution."""
    return fmep(p, rpm) * spec.displacement * spec.n_rotors / g.TWO_PI


def charge_temperature(p: ThermoParams, p_up):
    """Temperature of the charge after compressor and intercooler."""
    pr = np.maximum(np.asarray(p_up) / p.p_amb, 1.0)
    rise = p.t_amb * (pr ** 0.286 - 1.0) / p.compressor_eff
    return p.t_amb + (1.0 - p.intercooler_eff) * rise + p.charge_heating


def throttle_area(p: ThermoParams, throttle):
    th = np.minimum(np.maximum(np.asarray(throttle, dtype=float), 0.0), 1.0)
    return p.throttle_idle_area + (p.throttle_area - p.throttle_idle_area) * (1.0 - np.cos(0.5 * np.pi * th))


def phase_index(phi_deg, events: dict, spark_deg=-18.0):
    """0 intake, 1 compression, 2 power (combustion + expansion), 3 exhaust."""
    phi = np.asarray(phi_deg, dtype=float)
    out = np.full(phi.shape, 3, dtype=int)
    out = np.where((phi >= events["io_secondary"]) & (phi < events["ic"]), 0, out)
    out = np.where((phi >= events["ic"]) & (phi < spark_deg), 1, out)
    out = np.where((phi >= spark_deg) & (phi < events["eo"]), 2, out)
    return out


# --------------------------------------------------------------------------- tables
class PortTables:
    """Effective port areas and wall area against cycle angle (shared, read-only)."""

    def __init__(self, spec: EngineSpec, params: ThermoParams):
        ports = g.build_ports(spec)
        self.events = ports.events_deg
        self.phi = ports.phi_deg
        self.dphi = float(self.phi[1] - self.phi[0])
        a_in = (np.minimum(ports.area_primary, spec.intake_primary_runner_area)
                + np.minimum(ports.area_secondary, spec.intake_secondary_runner_area))
        self.a_intake = params.cd_intake * a_in
        self.a_exhaust = params.cd_exhaust * np.minimum(ports.area_exhaust, spec.exhaust_runner_area)
        self.a_wall = g.chamber_wall_area(spec, self.phi)
        self.geometric = ports

    def _lookup(self, table, phi_deg):
        x = (np.asarray(phi_deg) + 540.0) / self.dphi
        i = np.minimum(np.maximum(x.astype(int), 0), len(table) - 2)
        f = x - i
        return table[i] * (1.0 - f) + table[i + 1] * f

    def intake(self, phi_deg):
        return self._lookup(self.a_intake, phi_deg)

    def exhaust(self, phi_deg):
        return self._lookup(self.a_exhaust, phi_deg)

    def wall(self, phi_deg):
        return self._lookup(self.a_wall, phi_deg)


# --------------------------------------------------------------------------- the model
class WankelThermo:
    """State and update of the six chambers plus the intake manifold."""

    def __init__(self, spec: EngineSpec | None = None, params: ThermoParams | None = None, batch: tuple = (),
                 manifold: str = "dynamic"):
        self.spec = spec or EngineSpec()
        self.p = params or ThermoParams()
        self.tables = PortTables(self.spec, self.p)
        self.batch = tuple(batch)
        self.manifold_mode = manifold
        self.fire = g.FIRE_DEG.reshape(6)
        self._nb = np.array([[1, 2], [2, 0], [0, 1], [4, 5], [5, 3], [3, 4]])   # leading / trailing neighbours
        self._lead, self._trail = self._nb[:, 0], self._nb[:, 1]
        # direction of each flank's midpoint at theta = 0 (it turns at 1/3 shaft speed)
        self._psi0 = np.array([FRAME.ecc_phase[r] / 3.0 + (j + 0.5) * g.THIRD for r in range(2) for j in range(3)])
        self._k23 = np.pi / 180.0 * (2.0 / 3.0)
        self._ht_c = self.p.ht_scale * 130.0 * self.spec.b ** -0.2 * BAR ** -0.8
        self.reset()

    # ---- state
    def reset(self, theta: float = 0.0, p_man=None):
        sp, p = self.spec, self.p
        shape = self.batch + (6,)
        phi = g.wrap_phi(np.degrees(theta) - self.fire)
        V = g.chamber_volume(sp, phi)
        self.T = np.full(shape, 360.0)
        self.m = np.broadcast_to(p.p_amb * V / (p.r_gas * 360.0), shape).copy()
        self.mf = 0.9 * self.m                        # fresh-charge mass (air + fuel)
        self.q_tot = np.zeros(shape)                  # energy this charge will release [J]
        self.mf_lat = np.zeros(shape)
        self.phi_burn = np.full(shape, 1e9)           # start of heat release (cycle angle)
        self.dur = np.full(shape, 80.0)
        self.xb = np.zeros(shape)
        self.spark_phi = np.full(shape, -18.0)        # last leading-spark angle, for display
        self.p_man = np.full(self.batch, p.p_amb if p_man is None else p_man, dtype=float)
        # gas pushed back through the intake ports waits in the runner and is drawn in first
        self.pool_m = np.zeros(self.batch + (2,))     # per rotor: mass, fresh mass, mass * temperature
        self.pool_mf = np.zeros(self.batch + (2,))
        self.pool_mt = np.zeros(self.batch + (2,))
        self.t_exh = np.full(self.batch, p.t_exhaust_init)
        self.theta = float(theta)
        self.P = self.m * p.r_gas * self.T / V
        self.V = np.broadcast_to(V, shape).copy()
        self.phi = np.broadcast_to(phi, shape).copy()
        z = np.zeros(self.batch)
        self.flow = dict(intake=z, air=z, exhaust=z, throttle=z, fuel=z)
        self.q_wall_rate = np.zeros(self.batch)

    # ---- one step of shaft angle
    def advance(self, theta_new: float, omega, throttle, boost):
        """Advance all chambers from ``self.theta`` to ``theta_new`` (rad) at shaft speed ``omega`` (rad/s).

        ``throttle`` in 0..1, ``boost`` = gauge pressure available upstream of the throttle [Pa].
        Returns chamber pressures at the new angle.
        """
        sp, p, tb = self.spec, self.p, self.tables
        dth = theta_new - self.theta
        omega = np.maximum(np.asarray(omega, dtype=float), 1.0)[..., None]
        if dth <= 0.0:                                # stalled or turning backwards: nothing to update
            return self.P
        dt = dth / omega                              # (..., 1)
        rpm = omega * RPM
        R = p.r_gas

        phi0 = np.mod(np.degrees(self.theta) - self.fire + 540.0, 1080.0) - 540.0
        dphi = np.degrees(dth)
        phi1 = phi0 + dphi
        phim = np.mod(phi0 + 0.5 * dphi + 540.0, 1080.0) - 540.0
        hd = 0.5 * sp.displacement
        V0 = sp.v_min + hd * (1.0 - np.cos(phi0 * self._k23))
        V1 = sp.v_min + hd * (1.0 - np.cos(phi1 * self._k23))

        m, T, mf = self.m, self.T, self.mf
        gam = gamma_of(p, T)
        cv = R / (gam - 1.0)

        # 1) volume change, isentropic
        T = T * (V0 / V1) ** (gam - 1.0)
        P = m * R * T / V1

        # 2) flows --------------------------------------------------------------
        p_man = self.p_man[..., None]
        boost = np.asarray(boost, dtype=float)
        p_up = p.p_amb + np.maximum(boost, 0.0)
        t_man = charge_temperature(p, p_up)[..., None] if np.ndim(p_up) else charge_temperature(p, p_up)
        t_exh = self.t_exh[..., None]
        p_exh = (p.p_amb + p.exhaust_pipe_loss * (rpm / 7000.0) ** 2 * (p_man / BAR)
                 + p.exhaust_turbine_gain * np.maximum(p_man - p.p_amb, 0.0))
        gf = p.gamma_flow
        y = np.minimum(np.maximum(mf / m, 0.0), 1.0)

        def exchange(area, p_out, t_out):
            """Mass in (>0) or out (<0) of each chamber over dt through ``area`` to a reservoir."""
            flux, inflow = flux_between(p_out, t_out, P, T, R, gf)
            dm = flux * area * dt
            # never overshoot pressure equalisation in one step
            lim = 0.6 * np.abs(p_out - P) * V1 / (gf * R * np.where(inflow, t_out, T))
            return np.minimum(np.maximum(dm, -lim), lim)

        p_port = p_man * (1.0 + ram_gain(p, rpm))
        dm_in = exchange(tb.intake(phim), p_port, t_man)
        dm_ex = exchange(tb.exhaust(phim), p_exh, t_exh)

        # runner pool: what a chamber pushes back into its intake runner is the first gas drawn in again
        if dm_in.min() >= 0.0 and not self.pool_m.any():
            in_y, in_t = 1.0, t_man
            fresh_from_manifold = np.sum(dm_in, axis=-1)
        else:
            rot = dm_in.reshape(dm_in.shape[:-1] + (2, 3))
            neg = np.minimum(rot, 0.0)
            back_m = -np.sum(neg, axis=-1)
            back_mf = -np.sum(neg * y.reshape(rot.shape), axis=-1)
            back_mt = -np.sum(neg * np.broadcast_to(T, dm_in.shape).reshape(rot.shape), axis=-1)
            draw = np.sum(np.maximum(rot, 0.0), axis=-1)
            take = np.minimum(draw, self.pool_m)
            frac = take / np.maximum(self.pool_m, 1e-30)
            took_mf, took_mt = frac * self.pool_mf, frac * self.pool_mt
            self.pool_m = self.pool_m - take + back_m
            self.pool_mf = self.pool_mf - took_mf + back_mf
            self.pool_mt = self.pool_mt - took_mt + back_mt
            share = np.repeat(take / np.maximum(draw, 1e-30), 3, axis=-1)      # part of each inflow that is pool gas
            pool_y = np.repeat(took_mf / np.maximum(take, 1e-30), 3, axis=-1)
            pool_t = np.repeat(took_mt / np.maximum(take, 1e-30), 3, axis=-1)
            in_y = 1.0 - share * (1.0 - pool_y)                                # fresh fraction of the inflow
            in_t = np.where(share > 0, (1.0 - share) * t_man + share * pool_t, t_man)
            fresh_from_manifold = np.sum(np.maximum(dm_in, 0.0) * (1.0 - share), axis=-1)

        # apex-seal leakage: from each chamber to its leading neighbour (positive) or back
        Pn, Tn, yn = P[..., self._lead], T[..., self._lead], y[..., self._lead]
        lk, fwd = flux_between(P, T, Pn, Tn, R, gf)
        lk = lk * (p.leak_area * dt)
        lk_t = np.where(fwd, T, Tn)                   # temperature and composition of the gas that moves
        lk_y = np.where(fwd, y, yn)
        back = self._trail                            # the chamber whose leading neighbour is this one
        dm_lk = -lk + lk[..., back]
        h_lk = -lk * lk_t + (lk * lk_t)[..., back]    # (cp added below)
        dmf_lk = -lk * lk_y + (lk * lk_y)[..., back]

        # 3) combustion ---------------------------------------------------------
        spark = np.broadcast_to(spark_leading_deg(p, rpm, p_man), P.shape)
        fire = (phi0 < spark) & (phi1 >= spark)
        if np.any(fire):
            lam = np.broadcast_to(lambda_of(p, p_man), P.shape)
            afr = lam * p.afr_stoich
            m_fuel = mf / (1.0 + afr)
            m_air = mf - m_fuel
            q = p.comb_eff * p.lhv * np.minimum(m_fuel, m_air / p.afr_stoich)
            self.q_tot = np.where(fire, q, self.q_tot)
            self.mf_lat = np.where(fire, mf, self.mf_lat)
            self.phi_burn = np.where(fire, spark + p.burn_delay_deg, self.phi_burn)
            self.dur = np.where(fire, np.broadcast_to(burn_duration_deg(p, rpm), P.shape), self.dur)
            self.spark_phi = np.where(fire, spark, self.spark_phi)

        def wiebe(phi):
            x = np.minimum(np.maximum((phi - self.phi_burn) / self.dur, 0.0), 1.0)
            return 1.0 - np.exp(-p.wiebe_a * x ** (p.wiebe_m + 1.0))

        xb1 = wiebe(phi1)
        dxb = xb1 - wiebe(phi0)
        dq = self.q_tot * dxb

        # 4) wall heat loss -----------------------------------------------------
        w = p.ht_velocity_factor * (omega / 3.0) * sp.R
        h = self._ht_c * P ** 0.8 * T ** -0.53 * w ** 0.8
        dq_wall = h * tb.wall(phim) * (T - p.t_wall) * dt

        # energy and mass balance at constant volume --------------------------
        cp = cv + R
        cp_man = R * gamma_of(p, t_man) / (gamma_of(p, t_man) - 1.0)
        cp_exh = R * gamma_of(p, t_exh) / (gamma_of(p, t_exh) - 1.0)
        h_in = np.where(dm_in > 0, cp_man * in_t, cp * T) * dm_in
        h_ex = np.where(dm_ex > 0, cp_exh * t_exh, cp * T) * dm_ex
        U = m * cv * T + dq - dq_wall + h_in + h_ex + cp * h_lk
        m_new = m + dm_in + dm_ex + dm_lk
        T_new = U / (m_new * cv)
        mf_new = (mf + np.where(dm_in > 0, in_y * dm_in, y * dm_in) + np.where(dm_ex > 0, 0.0, y * dm_ex) + dmf_lk
                  - self.mf_lat * dxb)
        mf_new = np.minimum(np.maximum(mf_new, 0.0), m_new)

        # manifold and exhaust reservoir -----------------------------------------
        m_in = np.sum(dm_in, axis=-1)
        dt0 = dt[..., 0]
        tm = t_man[..., 0] if np.ndim(t_man) else t_man
        m_th = p.cd_throttle * throttle_area(p, throttle) * flux_between(p_up, tm, self.p_man, tm, R, gf)[0] * dt0
        afr_now = lambda_of(p, self.p_man) * p.afr_stoich
        air_in = m_in * afr_now / (1.0 + afr_now)     # the manifold supplies the air; fuel is added at the ports
        if self.manifold_mode == "dynamic":
            self.p_man = np.maximum(self.p_man + R * tm / p.manifold_volume * (m_th - air_in), 0.05 * BAR)
        out = np.where(dm_ex < 0, -dm_ex, 0.0)
        m_out = np.sum(out, axis=-1)
        t_out = np.sum(out * T, axis=-1) / np.maximum(m_out, 1e-12)
        blend = np.minimum(m_out / 2.0e-3, 1.0)       # running mean over roughly 2 g of exhaust
        self.t_exh = self.t_exh + blend * (t_out - self.t_exh)

        # wrap: a chamber passing overlap TDC starts a new cycle
        wrapped = phi1 >= 540.0
        self.q_tot = np.where(wrapped, 0.0, self.q_tot)
        self.phi_burn = np.where(wrapped, 1e9, self.phi_burn)
        self.xb = np.where(wrapped, 0.0, xb1)

        self.m, self.T, self.mf = m_new, T_new, mf_new
        self.theta = theta_new
        self.phi = np.mod(phi1 + 540.0, 1080.0) - 540.0
        self.V = np.broadcast_to(V1, P.shape)
        self.P = m_new * R * T_new / V1
        self.flow = dict(intake=m_in / dt0, air=air_in / dt0, exhaust=m_out / dt0, throttle=m_th / dt0,
                         fuel=fresh_from_manifold / (1.0 + afr_now) / dt0)
        self.q_wall_rate = np.sum(dq_wall, axis=-1) / dt0
        return self.P

    # ---- outputs
    def chamber_torque(self):
        """Shaft torque of each chamber's gas, p * dV/dtheta [Nm]."""
        return self.P * (self.spec.displacement / 3.0 * np.sin(self.phi * self._k23))

    def gas_torque(self):
        return np.sum(self.chamber_torque(), axis=-1)

    def rotor_forces(self):
        """Gas force on each rotor in the engine frame, shape batch + (2, 2) [N].

        Each chamber pushes on its flank with p * b * sqrt(3) * R through the rotor centre,
        directed from the flank midpoint towards the centre.
        """
        psi = self.theta / 3.0 + self._psi0
        k = -g.gas_force_area(self.spec)
        shape = self.P.shape[:-1] + (2, 3)
        fx = (self.P * np.cos(psi)).reshape(shape).sum(-1) * k
        fy = (self.P * np.sin(psi)).reshape(shape).sum(-1) * k
        return np.stack([fx, fy], axis=-1)

    def phases(self):
        return phase_index(self.phi, self.tables.events, self.spark_phi)


# --------------------------------------------------------------------------- steady-state cycle
@dataclass
class CycleResult:
    rpm: np.ndarray
    throttle: np.ndarray
    boost: np.ndarray
    torque_indicated: np.ndarray     # mean gas torque [Nm]
    torque_friction: np.ndarray
    torque_brake: np.ndarray
    power_kw: np.ndarray
    p_manifold: np.ndarray
    air_flow: np.ndarray             # kg/s
    fuel_flow: np.ndarray            # kg/s
    bsfc: np.ndarray                 # g/kWh
    vol_eff: np.ndarray              # trapped fresh charge relative to manifold density * displacement
    p_peak: np.ndarray               # Pa
    phi_peak: np.ndarray             # deg after firing TDC
    t_exhaust: np.ndarray            # K
    heat_loss_frac: np.ndarray       # wall heat / fuel energy released
    converged: np.ndarray
    # traces over the last cycle for chamber 0 of the front rotor (batch + (n,))
    phi: np.ndarray
    P: np.ndarray
    T: np.ndarray
    V: np.ndarray
    xb: np.ndarray
    torque_trace: np.ndarray         # total gas torque vs shaft angle over 1080 deg
    torque_front: np.ndarray
    torque_rear: np.ndarray
    theta_deg: np.ndarray


def run_steady(spec: EngineSpec, params: ThermoParams, rpm, throttle, boost, dtheta_deg: float = 0.5,
               max_cycles: int = 40, tol: float = 2e-3) -> CycleResult:
    """Converged cycle at fixed shaft speed for any broadcastable set of operating points.

    The intake manifold pressure is solved, not integrated: every 180 deg of shaft (one
    intake event) it is moved towards the pressure at which throttle flow equals the air the
    engine swallowed.  This reaches the same steady state as the dynamic manifold, faster.
    Convergence is judged on both mean torque and the throttle/engine air-flow balance.
    """
    rpm, throttle, boost = np.broadcast_arrays(np.asarray(rpm, float), np.asarray(throttle, float),
                                               np.asarray(boost, float))
    batch = rpm.shape
    th = WankelThermo(spec, params, batch=batch, manifold="steady")
    p = th.p
    omega = rpm / RPM
    p_up = p.p_amb + np.maximum(boost, 0.0)
    th.reset(0.0, p_man=np.clip(p.p_amb * (0.3 + 0.7 * throttle) + boost * throttle, 0.25 * BAR, p_up))
    dth = np.radians(dtheta_deg)
    n_cyc = int(round(1080.0 / dtheta_deg))
    n_half = int(round(180.0 / dtheta_deg))
    t_man = charge_temperature(p, p_up)
    a_th = p.cd_throttle * throttle_area(p, throttle)

    # engine air demand per Pa of manifold pressure at 100 % filling; used as the slope of a
    # Newton-like update (the measured flow supplies the offset)
    slope = spec.displacement * spec.n_rotors * (rpm / 60.0) / (p.r_gas * t_man)

    def solve_manifold(mdot, p_now):
        """Manifold pressure at which throttle flow equals the engine's (linearised) air demand."""
        lo, hi = np.full(batch, 0.05 * BAR), p_up.astype(float).copy()
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            f = a_th * mass_flux(p_up, t_man, mid, p.r_gas, p.gamma_flow) - (mdot + slope * (mid - p_now))
            lo, hi = np.where(f > 0, mid, lo), np.where(f > 0, hi, mid)
        return 0.5 * (lo + hi)

    theta = 0.0
    prev = np.full(batch, np.inf)
    converged = np.zeros(batch, dtype=bool)
    keep = {}
    for cyc in range(max_cycles):
        last = cyc == max_cycles - 1 or bool(np.all(converged))
        acc = dict(tq=np.zeros(batch), air=np.zeros(batch), fuel=np.zeros(batch), qw=np.zeros(batch))
        if last:
            keep = {k: np.zeros(batch + (n_cyc,)) for k in ("phi", "P", "T", "V", "xb", "tq", "tqf", "tqr")}
        m_half = np.zeros(batch)
        for i in range(n_cyc):
            tq0 = th.chamber_torque()
            theta += dth
            th.advance(theta, omega, throttle, boost)
            tq1 = th.chamber_torque()
            tq = 0.5 * (tq0 + tq1)
            acc["tq"] += tq.sum(-1)
            acc["air"] += th.flow["air"]
            acc["fuel"] += th.flow["fuel"]
            acc["qw"] += th.q_wall_rate
            m_half += th.flow["air"]
            if last:
                keep["phi"][..., i] = th.phi[..., 0]
                keep["P"][..., i] = th.P[..., 0]
                keep["T"][..., i] = th.T[..., 0]
                keep["V"][..., i] = th.V[..., 0]
                keep["xb"][..., i] = th.xb[..., 0]
                keep["tq"][..., i] = tq.sum(-1)
                keep["tqf"][..., i] = tq[..., :3].sum(-1)
                keep["tqr"][..., i] = tq[..., 3:].sum(-1)
            if (i + 1) % n_half == 0:
                th.p_man = th.p_man + 0.8 * (solve_manifold(m_half / n_half, th.p_man) - th.p_man)
                m_half = np.zeros(batch)
        mean_tq = acc["tq"] / n_cyc
        air_th = a_th * mass_flux(p_up, t_man, th.p_man, p.r_gas, p.gamma_flow)
        air_eng = acc["air"] / n_cyc
        balanced = np.abs(air_th - air_eng) < 0.01 * np.maximum(air_eng, 2e-3)
        converged = (np.abs(mean_tq - prev) < tol * np.maximum(np.abs(mean_tq), 20.0)) & balanced
        prev = mean_tq
        if last:
            break

    tq_ind = acc["tq"] / n_cyc
    tq_fr = friction_torque(spec, p, rpm)
    tq_br = tq_ind - tq_fr
    power = tq_br * omega
    air_only = acc["air"] / n_cyc
    fuel = acc["fuel"] / n_cyc
    with np.errstate(divide="ignore", invalid="ignore"):
        bsfc = np.where(power > 100.0, fuel / np.maximum(power, 1e-9) * 3.6e9, np.nan)
    rho_man = th.p_man / (p.r_gas * t_man)
    vol_eff = air_only / (rho_man * spec.displacement * spec.n_rotors * rpm / 60.0)
    P = keep["P"]
    ip = np.argmax(P, axis=-1)
    phi_pk = np.take_along_axis(keep["phi"], ip[..., None], -1)[..., 0]
    burnable = np.minimum(fuel, air_only / p.afr_stoich) * p.lhv * p.comb_eff
    return CycleResult(
        rpm=rpm, throttle=throttle, boost=boost, torque_indicated=tq_ind, torque_friction=tq_fr, torque_brake=tq_br,
        power_kw=power / 1e3, p_manifold=th.p_man.copy(), air_flow=air_only, fuel_flow=fuel, bsfc=bsfc,
        vol_eff=vol_eff, p_peak=P.max(-1), phi_peak=phi_pk, t_exhaust=th.t_exh.copy(),
        heat_loss_frac=(acc["qw"] / n_cyc) / np.maximum(burnable, 1e-9), converged=converged,
        phi=keep["phi"], P=P, T=keep["T"], V=keep["V"], xb=keep["xb"], torque_trace=keep["tq"],
        torque_front=keep["tqf"], torque_rear=keep["tqr"],
        theta_deg=np.arange(1, n_cyc + 1) * dtheta_deg)


def with_params(params: ThermoParams, **kw) -> ThermoParams:
    return replace(params, **kw)
