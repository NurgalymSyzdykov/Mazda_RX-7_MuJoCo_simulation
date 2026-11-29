"""Sequential twin-turbo model for the 13B-REW: boost is a result, not an input.

Each turbocharger is one state, the kinetic energy of its rotor.  Power balance:

    d(energy)/dt = turbine power - compressor power - bearing/windage loss

* Compressor pressure rise is proportional to rotor energy (tip speed squared).
* Turbine power comes from the exhaust mass flow, its temperature and the expansion ratio;
  the expansion ratio follows from pushing that flow through the turbine's effective area.
* The wastegate is ideal: it bleeds off whatever would take boost above the target.

Sequential operation (thresholds from Mazda's Service Highlights):

* below the pre-control speed   all exhaust drives the primary turbo; the secondary is at rest
* pre-control range             a small bleed pre-spins the secondary; its air recirculates
* above the hand-over speed     both turbines share the exhaust and both compressors deliver.
                                The secondary still has to finish spooling, which shows as the
                                dip in boost at the hand-over.

Inputs each step are engine speed and the engine's air and fuel flow and exhaust temperature
(all from the stage-1 map).  What this model does not do: compressor/turbine maps, surge,
intercooler pressure drop, feedback of exhaust back-pressure onto engine torque (the stage-1
map has its own back-pressure assumption baked in).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np
from numba import njit

P_AMB = 101325.0
T_AMB = 298.0
CP_AIR = 1005.0
CP_EXH = 1150.0
R_EXH = 287.0
GAMMA_EXH = 1.33
K_AIR = 0.2857           # (gamma - 1) / gamma for air
K_EXH = (GAMMA_EXH - 1.0) / GAMMA_EXH


@dataclass(frozen=True)
class TurboSpec:
    # ---- boost control (published) ---------------------------------------------
    boost_target: float = 0.69e5          # gauge, up to ``taper_rpm[0]``
    boost_target_high: float = 0.627e5    # at ``taper_rpm[1]`` and above
    taper_rpm: tuple[float, float] = (5000.0, 6500.0)
    handover_rpm: float = 4500.0          # primary-only -> both turbos
    handback_rpm: float = 3300.0          # both -> primary-only (falling speed; forum figure, low confidence)
    precontrol_rpm: float = 3000.0        # secondary pre-spin starts (with load)
    load_throttle: float = 0.25           # pre-control / hand-over need at least this much throttle

    # ---- rotor (estimates) -----------------------------------------------------
    rotor_inertia: float = 1.9e-5         # kg m^2, one turbo
    tip_radius: float = 0.026             # compressor wheel exducer radius [m]
    work_coeff: float = 0.74              # compressor work = work_coeff * tip_speed^2
    loss_rate: float = 0.30               # bearing + windage: fraction of rotor energy lost per second

    # ---- aerodynamics of the machines (estimates; turbine_area and precontrol_area calibrated) --
    compressor_eff: float = 0.68          # same value stage 1 assumes for charge temperature
    turbine_eff: float = 0.62             # includes mechanical efficiency
    turbine_area: float = 4.3e-4          # effective flow area of one turbine [m^2]
    precontrol_area: float = 0.213e-4     # bleed that pre-spins the secondary [m^2] (calibrated)
    precontrol_area_prior: float = 0.55e-4   # what I assumed before calibrating: no visible dip
    recirc_flow: float = 0.030            # air the idle secondary churns round at reference speed [kg/s]
    exhaust_temp_factor: float = 0.93     # turbine inlet temperature / chamber exhaust temperature
    exhaust_loss: float = 0.30e5          # pressure drop after the turbines at ``exhaust_loss_flow`` [Pa]
    exhaust_loss_flow: float = 0.27       # kg/s
    wastegate_tau: float = 0.05           # how fast the ideal wastegate pulls boost back to target [s]

    @property
    def energy_ref(self) -> float:
        """Rotor energy at the reference boost (``boost_target``) [J]."""
        dh = CP_AIR * T_AMB * ((1.0 + self.boost_target / P_AMB) ** K_AIR - 1.0) / self.compressor_eff
        tip_speed = math.sqrt(dh / self.work_coeff)
        return 0.5 * self.rotor_inertia * (tip_speed / self.tip_radius) ** 2

    def pack(self) -> np.ndarray:
        """Parameter vector for the kernel (order is the kernel's contract)."""
        return np.array([
            self.boost_target, self.boost_target_high, self.taper_rpm[0], self.taper_rpm[1], self.handover_rpm,
            self.handback_rpm, self.precontrol_rpm, self.load_throttle, self.energy_ref, self.loss_rate,
            self.compressor_eff, self.turbine_eff, self.turbine_area, self.precontrol_area, self.recirc_flow,
            self.exhaust_temp_factor, self.exhaust_loss / self.exhaust_loss_flow**2, self.wastegate_tau,
        ])


TURBO_PROVENANCE = {
    "published": ("boost_target", "boost_target_high", "taper_rpm", "handover_rpm", "precontrol_rpm"),
    "literature": ("handback_rpm",),
    "calibrated": ("turbine_area", "precontrol_area"),
}


def provenance(name: str) -> str:
    for kind, names in TURBO_PROVENANCE.items():
        if name in names:
            return kind
    return "estimate"


# state vector layout
E1, E2, TWIN, BOOST, P3, WG, N_TURBO_STATE = 0, 1, 2, 3, 4, 5, 6


@njit(cache=True)
def _flow_fn(pr: float) -> float:
    """Orifice flow function for exhaust gas, pr = p_down / p_up."""
    crit = (2.0 / (GAMMA_EXH + 1.0)) ** (GAMMA_EXH / (GAMMA_EXH - 1.0))
    x = max(min(pr, 1.0), crit)
    return math.sqrt(2.0 * GAMMA_EXH / (GAMMA_EXH - 1.0) * (x ** (2.0 / GAMMA_EXH) - x ** ((GAMMA_EXH + 1.0) / GAMMA_EXH)))


@njit(cache=True)
def _inlet_pressure(mdot: float, area: float, t3: float, p4: float) -> float:
    """Pressure upstream of an orifice of ``area`` that passes ``mdot`` into ``p4`` (bisection)."""
    if mdot <= 0.0 or area <= 0.0:
        return p4
    k = area / math.sqrt(R_EXH * t3)
    lo, hi = p4, 6.0 * p4
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if k * mid * _flow_fn(p4 / mid) < mdot:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@njit(cache=True)
def boost_target(prm: np.ndarray, rpm: float) -> float:
    f = min(max((rpm - prm[2]) / (prm[3] - prm[2]), 0.0), 1.0)
    return prm[0] + (prm[1] - prm[0]) * f


@njit(cache=True)
def _comp_power(mdot: float, pr: float, eta_c: float) -> float:
    return mdot * CP_AIR * T_AMB * (pr ** K_AIR - 1.0) / eta_c


@njit(cache=True)
def turbo_step(st: np.ndarray, prm: np.ndarray, rpm: float, throttle: float, mdot_air: float, mdot_fuel: float,
               t_exh: float, dt: float) -> float:
    """Advance both turbos by ``dt``; returns delivered boost [Pa gauge].  ``st`` is updated in place."""
    b_lo, rpm_on, rpm_off, rpm_pre, thr_load = prm[0], prm[4], prm[5], prm[6], prm[7]
    e_ref, loss, eta_c, eta_t, a_t, a_pre, m_rec = prm[8], prm[9], prm[10], prm[11], prm[12], prm[13], prm[14]
    t_fac, k_ex, tau_wg = prm[15], prm[16], prm[17]
    e1, e2 = st[E1], st[E2]
    twin = st[TWIN] > 0.5
    # sequential logic with hysteresis
    if not twin and rpm >= rpm_on and throttle >= thr_load:
        twin = True
    elif twin and rpm < rpm_off:
        twin = False
    pre = (not twin) and rpm >= rpm_pre and throttle >= thr_load

    k_pr = (b_lo / P_AMB) / e_ref                      # pressure ratio rise per joule
    pr1, pr2 = 1.0 + k_pr * e1, 1.0 + k_pr * e2
    e_target = (boost_target(prm, rpm) / P_AMB) / k_pr

    mdot_exh = mdot_air + mdot_fuel
    t3 = t_fac * t_exh
    p4 = P_AMB + k_ex * mdot_exh * mdot_exh
    dh_t = CP_EXH * t3 * eta_t                          # turbine work per kg at full expansion

    if twin:
        p3 = _inlet_pressure(mdot_exh, 2.0 * a_t, t3, p4)
        m_t1 = 0.5 * mdot_exh
        m_t2 = m_t1
        pc1 = _comp_power(0.5 * mdot_air, pr1, eta_c)
        pc2 = _comp_power(0.5 * mdot_air, pr2, eta_c)
        boost = P_AMB * 0.5 * (pr1 + pr2 - 2.0)
    else:
        area = a_t + (a_pre if pre else 0.0)
        p3 = _inlet_pressure(mdot_exh, area, t3, p4)
        m_t1 = mdot_exh * a_t / area
        m_t2 = mdot_exh - m_t1
        pc1 = _comp_power(mdot_air, pr1, eta_c)
        # the idle secondary churns its own air round the charge-relief loop
        pc2 = _comp_power(m_rec * math.sqrt(max(e2, 0.0) / e_ref), pr2, eta_c)
        boost = P_AMB * (pr1 - 1.0)
    expand = 1.0 - (p4 / p3) ** K_EXH
    pt1, pt2 = m_t1 * dh_t * expand, m_t2 * dh_t * expand

    # ideal wastegate: free power balance below target, held at target above it
    wg = 0.0
    d1 = pt1 - pc1 - loss * e1
    if e1 >= e_target and d1 > 0.0:
        wg = d1 / max(pt1, 1e-9)                        # fraction of turbine power bled off
        d1 = (e_target - e1) / tau_wg
    d2 = pt2 - pc2 - loss * e2
    if twin and e2 >= e_target and d2 > 0.0:
        d2 = (e_target - e2) / tau_wg
    e1 = max(e1 + d1 * dt, 0.0)
    e2 = max(e2 + d2 * dt, 0.0)

    st[E1], st[E2], st[TWIN], st[BOOST], st[P3], st[WG] = e1, e2, (1.0 if twin else 0.0), boost, p3, wg
    return boost


def describe(spec: TurboSpec) -> list[tuple[str, object, str]]:
    return [(f.name, getattr(spec, f.name), provenance(f.name)) for f in fields(spec)]
