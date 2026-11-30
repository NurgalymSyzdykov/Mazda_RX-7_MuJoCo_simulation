"""Tyre forces for four wheels on flat ground: Magic Formula, combined slip, relaxation.

MuJoCo's own contact is switched off for the wheels; this kernel computes the forces and
writes them into ``xfrc_applied``.

Model
-----
* vertical     linear spring/damper on the penetration of an inclined disc
* pure slip    Magic Formula  F = D sin(C atan(Bx - E(Bx - atan Bx)))
               peak D = mu(Fz) Fz with linear load sensitivity; lateral stiffness
               Ky = ky_max Fz0 sin(2 atan(Fz / (ky_load Fz0))) so it saturates with load
* combined     slip-vector similarity: both slips are normalised by their peak values and the
               force follows the resultant slip
* camber       camber thrust as an equivalent slip-angle shift, fading out below ``v_low`` of
               rolling speed (a tyre that is not rolling makes none)
* transient    first-order relaxation of both slips over a travelled distance (relaxation length)
* moments      aligning torque from a pneumatic trail that vanishes at the friction peak;
               rolling resistance as a torque on the wheel, rising with speed squared;
               the longitudinal force turns the wheel with the effective rolling radius as its
               arm, so that force x road speed never exceeds torque x wheel speed

The coefficients in ``specs.TyreSpec`` are estimates for a 1993 225/50ZR16 performance tyre.
Not modelled: temperature, wear, pressure, turn slip, overturning moment, uneven ground.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from .specs import TyreSpec

# rows of the output array
FZ, FX, FY, KAPPA, ALPHA, MZ, GAMMA, VX, N_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 8


def peak_u(C: float, E: float) -> float:
    """Argument B*x at which the Magic Formula peaks (depends on C and E only)."""
    u = np.linspace(1e-3, 60.0, 200001)
    return float(u[np.argmax(np.sin(C * np.arctan(u - E * (u - np.arctan(u)))))])


def pack(t: TyreSpec) -> np.ndarray:
    return np.array([t.radius, t.k_vert, t.c_vert, t.fz0, t.mu_y, t.load_sens, t.cy, t.ey, t.ky_max, t.ky_load,
                     t.camber_stiffness, t.mu_x, t.cx, t.ex, t.kx, t.relax_x, t.relax_y, t.trail, t.v_low, t.rr0,
                     t.rr2, peak_u(t.cx, t.ex), peak_u(t.cy, t.ey)])


@njit(cache=True, fastmath=True)
def _mf(x, B, C, D, E):
    bx = B * x
    return D * math.sin(C * math.atan(bx - E * (bx - math.atan(bx))))


@njit(cache=True, fastmath=True)
def slip_forces(prm, fz, kappa, tan_alpha, lean, grip):
    """Steady-state (Fx, Fy, Mz) of one tyre.  ``lean`` = wheel top leaning towards +y [rad];
    ``grip`` scales the friction of the surface under this tyre."""
    fz0 = prm[3]
    dfz = fz / fz0 - 1.0
    load = max(1.0 - prm[5] * dfz, 0.3)
    dy = prm[4] * load * fz * grip
    dx = prm[11] * load * fz * grip
    ky = prm[8] * fz0 * math.sin(2.0 * math.atan(fz / (prm[9] * fz0)))
    kx = prm[14] * fz
    by = ky / (prm[6] * dy)
    bx = kx / (prm[12] * dx)
    k_pk = prm[21] / bx
    a_pk = prm[22] / by
    ta = tan_alpha - prm[10] * fz / ky * lean          # camber thrust as a slip-angle shift
    sx = kappa / k_pk
    sy = ta / a_pk
    s = math.sqrt(sx * sx + sy * sy)
    if s < 1e-9:
        return 0.0, 0.0, 0.0
    fx = _mf(s * k_pk, bx, prm[12], dx, prm[13]) * sx / s
    fy = -_mf(s * a_pk, by, prm[6], dy, prm[7]) * sy / s
    trail = prm[17] * math.sqrt(fz / fz0) * max(1.0 - s, 0.0)
    return fx, fy, -trail * fy


@njit(cache=True, fastmath=True)
def tyre_forces(xpos, xmat, xipos, cvel, subtree_com, wheel_ids, root_ids, omega, prm, grip, st, dt, xfrc, out, trq):
    """Forces of the four tyres.

    ``st`` (2, 4) holds the relaxed slips and is advanced by ``dt``.  Writes world-frame force
    and torque into ``xfrc`` rows of the wheel bodies, per-wheel quantities into ``out``
    (rows FZ..VX) and the rolling-resistance torque about each axle into ``trq``.
    """
    R, kz, cz, v_low = prm[0], prm[1], prm[2], prm[18]
    for i in range(4):
        b = wheel_ids[i]
        cx, cy, c_z = xpos[b, 0], xpos[b, 1], xpos[b, 2]
        ax, ay, az = xmat[b, 1], xmat[b, 4], xmat[b, 7]            # spin axis (body y), pointing left
        pen = R * math.sqrt(max(1.0 - az * az, 1e-9)) - c_z
        if pen <= 1e-5:                                           # wheel off the ground
            for j in range(6):
                xfrc[b, j] = 0.0
            for j in range(N_OUT):
                out[j, i] = 0.0
            st[0, i] *= 0.9
            st[1, i] *= 0.9
            trq[i] = 0.0
            continue
        # contact point: lowest point of the tyre circle
        dx, dy, dz = az * ax, az * ay, az * az - 1.0
        n = math.sqrt(dx * dx + dy * dy + dz * dz)
        rr = R - pen
        px, py, pz = cx + rr * dx / n, cy + rr * dy / n, c_z + rr * dz / n
        # wheel-centre velocity from the com-based spatial velocity
        r0 = root_ids[i]
        ox, oy, oz = cx - subtree_com[r0, 0], cy - subtree_com[r0, 1], c_z - subtree_com[r0, 2]
        wx, wy, wz = cvel[b, 0], cvel[b, 1], cvel[b, 2]
        vxw = cvel[b, 3] + wy * oz - wz * oy
        vyw = cvel[b, 4] + wz * ox - wx * oz
        vzw = cvel[b, 5] + wx * oy - wy * ox
        # heading and left unit vectors on the ground
        fx_, fy_ = ay, -ax
        fn = math.sqrt(fx_ * fx_ + fy_ * fy_)
        fx_ /= fn
        fy_ /= fn
        lx, ly = -fy_, fx_
        vx = vxw * fx_ + vyw * fy_
        vy = vxw * lx + vyw * ly
        fz = max(kz * pen - cz * vzw, 1.0)                           # never quite zero while touching
        r_eff = R - pen / 3.0
        den = math.sqrt(vx * vx + v_low * v_low)
        kappa = min(max((omega[i] * r_eff - vx) / den, -10.0), 10.0)
        tan_a = vy / den
        # relaxation: the slips build up over a rolled distance
        roll = max(abs(vx), abs(omega[i] * r_eff), v_low)
        st[0, i] += (kappa - st[0, i]) * min(roll / prm[15] * dt, 1.0)
        st[1, i] += (tan_a - st[1, i]) * min(roll / prm[16] * dt, 1.0)
        lean = -math.asin(max(min(az, 1.0), -1.0))
        # Camber thrust needs the tyre to roll.  Without this fade a parked car is pushed by the
        # thrust of its cambered, toed-in wheels (it crept at 0.25 mm/s).
        lean_rolling = lean * min(max(abs(vx), abs(omega[i] * r_eff)) / v_low, 1.0)
        f_x, f_y, m_z = slip_forces(prm, fz, st[0, i], st[1, i], lean_rolling, grip[i])
        FXw = f_x * fx_ + f_y * lx
        FYw = f_x * fy_ + f_y * ly
        rx, ry, rz = px - xipos[b, 0], py - xipos[b, 1], pz - xipos[b, 2]
        xfrc[b, 0] = FXw
        xfrc[b, 1] = FYw
        xfrc[b, 2] = fz
        # Slip is measured against the effective rolling radius, which is larger than the height of the
        # axle above the road.  For the tyre not to gain power at small slip, the longitudinal force
        # must turn the wheel with the effective radius as its arm: add the difference as a moment
        # about the spin axis (in a full tyre model this is the force-dependent part of My).
        m_y = -f_x * (r_eff - rr)
        xfrc[b, 3] = ry * fz - rz * FYw + m_y * ax
        xfrc[b, 4] = rz * FXw - rx * fz + m_y * ay
        xfrc[b, 5] = rx * FYw - ry * FXw + m_z + m_y * az
        # rolling resistance: a torque opposing rotation; the tyre then drags through a little slip
        v = abs(vx)
        trq[i] = -(prm[19] + prm[20] * v * v) * fz * r_eff * math.tanh(omega[i])
        out[FZ, i] = fz
        out[FX, i] = f_x
        out[FY, i] = f_y
        out[KAPPA, i] = st[0, i]
        out[ALPHA, i] = math.atan(st[1, i])
        out[MZ, i] = m_z
        out[GAMMA, i] = lean
        out[VX, i] = vx


def pure_slip_curves(t: TyreSpec, fz: float, n: int = 201) -> dict:
    """Steady pure-slip curves at one load, for plots and tests."""
    prm = pack(t)
    kappa = np.linspace(-1.0, 1.0, n)
    alpha = np.radians(np.linspace(-20.0, 20.0, n))
    fx = np.array([slip_forces(prm, fz, k, 0.0, 0.0, 1.0)[0] for k in kappa])
    fy = np.array([slip_forces(prm, fz, 0.0, math.tan(a), 0.0, 1.0)[1] for a in alpha])
    mz = np.array([slip_forces(prm, fz, 0.0, math.tan(a), 0.0, 1.0)[2] for a in alpha])
    return dict(kappa=kappa, fx=fx, alpha=alpha, fy=fy, mz=mz,
                cornering_stiffness=float(-np.gradient(fy, alpha)[n // 2]),
                slip_stiffness=float(np.gradient(fx, kappa)[n // 2]))
