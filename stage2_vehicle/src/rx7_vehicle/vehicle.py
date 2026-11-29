"""The car at run time: MuJoCo model + engine/turbo, driveline, brakes/ABS, aero and tyres.

    car = Vehicle()
    car.reset(speed=20.0, gear=3)
    car.step(Controls(steer=0.1, throttle=0.6), 0.05)
    car.telemetry()

Everything outside ``mj_step`` runs in two numba kernels per physics step: ``drive_step`` (this
file) and ``tyre.tyre_forces``.

Driver controls: steer -1..1 (left positive), throttle, brake, clutch pedal (1 = pressed),
handbrake, gear (0 neutral, 1-5, -1 reverse).  With ``auto=True`` the car works the clutch and
gearbox itself, for scripted tests and for the drift environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from numba import njit

from . import mjcf, tyre
from . import suspension as su
from . import powertrain as pt
from . import turbo as tb
from .specs import RHO_AIR, CarSpec

RPM = pt.RPM
CORNERS = mjcf.CORNERS


@dataclass
class Controls:
    steer: float = 0.0        # -1 (full right) .. +1 (full left)
    throttle: float = 0.0     # 0..1
    brake: float = 0.0        # 0..1
    clutch: float = 0.0       # 0 = pedal up (engaged) .. 1 = pedal down
    handbrake: float = 0.0    # 0..1
    gear: int = 1             # manual mode only: -1, 0, 1..5

    def array(self) -> np.ndarray:
        return np.array([self.steer, self.throttle, self.brake, self.clutch, self.handbrake, float(self.gear)])


# drive-state vector
(GEAR, GEAR_TARGET, SHIFT_T, SINCE_SHIFT, ENGAGE, RACK_CMD, ABS0, ABS1, ABS2, ABS3, T_ENG_PREV, T_CLUTCH, CLUTCH_FRAC,
 T_AXLE, THR_USED, CAP_PREV, ABS_T0, ABS_T1, ABS_T2, ABS_T3, BRAKE_P, N_DRIVE) = range(22)

# index vector
(I_ENG_DOF, I_ENG_Q, I_SPIN0, I_SPIN1, I_SPIN2, I_SPIN3, I_CHASSIS, I_UP_RL, I_UP_RR, I_WH_RL, I_WH_RR, I_TEN_CLUTCH,
 I_TEN_DIFF, I_WRAP, N_INDEX) = range(15)

# parameter vector
(P_RACK_TRAVEL, P_RACK_RATE, P_FINAL, P_REVERSE, P_SHIFT_TIME, P_CAPACITY, P_BITE0, P_BITE1, P_TBR_DRIVE, P_TBR_COAST,
 P_PRELOAD, P_EFF_GEAR, P_EFF_DIRECT, P_EFF_FINAL, P_DRAG0, P_DRAG1, P_UP_RPM, P_DOWN_RPM, P_LAUNCH_RPM, P_I_ENGINE,
 P_I_INPUT, P_ARM_BASE, P_BRAKE_F, P_BRAKE_R, P_HANDBRAKE, P_ABS_ON, P_ABS_SLIP_ON, P_ABS_SLIP_OFF, P_ABS_DROP,
 P_ABS_BUILD, P_ABS_VMIN, P_ABS_SELECT_LOW, P_DRAG_AREA, P_LIFT_F, P_LIFT_R, P_A, P_B, P_H, P_WELDED, P_DECLUTCH_HB,
 P_ENGAGE_TIME, P_ABS_HOLD, P_BRAKE_TAU, P_BRAKE_PMAX, P_PROP_KNEE, P_PROP_SLOPE, P_GEAR_LOCK, N_PARAM) = range(48)


def pack_params(spec: CarSpec, engine_side_inertia: float, input_inertia: float, welded_diff: bool,
                declutch_on_handbrake: bool) -> np.ndarray:
    d, b, a = spec.driveline, spec.brakes, spec.aero
    p = np.zeros(N_PARAM)
    L = spec.wheelbase
    full_lock_per_s = spec.handwheel_rate / (spec.steering_turns * np.pi)        # fraction of full lock per second
    p[P_RACK_TRAVEL], p[P_RACK_RATE] = spec.rack_travel, full_lock_per_s * spec.rack_travel
    p[P_FINAL], p[P_REVERSE], p[P_SHIFT_TIME] = d.final_drive, d.reverse, d.shift_time
    p[P_CAPACITY], p[P_BITE0], p[P_BITE1] = d.clutch_capacity, d.clutch_bite[0], d.clutch_bite[1]
    p[P_TBR_DRIVE], p[P_TBR_COAST], p[P_PRELOAD] = d.tbr_drive, d.tbr_coast, d.diff_preload
    p[P_EFF_GEAR], p[P_EFF_DIRECT], p[P_EFF_FINAL] = d.eff_gear, d.eff_direct, d.eff_final
    p[P_DRAG0], p[P_DRAG1] = d.drag_torque, d.drag_speed
    p[P_UP_RPM], p[P_DOWN_RPM], p[P_LAUNCH_RPM] = d.auto_upshift_rpm, d.auto_downshift_rpm, d.launch_rpm
    p[P_I_ENGINE], p[P_I_INPUT], p[P_ARM_BASE] = engine_side_inertia, input_inertia, 0.0
    p[P_BRAKE_F], p[P_BRAKE_R], p[P_HANDBRAKE] = b.torque_per_pa_front, b.torque_per_pa_rear, b.handbrake_torque
    p[P_BRAKE_PMAX], p[P_PROP_KNEE], p[P_PROP_SLOPE] = b.max_pressure, b.prop_knee, b.prop_slope
    p[P_ABS_ON], p[P_ABS_SLIP_ON], p[P_ABS_SLIP_OFF] = float(b.abs_enabled), b.abs_slip_on, b.abs_slip_off
    p[P_ABS_DROP], p[P_ABS_BUILD], p[P_ABS_VMIN] = b.abs_drop, b.abs_build_rate, b.abs_min_speed
    p[P_ABS_HOLD], p[P_BRAKE_TAU] = b.abs_hold_time, b.apply_time
    p[P_ABS_SELECT_LOW] = float(b.abs_rear_select_low)
    q = 0.5 * RHO_AIR * a.frontal_area
    p[P_DRAG_AREA], p[P_LIFT_F], p[P_LIFT_R] = q * a.cd, q * a.cl_front, q * a.cl_rear
    p[P_A] = (1.0 - spec.front_weight_frac) * L
    p[P_B] = L - p[P_A]
    p[P_H] = spec.cg_height
    p[P_WELDED], p[P_DECLUTCH_HB], p[P_ENGAGE_TIME] = float(welded_diff), float(declutch_on_handbrake), d.engage_time
    return p


@njit(cache=True)
def _ratio(gears, prm, g):
    """Engine speed / rear-axle speed in gear ``g`` (0 in neutral, negative in reverse)."""
    if g >= 1:
        return gears[g - 1] * prm[P_FINAL]
    if g == -1:
        return -prm[P_REVERSE] * prm[P_FINAL]
    return 0.0


@njit(cache=True)
def _set_gear(g, gears, prm, idx, wrap_prm, dof_armature):
    G = _ratio(gears, prm, g)
    w = idx[I_WRAP]
    wrap_prm[w + 1] = -0.5 * G
    wrap_prm[w + 2] = -0.5 * G
    arm = prm[P_ARM_BASE] + 0.5 * prm[P_I_INPUT] * G * G        # gearbox input shaft, reflected to each wheel
    dof_armature[idx[I_SPIN2]] = arm
    dof_armature[idx[I_SPIN3]] = arm
    return G


@njit(cache=True)
def drive_step(u, auto, ds, prm, gears, idx, est, eprm, ax_rpm, ax_thr, ax_boost, t_torque, t_air, t_fuel, t_texh,
               t_fric, ripple, qpos, qvel, qacc, ctrl, qfrc, xfrc, xmat, tendon_fl, dof_fl, wrap_prm, dof_armature,
               tyre_out, dt):
    """Everything between the driver's controls and the forces MuJoCo integrates, except the tyres."""
    steer = min(max(u[0], -1.0), 1.0)
    thr = min(max(u[1], 0.0), 1.0)
    brk = min(max(u[2], 0.0), 1.0)
    clu = min(max(u[3], 0.0), 1.0)
    hb = min(max(u[4], 0.0), 1.0)
    n_gears = gears.shape[0]
    ie = idx[I_ENG_DOF]
    s_rl, s_rr = idx[I_SPIN2], idx[I_SPIN3]
    w_e = qvel[ie]
    rpm = w_e * RPM
    w_ax = 0.5 * (qvel[s_rl] + qvel[s_rr])
    for i in range(qfrc.shape[0]):
        qfrc[i] = 0.0

    # ---- steering: the driver turns the wheel at a limited rate; a servo moves the rack
    target = -steer * prm[P_RACK_TRAVEL]
    step = prm[P_RACK_RATE] * dt
    ds[RACK_CMD] += min(max(target - ds[RACK_CMD], -step), step)
    ctrl[0] = ds[RACK_CMD]

    # ---- gearbox
    g = int(ds[GEAR])
    ds[SINCE_SHIFT] += dt
    if ds[SHIFT_T] > 0.0:
        ds[SHIFT_T] -= dt
        if ds[SHIFT_T] <= 0.0:
            g = int(ds[GEAR_TARGET])
            ds[GEAR] = g
            _set_gear(g, gears, prm, idx, wrap_prm, dof_armature)
    else:
        tgt = int(ds[GEAR_TARGET])
        req = tgt
        if auto:
            if prm[P_GEAR_LOCK] > 0.5:                # automatic clutch, but stay in one gear
                req = int(prm[P_GEAR_LOCK])
            elif tgt == 0:
                req = 1
            elif tgt >= 1 and ds[SINCE_SHIFT] > 0.35:
                if rpm > prm[P_UP_RPM] and tgt < n_gears and ds[ENGAGE] > 0.99:
                    req = tgt + 1
                elif tgt > 1 and rpm < prm[P_DOWN_RPM] and _ratio(gears, prm, tgt - 1) * w_ax * RPM < prm[P_UP_RPM] - 600.0:
                    req = tgt - 1
        else:
            req = int(round(u[5]))
            req = min(max(req, -1), n_gears)
        if req != tgt:
            ds[GEAR_TARGET] = req
            ds[SHIFT_T] = prm[P_SHIFT_TIME]
            ds[SINCE_SHIFT] = 0.0
            ds[GEAR] = 0.0
            g = 0
            _set_gear(0, gears, prm, idx, wrap_prm, dof_armature)
    G = _ratio(gears, prm, g)
    shifting = ds[SHIFT_T] > 0.0

    # ---- clutch: fraction of its torque capacity that is clamped
    thr_used = thr
    pedal = min(max((prm[P_BITE1] - clu) / (prm[P_BITE1] - prm[P_BITE0]), 0.0), 1.0)
    if auto:
        if shifting or g == 0:
            frac = 0.0
            ds[ENGAGE] = 0.0
            thr_used = 0.0
        else:
            rpm_ws = abs(G * w_ax) * RPM
            if rpm_ws < 1100.0 and thr <= 0.03:       # stopped and idling: clutch open
                ds[ENGAGE] = 0.0
            else:                                     # pulling away or after a shift: let the pedal up
                ds[ENGAGE] = min(ds[ENGAGE] + dt / prm[P_ENGAGE_TIME], 1.0)
            frac = ds[ENGAGE]
            if rpm_ws < 1100.0:                       # slip rather than stall while the car is still slow
                frac *= min(max((rpm - 1000.0) / 500.0, 0.0), 1.0)
        if hb > 0.5 and prm[P_DECLUTCH_HB] > 0.5:
            frac = 0.0
        frac = min(frac, pedal)                       # the driver can always press the pedal
    else:
        frac = pedal
        if g == 0:
            frac = 0.0
    capacity = frac * prm[P_CAPACITY]
    tendon_fl[idx[I_TEN_CLUTCH]] = capacity
    ds[CLUTCH_FRAC] = frac
    ds[THR_USED] = thr_used

    # ---- engine and turbo
    t_e = pt.engine_step(est, eprm, ax_rpm, ax_thr, ax_boost, t_torque, t_air, t_fuel, t_texh, t_fric, ripple, rpm,
                         thr_used, qpos[idx[I_ENG_Q]], dt)
    qfrc[ie] = t_e

    # ---- torque through the clutch last step, from the flywheel's own equation of motion
    t_c = ds[T_ENG_PREV] - prm[P_I_ENGINE] * qacc[ie]
    cap_prev = ds[CAP_PREV]
    t_c = min(max(t_c, -cap_prev), cap_prev)
    ds[T_ENG_PREV] = t_e
    ds[CAP_PREV] = capacity
    ds[T_CLUTCH] = t_c
    t_ax = G * t_c                                    # into the final drive, before losses
    eff = (prm[P_EFF_DIRECT] if g == 4 else prm[P_EFF_GEAR]) * prm[P_EFF_FINAL]
    roll_dir = math.tanh(w_ax / 0.5)
    loss = (1.0 - eff) * abs(t_ax) * roll_dir
    drag = prm[P_DRAG0] * roll_dir + prm[P_DRAG1] * w_ax
    qfrc[s_rl] -= 0.5 * (loss + drag)
    qfrc[s_rr] -= 0.5 * (loss + drag)
    t_net = t_ax - loss
    ds[T_AXLE] = t_net

    # ---- Torsen: friction between the half-shafts limited by the torque bias ratio.
    # With input torque T the two shafts can differ by at most (TBR - 1) / (TBR + 1) * T, which
    # makes the slower shaft's torque TBR times the faster one's.  A friction force F on the
    # tendon (left - right) puts +F on one wheel and -F on the other, so F is half that difference.
    if prm[P_WELDED] > 0.5:
        tendon_fl[idx[I_TEN_DIFF]] = 1.0e5
    else:
        tbr = prm[P_TBR_DRIVE] if t_ax * roll_dir >= 0.0 else prm[P_TBR_COAST]
        tendon_fl[idx[I_TEN_DIFF]] = 0.5 * ((tbr - 1.0) / (tbr + 1.0) * abs(t_net) + prm[P_PRELOAD])

    # ---- brakes with ABS; the handbrake works on the rear wheels and is not modulated
    # Line pressure follows the pedal with a short lag; the rear line goes through the proportioning
    # valve (follows the front up to the knee, then rises at a reduced slope).  Each ABS channel
    # scales the pressure at its caliper(s) and works the classic cycle:
    # when a wheel's slip passes the threshold, drop pressure by a fixed fraction and hold; if it
    # is still slipping after the hold, drop again; once slip is back under the lower threshold,
    # build pressure at a limited rate.
    ds[BRAKE_P] += (brk - ds[BRAKE_P]) * min(dt / prm[P_BRAKE_TAU], 1.0)
    brk = ds[BRAKE_P]
    for i in range(4):
        slip = -tyre_out[tyre.KAPPA, i]
        p = ds[ABS0 + i]
        timer = max(ds[ABS_T0 + i] - dt, 0.0)
        if prm[P_ABS_ON] > 0.5 and brk > 0.01 and tyre_out[tyre.VX, i] > prm[P_ABS_VMIN]:
            if slip > prm[P_ABS_SLIP_ON]:
                if timer <= 0.0:
                    p *= 1.0 - prm[P_ABS_DROP]
                    timer = prm[P_ABS_HOLD]
            elif slip < prm[P_ABS_SLIP_OFF] and timer <= 0.0:
                p += prm[P_ABS_BUILD] * dt
        else:
            p += 4.0 * prm[P_ABS_BUILD] * dt
        ds[ABS0 + i] = min(max(p, 0.03), 1.0)
        ds[ABS_T0 + i] = timer
    p_rl, p_rr = ds[ABS2], ds[ABS3]
    if prm[P_ABS_SELECT_LOW] > 0.5:
        p_rl = min(p_rl, p_rr)
        p_rr = p_rl
    line_f = brk * prm[P_BRAKE_PMAX]
    line_r = line_f if line_f <= prm[P_PROP_KNEE] else prm[P_PROP_KNEE] + prm[P_PROP_SLOPE] * (line_f - prm[P_PROP_KNEE])
    dof_fl[idx[I_SPIN0]] = prm[P_BRAKE_F] * line_f * ds[ABS0]
    dof_fl[idx[I_SPIN1]] = prm[P_BRAKE_F] * line_f * ds[ABS1]
    dof_fl[s_rl] = prm[P_BRAKE_R] * line_r * p_rl + hb * prm[P_HANDBRAKE]
    dof_fl[s_rr] = prm[P_BRAKE_R] * line_r * p_rr + hb * prm[P_HANDBRAKE]

    # ---- aerodynamics on the body: drag along the airflow, lift at each axle
    c = idx[I_CHASSIS]
    vx, vy = qvel[0], qvel[1]
    speed = math.sqrt(vx * vx + vy * vy)
    fwd_x, fwd_y = xmat[c, 0], xmat[c, 3]
    u_fwd = vx * fwd_x + vy * fwd_y
    q_drag = prm[P_DRAG_AREA] * speed
    lift_f = prm[P_LIFT_F] * u_fwd * u_fwd
    lift_r = prm[P_LIFT_R] * u_fwd * u_fwd
    # moments about the CG, body axes: lift at the axles, drag acting at ground level
    m_pitch = -prm[P_A] * lift_f + prm[P_B] * lift_r + prm[P_H] * q_drag * u_fwd
    xfrc[c, 0] = -q_drag * vx
    xfrc[c, 1] = -q_drag * vy
    xfrc[c, 2] = lift_f + lift_r
    xfrc[c, 3] = m_pitch * xmat[c, 1]
    xfrc[c, 4] = m_pitch * xmat[c, 4]
    xfrc[c, 5] = m_pitch * xmat[c, 7]

    # ---- drive torque reaches the wheels through half-shafts from a body-mounted differential:
    # move its reaction from the uprights (where the joint torque puts it) to the chassis
    t_w = 0.5 * t_net
    for j in range(2):
        up = idx[I_UP_RL + j]
        wh = idx[I_WH_RL + j]
        ax_, ay_, az_ = xmat[wh, 1], xmat[wh, 4], xmat[wh, 7]
        xfrc[up, 0] = 0.0
        xfrc[up, 1] = 0.0
        xfrc[up, 2] = 0.0
        xfrc[up, 3] = t_w * ax_
        xfrc[up, 4] = t_w * ay_
        xfrc[up, 5] = t_w * az_
        xfrc[c, 3] -= t_w * ax_
        xfrc[c, 4] -= t_w * ay_
        xfrc[c, 5] -= t_w * az_
    return t_e


class Vehicle:
    def __init__(self, spec: CarSpec | None = None, engine: pt.EngineSpec | None = None,
                 turbo: tb.TurboSpec | None = None, opts: mjcf.BuildOptions | None = None, auto: bool = True,
                 welded_diff: bool = False, declutch_on_handbrake: bool = False, pulsation: bool = False):
        self.spec = spec or CarSpec()
        self.engine_spec, self.turbo_spec = engine or pt.EngineSpec(), turbo or tb.TurboSpec()
        self.opts = opts or mjcf.BuildOptions()
        self.auto = auto
        self.tables = pt.EngineTables()
        self.inertia = pt.engine_inertia(self.engine_spec)
        self.eprm = pt.pack_params(self.engine_spec, self.turbo_spec, pulsation=pulsation)
        self.prm = pack_params(self.spec, self.inertia["engine_side"], self.inertia["gearbox_input"], welded_diff,
                               declutch_on_handbrake)
        self.gears = np.array(self.spec.driveline.gears, dtype=np.float64)
        self.tyre_prm = tyre.pack(self.spec.tyre)
        self.grip = np.ones(4)                       # friction scale under each tyre: FL, FR, RL, RR
        self.external = np.zeros(6)                  # extra force and torque on the body at its CG, world axes
        # mean road-wheel angle against rack position (the linkage is not linear: it gears up towards lock)
        pts = mjcf.corner_points(self.spec)
        left = su.steer_curve(pts["FL"], self.spec.rack_travel, n=41)
        self._rack_axis = left["rack"]
        self._road_angle = 0.5 * (left["steer"] - left["steer"][::-1])       # left wheel and mirrored right wheel
        self.steer_gain = float(np.gradient(self._road_angle, -self._rack_axis / self.spec.rack_travel)[20])
        self.spring_refs = self._calibrate_ride_height()
        self._load(self.spring_refs, self.opts)
        self.reset()

    # ------------------------------------------------------------------ construction
    def xml(self, spring_refs=None, opts=None) -> str:
        return mjcf.build_car(self.spec, self.engine_spec, opts or self.opts, spring_refs)

    def _load(self, spring_refs, opts) -> None:
        self.model = mujoco.MjModel.from_xml_string(self.xml(spring_refs, opts))
        self.data = mujoco.MjData(self.model)
        m = self.model
        jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        tid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TENDON, n)
        self.spin_dofs = np.array([m.jnt_dofadr[jid(f"spin_{c}")] for c in CORNERS])
        self.susp_qadr = np.array([m.jnt_qposadr[jid(f"susp_{c}")] for c in CORNERS])
        self.wheel_bids = np.array([bid(f"wheel_{c}") for c in CORNERS], dtype=np.int64)
        self.root_ids = m.body_rootid[self.wheel_bids].astype(np.int64)
        self.chassis_bid = bid("chassis")
        self.engine_dof = int(m.jnt_dofadr[jid("engine")])
        self.rack_qadr = int(m.jnt_qposadr[jid("rack")])
        idx = np.zeros(N_INDEX, dtype=np.int64)
        idx[I_ENG_DOF], idx[I_ENG_Q] = self.engine_dof, m.jnt_qposadr[jid("engine")]
        idx[I_SPIN0:I_SPIN3 + 1] = self.spin_dofs
        idx[I_CHASSIS] = self.chassis_bid
        idx[I_UP_RL], idx[I_UP_RR] = bid("upright_RL"), bid("upright_RR")
        idx[I_WH_RL], idx[I_WH_RR] = self.wheel_bids[2], self.wheel_bids[3]
        idx[I_TEN_CLUTCH], idx[I_TEN_DIFF] = tid("clutch"), tid("diff")
        idx[I_WRAP] = m.tendon_adr[tid("clutch")]
        self.idx = idx
        self.prm[P_ARM_BASE] = m.dof_armature[self.spin_dofs[2]]
        self.dt = float(m.opt.timestep)
        self.est = np.zeros(pt.N_ENGINE_STATE)
        self.ds = np.zeros(N_DRIVE)
        self.tyre_st = np.zeros((2, 4))
        self.tyre_out = np.zeros((tyre.N_OUT, 4))
        self.tyre_trq = np.zeros(4)
        self._u = np.zeros(6)

    def _calibrate_ride_height(self) -> dict[str, float]:
        """Spring reference angles that hold the car at design ride height with the driver aboard.

        Starts from the analytic preload and corrects it twice from a short settling run.
        """
        refs = {c: s["preload_angle"] for c, s in mjcf.spring_setup(self.spec).items()}
        quiet = mjcf.BuildOptions(body="procedural", show_suspension=False, offscreen=(64, 64))
        for _ in range(3):
            self._load(refs, quiet)
            self.reset()
            hold = Controls(brake=0.3)
            for _ in range(int(1.2 / self.dt)):
                self.substep(hold)
            q = self.data.qpos[self.susp_qadr]
            refs = {c: refs[c] - float(q[i]) for i, c in enumerate(CORNERS)}
        return refs

    # ------------------------------------------------------------------ state
    def reset(self, pos=(0.0, 0.0), yaw: float = 0.0, speed: float = 0.0, gear: int = 1, boost: float = 0.0) -> None:
        """Place the car at rest on its springs, or rolling straight at ``speed`` in ``gear``."""
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        d.qpos[0:2] = pos
        d.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        d.qvel[0:2] = speed * math.cos(yaw), speed * math.sin(yaw)
        w = speed / self.spec.loaded_radius
        d.qvel[self.spin_dofs] = w
        self.ds[:] = 0.0
        self.ds[ABS0:ABS3 + 1] = 1.0
        self.ds[GEAR] = self.ds[GEAR_TARGET] = gear
        G = _set_gear(int(gear), self.gears, self.prm, self.idx, m.wrap_prm, m.dof_armature)
        rpm = max(self.engine_spec.idle_rpm, G * w * RPM)
        d.qvel[self.engine_dof] = rpm / RPM
        self.ds[ENGAGE] = 1.0 if G * w * RPM > 1100.0 else 0.0
        self.est[:] = 0.0
        if boost > 0.0:
            e = boost / tb.P_AMB / ((self.turbo_spec.boost_target / tb.P_AMB) / self.turbo_spec.energy_ref)
            self.est[tb.E1] = e
            self.est[tb.BOOST] = boost
        self.tyre_st[:] = 0.0
        self.tyre_out[:] = 0.0
        m.tendon_frictionloss[self.idx[I_TEN_CLUTCH]] = 0.0
        m.tendon_frictionloss[self.idx[I_TEN_DIFF]] = 0.0
        m.dof_frictionloss[self.spin_dofs] = 0.0
        mujoco.mj_forward(m, d)

    def hold_gear(self, gear: int | None) -> None:
        """Automatic mode only: stay in ``gear`` (the clutch is still worked automatically); None releases it."""
        self.prm[P_GEAR_LOCK] = float(gear or 0)

    def set_grip(self, scale) -> None:
        """Scale tyre friction: one number for the whole surface, or four (FL, FR, RL, RR)."""
        self.grip[:] = scale

    # ------------------------------------------------------------------ stepping
    def substep(self, u: Controls | np.ndarray) -> None:
        m, d = self.model, self.data
        ua = u if isinstance(u, np.ndarray) else u.array()
        tb_ = self.tables
        drive_step(ua, self.auto, self.ds, self.prm, self.gears, self.idx, self.est, self.eprm, tb_.rpm, tb_.throttle,
                   tb_.boost, tb_.torque, tb_.air, tb_.fuel, tb_.t_exh, tb_.friction, tb_.ripple, d.qpos, d.qvel,
                   d.qacc, d.ctrl, d.qfrc_applied, d.xfrc_applied, d.xmat, m.tendon_frictionloss, m.dof_frictionloss,
                   m.wrap_prm, m.dof_armature, self.tyre_out, self.dt)
        tyre.tyre_forces(d.xpos, d.xmat, d.xipos, d.cvel, d.subtree_com, self.wheel_bids, self.root_ids,
                         d.qvel[self.spin_dofs], self.tyre_prm, self.grip, self.tyre_st, self.dt, d.xfrc_applied, self.tyre_out,
                         self.tyre_trq)
        d.qfrc_applied[self.spin_dofs] += self.tyre_trq
        d.xfrc_applied[self.chassis_bid] += self.external
        mujoco.mj_step(m, d)

    def step(self, u: Controls | np.ndarray, duration: float) -> None:
        ua = u if isinstance(u, np.ndarray) else u.array()
        for _ in range(max(1, int(round(duration / self.dt)))):
            self.substep(ua)

    # ------------------------------------------------------------------ read-outs
    @property
    def rpm(self) -> float:
        return float(self.data.qvel[self.engine_dof] * RPM)

    @property
    def gear(self) -> int:
        return int(self.ds[GEAR_TARGET])

    @property
    def boost(self) -> float:
        return float(self.est[tb.BOOST])

    @property
    def speed(self) -> float:
        v = self.data.qvel
        return float(math.hypot(v[0], v[1]))

    def road_wheel_angle(self, steer: float | None = None) -> float:
        """Mean steer angle of the front wheels [rad], left positive, for a steer command (-1..1) or,
        with no argument, at the rack's present position."""
        rack = float(self.data.qpos[self.rack_qadr]) if steer is None else -steer * self.spec.rack_travel
        return float(np.interp(rack, self._rack_axis, self._road_angle))

    def steer_for_angle(self, angle: float) -> float:
        """Steer command (-1..1) that puts the front wheels at a mean angle [rad]."""
        return float(np.interp(angle, self._road_angle[::-1], -self._rack_axis[::-1] / self.spec.rack_travel))

    def wheel_alignment(self) -> dict:
        """Camber, toe [rad] and travel [m, bump positive] of each wheel relative to the body, with the
        sign conventions of ``suspension`` (negative camber = top in, positive toe = toe-in)."""
        d = self.data
        R = d.xmat[self.chassis_bid].reshape(3, 3)
        camber, toe, travel = np.zeros(4), np.zeros(4), np.zeros(4)
        for i, c in enumerate(CORNERS):
            a = R.T @ d.xmat[self.wheel_bids[i]].reshape(3, 3)[:, 1]       # spin axis in body axes
            side = 1.0 if c[1] == "L" else -1.0
            camber[i] = -side * math.asin(max(min(a[2], 1.0), -1.0))
            toe[i] = side * math.atan2(a[0], a[1])
            z = (R.T @ (d.xpos[self.wheel_bids[i]] - d.xpos[self.chassis_bid]))[2]
            travel[i] = z + self.spec.cg_height - self.spec.loaded_radius
        return dict(camber=camber, toe=toe, travel=travel)

    def total_mass(self) -> float:
        return float(self.model.body_subtreemass[self.chassis_bid])

    def telemetry(self) -> dict:
        d = self.data
        R = d.xmat[self.chassis_bid].reshape(3, 3)
        v_body = R.T @ d.qvel[0:3]               # free-joint linear velocity is in the world frame
        w_body = d.qvel[3:6]                     # ... angular velocity in the body frame
        speed = float(np.hypot(v_body[0], v_body[1]))
        o = self.tyre_out
        return dict(
            t=d.time, x=d.qpos[0], y=d.qpos[1], z=d.qpos[2], yaw=math.atan2(R[1, 0], R[0, 0]),
            roll=math.atan2(R[2, 1], R[2, 2]), pitch=-math.asin(max(min(R[2, 0], 1.0), -1.0)),
            vx=v_body[0], vy=v_body[1], speed=speed, beta=math.atan2(v_body[1], v_body[0]) if speed > 0.5 else 0.0,
            yaw_rate=w_body[2], ax=float((R.T @ d.qacc[0:3])[0]), ay=float((R.T @ d.qacc[0:3])[1]),
            rpm=self.rpm, gear=self.gear, gear_engaged=int(self.ds[GEAR]), boost=self.boost,
            clutch=float(self.ds[CLUTCH_FRAC]), throttle=float(self.ds[THR_USED]),
            twin=bool(self.est[tb.TWIN] > 0.5), fuel_cut=bool(self.est[pt.FUEL_CUT] > 0.5),
            engine_torque=float(self.ds[T_ENG_PREV]), axle_torque=float(self.ds[T_AXLE]),
            rack=float(d.qpos[self.rack_qadr]), steer=float(-d.qpos[self.rack_qadr] / self.spec.rack_travel),
            # the handwheel is where the driver put it; the rack sits a little short of that under load
            road_wheel_angle=self.road_wheel_angle(),
            handwheel_angle=float(-self.ds[RACK_CMD] / self.spec.rack_travel * self.spec.steering_turns * math.pi),
            wheel_omega=d.qvel[self.spin_dofs].copy(), susp=d.qpos[self.susp_qadr].copy(),
            fz=o[tyre.FZ].copy(), fx=o[tyre.FX].copy(), fy=o[tyre.FY].copy(), kappa=o[tyre.KAPPA].copy(),
            alpha=o[tyre.ALPHA].copy(), abs=self.ds[ABS0:ABS3 + 1].copy(),
        )
