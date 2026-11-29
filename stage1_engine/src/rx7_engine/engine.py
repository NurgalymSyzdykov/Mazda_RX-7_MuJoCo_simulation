"""The engine as a component: MuJoCo mechanism + chamber thermodynamics.

    eng = Engine()
    eng.reset(rpm=2000)
    out = eng.step(throttle=1.0, boost=0.69e5, load_torque=150.0, dt=1e-3)
    out.rpm, out.torque

Each MuJoCo step:

1. read shaft angle and speed from the simulation
2. advance the six chambers to that angle (``thermo.WankelThermo``)
3. apply each rotor's gas force at the rotor centre, friction and load on the shaft
4. ``mj_step``

so shaft torque is produced by the mechanism itself.  ``Engine`` can also drive the engine
bodies inside a larger model (stage 2): pass ``model``/``data`` and the name ``prefix``.

``MapEngine`` has the same ``step`` signature but looks torque up in the dataset written by
``scripts/sweep_torque_map.py``; it is far faster and meant for stage 2 and RL.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import geometry as g
from . import mjcf
from .specs import EngineSpec
from .thermo import RPM, ThermoParams, WankelThermo, friction_torque


@dataclass
class EngineOutput:
    rpm: float               # shaft speed at the end of the call
    torque: float            # brake torque (gas - friction), mean over the call [Nm]
    torque_gas: float        # mean gas torque over the call [Nm]
    torque_friction: float   # mean friction torque over the call [Nm]
    power_kw: float          # brake power, mean torque * end speed
    theta: float             # shaft angle [rad]
    p_manifold: float        # intake manifold pressure [Pa]
    chamber_p: np.ndarray    # six chamber pressures [Pa]: front 0-2, rear 0-2


class Engine:
    def __init__(self, spec: EngineSpec | None = None, params: ThermoParams | None = None,
                 xml: str | Path | None = None, model: mujoco.MjModel | None = None,
                 data: mujoco.MjData | None = None, prefix: str = "", rpm: float = 1000.0,
                 idle_control: bool = True):
        self.spec = spec or EngineSpec()
        self.params = params or ThermoParams()
        self.idle_control = idle_control
        if model is None:
            model = mujoco.MjModel.from_xml_path(str(xml or mjcf.model_path()))
        self.model = model
        self.data = data if data is not None else mujoco.MjData(model)
        self.h = float(model.opt.timestep)
        self.thermo = WankelThermo(self.spec, self.params)

        def jid(name):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
            if j < 0:
                raise KeyError(f"joint {prefix + name!r} not in model")
            return j

        self.q_shaft, self.v_shaft = model.jnt_qposadr[jid("eshaft")], model.jnt_dofadr[jid("eshaft")]
        self.q_rotor = [model.jnt_qposadr[jid(f"rotor_{r}")] for r in mjcf.ROTORS]
        self.v_rotor = [model.jnt_dofadr[jid(f"rotor_{r}")] for r in mjcf.ROTORS]
        bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + n)
        self.b_engine = bid("engine")
        self.b_rotor = [bid(f"rotor_{r}") for r in mjcf.ROTORS]
        # a block that can move (stage 2) must feel the reaction of the gas forces
        self.block_moves = model.body_weldid[self.b_engine] != 0
        self._jacp = np.zeros((3, model.nv))
        self.reset(rpm)

    # ---- state
    @property
    def theta(self) -> float:
        return float(self.data.qpos[self.q_shaft])

    @property
    def omega(self) -> float:
        return float(self.data.qvel[self.v_shaft])

    @property
    def rpm(self) -> float:
        return self.omega * RPM

    def reset(self, rpm: float = 1000.0, theta: float = 0.0, p_man: float | None = None) -> None:
        d = self.data
        omega = rpm / RPM
        d.qpos[self.q_shaft], d.qvel[self.v_shaft] = theta, omega
        for q, v in zip(self.q_rotor, self.v_rotor):
            d.qpos[q], d.qvel[v] = -2.0 / 3.0 * theta, -2.0 / 3.0 * omega
        d.xfrc_applied[:] = 0.0
        d.qfrc_applied[:] = 0.0
        d.time = 0.0
        self.thermo.reset(theta, p_man)
        mujoco.mj_forward(self.model, d)

    # ---- one physics step
    def apply_gas_forces(self) -> np.ndarray:
        """Put the current chamber pressures onto the rotors (and the block).  Returns forces (2, 2)."""
        d = self.data
        F = self.thermo.rotor_forces()
        Rw = d.xmat[self.b_engine].reshape(3, 3)
        for r, b in enumerate(self.b_rotor):
            fw = Rw[:, :2] @ F[r]
            d.xfrc_applied[b, :3] = fw
            if self.block_moves:
                mujoco.mj_applyFT(self.model, d, -fw, np.zeros(3), d.xipos[b], self.b_engine, d.qfrc_applied)
        return F

    def substep(self, throttle: float, boost: float, load_torque: float = 0.0) -> tuple[float, float]:
        """One MuJoCo timestep.  Returns (gas torque, friction torque) applied during it."""
        d = self.data
        theta, omega = d.qpos[self.q_shaft], d.qvel[self.v_shaft]
        self.thermo.advance(theta, omega, throttle, boost)
        d.qfrc_applied[:] = 0.0
        self.apply_gas_forces()
        fr = float(friction_torque(self.spec, self.params, omega * RPM)) * np.tanh(omega / 3.0)
        d.qfrc_applied[self.v_shaft] += -fr - load_torque
        tq = float(self.thermo.gas_torque())
        mujoco.mj_step(self.model, d)
        return tq, fr

    def idle_air(self, throttle: float) -> float:
        """Idle-speed control: open the throttle a crack when speed sags below idle.

        Stands in for the ECU's bypass-air valve; without it a closed-throttle overrun
        undershoots idle and stalls.  Proportional only, at most 10 % throttle.
        """
        sag = (self.spec.idle_rpm - self.rpm) / self.spec.idle_rpm
        return max(throttle, min(max(0.3 * sag, 0.0), 0.10))

    def step(self, throttle: float, boost: float, load_torque: float, dt: float) -> EngineOutput:
        """Advance by ``dt`` seconds (rounded to whole MuJoCo steps).

        throttle     0..1
        boost        gauge pressure available upstream of the throttle [Pa] (0 = naturally aspirated)
        load_torque  torque resisting the shaft [Nm]; negative values drive it (starter, overrun)
        """
        n = max(1, int(round(dt / self.h)))
        gas = fr = 0.0
        if self.idle_control:
            throttle = self.idle_air(throttle)
        for _ in range(n):
            a, b = self.substep(throttle, boost, load_torque)
            gas += a
            fr += b
        gas, fr = gas / n, fr / n
        return EngineOutput(rpm=self.rpm, torque=gas - fr, torque_gas=gas, torque_friction=fr,
                            power_kw=(gas - fr) * self.omega / 1e3, theta=self.theta,
                            p_manifold=float(self.thermo.p_man), chamber_p=self.thermo.P.copy())

    # ---- checks and test-bench helpers
    def jacobian_torque(self) -> float:
        """Shaft torque of the applied rotor forces through MuJoCo's own kinematics (J^T F)."""
        tq = 0.0
        for b in self.b_rotor:
            mujoco.mj_jacBodyCom(self.model, self.data, self._jacp, None, b)
            tq += float(self._jacp[:, self.v_shaft] @ self.data.xfrc_applied[b, :3])
        return tq

    def run_dyno(self, rpm: float, throttle: float, boost: float, settle_revs: float = 12.0,
                 measure_revs: float = 6.0, gain: float = 20.0, record_every: int = 0) -> dict:
        """Hold shaft speed with a PI-controlled brake and measure mean brake torque.

        ``measure_revs`` should be a multiple of 3 (one full cycle of every chamber).
        ``record_every`` > 0 also returns a log sampled every that many steps:
        columns theta, omega, gas torque, brake torque, then the six chamber pressures.
        """
        w_ref = rpm / RPM
        self.reset(rpm)
        ki = gain / (2.0 * g.TWO_PI / w_ref)           # integral time: two revolutions
        integ = 0.0
        t_settle, t_end = settle_revs * g.TWO_PI, (settle_revs + measure_revs) * g.TWO_PI
        acc = dict(load=0.0, gas=0.0, fr=0.0, w=0.0, n=0)
        log = []
        while self.theta < t_end:
            err = self.omega - w_ref
            integ += ki * err * self.h
            load = gain * err + integ
            gas, fr = self.substep(throttle, boost, load)
            if self.theta >= t_settle:
                acc["load"] += load
                acc["gas"] += gas
                acc["fr"] += fr
                acc["w"] += self.omega
                acc["n"] += 1
                if record_every and acc["n"] % record_every == 0:
                    log.append((self.theta, self.omega, gas, load, *self.thermo.P))
        n = max(acc["n"], 1)
        out = dict(rpm=acc["w"] / n * RPM, torque_brake=acc["load"] / n, torque_gas=acc["gas"] / n,
                   torque_friction=acc["fr"] / n, p_manifold=float(self.thermo.p_man), steps=acc["n"])
        out["power_kw"] = out["torque_brake"] * acc["w"] / n / 1e3
        if record_every:
            out["log"] = np.array(log)
        return out


def record_run(engine: Engine, rpm: float, throttle: float, boost: float, revs: float, sample_deg: float,
               settle_revs: float = 12.0, gain: float = 20.0) -> dict:
    """Run on the brake and sample the full state every ``sample_deg`` of shaft rotation.

    Returns arrays over the samples: shaft and rotor joint angles, speed, the six chambers'
    cycle angle / pressure / temperature / volume / burn fraction / phase / last spark angle,
    gas torque per chamber, brake torque and manifold pressure.  The render scripts play these
    back, so what the videos show is the simulation.
    """
    w_ref = rpm / RPM
    engine.reset(rpm)
    ki = gain / (2.0 * g.TWO_PI / w_ref)
    integ = 0.0
    th = engine.thermo
    t0 = settle_revs * g.TWO_PI
    n = int(round(revs * 360.0 / sample_deg))
    keys = ("theta", "q_rotor", "omega", "phi", "P", "T", "V", "xb", "phase", "spark", "tq", "load", "p_man", "time")
    out = {k: [] for k in keys}
    k = 0
    while k < n:
        err = engine.omega - w_ref
        integ += ki * err * engine.h
        load = gain * err + integ
        engine.substep(throttle, boost, load)
        if th.theta >= t0 + k * np.radians(sample_deg):
            d = engine.data
            out["theta"].append(th.theta)                       # chambers are at this angle
            out["q_rotor"].append([-2.0 / 3.0 * th.theta + (d.qpos[q] + 2.0 / 3.0 * d.qpos[engine.q_shaft])
                                   for q in engine.q_rotor])    # rotor joints incl. the tiny constraint error
            out["omega"].append(engine.omega)
            for key, val in (("phi", th.phi), ("P", th.P), ("T", th.T), ("V", th.V), ("xb", th.xb),
                             ("phase", th.phases()), ("spark", th.spark_phi), ("tq", th.chamber_torque())):
                out[key].append(np.array(val, dtype=float))
            out["load"].append(load)
            out["p_man"].append(float(th.p_man))
            out["time"].append(d.time)
            k += 1
    res = {key: np.array(v) for key, v in out.items()}
    res.update(rpm=rpm, throttle=throttle, boost=boost, sample_deg=sample_deg,
               events=dict(th.tables.events), trailing_split=engine.params.trailing_split_deg)
    return res


class MapEngine:
    """Fast stand-in for ``Engine``: brake torque from the swept map, one inertia.

    Same ``step`` signature.  No MuJoCo, no chambers, no torque ripple, no manifold lag.
    Steady-state torque is interpolated linearly in rpm, throttle and boost and clamped to the
    edges of the map.
    """

    def __init__(self, map_path: str | Path, inertia: float | None = None, rpm: float = 1000.0):
        z = np.load(map_path)
        self.axes = tuple(z[k].astype(float).tolist() for k in ("rpm", "throttle", "boost"))
        self.table = z["torque_brake"]
        self.friction = z["torque_friction"][:, 0, 0].astype(float)
        self.inertia = float(inertia if inertia is not None else z["inertia"])
        self.omega = rpm / RPM
        self.theta = 0.0

    @property
    def rpm(self) -> float:
        return self.omega * RPM

    def reset(self, rpm: float = 1000.0) -> None:
        self.omega, self.theta = rpm / RPM, 0.0

    @staticmethod
    def _locate(axis: list, x: float) -> tuple[int, float]:
        x = min(max(x, axis[0]), axis[-1])
        i = min(max(bisect.bisect_right(axis, x) - 1, 0), len(axis) - 2)
        return i, (x - axis[i]) / (axis[i + 1] - axis[i])

    def torque(self, rpm: float, throttle: float, boost: float) -> float:
        """Steady brake torque [Nm] at an operating point."""
        (i, a), (j, b), (k, c) = (self._locate(ax, x) for ax, x in zip(self.axes, (rpm, throttle, boost)))
        t = self.table[i:i + 2, j:j + 2, k:k + 2]
        t = t[0] * (1.0 - a) + t[1] * a
        t = t[0] * (1.0 - b) + t[1] * b
        return float(t[0] * (1.0 - c) + t[1] * c)

    def step(self, throttle: float, boost: float, load_torque: float, dt: float) -> EngineOutput:
        rpm = self.rpm
        tq = self.torque(rpm, throttle, boost)
        if rpm < self.axes[0][0]:                       # below the map: firing fades out, a stalled engine stays stalled
            tq *= rpm / self.axes[0][0]
        self.omega = max(self.omega + (tq - load_torque) / self.inertia * dt, 0.0)
        self.theta += self.omega * dt
        i, a = self._locate(self.axes[0], rpm)
        fr = float(self.friction[i] * (1.0 - a) + self.friction[i + 1] * a)
        return EngineOutput(rpm=self.rpm, torque=tq, torque_gas=tq + fr, torque_friction=fr,
                            power_kw=tq * self.omega / 1e3, theta=self.theta, p_manifold=float("nan"),
                            chamber_p=_NAN6)


_NAN6 = np.full(6, np.nan)
