"""Engine in the car: stage-1 torque map + turbo model + idle control + fuel cut.

Torque comes from stage 1's ``MapEngine`` table (rpm x throttle x boost).  Stage 1 treats boost
as an input; here ``turbo.turbo_step`` produces it, driven by the engine's own exhaust flow,
which also comes from the stage-1 map.  Everything that runs every physics step is a numba
kernel working on plain arrays.

The rotating inertia is not a new guess: it is stage 1's ``effective_inertia`` (rotors,
eccentric shaft, counterweights, flywheel, computed from the stage-1 geometry and masses)
plus the clutch cover and pressure plate, which stage 1 did not have.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numba import njit

from rx7_engine import mjcf as engine_mjcf
from rx7_engine.engine import MapEngine
from rx7_engine.specs import EngineSpec as Stage1Spec

from . import turbo as tb

RPM = 30.0 / np.pi                     # rad/s -> rev/min
STAGE1 = Path(engine_mjcf.__file__).resolve().parents[2]
MAP_PATH = STAGE1 / "outputs" / "data" / "torque_map.npz"
RIPPLE_PATH = STAGE1 / "outputs" / "data" / "plot_torque_vs_angle.csv"


@dataclass(frozen=True)
class EngineSpec:
    idle_rpm: float = 725.0               # published (700-750)
    rev_limit_rpm: float = 8100.0         # published fuel cut
    rev_limit_hysteresis: float = 200.0   # estimate: fuel returns this far below the cut
    idle_gain: float = 0.3                # idle-air controller, same law as stage 1's Engine
    idle_max_throttle: float = 0.10
    manifold_volume: float = 3.5e-3       # stage-1 estimate; sets the torque filling lag
    cut_exhaust_temp: float = 500.0       # exhaust temperature while fuel is cut [K] (estimate)
    # clutch (cover + pressure plate turn with the engine; the disc turns with the gearbox)
    clutch_disc_od: float = 0.236         # published
    clutch_disc_id: float = 0.160         # published
    # published: flywheel 8.47 kg; flywheel + cover + disc 15.21 kg, so cover + disc = 6.74 kg.
    # The split of the 6.74 kg between the parts is an estimate.
    clutch_cover_mass: float = 5.50       # cover + diaphragm spring + pressure plate
    pressure_plate_mass: float = 3.0      # the cast ring, part of the above
    clutch_disc_mass: float = 1.24
    gearbox_input_inertia: float = 0.0015  # estimate: input shaft + the gears it always drives
    # Stage 1's map keeps gaining power above the published peak (190 kW at 6500 rpm): it reaches
    # 216 kW at 8000 rpm.  With the cap on, torque above ``rated_rpm`` is limited to
    # rated_power / speed, i.e. power stays flat at the published peak.  Off = raw stage-1 map.
    rated_power_cap: bool = True
    rated_power: float = 190.0e3          # published (255 PS)
    rated_rpm: float = 6500.0             # published


def clutch_inertias(spec: EngineSpec) -> tuple[float, float]:
    """(engine side, gearbox side) inertia added by the clutch [kg m^2].

    Pressure plate: annulus with the disc's friction-face radii.  The rest of the cover
    (pressed steel + diaphragm spring): thin ring out to just beyond the disc.
    """
    ro, ri = 0.5 * spec.clutch_disc_od, 0.5 * spec.clutch_disc_id
    plate = 0.5 * spec.pressure_plate_mass * (ro * ro + ri * ri)
    cover = (spec.clutch_cover_mass - spec.pressure_plate_mass) * (0.85 * ro) ** 2
    # friction disc: lining annulus carries about 60 % of the mass, the hub the rest
    disc = 0.6 * spec.clutch_disc_mass * 0.5 * (ro * ro + ri * ri) + 0.4 * spec.clutch_disc_mass * 0.5 * (0.6 * ri) ** 2
    return plate + cover, disc + spec.gearbox_input_inertia


def engine_inertia(spec: EngineSpec | None = None, stage1: Stage1Spec | None = None) -> dict:
    """Inertia on the engine side of the clutch, with its breakdown [kg m^2]."""
    spec, stage1 = spec or EngineSpec(), stage1 or Stage1Spec()
    ra = engine_mjcf.rotating_assembly(stage1)
    rotor_izz, _ = engine_mjcf.rotor_inertia(stage1)
    rotors = stage1.n_rotors * (rotor_izz / 9.0 + stage1.rotor_mass * stage1.e ** 2)
    clutch_engine, clutch_gearbox = clutch_inertias(spec)
    return dict(shaft_flywheel_counterweights=ra.izz, rotors_reflected=rotors,
                stage1_total=engine_mjcf.effective_inertia(stage1), clutch_cover=clutch_engine,
                engine_side=engine_mjcf.effective_inertia(stage1) + clutch_engine, gearbox_input=clutch_gearbox)


class EngineTables:
    """The stage-1 map as flat arrays for the kernels."""

    def __init__(self, map_path: str | Path = MAP_PATH):
        self.map_engine = MapEngine(map_path)                 # the stage-1 object the car "uses"
        z = np.load(map_path)
        self.rpm, self.throttle, self.boost = (np.ascontiguousarray(z[k], dtype=np.float64)
                                               for k in ("rpm", "throttle", "boost"))
        self.torque = np.ascontiguousarray(self.map_engine.table, dtype=np.float64)
        self.friction = np.ascontiguousarray(self.map_engine.friction, dtype=np.float64)
        self.air = np.ascontiguousarray(z["air_flow"], dtype=np.float64)
        self.fuel = np.ascontiguousarray(z["fuel_flow"], dtype=np.float64)
        self.t_exh = np.ascontiguousarray(z["t_exhaust"], dtype=np.float64)
        self.stage1_inertia = float(z["inertia"])
        self.ripple = load_ripple()

    def args(self):
        return (self.rpm, self.throttle, self.boost, self.torque, self.air, self.fuel, self.t_exh, self.friction,
                self.ripple)


def load_ripple(path: str | Path = RIPPLE_PATH, n: int = 180) -> np.ndarray:
    """Torque ripple shape over one firing interval (180 deg of shaft), mean 1.

    Taken from stage 1's torque-vs-angle trace at 5000 rpm, full boost.  Used only when
    pulsation is switched on; one shape for all operating points is an approximation.
    """
    try:
        d = np.loadtxt(path, delimiter=",", skiprows=1)
    except OSError:
        return np.ones(n)
    ang, tot = d[:, 0], d[:, 3]
    grid = np.arange(n) * (180.0 / n)
    shape = np.mean([np.interp(grid + 180.0 * k, ang, tot) for k in range(5)], axis=0)
    return shape / shape.mean()


# ---- kernels ---------------------------------------------------------------------------------
@njit(cache=True)
def _locate(axis: np.ndarray, x: float):
    n = axis.shape[0]
    if x <= axis[0]:
        return 0, 0.0
    if x >= axis[n - 1]:
        return n - 2, 1.0
    lo, hi = 0, n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if axis[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo, (x - axis[lo]) / (axis[lo + 1] - axis[lo])


@njit(cache=True)
def interp3(ax0, ax1, ax2, tab, x0, x1, x2):
    """Trilinear lookup, clamped at the edges: identical to stage 1's ``MapEngine.torque``."""
    i, a = _locate(ax0, x0)
    j, b = _locate(ax1, x1)
    k, c = _locate(ax2, x2)
    c00 = tab[i, j, k] * (1 - a) + tab[i + 1, j, k] * a
    c01 = tab[i, j, k + 1] * (1 - a) + tab[i + 1, j, k + 1] * a
    c10 = tab[i, j + 1, k] * (1 - a) + tab[i + 1, j + 1, k] * a
    c11 = tab[i, j + 1, k + 1] * (1 - a) + tab[i + 1, j + 1, k + 1] * a
    return (c00 * (1 - b) + c10 * b) * (1 - c) + (c01 * (1 - b) + c11 * b) * c


# engine state vector = turbo state followed by these
FUEL_CUT = tb.N_TURBO_STATE
TQ_LAG = tb.N_TURBO_STATE + 1
THR_EFF = tb.N_TURBO_STATE + 2
AIR = tb.N_TURBO_STATE + 3
N_ENGINE_STATE = tb.N_TURBO_STATE + 4

# engine parameter vector = turbo parameters followed by these
N_TURBO_PRM = 18
(P_IDLE, P_CUT, P_HYST, P_IDLE_GAIN, P_IDLE_MAX, P_FILL, P_CUT_T, P_PULSE, P_CAP_POWER,
 P_CAP_RPM) = (N_TURBO_PRM + i for i in range(10))


def pack_params(engine: EngineSpec, turbo: tb.TurboSpec, stage1: Stage1Spec | None = None,
                pulsation: bool = False) -> np.ndarray:
    stage1 = stage1 or Stage1Spec()
    # manifold filling time = volume / swept flow; stored as (seconds * rev/s)
    fill = engine.manifold_volume / (stage1.displacement * stage1.n_rotors * 0.85)
    extra = [engine.idle_rpm, engine.rev_limit_rpm, engine.rev_limit_hysteresis, engine.idle_gain,
             engine.idle_max_throttle, fill, engine.cut_exhaust_temp, 1.0 if pulsation else 0.0,
             engine.rated_power if engine.rated_power_cap else 0.0, engine.rated_rpm]
    return np.concatenate([turbo.pack(), extra])


@njit(cache=True)
def engine_step(st, prm, ax_rpm, ax_thr, ax_boost, t_torque, t_air, t_fuel, t_texh, t_fric, ripple,
                rpm, throttle, theta, dt):
    """Brake torque at the flywheel [Nm] for this step; advances turbo and engine states in ``st``.

    ``throttle`` 0..1 from the driver, ``theta`` = shaft angle [rad] (only used for pulsation).
    """
    idle, cut_rpm, hyst = prm[P_IDLE], prm[P_CUT], prm[P_HYST]
    # idle-air controller: the same proportional law as stage 1's Engine.idle_air
    sag = (idle - rpm) / idle
    thr = max(min(max(throttle, 0.0), 1.0), min(max(prm[P_IDLE_GAIN] * sag, 0.0), prm[P_IDLE_MAX]))
    # rev limiter: fuel cut with hysteresis
    cut = st[FUEL_CUT] > 0.5
    if rpm >= cut_rpm:
        cut = True
    elif rpm < cut_rpm - hyst:
        cut = False
    st[FUEL_CUT] = 1.0 if cut else 0.0

    boost = st[tb.BOOST]
    r = max(rpm, 0.0)
    air = interp3(ax_rpm, ax_thr, ax_boost, t_air, r, thr, boost)
    if cut:
        torque = interp3(ax_rpm, ax_thr, ax_boost, t_torque, r, 0.0, boost)   # motoring: pumping + friction
        fuel, t_exh = 0.0, prm[P_CUT_T]
    else:
        torque = interp3(ax_rpm, ax_thr, ax_boost, t_torque, r, thr, boost)
        fuel = interp3(ax_rpm, ax_thr, ax_boost, t_fuel, r, thr, boost)
        t_exh = interp3(ax_rpm, ax_thr, ax_boost, t_texh, r, thr, boost)
    if prm[P_CAP_POWER] > 0.0 and r > prm[P_CAP_RPM]:   # no more than the published peak power
        torque = min(torque, prm[P_CAP_POWER] / (r / RPM))
    if r < ax_rpm[0]:                                 # below the map: firing fades out (stall)
        scale = r / ax_rpm[0]
        torque *= scale
        air *= scale
        fuel *= scale
    tb.turbo_step(st, prm, r, thr, air, fuel, t_exh, dt)

    # intake manifold filling: torque follows the map with a first-order lag
    tau = prm[P_FILL] / max(r / 60.0, 5.0)
    st[TQ_LAG] += (torque - st[TQ_LAG]) * min(dt / tau, 1.0)
    st[THR_EFF] = thr
    st[AIR] = air
    out = st[TQ_LAG]
    if prm[P_PULSE] > 0.5:
        i, _a = _locate(ax_rpm, r)
        gas = out + t_fric[i]                          # mean gas torque = brake + friction
        if gas > 0.0:
            n = ripple.shape[0]
            x = (theta * (180.0 / np.pi)) % 180.0 * (n / 180.0)
            j = int(x) % n
            f = x - int(x)
            out += gas * (ripple[j] * (1 - f) + ripple[(j + 1) % n] * f - 1.0)
    return out


class EngineBench:
    """The engine + turbo on a test bench, for checks and plots (not used in the car).

    ``hold(rpm)`` clamps speed like a dynamometer; ``free(inertia, load)`` lets it accelerate.
    """

    def __init__(self, engine: EngineSpec | None = None, turbo: tb.TurboSpec | None = None, dt: float = 1e-3,
                 pulsation: bool = False):
        self.engine, self.turbo = engine or EngineSpec(), turbo or tb.TurboSpec()
        self.tables = EngineTables()
        self.prm = pack_params(self.engine, self.turbo, pulsation=pulsation)
        self.st = np.zeros(N_ENGINE_STATE)
        self.dt = dt
        self.inertia = engine_inertia(self.engine)["engine_side"]
        self.omega, self.theta, self.time = self.engine.idle_rpm / RPM, 0.0, 0.0

    @property
    def rpm(self) -> float:
        return self.omega * RPM

    @property
    def boost(self) -> float:
        return float(self.st[tb.BOOST])

    def reset(self, rpm: float = 725.0) -> None:
        self.st[:] = 0.0
        self.omega, self.theta, self.time = rpm / RPM, 0.0, 0.0

    def step(self, throttle: float, rpm_hold: float | None = None, load: float = 0.0, inertia: float | None = None):
        if rpm_hold is not None:
            self.omega = rpm_hold / RPM
        tq = engine_step(self.st, self.prm, *self.tables.args(), self.rpm, throttle, self.theta, self.dt)
        if rpm_hold is None:
            self.omega = max(self.omega + (tq - load) / (inertia or self.inertia) * self.dt, 0.0)
        self.theta += self.omega * self.dt
        self.time += self.dt
        return tq

    def settle(self, throttle: float, rpm: float, seconds: float = 6.0) -> float:
        tq = 0.0
        for _ in range(int(seconds / self.dt)):
            tq = self.step(throttle, rpm_hold=rpm)
        return tq
