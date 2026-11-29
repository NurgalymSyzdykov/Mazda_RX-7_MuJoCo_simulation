# Stage 1: Mazda 13B-REW twin-rotor Wankel engine in MuJoCo

A simulation of the RX-7 FD3S engine built from the trochoid geometry up: every part is generated
from math, the mechanism runs in MuJoCo, and a 0-D gas model in each of the six chambers produces
the forces that turn the shaft. The mechanism and geometry are exact to numerical precision. The
torque level is **calibrated** to Mazda's two published figures; it is not a prediction.

Stages 2 (vehicle) and 3 (drift RL) are not started.

## Results

### Videos (1920×1080, 60 fps)

| File | What it shows |
|---|---|
| [outputs/videos/a_cutaway_running.mp4](outputs/videos/a_cutaway_running.mp4) | The engine running at 3000 rpm, 50× slowed. First the front rotor with the front housing removed: chambers coloured by phase, spark flashes, the phasing gears meshing. Then the whole engine with a quarter of every housing cut away. |
| [outputs/videos/b_one_chamber_cycle.mp4](outputs/videos/b_one_chamber_cycle.mp4) | One chamber through one full cycle (1080° of shaft), 300× slowed, beside its volume and pressure curves with a moving cursor and live phase, volume, pressure and temperature. |
| [outputs/videos/c_exploded_view.mp4](outputs/videos/c_exploded_view.mp4) | Parts slide apart along the shaft, are named, slide back together; the housings turn to glass and the engine runs. |

Stills from the three videos:

![Front rotor with the front housing removed, chambers coloured by phase](outputs/videos/a_cutaway_still_150.png)
![One chamber during combustion beside its volume and pressure curves](outputs/videos/b_cycle_still_575.png)
![Exploded view with the parts named](outputs/videos/c_exploded_still_420.png)

### Plots

| File | What it shows |
|---|---|
| [outputs/plots/volume_vs_angle.png](outputs/plots/volume_vs_angle.png) | Chamber volume against shaft angle, closed form against values measured from the part outlines |
| [outputs/plots/pv_diagram.png](outputs/plots/pv_diagram.png) | Pressure against volume for one chamber at 5000 rpm, full boost |
| [outputs/plots/torque_vs_angle.png](outputs/plots/torque_vs_angle.png) | Shaft torque against angle: each rotor and both together |
| [outputs/plots/torque_vs_rpm.png](outputs/plots/torque_vs_rpm.png) | Mean brake torque and power against rpm at three boost levels, with the published points |

The numbers behind each plot are in `outputs/data/plot_*.csv`.

### Acceptance checks

Measured from the running MuJoCo simulation at 5000 rpm, full throttle, 0.69 bar boost (geometry
rows: from the generated part outlines). Reproduce with `scripts/run_checks.py`; raw values are in
[outputs/data/acceptance.json](outputs/data/acceptance.json).

| Check | Expected | Measured |
|---|---|---|
| Rotor speed / shaft speed | 1/3 | 0.3333333 for both rotors (range 0.3333333 to 0.3333334) |
| Displacement per chamber | 654.7 cc (3√3·e·R·b) | 654.70 cc in all six chambers |
| Compression ratio as modelled | 9.0 | 9.000 (736.5 cc / 81.8 cc) |
| Apex tips follow the bore | 0 mm | max deviation 0.000002 mm over 5184 samples |
| Power strokes per shaft revolution, per rotor | 1 | 1.00 front, 1.00 rear |
| Rear rotor fires after the front by | 180° | 180.04° (the engine fires every 180.04° ± 0.06°) |
| Torque from the rotor forces equals p·dV/dθ | equal | differ by at most 1e-11 Nm, on a 686 Nm peak |
| Gear constraint error | 0 | at most 4.5e-8 rad |

Simulation speed is in [its own section](#simulation-speed).

Two further geometry checks: the closed-form rotor flank agrees with a brute-force envelope of the
bore to 0.0001 mm, and chamber volume follows the exact sinusoid to 0.02 cc.

### Torque and power against published figures

"MuJoCo on the brake" holds the simulated engine at constant speed and averages the brake torque
over six revolutions. "Cycle solver" is the same gas model run alone at fixed speed.

| Operating point | Published | MuJoCo on the brake | Cycle solver | Status |
|---|---|---|---|---|
| 5000 rpm, full throttle, 0.69 bar boost | 294 Nm | 294.3 Nm (154.1 kW) | 294.0 Nm | calibrated to this point |
| 6500 rpm, full throttle, 0.63 bar boost | 190 kW (279 Nm) | 190.5 kW (279.9 Nm) | 190.0 kW | calibrated to this point |
| 4000 rpm, full throttle, no boost | 180 Nm, 349 g/kWh ¹ | 179.3 Nm | 179.2 Nm, 332 g/kWh | not calibrated |
| 3500 rpm, full throttle, no boost | 176 Nm, 338 g/kWh ¹ | | 174.8 Nm, 332 g/kWh | not calibrated |
| 3000 rpm, full throttle, 0.69 bar boost | | 264.3 Nm (83.0 kW) | 264.7 Nm | |
| 2000 rpm, full throttle, no boost | | 147.9 Nm (31.0 kW) | 148.5 Nm | |
| 3000 rpm, 15 % throttle, no boost | | 67.5 Nm (21.2 kW) | 66.3 Nm | |

¹ NASA dynamometer test of a 1987 13B without a turbocharger: six-port, carburetted
(NTRS 19890008228). It is a different variant of the engine, so the close match is encouraging
but is not validation of this model.

At the two calibration points the model has: friction 31.8 and 40.5 Nm, filling (air trapped
relative to manifold density) 0.91 and 0.93, fuel consumption 351 and 365 g/kWh, peak pressure
63 bar at 42° and 59 bar at 44° after top dead centre, wall heat loss 21 % and 20 % of the heat
released. I found no published 13B-REW values for these to compare with.

### Simulation speed

| | |
|---|---|
| Timestep | 25 µs (0.98° of shaft per step at 6500 rpm) |
| Coupled engine (MuJoCo + gas model) | 1400 to 1600 steps/s, about 0.04 × real time |
| MuJoCo alone, same model | 130 000 to 150 000 steps/s |
| `MapEngine` (torque-map lookup) | about 58 000 steps/s |

The gas model is NumPy code called once per step and takes about 99 % of the time. With a 50 µs
timestep brake torque at 6500 rpm changed by about 0.5 %, so the timestep can be doubled if speed
matters more. Stage 2 should use `MapEngine` wherever chamber-level detail is not needed.

## How to run

From the repository root, after `uv sync`:

```bash
uv run stage1_engine/scripts/build_assets.py       # meshes + the three MJCF models into assets/
uv run stage1_engine/scripts/run_checks.py         # acceptance checks (about 4 minutes)
uv run stage1_engine/scripts/run_engine.py         # the engine interface: idle, pull, lift off
uv run stage1_engine/scripts/make_plots.py         # the four plots
uv run stage1_engine/scripts/sweep_torque_map.py   # rpm x throttle x boost torque map
uv run stage1_engine/scripts/render_cutaway.py     # video (a)
uv run stage1_engine/scripts/render_cycle.py       # video (b)
uv run stage1_engine/scripts/render_exploded.py    # video (c)
uv run stage1_engine/scripts/calibrate.py          # re-derive the calibrated parameters
uv run pytest stage1_engine                        # fast tests
```

Rendering is offscreen through EGL by default, which needs a GPU driver with EGL. Set
`MUJOCO_GL=osmesa` to render on the CPU. To look at a model interactively:
`uv run python -m mujoco.viewer --mjcf=stage1_engine/assets/mjcf/engine_13b_rew.xml`.

## How it works

### Geometry

Everything comes from R = 105 mm, e = 15 mm, b = 80 mm and the published port timing.

- **Bore**: the epitrochoid H(t) = e·cis(3t) + R·cis(t).
- **Rotor flank**: the inner envelope of the bore seen from the rotor, in closed form
  (`geometry.flank_point`), set back 0.5 mm for running clearance.
- **Combustion recess**: a "bathtub" pocket in each flank, deeper on the leading side. Its depth
  is solved so the compression ratio comes out at 9.0, which gives 36.4 cc per flank and
  11.6 mm at the deepest point. The bare trochoid would give 18.3; the clearance alone, 15.4.
- **Phasing gears**: involute outlines, 34 and 51 teeth on 30 and 45 mm pitch radii, phased so
  they mesh at every angle.
- **Intake ports** (side ports): each is the region of the side wall that a chamber uncovers only
  between "intake opens" and "intake closes". The edge nearest the bore is the rotor flank at the
  opening angle, the outer edge is the flank at the closing angle, so the port's shape and its
  timing cannot disagree. Primary ports sit in the intermediate housing, secondary ports in the
  end housings.
- **Exhaust port** (peripheral): spans the bore between the leading apex at "exhaust opens" and
  the trailing apex at "exhaust closes", which makes it 23.1 mm tall.
- **Counterweights**: sized to cancel the rocking couple of the two rotors and journals
  (0.92 kg at the front, 0.47 kg on the flywheel).

### Mechanism (MJCF)

Three joints: the eccentric shaft (hinge) and one hinge per rotor on its journal. Two joint
equalities, q_rotor = −⅔·q_shaft, stand in for the phasing gears, so each rotor turns at one
third of shaft speed. There is no contact anywhere. Three models are generated:

| Model | Use |
|---|---|
| `assets/mjcf/engine_13b_rew.xml` | dynamics and most renders |
| `assets/mjcf/engine_13b_rew_cut.xml` | a quarter of every housing removed |
| `assets/mjcf/engine_13b_rew_exploded.xml` | extra slide joints for the exploded-view animation only |

Engine frame: +z along the shaft towards the flywheel, +x the major axis of the bore (up in the
car), +y towards the spark plugs. Shaft angle 0 is firing top dead centre of front-rotor chamber 0.
Inertia reflected to the shaft is 0.113 kg·m², almost all of it the flywheel; there is no clutch.

### Thermodynamics

Each chamber is one well-mixed zone of ideal gas (`thermo.WankelThermo`). Per step:

1. volume change, done as an exact isentropic step;
2. flow through the intake ports, the exhaust port and past the apex seals, as compressible
   orifice flow through the port areas from the geometry;
3. Wiebe heat release started by the leading spark;
4. wall heat loss with a Woschni-form coefficient.

Pressure on a flank between two apex seals is equivalent to a force through the rotor centre, so
the gas force is applied to each rotor at its centre and reaches the shaft through the eccentric,
as in the real engine. The gears carry almost nothing. The sim's shaft torque is therefore an
output of the multibody dynamics, and p·dV/dθ is an independent check on it (last row but one of
the acceptance table).

Around the chambers: a throttle and intake manifold with its own pressure state, charge
temperature from an assumed compressor and intercooler, exhaust back-pressure that rises with
boost and speed, a friction term, and a proportional idle-air controller.

**Inputs**: throttle 0 to 1, boost (gauge pressure available upstream of the throttle), and either a
load torque with the speed free, or a held speed. **Outputs**: shaft torque against angle, mean
torque, power, and the state of every chamber.

### Chamber colouring

MuJoCo's renderer has no deformable solids or boolean cuts, so the gas in a chamber cannot be a
fixed mesh. The workaround: each chamber is a mesh whose vertices are recomputed every frame and
re-uploaded to the GPU (`mjr_uploadMesh`), with its colour set through `geom_rgba`. Text, legends
and charts are composited onto the rendered frames with Pillow. What the videos show is a playback
of the coupled simulation, sampled at fixed steps of shaft angle.

Phase colours are three hues checked for separation under colour-vision deficiency, plus a
neutral grey for exhaust gas; a legend is always on screen. A burning chamber is brightened
towards yellow, and each spark shows as a short flash at its plug.

## Which numbers are real

**Published**: from Mazda, or a measurement of the real part. **Literature**: from published work
on other Mazda rotaries or common tuning practice. **Derived**: computed from published figures.
**Estimate**: my judgement, nothing reliable found. **Calibrated**: tuned to hit published
torque and power. `scripts/data_table.py` prints every field with its tag and source.

### Geometry and mechanism

| Quantity | Value | Kind | Source |
|---|---|---|---|
| R + a, e, rotor width | 105, 15, 80 mm | published | Task brief; Yamamoto, *Rotary Engine* (1981) |
| Displacement per chamber | 654.7 cc | derived | 3√3·e·R·b |
| Compression ratio | 9.0 | published | Mazda 1993 RX-7 workshop manual, technical data |
| Main / rotor journal | 43 / 74 mm | published | same |
| Apex seal, corner seal | 2.0 × 8.0 mm, 11.0 mm | published | same (it gives seal height as both 8.0 and 8.5 mm) |
| Rotor side clearance | 0.2 mm total | published | same: 0.12 to 0.21 mm |
| Gear teeth | 34 / 51 | published | automotivetechinfo.com "Rotary Engines" (not a Mazda document) |
| Rotor mass | 4.433 kg | published | MotoIQ "Project FD RX7 Restomod", part 12 (weighed) |
| Flywheel mass | 8.6 kg | published | Racing Beat flywheel listing (19 lb, 1993 to 1995) |
| Rotor flank clearance | 0.5 mm | literature | Yamamoto p. 19: "generally … approximately 0.5 mm" |
| Spark plug positions | 18 mm past, 30 mm before the minor axis | literature | Yamamoto figs 4.18 and 4.56, a Mazda research engine, read off graphs |
| Recess volume | 36.4 cc | derived | whatever makes the compression ratio 9.0 |
| Recess footprint and leading bias | 113 × 56 mm, 35 % | estimate | Yamamoto says only "bathtub, deeper on the leading side" |
| Housing wall, side-housing thicknesses | 34 mm; 40 / 50 / 60 mm | estimate | thicknesses guessed from Racing Beat's resurfacing limits for 1971 to 1985 housings |
| Flywheel diameter, pulley, gear face width | 280 mm, 130 mm, 16 mm | estimate | |
| Rotor inertia | 0.0201 kg·m² | estimate | uniform prism with the rotor outline, scaled to the weighed mass |
| Counterweights | 0.92 and 0.47 kg | derived | from balancing the modelled parts, not Mazda's |

### Timing and ports

| Quantity | Value | Kind | Source |
|---|---|---|---|
| Intake opens, primary / secondary | 45° / 32° after TDC | published | MotoIQ part 13; rx7club; Mazda 1991 technical data ² |
| Intake closes | 50° after BDC | published | same |
| Exhaust opens / closes | 75° before BDC / 48° after TDC | published | same |
| Exhaust port height on the bore | 23.1 mm | derived | from the two exhaust events |
| Intake port outlines | 12.6 and 15.8 cm² | derived + estimate | timing edges derived; inner extent and ends are my trim |
| Exhaust port width, runner areas | 46 mm; 8.5 / 11 / 19.6 cm² | estimate | exhaust outlet "about 50 mm round" from a forum |
| Throttle bores | 45 mm + 2 × 50 mm | published | Mazda 1993 technical data |
| Leading spark | 18° before TDC at 5000 rpm in boost | literature | shaped like the Apexi Power FC default map; Mazda's map is not published |
| Trailing spark | 15° after the leading | literature | Power FC default |

² The 1993 manual prints the intake figures as "BTDC". The 1991 manual and both other sources
give the same numbers as ATDC, so I treat the 1993 entry as a misprint.

### Gas model

| Quantity | Value | Kind | Source |
|---|---|---|---|
| Wiebe shape | a = 5, m = 2 | literature | University of Bath, SAE 2018-01-1452 |
| Burn duration | 66° + 28° by 7000 rpm (86° at 5000) | literature | 90 to 100° in a 13B-size model (Energies 12, 4096) |
| Combustion efficiency | 0.89 | literature | Yamamoto fig 4.5: about 11 % of fuel energy unburned |
| Mixture | λ 1.0 at part load, 0.84 at full throttle, 0.78 in boost | literature | Power FC tuning guide targets |
| Apex seal leakage | 0.5 mm² per apex | literature | 1.5 to 2 mm² per rotor (Picard, via SAE 2018-01-0372); others 1 to 2 mm² per chamber |
| Friction | 0.30 + 0.22·N + 0.005·N² bar, N in 1000 rpm | literature | fitted to NASA measurements on a Mazda 12A (NTRS 19810007539) |
| Exhaust back-pressure | about 1.2 bar gauge at rated power | literature | SAE AEI (1999) implies roughly 1.3 bar |
| Heat transfer | Woschni form, multiplier 1.0, wall 450 K | estimate | |
| Discharge coefficients | 0.70 intake, 0.72 exhaust, 0.82 throttle | estimate | |
| Compressor and intercooler | 68 % and 60 % effective | estimate | |
| Manifold volume | 3.5 L | estimate | |
| **Intake charging gain** | **0.169 at 5000 rpm, 0.196 at 6500 rpm** | **calibrated** | see below |
| **Idle bypass area** | **11.9 mm²** | **calibrated** | for a 725 rpm idle |

Published targets: 294 Nm at 5000 rpm and 190 kW at 6500 rpm (SAE Automotive Engineering
International, 1999); boost about 0.69 bar at the torque peak (Wikipedia, "Mazda RX-7") and
62.7 kPa at 6500 rpm (SAE AEI); idle 700 to 750 rpm and fuel cut at 8100 rpm (Mazda).

## Calibration, not prediction

A 0-D model has no gas inertia in the intake runners, so it cannot produce the ram charging of
the real tuned intake. With everything at its literature value the model filled its chambers to
0.76 of manifold density at 5000 rpm and made 234 Nm where Mazda quotes 294.

I close that gap with one explicit term: the ports see manifold pressure times (1 + gain). The
gain is zero at 1500 rpm and takes the two values that make the model reproduce the two published
points; between and beyond them it follows the parabola through those three points. That is two
published numbers fixing two parameters, so **the model reproduces 294 Nm and 190 kW by
construction**. Everything else about the torque curve is the model's own behaviour and is
unverified: I found no published torque curve for this engine to test it against.

One more caveat on the curves: boost is an input. The real turbochargers cannot make 0.69 bar
below roughly 1800 to 2500 rpm, so the low-speed end of the full-boost line is optimistic.

## Reusing the engine in stage 2

```python
from rx7_engine.engine import Engine, MapEngine

eng = Engine()                                    # full model: MuJoCo mechanism + gas model
eng.reset(rpm=2000)
out = eng.step(throttle=1.0, boost=0.69e5, load_torque=150.0, dt=1e-3)
out.rpm, out.torque                               # also .power_kw, .theta, .p_manifold, .chamber_p

fast = MapEngine("stage1_engine/outputs/data/torque_map.npz")   # same step(), lookup + one inertia
```

- `Engine(model=..., data=..., prefix=...)` drives the engine bodies inside a larger MuJoCo model.
  When the block can move it also receives the reaction of the gas forces. A test runs the engine
  on a free-floating block and checks that it gains no linear momentum.
- `thermo.WankelThermo` and `thermo.run_steady` need no MuJoCo.
- `scripts/sweep_torque_map.py` writes brake torque, friction, manifold pressure, air and fuel
  flow on an 18 × 10 × 6 grid of rpm × throttle × boost to `outputs/data/torque_map.npz` and
  `.csv`. Closed-throttle engine braking is included.
- `MapEngine` has no torque ripple and no manifold lag. It runs at about 58 000 steps/s in pure
  Python, which is 58 × real time at a 1 ms step.
- `load_torque` may be negative (starter, overrun). There is no rev limiter; apply the 8100 rpm
  fuel cut in stage 2 if it is wanted.

## What did not work, and what is approximated

**Changed along the way**

- *Intake port size.* Trimming the constructed port to a radial band cut off its opening edge and
  moved the timing 7 to 8° late. The port is now trimmed only from the inside and at its ends.
- *Seal leakage.* 1.5 mm² per apex, my first value, cost a quarter of the torque at 5000 rpm.
  0.5 mm² per apex matches the per-rotor figure in the literature.
- *Friction as a calibration knob.* With literature friction the fit wanted a negative quadratic
  term. Friction now stays at its literature value and the intake gain is calibrated instead.
- *Idle.* On a closed-throttle overrun the model undershoots idle and stalls, as an engine with
  no idle control would. `Engine` adds a small proportional idle-air controller (on by default).
- *Engine-frame sensors.* MJCF `reftype="body"` means the inertial frame; `xbody` is needed.

**Approximated**

- *Bore shape.* The production bore is a 3 mm parallel offset of an R = 102 mm trochoid (Yamamoto).
  I modelled a pure R = 105 mm epitrochoid, as the brief specifies. The two differ by at most
  0.30 mm and have the same displacement.
- *Seals* are rigid and perfect apart from the leakage orifice. Side and oil seals are drawn only.
- *Gears* are drawn and phased correctly, but the gearing is a constraint, not tooth contact.
- *Intake ports* use the rotor's flank edge as the covering line; the real rotor covers with its
  side seals a few millimetres further in. Real port shapes are not published.
- *Housings* are plain extrusions: no water jackets, bolts or manifolds, and estimated thicknesses.
- *Gas model*: one zone per chamber; no flame geometry, no knock, no wave dynamics; estimated
  spark map, burn duration and heat transfer; algebraic exhaust back-pressure.
- *Turbochargers* are not modelled. Boost is an input.
- *Inertia*: flywheel and shaft only. No clutch, no accessories.

**Rendering limits**

- The chamber-gas workaround uses two private attributes of `mujoco.Renderer`
  (`_mjr_context`, `_gl_context`) and may need adjusting for a future MuJoCo release.
- The gas does not fill the rotor recess, and with glass housings MuJoCo's per-object
  transparency sorting occasionally draws layers in the wrong order.
- The exploded view is a kinematic animation. In the cutaway model the intake ports fall inside
  the removed quarter, so they are only visible in the first shot of video (a) and in video (b).
- A real-time view of a running engine is not offered: at 60 fps the shaft turns 300° per frame at
  3000 rpm, so the videos are slow motion.

## Layout

```
src/rx7_engine/
  specs.py              dimensions and data, each tagged with its provenance
  geometry.py           trochoid, rotor flank, kinematics, volumes, ports
  meshes.py             procedural meshes for every part
  mjcf.py               MJCF builder (three variants)
  thermo.py             chamber gas model and the steady-cycle solver
  engine.py             Engine (MuJoCo + gas model), MapEngine, run recorder
  checks.py             acceptance measurements
  viz.py                rendering, chamber colouring, overlays, video writer
scripts/                entry points listed under "How to run"
assets/meshes, assets/mjcf   generated
outputs/videos, plots, data
tests/
```
