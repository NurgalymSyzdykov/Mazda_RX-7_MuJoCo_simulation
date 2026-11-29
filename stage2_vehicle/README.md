# Stage 2: the RX-7 (FD3S) as a car

The stage-1 engine in a complete vehicle: sequential twin turbos, clutch, 5-speed gearbox, Torsen
differential, double wishbones at all four corners, steering rack, hydraulic brakes with ABS, Magic
Formula tyres and aerodynamics, in MuJoCo 4.0.1. The car is a **1993 US-spec RX-7 R1, 5-speed manual**.

It is driven by scripted test drivers and checked against published road tests. No reinforcement
learning is trained here; the drift environment for stage 3 is ported and passes Gymnasium's checker.

## Results at a glance

| | Simulation | Published |
|---|---|---|
| Curb mass, front weight, CG height | 1288 kg, 50.0 %, 0.460 m | 1288 kg (2840 lb), 50 %, CG height not published (estimate 0.46 m) |
| 0–100 km/h | 5.46 s | 5.3 to 5.6 s |
| Quarter mile (1 ft rollout) | 13.38 s at 169 km/h | 13.9 to 14.0 s at 160 to 161 km/h |
| Top speed | 263 km/h | 253 to 256 km/h |
| Braking 60–0 mph, 70–0 mph | 36.1 m, 48.5 m | 33.5 to 37.5 m, 47.5 m |
| Skidpad, 200 ft / 300 ft | 0.95 g (calibrated to) / 0.96 g | 0.95 g / 0.99 g |
| Boost after snapping the throttle open | 90 % in 0.79 s at 2500 rpm, 0.47 s at 5000 rpm | not found |
| Scripted drift, 15 m circle | held 30 s at 30° slip angle, 0.17 m from the line on average | – |
| Simulation speed | 17 × real time on one core, 1 ms timestep | target: at least 5 × |

Braking and cornering land inside the published figures. In a straight line the car is stronger than
the test cars: the quarter-mile trap speed is 5 % high and top speed 3 % high. That is not tuned
away; [what I can and cannot account for is below](#where-the-simulation-and-the-road-tests-disagree).

## How to run

Everything runs from the repository root, in the workspace's environment (`uv sync` once).

```bash
uv run pytest                                             # both stages: 48 tests in stage 2
uv run python stage2_vehicle/scripts/run_checks.py        # all the numbers in this file -> outputs/data/checks.json (about 5 min)
uv run python stage2_vehicle/scripts/make_plots.py        # outputs/plots/*.png
uv run python stage2_vehicle/scripts/render_launch.py     # the three videos (each takes a few minutes)
uv run python stage2_vehicle/scripts/render_handling.py
uv run python stage2_vehicle/scripts/render_drift.py
uv run python stage2_vehicle/scripts/build_assets.py      # assets/rx7_fd3s.xml and the hard points
uv run python stage2_vehicle/scripts/calibrate.py         # reproduces the two calibrations
uv run python stage2_vehicle/scripts/report_tables.py     # the tables below, as Markdown
```

Driving it from Python:

```python
import rx7_vehicle                              # import this before mujoco: it selects the EGL renderer
from rx7_vehicle.vehicle import Vehicle, Controls

car = Vehicle()                                 # automatic clutch and gearbox; Vehicle(auto=False) for manual
car.reset(speed=20.0, gear=3)
car.step(Controls(steer=0.1, throttle=0.8), 0.05)     # steer, throttle, brake, clutch, handbrake, gear
print(car.telemetry()["rpm"], car.boost)
```

`rx7_vehicle.maneuvers` has the test manoeuvres (`acceleration`, `braking`, `skidpad`, `step_steer`,
`top_speed`, `dyno_pull`, `drift`) and `rx7_vehicle.drivers` the scripted drivers they use.

The stage-1 torque map must exist (`stage1_engine/outputs/data/torque_map.npz`; it is in the repository).

The render scripts draw the car with the body model in `assets/rx7_body/` and write to
`outputs/videos_body_model/`; `--body procedural` draws the placeholder body instead and writes to
`outputs/videos/`, which is not kept in git. `uv run python -I stage2_vehicle/scripts/convert_body.py` rebuilds the converted
meshes from `assets/rx7_body/source/`.

## Videos and plots

| | |
|---|---|
| [a_launch.mp4](outputs/videos_body_model/a_launch.mp4) | standing start and full-throttle run through the gears, with speed, rpm, boost and gear |
| [b_skidpad.mp4](outputs/videos_body_model/b_skidpad.mp4) | 200 ft skidpad: speed raised until the front tyres give up |
| [c_drift.mp4](outputs/videos_body_model/c_drift.mp4) | the scripted drift, 30 s on a 15 m circle |

These are in `outputs/videos_body_model/` and show the RX-7 body model, which is third-party work
under CC BY-NC-SA 4.0 ([credits and terms](#the-body-model)).

![drift](outputs/videos_body_model/c_drift_still.png)

Plots, all in [outputs/plots/](outputs/plots/): `validation.png` (simulation against road tests),
`boost_response.png` and `boost_vs_rpm.png` (turbo behaviour), `wheel_torque_per_gear.png`,
`engine_curve.png`, `launch.png`, `braking.png`, `skidpad.png`, `step_steer.png`, `drift.png`,
`suspension_kinematics.png`, `tyre_curves.png`.

![validation](outputs/plots/validation.png)

## What is modelled

One physics step (1 ms) runs two compiled kernels and then MuJoCo:

1. `vehicle.drive_step`: steering, gearbox and clutch logic, engine and turbos, driveline losses,
   differential, brakes and ABS, aerodynamics.
2. `tyre.tyre_forces`: the four tyres.
3. `mj_step`: the multibody car (28 degrees of freedom) with those forces applied.

**Engine.** Torque is stage 1's `MapEngine` table, looked up by speed, throttle and boost (the
chamber-level stage-1 `Engine` is not in the loop). Around it: idle control (the same law as stage 1),
fuel cut at 8100 rpm with hysteresis, engine braking from the map's closed-throttle torque, a
first-order manifold filling lag, and firing pulsation as an option that is off by default
(`Vehicle(pulsation=True)`). Stage 1's map keeps gaining power above the published 190 kW peak
(216 kW at 8000 rpm); the car limits torque above 6500 rpm so that power stays at 190 kW.
`EngineSpec(rated_power_cap=False)` gives the raw map, and the "before calibration" results use it.

**Turbos** (`turbo.py`). Boost is a result here, not an input. Each turbo is one state, the kinetic
energy of its rotor: turbine power (from the engine's exhaust flow and temperature, which come from the
stage-1 map) minus compressor power minus losses. The wastegate holds the target (0.69 bar to 5000 rpm,
tapering to 0.627 bar at 6500). Sequential logic follows Mazda's description: the primary alone at low
speed, a bleed that pre-spins the secondary from 3000 rpm, both from 4500 rpm (back to one below 3300).
The secondary still has to finish spooling when it joins, which is the dip in boost at the hand-over.

**Rotating inertia** is not a new guess: stage 1's `effective_inertia` plus the clutch
([derivation below](#2-engine-inertia)).

**Driveline.** The clutch and the differential are dry friction that MuJoCo's solver resolves
implicitly, so stick and slip need no special cases. The clutch is a friction constraint between the
flywheel and the mean of the rear wheels through the current ratio; its capacity is 2 × friction ×
clamp load × mean radius = 457 Nm with Mazda's 7220 N clamp load, scaled by the pedal. A gear
change puts the box in neutral for 0.25 s. The Torsen is friction between the half-shafts limited to
(TBR − 1)/(TBR + 1) of the input torque, which makes the slower wheel's torque at most TBR times the
faster one's (TBR 3.0 driving, 2.5 coasting: Mazda gives none, Torsen quotes 2.8 to 4 for this type).
Losses: 3 % in an indirect gear, 1.5 % in direct fourth, 5 % in the final drive, plus a small drag.
Controls are steer, throttle, brake, clutch, handbrake and gear; with `auto=True` the car works the
clutch and gearbox itself (used by the tests and by the drift environment).

**Chassis and suspension.** A rigid body with the published mass and weight distribution, and inertias
scaled from NHTSA measurements of comparable cars. Each corner is a double wishbone: lower A-arm
(hinge, carrying the spring, damper and anti-roll bar), upright (ball joint), wheel (hinge); the upper
arm and the tie rod are fixed-length links. Wheel rates are published (18.6 N/mm at both ends); bar
diameters are published and their lever geometry estimated. **The hard points are estimates**: Mazda
does not publish them. Two things constrain the front: the kingpin axis has the published inclination
and caster, and the steering arm is the one that gives the published lock angles (36° and 32°) at the
published rack stroke. The steering is a rack with a position servo; its stiffness (600 N/mm) is what
gives the car its steering compliance.

**Brakes.** Line pressure from the pedal, through Mazda's proportioning valve (rear follows the front
to 3.92 MPa, then rises at 0.4 of the slope), onto Mazda's piston areas: 2259 Nm per front wheel and
629 Nm per rear wheel at full pedal. ABS is three-channel with select-low at the rear, as on the car;
each channel drops pressure when its wheel slips past 12 %, holds, and rebuilds. The handbrake acts on
the rear wheels only.

**Tyres** (`tyre.py`). Magic Formula in pure slip, combined by slip-vector similarity; peak friction
falls with load; cornering stiffness saturates with load; camber thrust; relaxation lengths for both
slips; aligning torque from a pneumatic trail; rolling resistance that rises with speed squared.
MuJoCo's own wheel contact is switched off. No measured data exists for the R1's Bridgestone Expedia
S-07, so the shapes are estimates and the grip level is calibrated ([below](#calibration)).

**Aerodynamics.** Drag (Cd 0.31 on 1.79 m²) along the airflow and lift at each axle (coefficients
0.04 front, 0.01 rear, Mazda's figures for the car with spoilers).

### The body model

The body is visual only: masses and inertias are set explicitly. `scripts/convert_body.py` turns the
glTF model into what MuJoCo needs: metres, x forward, z up, origin under the middle of the wheelbase,
one OBJ per material with its texture, the wheel split out, re-centred on its axle, narrowed to the
real tyre width and mirrored for the other side. Blender is not installed on this machine, so the
conversion uses `trimesh`; the model is about 26,000 triangles, so nothing was decimated. Without the
converted files the car is drawn with a procedural placeholder.

**Credit and licence.** The model is based on
["2002 Mazda RX-7 Spirit-R"](https://sketchfab.com/3d-models/2002-mazda-rx-7-spirit-r-277e2569280d4c9fa3bc3a85bbc627f1)
by [OUTPISTON](https://sketchfab.com/outpiston), licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), in the version prepared for the
[rx7sim](https://www.aaroncendan.me/rx7sim) project, which is under the same licence. That licence
asks for credit, forbids commercial use, and requires anything made from the model to be shared under
the same terms. So two directories of this repository are CC BY-NC-SA 4.0 and say so in a
`LICENSE.md` of their own: [assets/rx7_body/](assets/rx7_body/) (the model and the meshes converted
from it) and [outputs/videos_body_model/](outputs/videos_body_model/) (videos and stills that show
it). Nothing else here derives from the model.

## Acceptance checks

All numbers are from `outputs/data/checks.json`, written by `scripts/run_checks.py`.

### 1. Mass, weight distribution, CG height

| | Simulation | Published |
|---|---|---|
| Curb mass | 1288 kg | 1288 kg (R1 weighed at 2840 lb by Car and Driver; Mazda quotes 2800 lb for the base car) |
| Front weight, curb | 50.0 % | 50 % (Mazda) |
| Test mass with a 75 kg driver | 1363 kg | Road & Track tested at 3040 lb (1379 kg), a Touring |
| Front weight with driver | 49.0 % | 48 % (Road & Track) |
| CG height, curb | 0.460 m | not published. Estimate: NHTSA measured 0.485 to 0.507 m on the MR2, 280ZX and Fiero; the FD is lower and wider |
| Roll / pitch / yaw inertia, curb | 370 / 1708 / 1837 kg m² | not published. Scaled from the same NHTSA measurements |
| Unsprung mass per corner | 45 kg | 45 kg (Mazda UK) |

The weight on the four tyres at rest adds up to the car's weight and reproduces these figures
(left side 51.4 % with the driver aboard). Ride frequencies come out at 1.28 Hz front and 1.25 Hz rear;
the front axle has 61 % of the roll stiffness.

### 2. Engine inertia

| Part | kg m² | From |
|---|---|---|
| Eccentric shaft, counterweights, flywheel | 0.1070 | stage-1 geometry and masses |
| Two rotors, reflected to the shaft | 0.0065 | stage 1: each rotor turns at 1/3 shaft speed and its centre orbits at shaft speed |
| **Stage 1 `effective_inertia`** | **0.1134** | the same number stage 1's engine uses |
| Clutch cover and pressure plate | 0.0556 | published disc size (236 × 160 mm); cover + disc weigh 6.74 kg (published); the split between them is an estimate |
| **Engine side of the clutch** | **0.1690** | |
| Clutch disc and gearbox input shaft | 0.0096 | estimate; turns with the wheels, reflected through the gear ratio |

### 3. Turbo behaviour

Throttle snapped open at constant engine speed, turbos starting from rest
([plot](outputs/plots/boost_response.png)):

| Engine speed | Boost after 0.5 s | 50 % of target | 90 % of target | Torque after 0.1 s → settled |
|---|---|---|---|---|
| 2500 rpm (primary alone) | 0.43 bar | 0.39 s | 0.79 s | 117 → 250 Nm |
| 5000 rpm (both) | 0.66 bar | 0.25 s | 0.47 s | 183 → 294 Nm |

So the lag shows in the throttle response: at 2500 rpm the engine gives less than half its settled
torque for the first tenths of a second.

Boost against engine speed ([plot](outputs/plots/boost_vs_rpm.png)): held at each speed, full boost
is there from 2500 rpm. In a full-throttle pull:

| Gear | Boost at 3000 rpm | Lowest boost at the hand-over | Back within 0.5 psi after | Torque lost in the dip | Boost at 6500 rpm |
|---|---|---|---|---|---|
| 2nd | 10.0 psi | 7.5 psi | 0.26 s | 16 Nm | 0.629 bar |
| 3rd | 10.0 psi | 8.0 psi | 0.24 s | 13 Nm | 0.628 bar |
| 4th | 10.0 psi | 8.2 psi | 0.23 s | 12 Nm | 0.627 bar |

Published for comparison: hand-over at 4500 rpm at full load (Mazda); 0.627 bar at the power peak
(SAE paper); a "10-8-10 psi" pattern in a third-gear pull (owners' boost logs, low confidence). The
depth of the dip is calibrated to that last figure; before calibration it was 9.9 psi, that is,
no visible dip. No boost-against-time measurements were found, so the lag itself is unvalidated.

### 4. Validation against road tests

"Before calibration" is the same car with the values I started from: tyre grip priors, no pre-spin
calibration, raw stage-1 map. Published figures are for the R1 unless marked.

| Test | Simulation | Before calibration | Published | Source |
|---|---|---|---|---|
| 0–60 mph, 1 ft rollout, s | **4.84** | 5.16 | 5.30<br>5.30 | Car and Driver, September 1993<br>Motor Trend, July/August 1993 |
| 0–60 mph, from rest, s | **5.21** | 5.53 | 5.50<br>5.30 | Road & Track, April 1992, Touring<br>AutoWeek, 1993 (rollout convention not known) |
| 0–100 km/h, from rest, s | **5.46** | 5.77 | 5.60<br>5.30<br>5.30 | AutoWeek, 1993<br>Mazda UK brochure, 1993 (claim for the 239 PS UK car, 0-62 mph)<br>task brief (source not given) (given as 5.2-5.4 s) |
| 0–100 mph, from rest, s | **12.5** | 12.5 | 14.6 | Road & Track, April 1992, Touring |
| Quarter mile, 1 ft rollout, s | **13.38** | 13.58 | 14.00<br>13.90 | Car and Driver, September 1993<br>Motor Trend, July/August 1993 |
| Quarter mile, from rest, s | **13.75** | 13.95 | 14.00<br>14.10<br>13.40 | Road & Track, April 1992, Touring<br>AutoWeek, 1993<br>task brief (source not given) |
| Quarter-mile trap speed, km/h | **169** | 170 | 161<br>160<br>159<br>161 | Car and Driver, September 1993<br>Motor Trend, July/August 1993<br>Road & Track, April 1992, Touring<br>task brief (source not given) |
| Top speed, km/h | **263** | 265 | 256<br>253<br>254 | Motor Trend, July/August 1993 (measured)<br>Car and Driver, September 1993 (drag limited)<br>Road & Track, April 1992, Touring (estimated, at 6475 rpm in 5th) |
| Braking 60–0 mph, m | **36.1** | 38.6 | 33.5<br>37.5<br>34.0 | Motor Trend, July/August 1993<br>Road & Track, April 1992, Touring<br>task brief (source not given) |
| Braking 65–0 mph, m | **41.9** | 44.8 | 38.7 | AutoWeek, 1993 |
| Braking 70–0 mph, m | **48.5** | 51.9 | 47.5 | Car and Driver, September 1993 |
| Braking 80–0 mph, m | **63.0** | 66.7 | 67.7 | Road & Track, April 1992, Touring |
| Skidpad, 200 ft, g | **0.95** | 0.87 | 0.95<br>0.94 | Road & Track, April 1992 (the figure the tyre grip factor is calibrated to)<br>Road & Track, April 1992, Touring |
| Skidpad, 300 ft, g | **0.96** | 0.88 | 0.99 | Car and Driver, September 1993 |
| Understeer gradient at the road wheels, deg/g | **0.89** | 0.93 | not found | |
| Understeer gradient at the steering wheel, deg/g | **35.02** | 34.76 | not found | |
| Roll gradient, deg/g | **5.15** | 5.15 | not found | |

How the tests are driven: a clutch-slip launch from 5000 rpm with the throttle feathered for
traction and shifts at 7800 rpm; full pedal on the ABS for the stops; the skidpad in second gear with
the speed raised by 0.15 m/s² until the car runs wide (the figure is the best two-second average while
within 0.75 m of the line). Car and Driver and Motor Trend subtract a one-foot rollout; Road & Track did
not at the time.

Engine and driveline ([plot](outputs/plots/engine_curve.png)): the flywheel curve passes through the
two published points (294 Nm at 5000 rpm, 190 kW at 6500 rpm) with the turbos in the loop. No factory
or independent dyno curve was found to compare the shape with. In a fourth-gear pull 177 kW
(237 hp) reaches the wheel hubs, 7 % less than at the flywheel. Owners report 219 to 230 hp for
stock cars on chassis dynos (low confidence); a roller figure is lower than a hub figure by the tyres'
losses, which would be roughly 10 hp here, so the two are consistent.

Step steer at 100 km/h ([plot](outputs/plots/step_steer.png)): 28° at the steering wheel gives
0.42 g; yaw rate reaches 90 % in 0.17 s and overshoots 11 %; 2.1° of roll. Nothing
published to compare with.

### 5. Suspension kinematics

From the analytic solver in `suspension.py` ([plot](outputs/plots/suspension_kinematics.png)). The
hard points are estimates, so these describe the model, not a measured FD.

| | Front | Rear |
|---|---|---|
| Camber gain, deg per 25 mm of bump | -0.71 | -0.79 |
| Camber at 50 mm bump / 50 mm droop, deg | -1.62 / +1.25 | -3.09 / +0.11 |
| Roll-centre height at ride height, mm | 49 | 109 |
| Roll-centre height at 25 mm bump / droop, mm | 23 / 80 | 84 / 139 |
| Bump steer, deg per 25 mm (toe-in positive) | +0.000 | +0.055 |
| Toe at 50 mm bump / droop, deg | +0.03 / +0.02 | +0.21 / -0.01 |
| Kingpin inclination / caster, deg | 13.92 / 6.08 (set to the published values) | – |
| Scrub radius / mechanical trail, mm | 10 / 17 | – |

Steering: 36.0° and 32.0° at full lock, which is the published figure by construction (the steering
arm was chosen for it). Not constructed: the ratio is 16.6 on centre and 15.4 averaged lock to
lock (published: 15.0 overall), and the turning circle is 10.5 m through the outer front tyre
(published 10.8 m). The MuJoCo linkage follows the solver: with the body pushed down
56 mm, camber differs by at most 0.008° and toe by 0.023°.

### 6. Scripted drift

`drivers.DriftController` on a 15 m circle in second gear ([plot](outputs/plots/drift.png)): a short
handbrake pull to start, then the steering holds the front tyres at a small slip angle relative to
where the front axle is going (opposite lock appears by itself) and the throttle holds the slip angle
through rear wheelspin.

| | Counter-clockwise | Clockwise |
|---|---|---|
| Held for 30 s | yes | yes |
| Slip angle after the first 4 s, mean ± standard deviation | 29.6 ± 1.6° | 30.1 ± 1.8° |
| Distance from the line, mean / largest | 0.17 / 0.93 m | 0.17 / 1.14 m |
| Speed, laps | 41 km/h, 3.6 | 40 km/h, 3.6 |

With tyre grip changed and the gains left alone, it holds for 30 s at 0.9, 0.95, 1.05 and 1.1 times nominal grip and
fails at 0.85 and 1.15. The gains are plain numbers for a hand-written control law, found by a random
search of about 300 trials; nothing is learned.

### 7. Simulation speed

17 × real time on one core (59 µs per step) at the 1 ms timestep, with the stage-1 `MapEngine`
table as the engine; 14 × with a Python driver reading telemetry at 100 Hz; the drift environment
runs at 15 × with random actions. MuJoCo 4.0.1, 28 degrees of freedom.

Halving the timestep to 0.5 ms changes 0–100 km/h, the quarter mile, the 60–0 mph stop and the skidpad
figure by 0.56 % at most (60–0 mph distance).

### 8. Drift environment

`rx7_vehicle.env.DriftCircleEnv` passes `gymnasium.utils.env_checker.check_env`. A random rollout of
2000 steps (61 episodes ended) stayed finite, with observations between -1.2 and 1.7.
It has 18 observations and 3 actions (steer, throttle, handbrake), second gear with an automatic
clutch, the reward and termination rules of the prototype, and tyre grip randomised by ±10 %.
Observations are mirrored so that a clockwise circle looks like a counter-clockwise one. Nothing was
trained.

```python
from rx7_vehicle.env import DriftCircleEnv

env = DriftCircleEnv(radius=15.0, beta_target_deg=30.0)       # render_mode="rgb_array" for frames
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Calibration

Two parameters are calibrated. `scripts/calibrate.py` reproduces both.

| Parameter | Before | Calibrated | Calibrated to | Why it is plausible |
|---|---|---|---|---|
| `tyre.grip_cal`: one factor on both friction peaks | 1.0 (lateral peak 1.02, longitudinal 1.10) | 1.115 (1.14 and 1.23) | 0.95 g on Road & Track's 200 ft skidpad | Peak friction of 1.1 to 1.25 is normal for a performance street tyre on a clean dry test surface, and three magazines measured 0.95 to 0.99 g |
| `turbo.precontrol_area`: the bleed that pre-spins the secondary | 0.55 cm² | 0.213 cm² | boost dipping to 8 psi at the hand-over in third gear | Owners' boost logs (low confidence). With the larger bleed the secondary is fully spun up before it joins and there is no dip at all, which is not how the car behaves |

Two more things are in the spirit of calibration and are labelled as such: the rated-power cap
described above, and the turbine's effective area, which was sized in step 1 so that the primary
reaches full boost by about 2500 rpm.

What is **not** calibrated: acceleration, quarter mile, top speed and braking are predictions. I had
planned to fit the longitudinal grip to Motor Trend's 110 ft stop from 60 mph; it would have needed a
peak friction of 1.39, which is not believable for a 1993 street tyre, so I dropped that and let both
peaks scale together.

## Where the simulation and the road tests disagree

### Top speed, and why the prototype's was too high

The prototype reached more than 270 km/h. Its own parameters explain that without any bug: 190 kW
× 0.88 driveline efficiency = 167 kW at the wheels, against 147 kW of drag and only 16 kW of rolling
resistance at 270 km/h. The rolling resistance is the weak part. The prototype used a fit meant for
ordinary speeds, which gives a coefficient of 0.016 at 256 km/h; tyre rolling resistance rises steeply
above 150 km/h, and formulas meant for high speed give 0.038 (pressure-based formula, used here) to
0.063 (the formula Gillespie quotes; its coefficients are from my memory of his chart, so low
confidence). With the prototype's fit this car reaches 275 km/h (table below). Lift, which the
prototype's notes suspected, is small on this car (about 292 N at top speed) and makes almost no
difference.

Where the power goes in fifth gear:

| kW | At the published top speed, 256 km/h | At the simulated top speed, 263 km/h |
|---|---|---|
| Engine | 189 | 190 |
| Gear-mesh losses | −15 | −15 |
| Bearing and oil drag | −3 | −3 |
| **At the wheels** | **171** | **172** |
| Aerodynamic drag | −122 | −132 |
| Rolling resistance (coefficient 0.038 / 0.039) | −35 | −37 |
| **Left over** | **13** | 2 |

(The 2 kW left at the simulated top speed is what the driven tyres lose in slip, which this budget
does not list.) So at the speed the real car stops accelerating, the simulated one still has
13 kW in hand, and it ends up 3 % faster. One change at a time:

| One change from the car as shipped | Top speed, km/h | 0–100 km/h, s | Quarter mile | Trap speed, km/h |
|---|---|---|---|---|
| baseline | 262.6 | 5.46 | 13.75 s | 169.1 |
| raw stage-1 map (no cap at the published power peak) | 265.0 (+2.4) | 5.41 | 13.67 s | 170.8 (+1.7) |
| final-drive efficiency 0.95 -> 0.92 (total gear loss 8 % -> 11 %) | 259.6 (-2.9) | 5.56 | 13.87 s | 167.4 (-1.7) |
| frontal area 1.79 -> 1.88 m2 (+5 %) | 259.1 (-3.4) | 5.46 | 13.76 s | 168.7 (-0.4) |
| Cd 0.31 -> 0.33 | 258.2 (-4.4) | 5.46 | 13.77 s | 168.7 (-0.4) |
| rolling resistance: Wong's fit (what the prototype used; 0.016 at 256 km/h) | 275.3 (+12.7) | 5.48 | 13.75 s | 169.8 (+0.7) |
| rolling resistance: Stuttgart formula as quoted by Gillespie (0.063 at 256 km/h) | 248.9 (-13.7) | 5.47 | 13.80 s | 167.7 (-1.4) |
| upshift at 7000 instead of 7800 rpm | 262.5 (-0.0) | 5.84 | 13.98 s | 166.8 (-2.3) |
| gear change 0.25 -> 0.40 s in neutral | 262.6 (-0.0) | 5.58 | 13.92 s | 166.8 (-2.3) |
| test weight +50 kg | 261.8 (-0.7) | 5.56 | 13.87 s | 167.5 (-1.6) |
| what if: engine torque 10 % lower everywhere (not applied) | 252.2 (-10.4) | 5.76 | 14.03 s | 165.2 (-3.9) |
| what if: power falls from 190 kW at 6500 rpm to 150 kW at 8000 rpm, upshift at 7400 (not applied) | 259.2 (-3.4) | 5.68 | 14.05 s | 163.8 (-5.3) |

The rolling-resistance formula alone moves the top speed across the whole published range and beyond,
so I cannot say the remaining 7 km/h is anything more than that uncertainty. I kept the
pressure-based formula because it is the one I could check against its source.

### Acceleration

The 0–100 km/h time is inside the published range, but once it is moving the car is quicker than
the test cars: 8 km/h faster through the quarter-mile trap, and 60 to 100 mph in 7.3 s
where Road & Track's car took 9.1 s. The weight is right, so over that stretch the simulated car puts
something like 15 to 20 % more thrust on the road than the test cars did. Its peak power at the wheels
agrees with chassis-dyno figures (above), so the difference is in how much of that peak is actually
used on a run. No single change to the data closes the gap: even 10 % less engine torque everywhere
(a what-if, not applied) only takes the trap speed down to 165 km/h. The largest single effect in the
table is the last row, a guess at how the real engine's power falls away above its peak: 14.05 s at
164 km/h, and 259 km/h top speed.

What I think adds up to it, without being able to apportion it:

* **Power above 6500 rpm.** The cap holds 190 kW to the red line, so between shifts the engine
  averages about 98 % of its peak. A real engine falls away after its peak; no curve was found, so the
  car has the most power the published peak allows. I think this is the main part of it.
* **Engines in tested cars.** Stage 1 is calibrated to deliver the rated power. Heat soak of the
  intercooler on a test day is not modelled.
* **Shifts and launch.** The scripted driver does not miss: 0.4 s per shift with boost back at once,
  and a clutch-slip launch that holds the tyres at their peak.

### Braking

Inside the published spread (33.5 to 37.5 m from 60 mph; within 2 % of Car and Driver's 70–0),
at 1.02 g on average from 60 mph. These are predictions: nothing was fitted to a braking figure. The
rear brakes do less than the tyres could take, because of the proportioning valve, as on the car.

### Handling

The 300 ft skidpad figure (0.96 g against 0.99 g) is a prediction and is 3 % low. The understeer
gradient is 0.9 deg/g measured at the road wheels and 35 deg/g at the steering wheel, which is
2.1 deg/g through the on-centre steering ratio; the difference is steering compliance. The roll
gradient is 5.1 deg/g. Neither is published for the FD; both depend on my estimates of the
anti-roll bars' lever geometry, the steering stiffness and the hard points.

## Where each number comes from

Kinds: **published** (Mazda, or a measurement of the real car), **literature** (comparable cars or
general practice), **derived** (computed from published figures), **estimate** (my judgement; nothing
reliable found), **calibrated** (see above), **choice** (a setting of the simulation or of the test
driver, not a property of the car). The same tags are in `specs.py` (`PROVENANCE`); the published
figures used for comparison are in `published.py`, each with its source.

Not found anywhere, and therefore estimated or left unvalidated: suspension hard points, roll-centre
heights, CG height, inertias, damper curves, understeer and roll gradients, tyre data for the Expedia
S-07, the Torsen's bias ratio, factory dyno curves, boost against time.

<details>
<summary>Every field of the car, engine and turbo specifications</summary>

| Field | Value (SI) | Kind | Source or reasoning |
|---|---|---|---|
| `wheelbase` | 2.425 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `track_front` | 1.46 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `track_rear` | 1.46 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `length` | 4.28 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `width` | 1.75 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `height` | 1.23 | published | Mazda UK RX-7 brochure, 1993; Motor Trend and Road & Track data panels |
| `curb_mass` | 1288 | published | R1 weighed at 2840 lb by Car and Driver comparison test, September 1993; Mazda's base curb weight is 2800 lb |
| `driver_mass` | 75 | choice | one 75 kg driver, as in most road tests; no passenger, full tank assumed in the curb weight |
| `front_weight_frac` | 0.5 | published | 50/50 (Mazda; Motor Trend, Car and Driver).  Road & Track measured 48/52 with driver |
| `cg_height` | 0.46 | estimate | not published (Mazda: '25 mm lower than the previous car').  SAE 1999-01-1336, measured vehicle inertial parameters (NHTSA) lists 0.485-0.507 m for the MR2, 280ZX and Fiero; the FD is lower and wider |
| `yaw_radius_factor` | 0.97 | literature | SAE 1999-01-1336, measured vehicle inertial parameters (NHTSA): Izz/(m a b) is 0.94-0.98 for the mid-engined MR2 and Fiero, 1.17 for the 280ZX |
| `pitch_inertia_ratio` | 0.93 | literature | SAE 1999-01-1336, measured vehicle inertial parameters (NHTSA): pitch/yaw inertia 0.90-0.95 for the same cars |
| `roll_inertia` | 370 | literature | SAE 1999-01-1336, measured vehicle inertial parameters (NHTSA): roll inertia 329-375 kg m2 for cars of 1090-1295 kg |
| `driver_pos` | -0.45, 0.36, 0.4 | estimate | left-hand drive: seat a little behind mid-wheelbase, 0.36 m left of the centreline, hip height 0.40 m |
| `wheel_mass` | 7 | published | Mazda UK RX-7 brochure, 1993: '16x8JJ alloy wheels each weigh only 7kg', tyres 'less than 10.5kg each' |
| `tyre_mass` | 10 | published | Mazda UK RX-7 brochure, 1993: '16x8JJ alloy wheels each weigh only 7kg', tyres 'less than 10.5kg each' |
| `hub_rotating_mass` | 8 | derived | Mazda UK RX-7 brochure, 1993: 'each wheel assembly now weighs only 45kg'; the split between parts is my estimate |
| `wheel_spin_inertia` | 1.1 | estimate | from the masses above at representative radii |
| `upright_mass` | 14 | derived | Mazda UK RX-7 brochure, 1993: 'each wheel assembly now weighs only 45kg'; the split between parts is my estimate |
| `lower_arm_mass` | 6 | derived | Mazda UK RX-7 brochure, 1993: 'each wheel assembly now weighs only 45kg'; the split between parts is my estimate |
| `wheel_rate_front` | 1.856e+04 | published | 106 lb/in at the wheel, front and rear (Motor Sport road test, March 1993) |
| `wheel_rate_rear` | 1.856e+04 | published | 106 lb/in at the wheel, front and rear (Motor Sport road test, March 1993) |
| `spring_rate_front` | 4.71e+04 | derived | Mazda 1993 RX-7 Service Highlights: front spring wire 12.4 mm, coil 104.9 mm, 4.27 active coils; rear 12.2 / 114.7 / 4.21.  k = G d^4 / (8 D^3 n) with G = 78.5 GPa |
| `spring_rate_rear` | 3.42e+04 | derived | Mazda 1993 RX-7 Service Highlights: front spring wire 12.4 mm, coil 104.9 mm, 4.27 active coils; rear 12.2 / 114.7 / 4.21.  k = G d^4 / (8 D^3 n) with G = 78.5 GPa |
| `damping_ratio_front` | 0.35 | estimate | typical of a firm road damper; R1 dampers are stiffer than the base car's but no curves were found |
| `damping_ratio_rear` | 0.35 | estimate | typical of a firm road damper; R1 dampers are stiffer than the base car's but no curves were found |
| `arb_front.d_outer` | 0.0286 | published | Mazda 1993 RX-7 Service Highlights |
| `arb_front.d_inner` | 0.021 | literature | bore of the hollow bars, from Racing Beat via robrobinette.com |
| `arb_front.length` | 0.85 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_front.lever` | 0.28 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_front.motion_ratio` | 0.55 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_front.efficiency` | 0.7 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_rear.d_outer` | 0.0173 | published | Mazda 1993 RX-7 Service Highlights |
| `arb_rear.d_inner` | 0.01219 | literature | bore of the hollow bars, from Racing Beat via robrobinette.com |
| `arb_rear.length` | 0.8 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_rear.lever` | 0.2 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_rear.motion_ratio` | 0.6 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `arb_rear.efficiency` | 0.7 | estimate | bar geometry measured off photographs; the efficiency allows for bushings and bending of the arms |
| `bump_travel` | 0.075 | estimate | typical sports-car travel to the bump and droop stops |
| `droop_travel` | 0.085 | estimate | typical sports-car travel to the bump and droop stops |
| `static_camber_front` | 0.001454 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `static_camber_rear` | -0.02123 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `static_toe_front` | 0.0008727 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `static_toe_rear` | 0.001454 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `kingpin_inclination` | 0.2429 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `caster` | 0.1062 | published | Mazda 1993 RX-7 Service Highlights alignment table (unladen) |
| `steering_ratio` | 15 | published | Road & Track road test, April 1992: overall ratio 15.0:1; Mazda 1993 RX-7 Service Highlights: 2.9 turns, rack stroke 160 mm |
| `steering_turns` | 2.9 | published | Road & Track road test, April 1992: overall ratio 15.0:1; Mazda 1993 RX-7 Service Highlights: 2.9 turns, rack stroke 160 mm |
| `rack_travel` | 0.08 | published | Road & Track road test, April 1992: overall ratio 15.0:1; Mazda 1993 RX-7 Service Highlights: 2.9 turns, rack stroke 160 mm |
| `handwheel_rate` | 15.71 | choice | how fast the scripted drivers can turn the wheel |
| `tyre.radius` | 0.3157 | published | 225/50ZR16 Bridgestone Expedia S-07 on the R1 (Motor Trend, July and August 1993; Car and Driver comparison test, September 1993); 220 kPa (Mazda 1993 RX-7 Service Highlights) |
| `tyre.width` | 0.225 | published | 225/50ZR16 Bridgestone Expedia S-07 on the R1 (Motor Trend, July and August 1993; Car and Driver comparison test, September 1993); 220 kPa (Mazda 1993 RX-7 Service Highlights) |
| `tyre.k_vert` | 2.5e+05 | estimate | typical of a 225/50R16 at 2.2 bar |
| `tyre.c_vert` | 1500 | estimate | typical of a 225/50R16 at 2.2 bar |
| `tyre.fz0` | 3350 | choice | reference load of the tyre data: a quarter of the test weight |
| `tyre.grip_cal` | 1.115 | calibrated | one grip factor on both friction peaks, set so that the car reaches the 0.95 g that Road & Track measured for the R1 on a 200 ft skidpad |
| `tyre.mu_y` | 1.137 | calibrated | one grip factor on both friction peaks, set so that the car reaches the 0.95 g that Road & Track measured for the R1 on a 200 ft skidpad |
| `tyre.mu_y_prior` | 1.02 | estimate | starting values for a 1993 ultra-high-performance street tyre; the longitudinal peak is put 8 % above the lateral one, as is usual in published Magic Formula data sets |
| `tyre.load_sens` | 0.12 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.cy` | 1.45 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.ey` | -0.6 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.ky_max` | 24 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.ky_load` | 2 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.camber_stiffness` | 0.9 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.mu_x` | 1.227 | calibrated | one grip factor on both friction peaks, set so that the car reaches the 0.95 g that Road & Track measured for the R1 on a 200 ft skidpad |
| `tyre.mu_x_prior` | 1.1 | estimate | starting values for a 1993 ultra-high-performance street tyre; the longitudinal peak is put 8 % above the lateral one, as is usual in published Magic Formula data sets |
| `tyre.cx` | 1.55 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.ex` | -0.3 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.kx` | 26 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.relax_x` | 0.15 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.relax_y` | 0.4 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.trail` | 0.035 | estimate | Magic Formula shape and stiffness typical of a low-profile performance street tyre (compare the data sets in Pacejka, Tyre and Vehicle Dynamics) |
| `tyre.v_low` | 2 | choice | numerical: slip is computed against at least this speed |
| `tyre.pressure_bar` | 2.2 | published | 225/50ZR16 Bridgestone Expedia S-07 on the R1 (Motor Trend, July and August 1993; Car and Driver comparison test, September 1993); 220 kPa (Mazda 1993 RX-7 Service Highlights) |
| `tyre.rr_alt` | 0.0136, 5.18e-07 | literature | generic formula for passenger tyres (engineeringtoolbox.com): 0.005 + (0.01 + 0.0095 (v/100 km/h)^2) / p[bar] |
| `tyre.rr_stuttgart` | 0.01, 1.04e-05 | literature | the formula Gillespie quotes (Fundamentals of Vehicle Dynamics): f0 + 3.24 fs (V/100 mph)^2.5, with f0 = 0.010 and fs = 0.005 as I remember its chart for this pressure (low confidence); used only for sensitivity |
| `tyre.rr_override` | None | choice | switch for the sensitivity study |
| `brakes.disc_d` | 0.294 | published | Mazda 1993 RX-7 Service Highlights: 294 mm ventilated discs; four-piston front calipers, bore 36.1 mm; single-piston rear, bore 34.9 mm |
| `brakes.piston_d_front` | 0.0361 | published | Mazda 1993 RX-7 Service Highlights: 294 mm ventilated discs; four-piston front calipers, bore 36.1 mm; single-piston rear, bore 34.9 mm |
| `brakes.piston_d_rear` | 0.0349 | published | Mazda 1993 RX-7 Service Highlights: 294 mm ventilated discs; four-piston front calipers, bore 36.1 mm; single-piston rear, bore 34.9 mm |
| `brakes.pad_mu` | 0.38 | estimate | typical semi-metallic road pad |
| `brakes.eff_radius` | 0.121 | derived | 294 mm disc less half the pad height |
| `brakes.prop_knee` | 3.92e+06 | published | Mazda 1993 RX-7 Service Highlights: proportioning valve switches at 3,920 kPa; slope from its two check points |
| `brakes.prop_slope` | 0.4 | published | Mazda 1993 RX-7 Service Highlights: proportioning valve switches at 3,920 kPa; slope from its two check points |
| `brakes.max_pressure` | 1.2e+07 | estimate | what a hard push gives; Mazda's check value is at least 7,750 kPa at 200 N on the pedal |
| `brakes.apply_time` | 0.06 | estimate |  |
| `brakes.handbrake_torque` | 1500 | estimate |  |
| `brakes.abs_enabled` | True | published | Mazda 1993 RX-7 Service Highlights: four-sensor, three-channel ABS with select-low on the rear axle |
| `brakes.abs_slip_on` | 0.12 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_slip_off` | 0.06 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_drop` | 0.22 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_hold_time` | 0.02 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_build_rate` | 5 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_min_speed` | 2 | estimate | Mazda publishes the ABS layout, not its logic; chosen by a sweep for short stops on dry and slippery surfaces |
| `brakes.abs_rear_select_low` | True | published | Mazda 1993 RX-7 Service Highlights: four-sensor, three-channel ABS with select-low on the rear axle |
| `aero.cd` | 0.31 | published | Mazda UK RX-7 brochure, 1993: Cd 0.31, front lift 0.04, rear lift 0.01 (car with front and rear spoilers, as the R1) |
| `aero.frontal_area` | 1.79 | literature | 1.79 m2, from an AutoSpeed article seen only as a search snippet |
| `aero.cl_front` | 0.04 | published | Mazda UK RX-7 brochure, 1993: Cd 0.31, front lift 0.04, rear lift 0.01 (car with front and rear spoilers, as the R1) |
| `aero.cl_rear` | 0.01 | published | Mazda UK RX-7 brochure, 1993: Cd 0.31, front lift 0.04, rear lift 0.01 (car with front and rear spoilers, as the R1) |
| `driveline.gears` | 3.483, 2.015, 1.391, 1, 0.719 | published | Mazda 1993 RX-7 Workshop Manual, technical data |
| `driveline.reverse` | 3.288 | published | Mazda 1993 RX-7 Workshop Manual, technical data |
| `driveline.final_drive` | 4.1 | published | Mazda 1993 RX-7 Service Highlights: 4.100 (41/10 teeth) |
| `driveline.clutch_set_load` | 7220 | published | Mazda 1993 RX-7 Service Highlights: diaphragm set load 7,220 N; disc 236 x 160 mm |
| `driveline.clutch_mu` | 0.32 | estimate | organic facing on cast iron; with the published clamp load and disc size this gives 457 Nm capacity, 1.55 times peak engine torque |
| `driveline.clutch_bite` | 0.25, 0.75 | estimate |  |
| `driveline.shift_time` | 0.25 | estimate | a quick manual shift: 0.25 s out of gear plus 0.15 s letting the clutch up |
| `driveline.engage_time` | 0.15 | estimate | a quick manual shift: 0.25 s out of gear plus 0.15 s letting the clutch up |
| `driveline.tbr_drive` | 3 | literature | Torsen says its Type-1 (worm-gear) units run 2.8:1 to 4:1; Mazda gives no number for the FD |
| `driveline.tbr_coast` | 2.5 | literature | Torsen says its Type-1 (worm-gear) units run 2.8:1 to 4:1; Mazda gives no number for the FD |
| `driveline.diff_preload` | 10 | estimate |  |
| `driveline.eff_gear` | 0.97 | literature | typical figures for a manual gearbox and a hypoid axle; chassis-dyno rules of thumb (15 %) also include tyre losses on the rollers |
| `driveline.eff_direct` | 0.985 | literature | typical figures for a manual gearbox and a hypoid axle; chassis-dyno rules of thumb (15 %) also include tyre losses on the rollers |
| `driveline.eff_final` | 0.95 | literature | typical figures for a manual gearbox and a hypoid axle; chassis-dyno rules of thumb (15 %) also include tyre losses on the rollers |
| `driveline.drag_torque` | 5 | estimate | bearings, seals and oil churning; small next to the mesh losses |
| `driveline.drag_speed` | 0.04 | estimate | bearings, seals and oil churning; small next to the mesh losses |
| `driveline.auto_upshift_rpm` | 7800 | choice | the test driver: shift just under the 8000 rpm red line, launch at 5000 rpm |
| `driveline.auto_downshift_rpm` | 3000 | choice | the test driver: shift just under the 8000 rpm red line, launch at 5000 rpm |
| `driveline.launch_rpm` | 5000 | choice | the test driver: shift just under the 8000 rpm red line, launch at 5000 rpm |
| `timestep` | 0.001 | choice | 1 ms; halving it changes the results by under 1 % (see the README) |

| Engine field | Value | Kind |
|---|---|---|
| `idle_rpm` | 725 | published |
| `rev_limit_rpm` | 8100 | published |
| `rev_limit_hysteresis` | 200 | estimate |
| `idle_gain` | 0.3 | estimate |
| `idle_max_throttle` | 0.1 | estimate |
| `manifold_volume` | 0.0035 | estimate |
| `cut_exhaust_temp` | 500 | estimate |
| `clutch_disc_od` | 0.236 | published |
| `clutch_disc_id` | 0.16 | published |
| `clutch_cover_mass` | 5.5 | derived |
| `pressure_plate_mass` | 3 | estimate |
| `clutch_disc_mass` | 1.24 | derived |
| `gearbox_input_inertia` | 0.0015 | estimate |
| `rated_power_cap` | True | calibrated |
| `rated_power` | 1.9e+05 | published |
| `rated_rpm` | 6500 | published |

| Turbo field | Value | Kind |
|---|---|---|
| `boost_target` | 6.9e+04 | published |
| `boost_target_high` | 6.27e+04 | published |
| `taper_rpm` | 5000, 6500 | published |
| `handover_rpm` | 4500 | published |
| `handback_rpm` | 3300 | literature |
| `precontrol_rpm` | 3000 | published |
| `load_throttle` | 0.25 | estimate |
| `rotor_inertia` | 1.9e-05 | estimate |
| `tip_radius` | 0.026 | estimate |
| `work_coeff` | 0.74 | estimate |
| `loss_rate` | 0.3 | estimate |
| `compressor_eff` | 0.68 | estimate |
| `turbine_eff` | 0.62 | estimate |
| `turbine_area` | 0.00043 | calibrated |
| `precontrol_area` | 2.13e-05 | calibrated |
| `precontrol_area_prior` | 5.5e-05 | estimate |
| `recirc_flow` | 0.03 | estimate |
| `exhaust_temp_factor` | 0.93 | estimate |
| `exhaust_loss` | 3e+04 | estimate |
| `exhaust_loss_flow` | 0.27 | estimate |
| `wastegate_tau` | 0.05 | estimate |

</details>

## Known limits

* Flat, dry, uniform ground only (a grip factor per wheel is the only surface property).
* There is no static friction: below about 2 m/s tyre forces are a smooth function of slip speed, so
  a parked car on level ground stays put, but a steady push would move it slowly.
* The tyre has no temperature, wear, pressure or turn-slip effects and no overturning moment, and its
  coefficients are estimates for a tyre nobody seems to have published data for.
* Suspension hard points are estimates. Bushing compliance is not modelled except in the steering;
  dampers are linear; there are bump stops only as travel limits.
* The turbo model has no compressor or turbine maps, no surge, no intercooler pressure drop, and
  turbine back-pressure does not feed back into engine torque (stage 1's map has its own exhaust
  assumption). Boost returns immediately after a gear change.
* Engine torque above 6500 rpm is the stage-1 map limited to constant power, not a measured curve.
* Driveline: rigid shafts (no wind-up or shunt), no synchroniser model, no clutch heat. The Torsen is
  a friction limit, which reproduces its torque bias but not its internal dynamics.
* The engine's reaction and gyroscopic moments act on the body, so the car is not quite the same in
  left and right turns (about 5 % in yaw rate in one test at the limit, next to nothing in normal
  driving). That is physical.
* ABS logic is generic; Mazda publishes only the layout.
* The drift controller's gains suit grip within about ±10 % of nominal and this circle only.
* Aerodynamics: constant coefficients, no yaw or ride-height dependence.

## Dead ends

* **Two tyre calibrations.** Fitting longitudinal grip to the shortest published stop needed a friction
  peak of 1.39. Dropped for a single grip factor.
* **Torsen as full input torque.** My first friction limit was twice what the bias ratio means, which
  sent all the drive to one wheel and cost about 0.03 g on the skidpad before I caught it there.
* **Axle height as the tyre force arm.** With slip measured against the effective rolling radius, this
  let the tyre deliver about 3 % more power than it received at small slip.
* **Default solver softness for friction.** A locked clutch crept by 0.5 to 0.8 % under load and a
  locked wheel kept turning slowly. The friction constraints are now much stiffer.
* **Wheel-bearing damping** I had put on the wheel joints and forgotten showed up as 5 % extra drag in
  the coast-down test, and as 3 km/h of top speed. Removed.
* **Dropping the clutch at the launch.** The engine bogged below the boost threshold and the car took
  6.2 s to 100 km/h. The launch driver now slips the clutch.
* **Pure-pursuit steering on the skidpad** ran wide before the tyres were at their limit and
  under-read the grip, by 0.07 g on the larger circle. It now has a slow correction on the radius.
* **The prototype's drift gains** spun the car in just over a second; its path-error gains have the
  opposite sign to what this car needs.
* **ABS on slip thresholds alone**, with slow re-application, was no better than locked wheels.
* **Camber thrust on a parked car.** The tyre model applied full camber thrust to wheels that were not
  rolling; with the rear wheels' camber and toe-in that left a fraction of a newton pushing the car, and
  it crept at 0.25 mm/s with the brakes off. Found by the standstill check stage 3 runs before training.
  Camber thrust now fades out below 2 m/s of rolling speed; the results above moved by under 1 %.

## Files

```
src/rx7_vehicle/
  specs.py        the car's data, each field tagged      published.py   road-test figures and sources
  turbo.py        sequential twin-turbo model            powertrain.py  engine in the car, inertia
  suspension.py   hard points, kinematic solver          mjcf.py        builds the MuJoCo model
  tyre.py         tyre kernel                            vehicle.py     the car at run time
  drivers.py      scripted drivers                       maneuvers.py   test manoeuvres
  env.py          Gymnasium drift environment            viz.py         camera, gauges, tyre marks
  bodymesh.py     conversion and loading of the visual body
scripts/          run_checks, make_plots, render_*, build_assets, calibrate, convert_body, report_tables
assets/           rx7_fd3s.xml (the model, placeholder body), hard_points.json, rx7_body/ (visual body, CC BY-NC-SA 4.0)
outputs/          data/checks.json, data/logs/*.npz, plots/, videos_body_model/ (CC BY-NC-SA 4.0)
tests/            test_powertrain, test_suspension, test_tyre, test_car, test_env
```
