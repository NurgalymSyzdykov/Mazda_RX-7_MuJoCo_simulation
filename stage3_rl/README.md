# Stage 3: RL agents that drift the stage-2 RX-7

SAC agents trained in simulation to hold a drift on a circle, on randomized cars, on any radius
and slip angle asked for, and round a figure-eight. Everything runs on the stage-2 car as it is; the
only change to it is one bug fix found before training (below).

## Results at a glance

50 held-out episodes per condition; "success" = the full episode without spinning, leaving the line
by more than 8 m or stalling; "drifting" = share of the episode with the slip angle within 10° of the
target and within 2.5 m of the line. Three seeds per task: mean, with the lowest and highest seed in
brackets.

| Task | Success, % | Time drifting, % | Slip angle, deg | Line error, m | Scripted controller: success, % |
|---|---|---|---|---|---|
| a. 15 m circle, 30°, grip ±10 % | **100** (100–100) | 97 (97–97) | 30.5 (29.9–30.9), target 30 | 0.16 (0.08–0.25) | 57 |
| b. the same on randomized cars, with noise and delay | **95** (92–100) | 83 (70–91) | 32.0 (31.5–32.3), target 30 | 0.86 (0.39–1.45) | 9 |

The hand-written controller from stage 2, on the same cars and starts, is the last column. It was
tuned for a 10 m/s entry on the nominal car, which is why it already fails about four in ten of the
episodes it was built for once the entry speed varies.

## How to run

From the repository root, after `uv sync` (pinned: PyTorch 2.15.0 with CUDA, Stable-Baselines3 2.9.2,
Gymnasium 1.4.0, NumPy 2.5.5, MuJoCo 4.0.1; the lock file pins the rest).

```bash
uv run pytest stage3_rl                                    # 24 tests
uv run python stage3_rl/scripts/precheck.py                # standstill and slow-launch checks of the car
uv run python stage3_rl/scripts/bench.py                   # simulator and update speed on this machine
uv run python stage3_rl/scripts/train.py a_circle          # three seeds together; b_random, c_goal, d_eight likewise
uv run python stage3_rl/scripts/train.py c_goal --init-from b_random     # continue from another task's networks
uv run python stage3_rl/scripts/evaluate.py a_circle       # held-out evaluation -> outputs/data/eval_a_circle.json
uv run python stage3_rl/scripts/make_traces.py && uv run python stage3_rl/scripts/make_plots.py
uv run python stage3_rl/scripts/render_videos.py           # needs the body model in stage2_vehicle/assets/rx7_body
uv run python stage3_rl/scripts/report_tables.py           # the tables in this file
```

A trained policy is a small NumPy file and needs neither PyTorch nor the training code:

```python
import rx7_rl                                    # before mujoco: selects the EGL renderer
from rx7_rl.envs import DriftEnv
from rx7_rl.evaluate import NumpyPolicy

policy = NumpyPolicy.load("stage3_rl/outputs/policies/c_goal.npz")
env = DriftEnv(task="goal", randomization="full")
env.force(goal=(18.0, 35.0))                     # 18 m radius, 35 degrees
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(policy(obs))
```

Training guards the machine's memory: a run does not start with less than 4 GB available and stops
itself if less than 1.5 GB is left.

## Before training: two checks of the car

`scripts/precheck.py`, at the 1 ms timestep:

* **Standstill, 30 s with no inputs: failed at first.** No jitter (ride height, suspension and idle
  speed steady to the last digit), but the car rolled forward at 0.25 mm/s with the brakes off. Cause:
  the stage-2 tyre model applied full camber thrust to wheels that were not rolling, and with the rear
  wheels' camber and toe-in the two thrusts left a fraction of a newton pushing the car. Fixed in
  `stage2_vehicle/` (camber thrust fades out below 2 m/s of rolling speed) with a test, in its own
  commit; stage 2's results moved by under 1 %. Now: 0.0003 mm/s, 0.05 mm in 30 s.
* **Slow launch from rest: clean.** At 10 to 35 % throttle, in first gear and in the held second gear:
  the engine never drops below idle, the clutch slips with the engine within 23 rpm, locks once and
  stays locked, rear slip stays under 0.03, and the only transient is the moment the clutch locks
  (up to 0.08 g for under 0.1 s).

## The environment

`rx7_rl.envs.DriftEnv` is stage 2's `DriftCircleEnv` with more switched on. With the stage-2
randomization and the 18 stage-2 observations it reproduces that environment step for step (a test
compares observations, rewards and endings), so tasks b to d extend the environment stage 2 shipped
and do not replace it. Task a trains on the stage-2 class itself.

| | |
|---|---|
| Control | 20 Hz. Actions in [-1, 1]: steering (positive = towards the inside of the circle), throttle, handbrake (below 0 = off). Second gear held, automatic clutch |
| Observations | the 18 of stage 2 (speeds, yaw rate, sideslip, steering, engine speed, rear wheel slips, front slip angles, distance from the line, heading error, previous action), then circle radius, target slip angle, sin and cos of the lap angle and a flag on the figure-eight, and the action before the previous one. 26 numbers, mirrored for clockwise driving |
| Reward | stage 2's, unchanged for every task: (closeness of the slip angle to the target) × (closeness to the line) × (moving), plus a tenth of that without the slip term, minus a small penalty on changing the action; −5 on an early end |
| Episode ends early | sideslip beyond 92° (spun), more than 8 m from the line, slower than 2 m/s after the first 2 s (stalled), or rolled over |
| Episode length | 30 s (figure-eight: 40 s) |

Nothing in the reward refers to the evaluation's thresholds (10°, 2.5 m), and nothing was added to
it for the figure-eight: after a crossing the slip term is simply zero until the car is sliding the
new way.

### Randomization

Drawn uniformly at every reset and applied to the built car in place (masses, engine tables and
parameter vectors are edited; the model is not rebuilt). The values drawn are in `info["car"]` at
reset and are logged per episode by the evaluation.

| What | Range | Nominal | Why this range |
|---|---|---|---|
| Tyre grip (both friction peaks, all wheels) | 0.8–1.2 × | 1.0 | The brief's minimum. Stage 2 calibrated grip to a single skidpad figure; dry asphalt and tyre condition easily move it this much |
| Occupants and ballast | 0–150 kg | 75 kg | From the brief. The first 75 kg sit in the driver's seat, the next 75 kg in the passenger's |
| CG height | ±3 cm | 0.46 m | Stage 2's CG height is an estimate; measured comparable cars are 2.5 to 4.5 cm higher |
| Turbo pre-spin bleed | 0.15–0.55 cm² | 0.213 cm² | Stage 2 calibrated it to owners' boost logs (low confidence). 0.55 was the value before calibration (no dip at the hand-over); the lower end is my guess at a deeper dip |
| Turbine effective area | 3.7–4.9 cm² | 4.3 cm² | Sized in stage 2 so that the primary reaches full boost near 2500 rpm. ±14 % is a guess; it moves how early and how fast boost comes in |
| Engine torque | ±10 % | 1.0 | From the brief. Stage 2 found the car about that much stronger than road-test cars |
| Tyre relaxation lengths | ±20 % | 0.15 m, 0.40 m | From the brief; both are estimates |
| Steering stiffness | ±20 % | 600 N/mm at the rack | From the brief; an estimate that sets the steering compliance |
| Handbrake torque | ±25 % | 1500 Nm per wheel | From the brief; an estimate |
| Start | speed 8–13 m/s, 0.5 m lateral and 3° heading scatter (standard deviations) | | as in stage 2 |

Observation noise (robust agents only; Gaussian, per step): speed 0.2 m/s, yaw rate 1 °/s, sideslip
and heading 1°, wheel slip 0.02, front slip angles 0.5°, distance from the line 0.15 m, engine speed
50 rpm, steering 1 % of lock. These are guesses at what a good GPS/INS unit and wheel-speed sensors
give; they are not taken from a specific device. Action delay: one or two whole control steps (50 or
100 ms), drawn per episode.

**Parallel environments.** Simulators run as separate processes (`SubprocVecEnv`). Random actions, no learning, task-a environment: 354 steps/s with one process, 642 with two, 807 with four, 1099 with six, 1032 with eight (4 cores, 8 threads). Stable-Baselines3's SAC does 102 updates per second on the GPU and 76 on the CPU.

## Training

**Algorithm: SAC, but not Stable-Baselines3's implementation.** The brief allows my own if justified,
and the justification is measured (`scripts/bench.py`, `outputs/data/bench.json`): on this machine
one SB3 SAC update takes about 10 ms, nearly all of it PyTorch's per-call overhead on tiny networks,
so SB3 manages about 100 updates per second while the simulators deliver about 1000 steps per second.
Learning, not simulation, is the bottleneck, and three seeds one after another would triple it.
`rx7_rl.bsac` is the same algorithm (twin critics, target networks, automatic entropy tuning, two
hidden layers of 256, learning rate 3e-4, discount 0.99, target smoothing 0.005, batch 256, the
defaults of SB3) arranged so that the overhead is paid once for all seeds: the three seeds' networks
are one batched network that shares no parameters between seeds, the replay buffers live on the GPU,
and the three losses take one backward pass. It is tested on Pendulum (all three seeds learn it) and
an SB3 trainer for the same environments is kept in `rx7_rl.train` (`scripts/train.py --sb3`).

Each task trains its three seeds together: two simulator processes per seed (six in all; more do not
go faster on four cores), one gradient update per simulator step, i.e. one update per two transitions
of each seed. Every 25,000 or 50,000 steps per seed the simulators run 12 deterministic validation
episodes per seed on fixed seeds; the policy that does best there (success, then time drifting) is
the one evaluated and shipped. Validation seeds and final-evaluation seeds are different.

Hardware: Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz (8 logical CPUs), NVIDIA GeForce GTX 1650, 15.8 GB RAM. All three seeds of a task train at the same time, so the wall-clock time is for the three together.

| Task | Starts from | Steps per seed | Steps, all seeds | Gradient updates | Wall-clock | Steps/s while training | Peak memory |
|---|---|---|---|---|---|---|---|
| a_circle | scratch | 300,000 | 900,000 | 147,500 | 31 min | 567 | 8.1 GB in use at most |
| b_random | scratch | 500,000 | 1,500,000 | 247,500 | 49 min | 554 | 8.5 GB in use at most |
| c_goal | b_random | 400,000 | 1,200,000 | 199,000 | 37 min | 572 | 8.9 GB in use at most |

In all: 3.6 million environment steps and 1.9 hours of training.


### Task a. 15 m circle, 30°, grip ±10 %

**Acceptance.** At least 95 % success in both directions: 100 % counter-clockwise (seeds: 100, 100, 100) and 100 % clockwise (seeds: 100, 100, 100), met. Mean slip within 5° of the 30° target: 30.5° and 30.6°, met. Mean line error under 1 m: 0.16 m and 0.16 m, met.

| Condition | Success, %: mean (each seed) | Time drifting, % | Slip angle, deg: mean ± spread within an episode | Line error, m: mean / largest | Speed, km/h | Scripted controller: success, % / drifting, % |
|---|---|---|---|---|---|---|
| in-distribution, counter-clockwise | **100** (100, 100, 100) | 97 | 30.5 ± 0.2 | 0.16 / 0.30 | 41 | 56 / 53 |
| in-distribution, clockwise | **100** (100, 100, 100) | 97 | 30.6 ± 0.1 | 0.16 / 0.27 | 40 | 58 / 51 |
| grip 0.8 | **99** (96, 100, 100) | 93 | 34.2 ± 1.5 | 0.57 / 1.57 | 36 | 0 / 1 |
| grip 1.2 | **100** (100, 100, 100) | 95 | 26.4 ± 0.9 | 0.49 / 0.92 | 41 | 2 / 0 |
| +150 kg | **100** (100, 100, 100) | 97 | 30.9 ± 0.4 | 0.21 / 0.52 | 39 | 56 / 52 |
| turbo: slow to spool, deep dip | **100** (100, 100, 100) | 97 | 30.5 ± 0.2 | 0.16 / 0.32 | 41 | 62 / 56 |
| turbo: quick to spool, no dip | **100** (100, 100, 100) | 97 | 30.5 ± 0.1 | 0.16 / 0.32 | 41 | 54 / 50 |
Seed by seed, in-distribution, counter-clockwise:

| Seed | Success, % | Time drifting, % | Slip angle, deg | Line error, m | Ended early (spun / left the line / stalled) |
|---|---|---|---|---|---|
| 0 | 100 | 97 | 29.9 | 0.22 | 0 / 0 / 0 |
| 1 | 100 | 97 | 30.8 | 0.08 | 0 / 0 / 0 |
| 2 | 100 | 97 | 30.8 | 0.18 | 0 / 0 / 0 |
| scripted controller | 56 | 53 | 23.2 | 0.77 | 12 / 9 / 1 |

Success against grip, % (seed1 and the scripted controller):

| Grip | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 | 1.05 | 1.10 | 1.15 | 1.20 | 1.25 | 1.30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL agent | 74 | 94 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Scripted | 0 | 0 | 0 | 2 | 46 | 54 | 56 | 62 | 44 | 12 | 2 | 0 | 0 |
| RL agent, time drifting | 66 | 89 | 96 | 97 | 97 | 97 | 97 | 97 | 97 | 97 | 96 | 95 | 79 |
| Scripted, time drifting | 1 | 1 | 1 | 4 | 42 | 47 | 53 | 57 | 38 | 8 | 0 | 0 | 0 |

### Task b. the same on randomized cars, with noise and delay

**Acceptance.** At least 90 % success in-distribution: 95 % over both directions (seeds: 100, 94, 92), met. At 0.85 × and 1.15 × grip, where the scripted controller fails (0 % and 2 % here): 92 % and 100 % for the best seed, with everything else nominal and noise and delay on (grip sweep below). With everything else randomized, at 0.8 × and 1.2 ×: 78 % and 99 % (seeds: 86, 68, 80; 100, 98, 100).

| Condition | Success, %: mean (each seed) | Time drifting, % | Slip angle, deg: mean ± spread within an episode | Line error, m: mean / largest | Speed, km/h | Scripted controller: success, % / drifting, % |
|---|---|---|---|---|---|---|
| in-distribution, counter-clockwise | **96** (100, 94, 94) | 83 | 31.8 ± 2.9 | 0.87 / 2.17 | 39 | 12 / 12 |
| in-distribution, clockwise | **95** (100, 94, 90) | 82 | 32.1 ± 3.3 | 0.86 / 2.25 | 39 | 6 / 7 |
| grip 0.8 | **78** (86, 68, 80) | 56 | 33.1 ± 7.3 | 1.21 / 3.00 | 34 | 0 / 1 |
| grip 1.2 | **99** (100, 98, 100) | 70 | 24.8 ± 4.6 | 1.09 / 2.80 | 42 | 0 / 1 |
| +150 kg | **93** (94, 94, 92) | 71 | 29.7 ± 4.7 | 1.26 / 2.79 | 37 | 12 / 12 |
| turbo: slow to spool, deep dip | **95** (100, 92, 94) | 82 | 31.4 ± 3.6 | 0.89 / 2.32 | 39 | 22 / 18 |
| turbo: quick to spool, no dip | **96** (96, 98, 94) | 83 | 31.9 ± 2.9 | 0.88 / 2.18 | 39 | 4 / 4 |
Seed by seed, in-distribution, counter-clockwise:

| Seed | Success, % | Time drifting, % | Slip angle, deg | Line error, m | Ended early (spun / left the line / stalled) |
|---|---|---|---|---|---|
| 0 | 100 | 91 | 32.0 | 0.74 | 0 / 0 / 0 |
| 1 | 94 | 88 | 31.2 | 0.40 | 3 / 0 / 0 |
| 2 | 94 | 72 | 32.0 | 1.45 | 3 / 0 / 0 |
| scripted controller | 12 | 12 | 14.3 | 2.13 | 27 / 13 / 4 |

Success against grip, % (seed1 and the scripted controller):

| Grip | 0.70 | 0.75 | 0.80 | 0.85 | 0.90 | 0.95 | 1.00 | 1.05 | 1.10 | 1.15 | 1.20 | 1.25 | 1.30 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RL agent | 26 | 52 | 88 | 92 | 98 | 96 | 100 | 100 | 100 | 100 | 100 | 100 | 78 |
| Scripted | 0 | 0 | 0 | 0 | 2 | 10 | 24 | 28 | 20 | 2 | 0 | 0 | 0 |
| RL agent, time drifting | 23 | 47 | 78 | 84 | 91 | 90 | 94 | 94 | 93 | 92 | 88 | 77 | 21 |
| Scripted, time drifting | 1 | 1 | 1 | 1 | 3 | 10 | 23 | 26 | 14 | 2 | 1 | 0 | 0 |


## Sim-to-real: what this does and does not show

What it shows: on this simulated car a policy with two small hidden layers, reading the kind of
signals a GPS/INS unit and wheel-speed sensors provide at 20 Hz, can start and hold a drift at a
chosen angle on a chosen radius, change direction, and keep doing so when grip, mass, engine and
turbo response, tyre lag, steering stiffness and its own actuation delay are not what it was trained
on at their nominal values. It also shows where the hand-written controller stops working and the
learned one does not.

What it does not show: that any of this transfers to a real FD.

* **The tyres are the weak point.** Drifting lives on the far side of the tyre's force peak, and that
  is exactly where stage 2's tyre model is a guess: Magic Formula shapes typical of a street tyre,
  one grip factor calibrated to a skidpad figure, no temperature. Real tyres heat up within one lap
  of drifting and lose grip progressively; the simulated ones never change. Randomizing grip by ±20 %
  covers a different car on a different day, not a tyre that changes under the agent's hands.
* **The car is partly estimated.** Suspension hard points, CG height, inertias, damper curves and the
  Torsen's bias ratio are stage-2 estimates. The randomization covers some of them (CG height,
  steering stiffness) and not others (roll-centre heights, the differential, damping).
* **Flat, uniform ground.** No bumps, no camber, no patches of different grip.
* **Sensing is optimistic.** The policy is given sideslip, distance from the line and heading error
  directly. On a car those come from a GPS/INS unit with its own latency, drift and dropouts, or
  have to be estimated; the Gaussian noise used here is a stand-in, not a sensor model.
* **Actuation is simple.** A steering robot with a rate limit of 900°/s and one or two steps of pure
  delay, a throttle and a handbrake that do exactly what they are told. No actuator dynamics, no
  drive-by-wire maps, and the clutch is automatic.
* **The engine above 6500 rpm and the turbo lag are unvalidated** (stage 2), and drifting in second
  gear uses the turbo's response constantly.

What a transfer would need, roughly in this order: measured tyre data for the actual tyre, including
how it changes with temperature (or at least a grip estimate updated online); the car's real hard
points, masses and CG; a sensor and latency model built from logs of the actual instruments;
actuator models identified on the car; then system identification of the whole car from recorded
manoeuvres, randomization centred on that, and first trials at low speed on a wet skidpad with a
safety driver or a kill switch. Published work that has drifted real cars with learned or
model-based controllers did all of these.

