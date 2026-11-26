<div align="center">

# DAIRLab Push Anything: exact simulation and propulsion analysis

![Drake](https://img.shields.io/badge/Drake-v1.51.1-blue)
![dairlib](https://img.shields.io/badge/dairlib-push__anything__dev%209d988c8-blue)
![c3](https://img.shields.io/badge/c3-5c08cb2-blue)
![Docker](https://img.shields.io/badge/docker-push--anything--env-informational)
![Robot](https://img.shields.io/badge/real%20robot-not%20used-lightgrey)

Runs DAIRLab's own Push Anything simulation unmodified and measures the propulsion artefact in its plans.

[Status](#status) • [How it works](#how-it-works) • [Findings](#findings) • [Terms](#terms) • [Getting started](#getting-started) • [Usage](#usage) • [Layout](#repository-layout)

</div>

These scripts run DAIRLab's Push Anything stack (C3+ contact-implicit MPC with end-effector sampling, a Franka arm in
Drake) exactly as published: their docker image, their source commit, their launch script. Every message is recorded,
and their plans are replayed offline through their own solver. The question was why the propulsion artefact stalls our
pin pushing on the FR3 while their system still reaches its goals. All results here are simulation only; no real robot
was involved.

The method comes from two DAIRLab papers: Push Anything ([arXiv 2510.19974](https://arxiv.org/abs/2510.19974), ICRA
2026; introduces C3+) and sampling-based global CI-MPC ([arXiv 2505.13350](https://arxiv.org/abs/2505.13350)).

## Status

| Component | What it does | Result | Status |
|---|---|---|---|
| Exact sim, Push-T | their image, their `start_experiment_no_logs` script, one T-shaped object, random goals | 23 goals in 898 s of sim time (about 39 s per goal), real-time factor 0.98, one 15 min run | works |
| Exact sim, 4 objects | same, default letters G R A S (0.05 kg in sim, 1 kg in the controller's model) | 2 goals (all 4 objects at once) in 1797 s, then stuck 26 min on one letter rotated about 180° | works (runs; their controller stalls) |
| Offline replay | rebuilds each logged solve in their C3+ (pyc3) and splits the plan's forces | 200 of 200 logged Push-T plans reproduced within 1 mm of object path over the horizon | works, Push-T only (no multi-object replay) |
| Native host build | dairlib built on Ubuntu 22.04 without docker | builds and runs; runs made with two stacks in parallel are invalid | superseded by the docker setup |

## How it works

```
 host (Ubuntu 22.04)                               docker container pa-exact (their image, Ubuntu 24.04)
 ─────────────────────────────                     ──────────────────────────────────────────────────────
 run_pa_sim.py --docker                            procman_headless.py (stdin) runs their procman script:
   ├─ launches the container's procman  ─────────►   franka_sim (Drake, 1 kHz)
   ├─ LCM listener: object state, goal               franka_osc_controller (task-space OSC, 1 kHz)
   │   → errors.jsonl, events.jsonl, summary.json    franka_sampling_c3_controller (C3+ planner, ~33 Hz plans)
   └─ lcm-logger → run.lcmlog (--lcmlog)   ◄───────  all traffic on LCM udpm://239.255.76.67:7667 (host network)

 offline: run.lcmlog → pa_propulsion.py / pa_mechanism.py (all plans)
                    → pa_extract_cases.py → cases.npz → pa_replay.py (their C3+ in pyc3) → force split, single levers
```

### Exact simulation

- **Image and source.** `xuanhien070594/push-anything-env:latest` (sha256 `2dc5538…`) with a clean clone of
  `DAIRLab/dairlib` at `push_anything_dev` 9d988c8 in `~/ext/dairlib_docker`, mounted where their compose file mounts it.
  It is built inside the container with their own `bazel build ...` and unmodified `.bazelrc` (Gurobi on), which took
  13.8 min.
- **Launch.** Their `.pmd` procman sheets and their `start_experiment_no_logs` script are used as published. Their
  headless sheriff (`bot-procman-sheriff -n <pmd> <script>`) cannot start anything. It sends orders to its deputy once per
  second, but the script finishes in about 50 ms, after which the sheriff exits or demotes itself before the first order
  goes out. `procman_headless.py` is libbot2's own headless code path with one change: after the script it keeps sending
  orders, as their GUI sheriff does. It is piped in over stdin, so their tree stays clean.
- **Scoring.** Passive, over LCM. The goal test is theirs (xy error < 2 cm and orientation error < 0.1 rad, all objects at
  once). In random-goal mode the goal is only resampled once every object meets it, so each change of the object goal in
  `C3_FINAL_TARGET` counts as one goal reached. The end-effector entries of that message follow the object and are
  ignored. Sim time comes from the object-state timestamps and gives the real-time factor.
- **One stack at a time.** Their controller runs asynchronously in wall-clock time, so CPU contention changes its
  behaviour. Two stacks in parallel dropped the Push-T sim to 0.89× real time, and that run pushed the T off the
  workspace. Only single-stack runs are reported.

### Propulsion analysis

- **What the published forces are.** Their option `end_on_qp_step: false` exports λ and u from the projection step δ,
  while x is re-rolled through the LCS with the last QP's λ. So the published contact forces are not the forces that
  move the planned object. `pa_replay.py` rebuilds each solve in pyc3 to recover the QP λ. It reproduces their LCS
  (contacts resolved to the nearest T link plus three ground spheres, Anitescu friction, μ 0.42 and 0.46, dt 0.075 s,
  horizon N 10), their pose and position cost sets including the quaternion-dependent Q, their workspace and velocity
  constraints, and their OSQP settings. It then splits the object's planned velocity change at the first knot into its
  pusher and table parts, as our `scripts/real/propulsion_budget.py` does.
- **What happens instead.** `pa_mechanism.py` compares, over each plan's 0.75 s horizon, the planned object and pusher
  travel along the planned push with the actual object travel (sim truth) and the actual end-effector travel (from the
  OSC tracking data). It also records the time share in pushing vs repositioning and why the mode switched.

## Findings

Full history: `docs/PROGRESS.md`, entries dated 2026-11-26 (~12:30 exact sim, ~13:15 single levers, ~13:45 LCS scaling).
Visual derivation: https://claude.ai/artifact/A8nm3EhBf94TzZkiugpQnN (private, owner access).

### 1. Their plans carry the same propulsion artefact as ours

From 200 replayed Push-T plans in pushing mode, at the first knot, along the planned push direction. Our values are from
the robot analyses in `docs/PROGRESS.md` (2026-11-23).

| Quantity | Their Push-T (exact sim) | Our FR3 pin pushing |
|---|---|---|
| Table share of the planned forward force | about 87 % (table +0.245 μmg, pusher +0.038 μmg) | 98–108 % |
| Table friction against the planned slip, as a fraction of μmg (physical sliding: 1.0) | −0.42 (the table pushes the object along) | 0.005 |
| Phantom plans (planned object travel ≥ 2 mm, actual < 1 mm), share of pushing-mode plans | 32 % of 12,427 | 74 % of 17,778 |
| Planned pusher velocity along the push, first knot | +20 mm/s (median) | −8 to −22 mm/s |

### 2. Their stack progresses only when the plan also moves the pusher forward

From all pushing-mode plans with the end effector within 120 mm of the object's centre:

- The object's actual motion follows the actual end-effector path (correlation 0.87 Push-T, 0.48–0.85 per letter), not
  the planned object motion (0.37 Push-T). The OSC tracks the planned end-effector path to within 0.13 mm (median), and
  its force tracking stays near zero.
- Where plans move the end effector forward, the phantom rate is low. Where they do not, it reaches our level:

| Run, object | Plans with planned pusher travel > 5 mm | Phantom rate, all plans | Phantom rate when planned pusher travel ≤ 0 |
|---|---|---|---|
| Push-T | 71 % | 31 % | 9 % |
| 4 objects, letters G / R | 76 % / 68 % | 45 % / 34 % | 54 % / 38 % |
| 4 objects, letters A / S (the stuck ones) | 21 % / 14 % | 78 % / 82 % | 87 % / 85 % |

- A progress check ends stalled pushes quickly. It switches to repositioning when the object configuration cost has not
  dropped 50 % within N control loops (N = 35 for Push-T, about 1 s at its ~33 Hz plan rate; N = 16 for the 4-object
  demo). It fired 288 times in the 15 min Push-T run and 402 times in the
  30 min 4-object run. All goal progress happens while pushing (3.3 m vs −0.02 m while repositioning, Push-T). Our
  controller has the same rule but runs it over about 3.4 s (48 loops at a 70 ms cycle).

### 3. What decides the forward pusher path: model mass (through LCS scaling) and goal distance

Replay of their logged solves with one quantity changed at a time: 7 model masses × 6 goal distances × 50 solves.

| Variant (100 solves) | Planned pusher velocity | Pusher travel per horizon | Plans pushing forward > 5 mm |
|---|---|---|---|
| Theirs: 1 kg model, logged sub-goal (median 41 mm) | +12 mm/s | +10 mm | 62 % |
| Model mass 22.6 g (our pin) | −14 mm/s | −1 mm | 19 % |
| Sub-goal 5× closer (about 8 mm) | −47 mm/s | −3 mm | 24 % |
| Both | −21 mm/s | −1 mm | 18 % |

The mass effect comes from C3+'s LCS scaling:

1. With `scale_lcs: true`, `LCS::ScaleComplementarityDynamics` sets s = ‖A‖/‖D‖, multiplies D by s and divides E, c, H
   by s. The solver works on λ/s and η/s; the projection only uses their ratio and is unaffected.
2. On their Push-T LCS, s = 0.278·m (in kg) from 10 g to 2 kg, because the object's rows dominate ‖D‖ (1545 at 10 g,
   15.4 at 1 kg; end-effector rows 2.86).
3. The ADMM consensus weights G are fixed on the scaled variables, so in physical units they weigh 1/s² ∝ 1/m²:
   12.5 at 1 kg and 24,500 at 22.6 g. η (gap and slip velocity) is kinematic and does not shrink with mass, so planned
   sliding becomes very expensive for a light model.
4. Light models therefore plan almost no object motion. The planned glide as a fraction of the goal distance fits
   1/(1 + (0.12 kg / m)^1.1), rms 0.09 over 30 grid cells. A one-dimensional quadratic sketch predicts exponent 2, so the
   formula is directional, not exact.
5. The pusher follows the planned object motion: it advances in 6 % of plans with under 2 mm of planned object travel
   and in 74 % of plans with 80–200 mm.

Turning the scaling off removes the mass effect. With `scale_lcs` off, a 22.6 g model plans 0.95 of the goal distance
(0.06–0.12 with it on), and its pusher travel goes from −1.2 mm to +20.3 mm per horizon at 2.5× the logged goal distance.
Goal distance still matters with the scaling off, so it is a separate lever.

Open and untested: whether these levers help our closed loop. A 1 kg planner model alone did not help in our push
environment (2026-11-24, short goals kept). The candidates are `scale_lcs` off or a fixed scale, a 1 kg model with a
15 cm look-ahead sub-goal, and a progress window of about 1 s, each tested on its own in Isaac first.

## Terms

| Term | Meaning |
|---|---|
| C3 / C3+ | Consensus Complementarity Control: ADMM over a linear complementarity system (LCS) model. C3+ (Push Anything paper) adds a slack η per contact and projects each (λ, η) pair in closed form. |
| LCS | linear complementarity system: x⁺ = A x + B u + D λ + d with 0 ≤ λ ⊥ η = E x + F λ + H u + c ≥ 0 |
| propulsion artefact | the plan moves the object with table force that physics would not supply: forward or missing friction instead of sliding friction μmg against the slip |
| phantom plan | a pushing-mode plan predicting ≥ 2 mm of object travel over its horizon while the object actually moves < 1 mm in the same window |
| pushing mode / repositioning | their sampling controller either runs C3+ from the current contact (pushing, called C3 mode) or moves the end effector to a sampled contact location |
| progress check | ends pushing mode when the object configuration cost has not dropped by a set fraction (0.5) within N control loops |
| μmg | friction force of the object at rest on the table, with μ = 0.46 and the model mass m |
| k | scale factor on the sub-goal distance in the replay (k = 1: logged sub-goal) |

## Getting started

Prerequisites: Docker (your user in the `docker` group; on this machine the session used `sg docker -c ...`), Drake
v1.51.1 and pyc3 built in `~/ext/c3` at c3 5c08cb2 for the replay, and a Python venv `~/ext/pa_venv` with
`lcm trimesh ruamel.yaml lxml fast_simplification vhacdx numpy`. LCM Python types are generated into `~/ext/pa_lcmtypes`
with `lcm-gen -p` from `~/ext/dairlib_docker/lcmtypes/*.lcm` and `~/ext/c3/lcmtypes/*.lcm`.

```bash
# 1. image and clean clone
sg docker -c "docker pull xuanhien070594/push-anything-env:latest"
git clone https://github.com/DAIRLab/dairlib.git ~/ext/dairlib_docker
git -C ~/ext/dairlib_docker checkout 9d988c835
chmod -R a+rwX ~/ext/dairlib_docker          # container user is uid 1000

# 2. container with their compose settings (host network, user pushanything)
sg docker -c "docker run -d --name pa-exact --network host --user pushanything -w /home/pushanything/dairlib \
  -e JAVA_HOME=/usr/lib/jvm/java-17-openjdk-amd64 -e GUROBI_HOME=/opt/gurobi/gurobi1003/linux64 \
  -e BAZEL_OUTPUT_USER_ROOT=/home/pushanything/.bazel-output \
  -v $HOME/ext/dairlib_docker:/home/pushanything/dairlib:rw xuanhien070594/push-anything-env:latest sleep infinity"
sg docker -c "docker exec pa-exact git config --global --add safe.directory /home/pushanything/dairlib"

# 3. build inside (their command)
sg docker -c "docker exec pa-exact bash -lc 'cd /home/pushanything/dairlib && bazel build ...'"
```

> [!WARNING]
> Real-FR3 sessions must not overlap these runs (see `ci_mpc/CLAUDE.md`). Check that no `ros2_control` or robot process
> is running first.

> [!WARNING]
> Run one stack at a time. All their binaries default to `--lcm_url=udpm://239.255.76.67:7667`, and their controller runs
> in wall-clock time, so two stacks share LCM traffic or CPU and the results are invalid.

> [!NOTE]
> Membership in the `docker` group is equivalent to root access on the host.

## Usage

| Command (from this directory) | What it shows | Expected |
|---|---|---|
| `~/ext/pa_venv/bin/python run_pa_sim.py --docker --demo push_t --duration 900 --lcmlog --out ~/ext/pa_runs/<name>` | exact Push-T run, scored and logged (3.3 GB per 15 min) | about 39 s per goal, real-time factor ≈ 0.98 |
| `... run_pa_sim.py --docker --demo anything --duration 1800 --lcmlog --out ...` | exact 4-object run (their script runs `multiyaml_rewrite.py` itself) | 2 goals in 30 min in our run |
| `~/ext/pa_venv/bin/python pa_propulsion.py <run dir>` | phantom rate, planned vs actual travel, OSC set-point lead, over all pushing-mode plans | Push-T: 32 % phantom |
| `~/ext/pa_venv/bin/python pa_mechanism.py <run dir> [--obj i] [--max-dist 120]` | object motion vs pusher path, phantom rate by planned pusher travel, mode budget | see Findings 2 |
| `~/ext/pa_venv/bin/python pa_extract_cases.py <run dir> --max 200` | samples pushing-mode solves into `cases.npz` for the replay | Push-T: 12,427 candidate solves |
| `cd ~/ext/c3 && bazel run --define=WITH_GUROBI=OFF //compare:pa_replay -- <run dir>/cases.npz` | replays the solves in their C3+, checks the reproduction, splits pusher vs table force | 200/200 within 1 mm |
| same, with `PA_MASS=0.0226`, `PA_GOAL_K=0.2`, `PA_SCALE_LCS=0`, `PA_MAXC=50`, `PA_TAG=_name` | single-lever variants (model mass, sub-goal distance scale, LCS scaling) | see Findings 3 |
| `cd ~/ext/c3 && bazel run --define=WITH_GUROBI=OFF //compare:pa_scale -- <run dir>/cases.npz` | LCS scale s = ‖A‖/‖D‖ vs model mass | s ≈ 0.278·m |
| `python3 pa_grid_summary.py <run dir>` | aggregates `replay_rows_grid_m<m>_k<k>.npy` into tables and `grid_summary.json` | see Findings 3 |

To watch a run, start their visualizer inside the container and open http://localhost:7000:
`sg docker -c "docker exec -d pa-exact bash -lc 'cd /home/pushanything/dairlib && bazel-bin/examples/sampling_c3/franka_visualizer --is_simulation=true --demo_name=push_t'"`.
The yellow spheres are this loop's candidate pusher positions, and the small dots are the buffer of past samples.

## Repository layout

| File | Purpose |
|---|---|
| `run_pa_sim.py` | launches a stack (`--docker`: their image and script; otherwise the native build), scores goals over LCM, optional full log |
| `procman_headless.py` | headless procman driver piped into the container (keeps sending orders after the script) |
| `pa_propulsion.py` | per-plan phantom and force statistics from a log |
| `pa_mechanism.py` | planned vs actual pusher and object motion, mode budget |
| `pa_extract_cases.py` | logged solves → `cases.npz` |
| `pa_replay.py` | copy of `~/ext/c3/compare/pa_replay.py` (the version that runs): their solve rebuilt in pyc3, force split, single levers |
| `pa_scale.py` | copy of `~/ext/c3/compare/pa_scale.py`: LCS scale vs model mass |
| `pa_grid_summary.py` | grid aggregation and collapse test |
| `build.sh`, `c3_no_gurobi.patch` | native host build (Gurobi off, MIQP stub compile fix); superseded by docker |

Run outputs live in `~/ext/pa_runs/` (not in git): `exact_pusht_900/` and `exact_anything_GRAS_1800/` hold the logs,
summaries, `cases.npz`, replay rows and grid files.
