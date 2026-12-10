# Vectorized Isaac Lab S1 push env (branch `vec-env`, worktree `~/wt_vecenv`)

Goal: a vectorized simulator that behaves like the current ros2_control Isaac pipeline (S1 pin declutter: FR3 +
screwdriver rod + pins, C++ Cartesian impedance controller at 240 Hz), so PPO and later evaluations can use it.
Isolation: own branch / worktree; pipeline files (push_c3plus.py, c3plus.py, push_scene.py, planner, configs, grasp
config) are NOT edited: needed changes live in copies under `scripts/vec_env/`. Euler jobs prefixed `vec_` only
(<= 1 GPU, <= 16 CPU, <= 3 h, <= 2 at a time). Results: `~/ci_mpc_runs/vec_env/` (local), `isaac_runs/vec_env/` (Euler).
Newest entry on top.

## 2026-12-09 night: spike step 0 - reference data + PRE-REGISTERED pass / fail thresholds (before any vec result)

### Why new reference runs
The existing S1 logs (e.g. `isaac_euler/ts_p{1,2,3}/PDGc3pR1844s04/s0/traj.npz`) do NOT contain the MpcCommand stream:
only 20 Hz samples of the set-point position `pd`, hand yaw `psi`, mode, feed-forward `ff`. Missing: twist, the exact
command times (push_c3plus publishes at /clock frame times, 60 Hz render frames, up to 200 Hz with catch-up), when each
command reached the 240 Hz controller, the applied torques, and anything at physics rate. Linear interpolation of 20 Hz
`pd` is off by up to ~1 mm in the 0.18 m/s repositioning moves (= the whole tracking budget).
So the reference is recorded anew, with the CURRENT pipeline unchanged (c3plus_batch.py command line + env for
`PDGc3pR1844s04`, scene 0 = s0, incl. the camera bracket geometry CAMERA_NO_RENDER=1 + hand spacer 3 mm, fixed push gains
push_gains_Dhalf.yaml, controller config isaac_sim_controllers_spacer3_posture20_Dhalf.yaml) through logging copies:
- `scripts/vec_env/record_ref.py` (launcher; reads c3plus_batch, changes nothing) -> `run_rec.sh` (copy of
  run_impedance_test.sh) -> `rec_sim.py` (copy of headless_impedance_sim.py + `step_logger.py`) and `push_c3plus_rec.py`
  (copy of push_c3plus.py + every published MpcCommand -> `cmds.npz`).
- `steps.npz`: every physics step: q, dq, applied effort (= the controller's command), hand pose, all 5 pin poses and
  velocities; rod-pin contacts from PhysX contact reports (PUSH_CONTACT_LOG only applies the report API, no dynamics change).
  `physics_settings.json`: effective physics scene / body / collider settings (the target for the vec env).
- Runs: `~/ci_mpc_runs/vec_env/ref/PDGc3pR1844s04/s{0,1,2}` (planner seeds 0-2, same scene s0 -> 3 different command
  streams on the identical initial scene).
- Secondary: the 3 existing ts_p1..3 s0 runs replayed from interpolated 20 Hz `pd` (shows how far the old logs carry).
- Floor: the same recorded command stream replayed open loop in the ros2_control pipeline itself (Isaac replay vs
  Isaac original) = what Isaac reproduces of itself (ROS delivery timing, GPU PhysX).

### Pre-registered thresholds (vec replay vs the Isaac original; written 2026-12-09 before any vec run)
| id | metric | pass |
|---|---|---|
| C0 | torch controller vs C++: torque from the logged state + command vs the logged applied effort | max abs <= 1e-3 Nm on >= 99 % of steps |
| T1 | pusher tip (rod end point, planner EE point) position, vec vs Isaac, open-loop replay of the whole run, 60 Hz samples | p95 <= 1.0 mm AND median <= 0.5 mm, per run |
| T2 | rod-pin contact onsets (contact after >= 0.25 s without contact to that pin), per goal segment with the vec state reset to Isaac's at the segment start | >= 90 % of Isaac onsets have a vec onset of the same pin within +-50 ms, and >= 90 % of vec onsets an Isaac one |
| T3 | pin pose at each segment end (same reset), every pin | >= 90 % of (segment, pin) pairs within 2 mm AND 0.05 rad |
| T4 | determinism: 16 envs, identical inputs | bit-identical q, dq, pin poses over the whole replay (else: report max diff; FAIL) |

- Segment = one planner goal; it starts at the first command step of the goal where the integral has been off for >= 1 s
  (integral state ~0, e^-5; the C++ integral itself is not observable), arm q / dq / last torque and all pin poses /
  velocities are set to Isaac's logged values at that step.
- Floor rule: if Isaac-replay vs Isaac-original itself fails a threshold, that metric is reported as "unattainable at
  this threshold" with the floor value, and vec is judged against floor x 1.5 instead. Stated here before any run.
- T1 is over the whole open-loop run (pin chaos does not matter for it: pin contact forces are < 0.2 N against K 2500 N/m).
  Final pin poses of the whole open-loop run are reported, not judged (contact chaos accumulates over ~10 pushes).

## Log
### 2026-12-09 — vec scene, determinism, controller port (C0)
- **Envs must share world coordinates for T4.** Grid layout (2 m spacing): env-to-env |dq| up to 8.5e-5 rad from step 0 on
  identical inputs (float32 positions at different offsets round differently). **Stacked layout** (all envs at the origin,
  one collision group per env with PhysX's inverted group filter, so envs only collide with themselves): 16 envs
  **bit-identical** (max diff 0.0) in the synthetic move test. `S1VecScene(..., stacked=True)` is now used everywhere. Settings
  diff vs the reference scene: still empty (the collision groups are a filter, not a solver change).
- **GPU PhysX first-step artefact:** the first joint-state write after `sim.reset()` becomes a joint-velocity impulse on the
  first simulate (home pose, zero torque: 0.73 rad/s on joint 2). A second write is exact (dq stays 0, like the pipeline,
  where the arm sits still until activation). `update_articulations_kinematic()` and zero-torque warm-up steps do not fix
  it (it is the first WRITE, not the first simulate): `post_reset()` now writes the home pose once and steps 4 times
  before handing over. Without this the full replay started with 0.69 rad/s on joint 2 and up to 9.7 mm tip error in the
  first 10 s (T1 p95 0.25 mm instead of 0.08 mm).
- **Logging timing:** the torque logged at step k is computed from the state logged at step k (the post-step logger reads the
  effort after the controller has written the command for the next step); it drives physics step k+1. Lag 0 decodes with a
  median of 7e-8 Nm, lag 1 with 0.12 Nm. (The first 240 active steps could not tell the two apart: the arm sits still under
  joint friction until step 241.) replay_vec.py is aligned accordingly.
- The C++ controller uses a constant dt of 1/240 (the measured-period hypothesis, 0.001 on the 3 of 4 steps where /clock does
  not advance, decodes 20x worse).
- **Command delivery is ambiguous during holds:** the planner re-sends an identical command every 13 steps (54 ms, just over
  the 50 ms timeout; isaac.log: "no MPC command for 54 ms" x6 in s1). An identical command only resets mpc_age, so its
  arrival step shows up only later through whether the timeout fires. The greedy decoder failed there (C0 3 %); c0_decode.py is
  now a beam decoder (hypotheses deduplicated on age / activity / set-point, causal: no command before its /clock publish time
  + one frame). s1, first 5000 steps: max 8.7e-7 Nm, 100 % <= 1e-3.
- Commands reach the controller within one 60 Hz frame of their /clock publish time (beam decode). (An earlier note here of
  ~0.7 s latency was an artefact of the broken greedy decoder.) s1: 8886 of 25428 published commands are seen by the
  controller; the rest are overwritten within the same update (catch-up bursts).
- Reference runs: s0 608 s sim (1/8 goals, push/time limit), s1 156 s (5/5 graspable, 6 pushes), s2 256 s (5/5 graspable).

### 2026-12-10 — spike results (3 reference runs, floor on 2)
Floor (Isaac pipeline replaying its own recorded command stream vs the original; `floor_metrics.py`, whole run, no reset):

| run | T1 median / p95 | T2 (full run) | T3 (no reset) |
|---|---|---|---|
| s1 | 0.33 / **1.59 mm** FAIL | 82 % / 90 % FAIL | 93 % PASS |
| s2 | 0.22 / **1.77 mm** FAIL | 88 % / 92 % FAIL | 93 % PASS |

Two pipeline runs differ by 2.6e-7 rad already at the first command, and their torques agree within 1e-3 Nm on only 0.1 % of
steps (command arrival timing over ROS). By the floor rule, T1 p95 <= 1 mm and T2 >= 90 % are unattainable for Isaac
itself. The floor x 1.5 limits (T1 p95 2.39 mm, T2 miss rate 27 %) are not needed: vec passes the original thresholds.

Vec (16 stacked envs, decoded command schedule, `replay_vec.py` + `metrics.py`):

| run | C0 | T1 median / p95 | T2 ref / vec matched | T3 within | T4 |
|---|---|---|---|---|---|
| s0 (608 s) | 99.97 % PASS | 0.017 / 0.51 mm PASS | 94 % / 96 % PASS | 39/40 PASS | **FAIL** (from 438.6 s) |
| s1 (156 s) | 99.95 % PASS | 0.014 / 0.08 mm PASS | 100 % / 91 % PASS | 30/30 PASS | PASS (bit-identical) |
| s2 (256 s) | 99.95 % PASS | 0.018 / 0.32 mm PASS | 92 % / 100 % PASS | 28/30 PASS | PASS (bit-identical) |

- C0 failures are the reference teardown (last 0.08-0.2 s after the checker exits), plus 1 step in s0 (a command picked up
  from the middle of a publish burst; the decode re-locks on the next step).
- T1 tails: the p95 spikes per 10 s bin (up to 1.6 mm in s0, 0.7 mm in s2) sit in long contact phases (pushes against
  pins whose state has drifted open loop); the last bin of each run (2-5 mm) is the reference teardown.
- T3 misses are rotation only (0.052-0.142 rad, position <= 1.43 mm), on pins pushed for 30-120 s.
- Open-loop whole-run final pins (not judged): s1 <= 1.6 mm, s2 <= 2.1 mm / 0.075 rad, s0 one pin 24.5 mm / 1.04 rad (chaos).
- **T4 on s0:** bit-identical until 438.6 s (72 % of the run), then envs 6-9 (a contiguous block of 4) separate on pin 2 by
  1.1e-5 and diverge chaotically (end: groups {0-5, 10-15} and {6-9}). Rerunning the whole replay reproduces the split
  bit-for-bit (same envs, same step; env 0 identical to the first run), and PhysX `enableEnhancedDeterminism` gives
  identical results to the baseline. So the sim is reproducible run-to-run, but the result depends on the env index once a
  particular contact situation occurs. Likely GPU contact-pair / partition order (float summation order), not something a
  setting fixes. A mid-run restart at 425 s does not trigger it (state-dependent, rare: 1 of 3 runs, 0 of 1025 s in s1/s2).
- Speed: 16 envs at 0.93 sim s per wall s each when alone (14.9x aggregate, 4.5 ms per step). The torch controller is
  0.9 ms of that at 16 envs and 5.4 ms at 256 (Pinocchio CPU loop 3.3 ms): fine next to C3+, a torch-kinematics rewrite
  if PPO ever needs hundreds of envs without C3+.

### 2026-12-10 — build phase 1 (user decisions: stop-and-go, shared episode module, T4 accepted)
Decisions recorded: stop-and-go instead of fixed-latency lockstep; episode logic only from the shared
`ci_mpc_planner/s1_episode.py` (setup-rebuild session; interface draft 5214f1e, not implemented yet: nothing here builds
against it); fixed, recorded (scene, seed, config) -> slot assignment; slot-spread and closed-loop fidelity check later.
Main (d5b9a2a) merged into vec-env.

**C3+ process pool** (`c3_pool.py`): one persistent spawned process per env, running push_c3plus's own `w_init / w_reset_goal /
w_set_progress / w_cycle` (imported from this branch's scripts/isaac/push_c3plus.py, not copied), BLAS/OMP threads 1,
`eval_workers` forced to 0, lockstep `call(fn, {env: args})`, `init()` = fresh planner (per-env reset). Workers are
non-daemon (a daemon cannot start the planner's own eval pool).

**C3+ determinism** (`test_c3_det.py`, s1: 474 logged replans, 90 c3 / 384 repos, open loop; outputs hashed without wall
times):

| variant | hash | wall |
|---|---|---|
| in-process serial, eval_workers 0 | f065fe85c9eb | 77 s |
| pool, 16 workers, same inputs (all 16 identical) | f065fe85c9eb | 160 s (47 replans/s total) |
| pool, 16 workers squeezed on 4 CPUs | f065fe85c9eb | 545 s |
| 1 worker with the run's eval_workers 2 (nested pool) | f065fe85c9eb | 41 s |
| 1 worker, 8 BLAS threads | f065fe85c9eb | 77 s |
| re-init mid-sequence, sequence again | f065fe85c9eb (= first pass) | |

The planner is a pure function of its call sequence (seeded RNG, OSQP iteration-based). The only remaining
non-determinism in the pipeline's planner input is `last_solve` (measured latency -> filtered solve time -> knot times and
predict_x0 clamp); stop-and-go must not feed it (see interface notes).

**Per-env reset** (`test_reset.py`, `diag_reset.py`; s1 full replay, 16 envs, 14 staggered starts 1.45 s apart + 2 envs
reset twice mid-replay):
- No first-write kick on partial resets: arm speed after the first step 3.9-4.3e-6 rad/s off the log in every run.
- R2 PASS: an env that is never reset is bit-identical to the plain full replay while its neighbours reset.
- R1 FAIL: a reset env is NOT bit-identical to the env started at iteration 0. Some PhysX state survives a write. It is
  1e-10..1e-9 rad right after the write, and grows with how different the pre-reset history was (identical histories ->
  bit-identical). Contact amplifies it: end of the 156 s replay, pins 1-6 mm off, 39 / 52 mm for the two envs reset after
  running part of a replay. Not removed by: writing twice, zeroing drive targets and efforts, rewriting the root, 1-10
  write + zero-torque step + rewrite cycles (link accelerations stay different); there is no setter for it in the tensor API.
  Joint friction off makes it larger (not the carrier).
- Reproducible: two runs of the full staggered schedule are bit-identical (q, pins, dq). So a job's result is a function of
  (n_envs, slot, its position in the slot queue, the earlier jobs in that slot) -> `slots.py`: canonical sort, slot = i % n,
  order = i // n, manifest with digest. Rerun one job exactly = rerun its slot queue.
- `cic_torch.activate` now resets K to the config stiffness (a command's K used to persist across a per-env reset).

**Interface review** (sent to the user 2026-12-10): no per-env pause in GPU PhysX -> freeze = global lockstep (requests of
a tick solved in parallel, physics waits; exact, no writes); hold-at-rest and snapshot rewind are not exact (creep, wall-
time-dependent tick count, reset trace). Requests: freeze defined as "state at set_plan = request state"; set_plan returns
the StepOut; SimState with full 3-D object state (C3+ x is 19-dim with quat / 3-D velocities); shared PlanRequest -> planner
calls and result -> Plan; planner flags for stop-and-go (no record_solve_time; predict_x0 has no switch, controller.py:821,
up to 9.8 mm anchoring at the 0.07 s nominal); PusherCommand with orientation / integral / K, D and the tip-flange offset;
observation noise inside the Episode's RNG; no module globals in the goal setter (declutter.set_shape_object).
Throughput estimate for lockstep at 16 envs: ~0.16x real time per env (2.6x aggregate), scales with envs while CPUs last.

### 2026-12-10 — user decisions (after phase 1)
- Planner never receives measured solve latency; with stop-and-go the planner's latency compensation is off (latency 0).
  Passed to the setup-rebuild session.
- Reset residue accepted for now with the slot manifest. Closed-loop test once stop-and-go exists: (a) same job in 16 fresh
  slots, (b) same job fresh vs after 1 and 3 earlier jobs in the slot, (c) same scene/config with 16 seeds, fresh. If (a)
  and (b) are not larger than (c): keep per-env resets. Otherwise reported evaluations use fresh starts (one job per env per
  launch), resets only for PPO.
- Interface points re-sent to the user in short form (list in the review section above).

### 2026-12-10 — build phase 2: closed loop on s1_episode v2 (eb17d75 merged)
**Interface check vs my 10 points:** 1-5, 7, 9, 10 as asked. Differ: (6) K/D and the tip -> flange conversion (R_yaw,
pusher_offset, mat_to_quat) stay in each caller (vec copies push_c3plus.publish exactly); (8) declutter's module-level
shape state is not removed, only excluded by an assert (pins fine, other objects in one process not); also the batch
passes one --seed = scene index = planner / episode seed (vec separates them).
Also: `Episode.step()` is not light (below).

**Runner** `sg_vec.py`: pipeline config captured from push_c3plus.main() itself (`vec_cfg.py`: parse + planner cfg,
intercepted at its planner-pool creation); control tick 1/60 s = 4 physics steps; per tick SimState (pins: one batched
read; pusher: FK of the controller's Pinocchio model, tip = TCP + z * 0.1704, velocity from the Jacobian), Episode.step;
goal and plan requests answered in the pool before physics advances (global pause; chained requests answered in the
same tick); command = push_c3plus.publish (TCP, R_yaw quaternion, twist (v, 0), wrench (ff, 0), fixed K / D, integral)
from the tick's first physics step. Pool (`c3_pool.py`): W worker processes, env e on worker e % W, one
s1_planner.C3Planner + PlanPushGoalSetter object per env (16 vs 8 workers: 16/16 jobs bit-identical; goal setter in
the pool vs in the main process: 16/16 bit-identical). Workers no longer re-import the Isaac script (spawn re-ran the
AppLauncher in every worker: 1.9 GB RSS each).
- test_c3_det.py bug (gpu-c3 session): sw.ee is already planner frame; table_z was subtracted again. Fixed; rerun: 16
  workers = serial, bit-identical over 474 replans (129 c3 / 345 repos now, was 90 / 384 with the infeasible tip).
  Integration code converts world <-> planner frame once each way; planner states only via s1_planner.planner_state().

**16 envs, scene s1, part scale (PDS1p), same job in all slots, full episode:** 0/8 goals in every slot (pilot part
scale 0.02), 1219 plans each, trajectories bit-identical in all 16 slots over the whole 518 s (spread (a) = 0 here).
2.64x aggregate (all 16 request plans in the same ticks while identical).

**Scaling (OSQP, 60 s sim per job, first goal, seeds 1-16 repeated, desynchronised):**

| config | envs | workers | aggregate | per env | pause ticks | plans / paused tick | pause med / p95 | straggler | physics | ctrl | step() | plan | goal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| part scale | 16 | 16 | 1.86x | 0.116 | | | | | 11 % | 3 % | 10 % | 67 % | 6 % |
| part scale | 64 | 28 | 4.47x | 0.070 | | | | | 7 % | 6 % | 21 % | 48 % | 11 % |
| part scale | 256 | 28 | 6.41x | 0.025 | | | | | 3.5 % | 4 % | 30 % | 39 % | 16 % |
| s 0.13 | 16 | 16 | 2.96x | 0.185 | 30 % | 1.4 | 185 / 207 ms | 0.96 | 18 % | 4 % | 13 % | 59 % | 1 % |
| s 0.13 | 64 | 28 | 6.54x | 0.102 | 31 % | 5.4 | 208 / 374 ms | 0.86 | 11 % | 8 % | 29 % | 41 % | 1 % |
| s 0.13 | 256 | 28 | 9.25x | 0.036 | 33 % | 20.7 | 463 / 976 ms | 0.69 | 6 % | 6 % | 42 % | 35 % | 2 % |

(part-scale rows: goal setter still in the main process; s 0.13 rows: in the pool. straggler = slowest solve / pause.)
Episode.step() per call (64 / 256 envs): exec 0.90 ms, settle 0.80 ms, preroll 0.02 ms; offline profile: 85 % in
episode_rules._poly_dist (the 10 Hz series row's nearest_neighbour / pusher_gap polygon distances, ~12 ms per row).
