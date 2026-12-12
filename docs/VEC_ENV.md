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

### 2026-12-10 — PROPOSED closed-loop fidelity thresholds (task 6; for agreement BEFORE any data)
Comparison: vec vs the owner's single-env stop-and-go pipeline, 10 scenes, same seeds, s 0.13 and part scale, same
qp_solver, same code tree (the owner's pusher-velocity / settle-hold / stall-window fixes in both: vec computes the true
pusher velocity already, so until the pipeline fix lands the two differ in every settle decision).
Known spreads: vec slot spread = 0 (16 slots bit-identical over 518 s, s1 part scale); vec reset residue: open loop
1e-10 rad -> mm (closed-loop size from tests (a)-(c)); pipeline: not bit-identical across GPU types (4090 vs RTX 6000),
same-GPU reproducibility being checked by the owner. Vec and pipeline differ by construction in the controller port
(C0: 99.95 % of steps within 1e-3 Nm), command delivery (pipeline: ROS with ack per tick; vec: direct) and the initial
settle (pipeline: bring-up time; vec: 1 s at home). So trajectories WILL diverge; the check is on distributions.

Reference spread R = the pipeline's own spread for the same 10 scenes x configs: two pipeline runs on DIFFERENT GPU types
(4090 vs Quadro RTX 6000; the floor a GPU-type change already costs). Metrics computed identically for vec-vs-pipeline and
pipeline-vs-pipeline (R). Floor rule as in the spike: where R exceeds a threshold, the threshold is 1.5 x R.

| id | metric | PASS if |
|---|---|---|
| F1 | trajectory agreement: per scene, sim time from the episode start until the target pin or the pusher first differs by > 1 mm (traj at 60 Hz) | median over scenes >= 0.5 x the median of R (and the first plan of the first goal identical in >= 8 / 10 scenes: same target, same mode) |
| F2 | goal success rate per config (5 mm AND 0.1 rad within 90 s clock; pooled attempts) | abs difference <= max(0.10, 1.5 x R) AND inside the 95 % interval of a paired-by-scene bootstrap of the difference |
| F3 | time per goal (clock_end of successful attempts) | medians within 20 % (or 1.5 x R) AND two-sample KS p > 0.05 |
| F4 | settled final pose of the target (after retract + settle): pos_err_final, yaw_err_final over all attempts | medians within 2 mm / 0.05 rad (or 1.5 x R) AND KS p > 0.05 each |
| F5 | hand_graspable / goal_pose_graspable rates (label_sg.py on both sides' attempts.csv) | abs difference <= max(0.10, 1.5 x R) |
| F6 | per-attempt process: n_cycles per attempt, settle_cap_hit share, plan_mode shares (c3 / repos) | medians within 20 % / shares within 0.10 (or 1.5 x R) |

Overall PASS = F2-F5 pass for BOTH configs; F1 and F6 are diagnostic (reported, not gating) unless R shows the pipeline is
bit-identical run-to-run on one GPU type, in which case F1 also gates. With 10 scenes x ~8 goals, a success-rate difference
of 0.10 is ~1.5 standard errors: the test is coarse; it catches a systematic shift, not a few points.

### 2026-12-10 — Episode.step() cost and proposal for the owner (s1_episode.py / episode_rules.py unchanged here)
Profile (cProfile of every step() call, 256 envs x 20 s, s 0.13; per-call cost does not depend on the env count; the 64-env
runs' own phase timer agrees: exec 0.90-0.91 ms, settle 0.80-0.81 ms per call, OSQP and HPIPM alike):

| part of step() | share | per call |
|---|---|---|
| `_series` 10 Hz row, of which `ER.nearest_neighbour` (only feeds attempts column `min_nn_dist`) | 87.7 % | 6.2 ms per row (6 pins: 5 bodies x 2x2 rect pairs x 32 point-segment distances in Python) |
| `_series` rest (pusher_gap, pose_error, dict) | 2.5 % | |
| SimState.poses (quat -> planar yaw) | 3.8 % | 28 us |
| settle check `_speeds` | 3.7 % | 98 us |
| success / tolerance tracking `_track` | 3.4 % | 44 us |
| command shaping `_cmd` + plan interpolation | 1.7 % | 28 us |
| clock bookkeeping / phase dispatch | < 1 % | |

Options: (a) a fast path for "executing, nothing to decide" skips only the ~10 % outside the series row (the row must
still be written at 10 Hz) -> <= 10 % gain. (b) step() at a lower rate during execution: the 10 Hz row costs the same;
gain <= 10 %, and it changes results: settle (< 1 mm/s) is detected up to one period later -> later plan -> different
trajectory; first-time-within-tolerance (TOL_LEVELS) and success clock quantized to the call period; `_cmd` interpolates
the plan per call -> held set-points -> different physics. Not identical; not recommended. (c) vectorizing the whole
per-env state machine: large rewrite for a cost that sits in one pure function; batched float math is not guaranteed
bit-identical to the scalar code.
RECOMMENDED (d): exact pruning in `ER.nearest_neighbour`: per body pair and per rect pair, a bounding-circle lower bound
(centre distance - radii); visit in increasing bound, skip when bound - 1e-9 > best so far. Exact: the minimum is still
the same `_poly_dist` call on the same polygons, so the value is bit-identical. Prototype `scripts/vec_env/nn_prefilter_proto.py`
on 14 184 real 10 Hz pin configurations (s1, 4 jobs): 0 differences, 3.57 -> 0.73 ms per call (4.9x).
Expected: step() exec ~0.90 -> ~0.30 ms; 64 envs HPIPM: Episode 174 -> ~55 s, wall 494 -> ~375 s (7.9x -> ~10.4x
aggregate); 256 envs: Episode ~700 -> ~230 s. Further (needs a tolerance decision): vectorised `_poly_dist` (numpy over all
point-segment pairs) ~10-20x more on that call but not guaranteed bit-identical (norm vs sqrt order).
Goal setter: in the worker pool since 5510249 (bit-identical); 64 envs: 8.3 s (OSQP) / 10.0 s (HPIPM) of 573 / 494 s wall.

### 2026-12-10 — scaling OSQP vs HPIPM (hpipm-int 191c0a6 merged), s 0.13, 60 s sim / job, first goal, seeds 1-16
| envs | solver | aggregate | plan | Episode.step | goal | physics | pause med / p95 | plans / paused tick | straggler |
|---|---|---|---|---|---|---|---|---|---|
| 16 | OSQP | 3.06x | 190 s (59 %) | 42 s (13 %) | 3 s | 71 s (22 %) | 182 / 200 ms | 1.4 | 0.96 |
| 16 | HPIPM | 4.60x | 83 s (39 %) | 42 s (20 %) | 2 s | 71 s (34 %) | 81 / 98 ms | 1.4 | 0.92 |
| 64 | OSQP | 6.81x | 229 s (40 %) | 174 s (30 %) | 8 s | 112 s (19 %) | 201 / 375 ms | 5.4 | 0.84 |
| 64 | HPIPM | 7.89x | 111 s (23 %) | 174 s (35 %) | 10 s | 141 s (29 %) | 103 / 220 ms | 5.5 | 0.74 |
| 256 | OSQP | 9.89x | 520 s (33 %) | 685 s (43 %) | 35 s | 172 s (11 %) | 405 / 948 ms | 20.7 | 0.67 |
| 256 | HPIPM | (9.18x INVALID) | 314 s | 773 s | 36 s | 378 s | 311 / 761 ms | 21.5 | 0.59 |
256 HPIPM: workstation load 14 -> 52 (other sessions: ffmpeg + 2 python jobs) during its last 25 min; physics and control
(solver-independent) took 2.2x / 3.2x the OSQP run's. Rerun as a clean pair on Euler (job vec_scale256, euler_vec.sh).

### 2026-12-10 — ESTIMATE: common replan grid (not built; `estimate_grid.py`)
Replay of each env's logged cycles with the request snapped to the next grid tick (time from request to next settle as
logged), requests on one tick share a pause = max over workers of summed solves (+ measured overhead per pause 1.6-4.8 ms).
Model check: grid 0 reproduces the measured planning time (187 vs 190, 225 vs 229, 514 vs 520 s).

| run | grid 0 | 25 ms | 50 ms | 100 ms |
|---|---|---|---|---|
| 16 OSQP: plans / paused tick, aggregate | 1.4, 3.06x | 1.6, 3.23x | 2.1, 3.74x | 3.2, 4.49x |
| 16 HPIPM | 1.4, 4.60x | 1.6, 4.81x | 2.1, 5.28x | 3.2, 5.82x |
| 64 OSQP | 5.5, 6.81x | 6.2, 7.01x | 8.2, 7.55x | 12.7, 8.12x |
| 64 HPIPM | 5.5, 7.89x | 6.2, 8.00x | 8.4, 8.31x | 12.8, 8.63x |
| 256 OSQP | 20.7, 9.89x | 24.4, 9.88x | 33.2, 10.10x | 51.7, 10.39x |
Extra episode-clock time per cycle (mean / max): 25 ms 2.2 / 16.7 ms, 50 ms 4.6 / 33.3 ms, 100 ms 11.6 / 83.3 ms (cycle
mean 548 ms: +0.4 / +0.9 / +2.1 %). Creep at rest during the wait (settled speed at the request x wait, linear, an upper
bound while decelerating): object p50 0, p99 6 / 13 / 35 um, max 16 / 33 / 80 um; pusher p99 30 / 60 / 130 um, max 33 /
67 / 167 um (pusher bounded by its 1 mm/s settle threshold x wait). 25 ms is not a multiple of the 1/60 s control tick:
50 ms (3 ticks) is the natural choice. Why the gain is small: at 16 envs requests are rare (1.4 / tick) and a 50 ms grid
only merges ~1/3 of the pauses; at 256 envs a pause is already 21 solves on 24 workers, so merging more makes each pause
longer (per-worker sums), and planning is no longer the largest cost (Episode.step is).

### 2026-12-10 — determinism rerun with OPENBLAS_CORETYPE=Haswell (+ 1 BLAS / OMP / MKL thread), workstation i9-13900K
Replay of PDGc3pR1844s04 s1 (474 replans): OSQP 8002fd82abd8 in all 6 variants (pool 16, serial, pool on 4 CPUs, eval_workers
2, 8 BLAS threads, re-init), HPIPM 627c47270c02 in all 6: unchanged from before the variable (no effect on this Intel CPU;
the cross-CPU point is the Euler AMD nodes). Modes c3 129 / repos 345 / none 6 under both solvers.

### 2026-12-10 — perception-3b merged (nn pruning 1ae0d55, test_nn_prune 4/4 here) + hpipm-int 5b9b86f (PDS2 options)
Interface change in s1_episode (d8d185a): first_contact "runner" is the default -> ApproachRequest, answered with
Episode.set_approach(start, hand_yaw) by s1_planner.RobotApproach (hand-yaw cost needs SimState.q). vec now passes
first_contact / hand_yaw_rule from the pipeline config (PDS1: c3plus / face; PDS2: runner / cost) and answers the request in
the env's pool worker with push_c3plus's constructor arguments; approach.csv per job. The first Euler job (before the fix)
stopped on "physics is frozen". PDS2s013 + qp_solver hpipm smoke (2 envs, 25 s): 69 cycles, solves 57-76 ms, no errors.
Fidelity check and spread tests now on PDS2s013 + hpipm (the evaluated configuration).

### 2026-12-10 — spread tests (a) / (b) / (c), closed loop, PDS2s013 + hpipm, scene s1, full episodes
- (a) slot: seed 1 in 16 fresh slots: all 16 bit-identical over 393 s (7/8 goals, same targets, clocks, 741 plans). Slot spread 0.
- (c) seed: seeds 1-16 fresh: 3-7 goals per job (mean 5.2 +- 1.0, 86 % of attempts), 11 distinct outcome sequences;
  first attempt succeeds in 16/16, its clock std 16 s.
- (b) history (plain state-write reset): seed 1 after 1 / 3 earlier jobs in the slot: 3/5 and 2/4-5 goals vs 7/8 fresh
  (each group bit-identical within itself). Cause, found: at job start (after the 1 s home settle) the pins that the previous
  job had pushed sat 54-77 um off the layout, displaced TOWARD their pre-reset poses (cos 0.80-0.92 between the shift and the
  previous displacement; untouched pins exactly on the layout): PhysX's cached table-contact / friction state survives the
  tensor-API pose write and pulls the body back. The closed loop amplifies it: > 1 mm at 12.6 s (first plan after the
  approach), then different decisions. Fix (sg_vec --reset-park 1, now default): park the env's pins 2 m above the table for
  one tick (contacts break), then write the layout. Start offset 77 -> 0.1 um (float32 rounding); fresh starts unchanged
  (bit-identical). A ~1 um arm / pusher difference remains (articulation state the tensor API does not reset; the
  controller's activate() resets all of its own state): > 1 um at 1.3 s, > 1 mm at 17 s. Closed-loop amplification of any
  um-level perturbation means a reset job behaves like a perturbed fresh job, not bit-identical; reproducible given the slot
  queue (manifest). Paired test (16 seeds after one history job vs fresh, park reset) running.

### 2026-12-10 — scaling on Euler, PDS2s013 (robot config), OSQP vs HPIPM, nn pruning in, job 24340894
Node eu-lo-g3-033: AMD EPYC 7742 (32 of 128 cores allocated), RTX 2080 Ti; node load 75-120 throughout (other users'
jobs on the remaining cores). 60 s sim / job, first goal, seeds 1-16, 24 workers.

| envs | solver | aggregate | plan | Episode.step | goal | physics | control | pause med / p95 | plans / paused tick | straggler | solve med |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | OSQP | 4.10x | 593 s (62 %) | 65 s (7 %) | 12 s | 204 s (21 %) | 93 s (10 %) | 733 / 1457 ms | 6.2 | 0.91 | 625 ms |
| 64 | HPIPM | 7.83x | 133 s (27 %) | 71 s (14 %) | 12 s | 206 s (41 %) | 93 s (19 %) | 150 / 318 ms | 5.9 | 0.84 | 133 ms |
| 256 | OSQP | 8.65x | 897 s (50 %) | 231 s (13 %) | 43 s | 399 s (22 %) | 234 s (13 %) | 839 / 2417 ms | 23.0 | 0.68 | 631 ms |
| 256 | HPIPM | 13.32x | 202 s (17 %) | 267 s (23 %) | 43 s | 408 s (35 %) | 236 s (20 %) | 200 / 637 ms | 23.1 | 0.58 | 137 ms |
Episode.step per call on the EPYC: exec 0.51-0.55 ms, settle 0.53-0.58 ms, approach 0.02-0.03 ms (the series row's
nearest_neighbour no longer dominates). PDS2's OSQP solve (625 ms median per replan, lam_nonneg / ground_dissipative /
qs ranking) is 4.7x HPIPM's. At 256 envs with HPIPM the GPU-side work (physics + controller, 55 %) is the largest cost.

### 2026-12-10 — paired history test (park reset): 16 seeds fresh (c) vs the same seeds after one earlier job
Success rate 83/96 = 0.865 fresh vs 72/92 = 0.783 after history; goals per job 5.19 vs 4.50; 0/16 identical sequences.
Per-seed difference sd 1.35 (independent seed draws: ~1.48) -> the spread is seed-like; mean -0.69 goals / job, bootstrap
95 % CI [-1.31, -0.06]: a possible bias, n = 16, cause not found (candidate: a later absolute start time, ~60 s vs 1 s).
Decision rule: spread not larger than (c), bias not cleared -> reported evaluations on fresh starts, per-env resets for PPO
only, until a start-time test and a 64-seed paired test clear it.

### 2026-12-10 — ESTIMATE: H1 coarse pass on vec (if the fidelity check passes)
Assumptions (to replace with the owner's exact counts): ~6000 runs (config x scene x seed), full declutter episodes of
~450 s sim each (s1 pins today: 393-515 s) -> ~2.7 M sim-s. Throughput per vec job (1 GPU, 32 CPUs, 256 envs, HPIPM):
13.3 sim-s / s measured (Euler EPYC 7742, PDS2s013, busy node). Per-user cap gpuhe/4 (<= 4 h): 346 CPUs / 48 GPUs ->
10 concurrent vec jobs at 32 CPUs (CPU-bound; 12 at 28 CPUs).
- Fresh starts only (one job per slot, one launch = 256 runs): episode lengths differ -> the launch waits for its longest
  episode, ~85 % utilisation; 256 x 450 s / 13.3 / 0.85 = 2.8 h per launch (+ ~5 min start-up) -> 24 launches = 3 waves
  of 10 -> ~9 h wall (~6 h at 12 concurrent: 2 waves).
- Per-env resets allowed (slot queues, ~95 % utilisation): 2.7 M / (10 x 13.3 x 0.95) = ~6 h wall, in <= 4 h jobs.
- Single-env pipeline under the same cap: 48 GPUs x RTF 0.41 = 19.7 sim-s / s -> ~38 h. vec ~4-6x faster.
Uncertain: per-object episode length and physics cost (nut / wrench mesh colliders, cube 1 kg), queue waits, node load.

Missing on the vec side:
1. Objects other than pins: S1VecScene builds its rigid-body views from the pin names and sg_vec hard-codes kinds = pin;
   generalise to the bodies push_scene.add_objects authors (obj_kind / clutter kinds: nut, cube, T, wrench) and their kinds.
2. Cube mass sweep 5-1000 g: one launch per mass (scene authored once) or per-env mass / inertia via the tensor API
   (to verify: inertia must scale with the mass as the pipeline authors it).
3. Per-object physics check vs the pipeline: settings diff (exists) + a short open-loop replay per object (mesh colliders).
4. Goal setter per object: reach map per object (PlanPushGoalSetter(reach_map=...)) and declutter's module-level shape
   state (interface point 8): safe only with ONE object type per launch (pool workers serve several envs) -> enforce it.
5. Generalised approach rule: import as is from the owner's module (RobotApproach / pin_approach generalisation).
6. Launcher: Euler job array over launches from the owner's manifest (scripts/h1/make_manifest.py), result collection
   into the owner's H1 layout (attempts / cycles per run, label_sg.py post hoc), resubmission of failed launches.
7. Euler permission beyond the vec_ limits: ~10 jobs x 32 CPUs x 1 GPU x <= 4 h, and its priority vs the owner's runs.

### 2026-12-10 — bias check (last determinism item; determinism work stopped after this, user decision)
16 seeds, PDS2s013 + hpipm, s1: fresh start at 1 s: 83/96 = 0.865 (5.19 goals / job); fresh start at 60 s (no reset, only a
longer home hold): 82/103 = 0.796 (5.12); after one history job (park reset): 72/92 = 0.783 (4.50). Paired goals / job:
late - fresh -0.06 (sd 2.08, 95 % CI [-1.06, 0.94]); history - fresh -0.69 ([-1.31, -0.06]); history - late -0.62
([-1.62, 0.31]). A fresh job that only starts later scatters as much as a reset job; history vs the late fresh start is not
significant. No clear reset bias -> per-env resets (park reset) are fine for evaluations (user rule 12-10); resolution of
this test ~1 goal / job (n = 16).

### 2026-12-10 — H1 coarse-pass estimate, corrected cap (230 CPUs / 48 GPUs / 664 GB for jobs <= 4 h)
- 7 jobs x 32 CPUs = 224 CPUs (fits the 230-CPU cap; 7 GPUs, 7 x 96 GB = 672 GB at 3 G/CPU -> use 2.9 G/CPU or 6 jobs
  if the memory cap binds). Each job ~13.3 sim-s / wall-s (Euler 256 envs HPIPM, job 24340894), ~95 % utilisation with
  per-env resets -> ~88 sim-s / wall-s overall. Coarse pass ~2.7 M sim-s -> **~8.5 h wall** (3 rounds of <= 4 h jobs);
  full ~6000-run pipeline ~48 h. Body-count / physics grouping (below) adds partially filled launches: + ~10-20 %.

### 2026-12-10 — objects other than pins (e2eb3db, f903755)
- Bodies from push_scene's authored clutter: kinds / masses / COMs per body (`push["CLUTTER"]`, `OBJECT_COM`);
  `--object` / `--mass` as the pipeline. One object type per launch (enforced: the pool's goal setter is per type).
- Object velocities are now reported at the body ORIGIN as `push_scene.state()` does (`v_o = v_c - w x R c`); vec
  reported the COM velocity before (pins: ~1.4 mm COM offset). Fidelity fix, small.
- Smoke (2 envs, 15 s, scene 0): OS_decS_nut_m8, OS_decS_cube_wood run, physics settings diff `{}`; OS_decS_pa_T scene 0
  runs but the goal setter returns no goal at once (nothing to declutter there: owner side); OS_decS_ycb_wrench:
  `c3plus_batch.seed_extra` raises `KeyError: 'ycb_wrench'` (no layout: owner side).
- Body counts per scene vary (nut 4-8, cube 4-8, T 4-6, pins 5-9 over seeds 0-19): one launch = one physics set-up AND
  one body count (the vec scene has a fixed body count).

### 2026-12-10 — H1 launcher (`euler_h1.py`, f903755 + sg_vec `--jobs --layout h1`)
- `plan`: manifest (make_manifest.py format) -> launches grouped by physics set-up (env without the layout keys, the
  physics args) and body count, split at --jobs-per-launch; `submit`: one Slurm array (`vec_h1_<batch>`, %concurrent,
  per-batch code copy); `status`; `collect` (rsync + label_sg.py); `resubmit` (runs without summary.json -> new launches).
- sg_vec `--jobs`: different configs / scenes per env in one launch (checked: same physics set-up, else refused); each
  env's layout written at its reset. `--layout h1`: `<config>/s<seed>/` with attempts / cycles csv, summary.json and
  run_config.json (`args`) -> the owner's `label_sg.py` labels them unchanged (tested: hand_graspable, goal_pose_graspable).
- Bug found and fixed: the park reset wrote the layout before any physics step had seen the parked bodies, so the
  contact cache dragged non-authored scenes ~80 um toward the authored layout (same mechanism as the history drag).
  Now the layout is written after a STEPPED parked tick: start offsets <= 0.07 um in every scene.
- Note for the owner: `PDS2s013_OO` / `PDS2p_OO` have no CONFIG_ENV entry (c3plus_batch.py line 603) -> they run with the
  default env (PUSH_OBJECT unset, PUSH_PUSHER fingers, mass 0.05) instead of PDS2s013's. Looks unintended.
- Euler test of the launcher (batch h1test, 10 runs: PDS2s013 / PDS2s013K2 scenes 1 4 7 in one launch, nut scenes 0-3 in
  four launches by body count; jobs 24354473 / 24355749): all launches rc 0; resubmit of 2 deleted runs -> new launch,
  completed, collected, labelled by label_sg.py. Launch overhead ~60 s (Kit start); 1-env launches are expensive, so
  the coarse-pass manifest should pack scenes by body count.

### 2026-12-10 — per-object physics check (settings diff + one open-loop replay per object)
Setup: the pin reference's command stream (PDGc3pR1844s04 s0, first 60 s) replayed open loop through the single-env
pipeline (`record_ref.py --env-override` + `replay_cmds.py --until 60`) with ONE body of the object at the reference
slider pose, then through vec (`replay_vec.py`, VEC_ENV_OVERRIDE, decoded schedule: C0 PASS for all three, max 9e-7 Nm).
Floor = the pipeline replaying the same stream again (`floor_metrics.py`, now also for replay references: relative shift,
object xy divergence when there are no goal segments). Results in ~/ci_mpc_runs/vec_env/objcheck/.

| object | first contact | moved | vec T1 p95 (floor) | object xy vs pipeline, max / end: vec (floor) |
|---|---|---|---|---|
| cube_wood (box) | 12.7 s | 44 mm | 0.08 mm (1.14) | < 1 / 0.01 mm (1.12 / 0.16) |
| pa_T (10 hulls) | 6.5 s | 13 mm | 1.08 mm (1.58) | < 5 / 0.28 mm (0.68 / 0.06) |
| **nut_m8 (12 hulls, 6 g)** | 23.2 s | 35 mm | 0.07 mm (1.70) | **33 / 33 mm** (1.10 / 1.10) |

- Settings diff `{}` for all three (scene level). Per body (new `diag_bodies.py`): collider and material attributes equal,
  rod -> PusherMaterial (mu 0.2, min), nut / table -> SurfaceMaterial (0.46), runtime mass 5.96 g.
- **Deviation: nut.** The first push (23.2-23.5 s) turns the nut +14.6 deg in the pipeline (floor +14.4 deg) but +24.6 deg
  in vec, with xy only 0.72 mm apart; vec keeps rod contact ~0.07 s longer. The second push (30 s) then diverges (33 mm).
  The floor arm is 25x further off than vec's, yet the floor nut agrees to 0.2 deg: not sensitivity to the arm.
  Ruled out (bit-identical or same rotation): PhysxRigidBodyAPI on the body (the pipeline has it applied with fallback
  values, vec not; applying it changed nothing), stacked envs (n 1 identical), the start-state write (park start: same
  rotation). Mechanism still open; next candidates: runtime collision shape data (cooked hulls, contact / rest offsets
  from the PhysX shape view in both sims).
- T: T1 p95 1.08 mm (> 1 mm) is from the rod jamming into the T (up to 79 N in 6-20 s; pins < 0.2 N); the floor is
  worse (1.58 mm). Within floor x 1.5.
- Wrench not checked (no layout in seed_extra).
- Fixed on the way: `c0_decode` re-exec'd itself when imported after Kit start (replay_vec) -> endless Kit relaunches in
  one process, each taking a Kit data-store lock (256 max); the guard now runs only when it is the main module.

### 2026-12-10 — step 3: owner's shared modules imported (perception-3b merged at 44e387d)
- Generalized approach rule: vec's RobotApproach now gets `start_head`, `kinds`, `sample_parts` exactly as push_c3plus
  (pins unchanged by the rule; the fidelity runs were submitted before this change: identical for pins).
- Replicates: the pipeline seeds the Episode with `seed + 7919 * sg_rep`; vec used `seed` (the planner seed had the
  offset via the captured cfg). Fixed: otherwise vec replicates would share latency / noise draws.
- Reach maps: per object through DECLUTTER_REACH_MAP in the config env; part of the launch's physics key, so one map
  per launch; the pool starts after the configs are read.
- Manifest: `make_manifest.py --h1-coarse` -> 7888 runs (365 configs). `euler_h1.py plan`: 7108 runs in 44 physics
  groups -> 52 launches of 78-196 jobs (one job per env, equal parts per group, <= 256). **Not plannable: the 780 wrench
  runs** (`object_set_configs.seed_extra`: no `ycb_wrench` layouts in object_set_layouts.json; owner side).
- 4 h limit: launch wall ~ episode length / per-env rate; at 196 envs ~0.06 sim-s / wall-s per env -> 600 s episodes
  ~2.8 h. Launches that overrun lose only their unfinished runs (resubmit picks them up).

### 2026-12-10 — FIDELITY CHECK: PASS (vec vs the owner's sg_fidelity1, PDS2s013K4, 10 scenes, fresh starts)
Vec: Euler batch fid1 (job 24362220, 5 launches by body count, TITAN RTX; reference 2080 Ti), code e73a44f-era vec-env
with perception-3b 44e387d merged; `fidelity.py`, no second pipeline set -> no R, absolute thresholds, F1 / F6 diagnostic.

| id | ref | vec | threshold | result |
|---|---|---|---|---|
| F2 success | 22/31 = 0.710 | 23/33 = 0.697 | abs diff <= 0.10, 0 in paired bootstrap 95 % | -0.013, CI [-0.185, 0.122] PASS |
| F3 time per goal (median) | 41.7 s | 36.1 s | within 20 %, KS p > 0.05 | -13 %, p 0.38 PASS |
| F4 pos_err_final / yaw_err_final (median) | 4.66 mm / 0.0857 | 4.51 mm / 0.0858 | 2 mm / 0.05 rad, KS p > 0.05 | p 0.33 / 0.83 PASS |
| F5 hand / goal-pose graspable | 0.645 / 0.710 | 0.697 / 0.788 | abs diff <= 0.10 | +0.052 / +0.078 PASS |
| F1 (diag) | | | | median 1.3 s to > 1 mm; first plan same 10 / 10 |
| F6 (diag) | cycles 90, cap hit 0.9 %, c3 / repos 74 / 26 % | 83, 0.7 %, 73 / 27 % | | within |

Per scene (ref / vec goals): s4 2/2 2/2, s8 1/1 1/1, s16 4/4 2/4, s20 3/4 5/6, s1005 3/4 2/3, s1012 1/1 1/1,
s1020 1/2 1/2, s1029 5/6 4/4, s1030 0/2 1/4, s1037 2/5 4/6. Trajectories diverge within ~1 s (F1), as expected from
the construction differences; the distributions agree. Caveat: 10 scenes x ~3 goals is coarse (F2 CI +-0.15), and F5
is the closest to its limit (goal-pose graspable +0.078).
Timing: launches 3-22 min; longest episode 310 s sim; 1-env launches run at 0.26-0.43x.

### Coarse pass ready state (2026-12-10)
- Merged perception-3b 1b57208: `h1_coarse.STANDOFF = 0.012`. Every one of the 7108 plannable runs in plan `h1c` carries `--sg-start-head 0.012`. The fidelity check (fid1) ran at the reference 25 mm.
- Manifest `~/ci_mpc_runs/vec_env/h1c_manifest.json` is identical to the earlier one (the standoff lives in the config args, not the manifest).
- Plan `h1c`: 7108 runs, 44 physics groups, 52 launches of 39–196 jobs.
- Not planned: 780 `ycb_wrench` runs, because `object_set_configs.seed_extra` raises KeyError 'ycb_wrench' (no wrench layouts in object_set_layouts.json).

### Coarse pass launch 1 (h1c1, 2026-12-10)
- Euler array 24385715: 47 launches (39 physics groups), 6328 runs (pin 868, cube 4680 incl. mass sweep, T 780).
  7 concurrent × 32 CPUs × 1 GPU, 2900 MB/CPU (650 GB < 664 GB cap), ≤ 4 h. Nut held (per-object deviation); wrench has no layouts.
- New in sg_vec: `check_massprops` at launch start reads the runtime PhysX mass and inertia of every body. The launch
  fails if a mass differs from its config, if envs differ, or if bodies of one kind differ in I/m.
  Values go into each run_config.json (`massprops`). Local smoke test, cube 500 g: m 0.5 kg; I/m 2.667e-4 m² = a²/6 for a = 40 mm (solid cube).
- Planner-call logging for one run per config (287 configs, lowest scene): job field `diag`. It writes
  `diag_requests.pkl` in the push_c3plus `--sg-diag` format, and `euler_h1 collect` copies it to
  `~/ci_mpc_runs/pds2_calls/h1c_sample/<config>/` with a README.
  A/B check (cube 500 g, scene 3, 20 s, 24 calls): traj / attempts / series / settle are bit-identical with logging on and
  off, and cycles differ only in wall-clock columns. restore() + plan() reproduces 8 logged calls exactly (40 arrays, max diff 0).

### Collider comparison vs docs/OBJECT_SET_COLLIDERS.md (owner, 80b2f29)
The vec env_0 is the pipeline's own authoring (`push_scene.add_objects` on an in-memory stage, Sdf.CopySpec per env),
so per-prim collider data is identical by construction. `diag_bodies` confirms it: colliders {} and materials {} differ,
same bindings (pieces and table → SurfaceMaterial 0.46; rod → PusherMaterial 0.2, combine min). Same install
(Isaac Sim 6.2, omni.physx 110.4.4), so the cooking code is the same too.
Differences, all at scene, process or reset level:
1. PhysicsScene: vec applies PhysxSceneAPI and sets the dynamics keys (SCENE_KEYS) to the reference run's values
   (diff {} after setting). Isaac Lab also authors gravity explicitly (same value) and GPU capacities.
2. Stacked mode: invertCollisionGroupFilter plus one collision group per env (n = 1 gives an identical result, so no effect).
3. App: Isaac Lab AppLauncher experience vs SimulationApp; both GPU 0.
4. PhysxRigidBodyAPI: present in the reference (fallback values), not applied in vec. Applying it changed nothing (earlier test).
5. Start pose: written through the tensor API after a parked tick vs authored in USD. The wrench would start 0.96 mm
   inside the table on both sides (same template z), but the push-out happens after a tensor write in vec.
   `--park-start` gave the same nut rotation, so this is not the nut cause.
6. Runtime auto offsets read back in vec (`diag_bodies` runtime_offsets): nut pieces contact 0.3406 mm (= 2·g·dt² at
   240 Hz), rest 0; robot links 0.34 / 0.62 mm. The single-env values have not been read back yet (owner).
Cooked hull vertex counts are not read back on either side. They matter for the wrench (9 pieces > 64 vertices); the
owner's offline-reduced hulls will make them explicit.
- Read-back vs the owner's collider_probe (colprobe4, single-env):
  - Nut: per-shape contact offsets 0.3406 mm × 12 and rest offsets 0 are identical. Mass 5.96 g, COM and inertia
    (incl. the -1.06° inertia-frame yaw) are bit-identical. Cooked hulls: 8 vertices per piece.
  - Rod contact offset 0.341 mm on both sides.
  - The probe's hand link has 2 shapes (1.264 mm + rod) because the probe scene has no wrist camera mount. The real
    pipeline run (objcheck nut physics_settings.json) and vec both have rod + camera_1/body + camera_2/body (0.62 mm).
  - The static table's offset is not readable through the tensor API (vec: no view of static bodies; probe: a
    kinematic copy reads 4 mm).
  - Conclusion: no collider or mass-property difference found for the nut. The 33 mm deviation is still unexplained by
    the collider setup.

### Coarse launch 1, first attempt cancelled (24385715 / test 24385952), relaunched as 24386471
- 195 stacked envs overflowed the GPU broadphase found/lost pairs buffer at reset and at the layout write (PhysX: "needs
  foundLostPairsCapacity 5971290, otherwise the simulation will miss interactions"; the Isaac Lab default was 2^21).
  Fix: capacities scaled with n (s1_vec_scene.set_capacities). Any PhysX error now kills the launch and fails the task (euler_h1).
- All 383 T runs finished at 1.0 s with 0 goals. The pool workers' declutter used the pin footprint, because
  `set_shape_object(--object)` with `--declutter-shape` happens in push_c3plus main and never in the vec workers.
  Every T counted as graspable. Fix: gs_init sets the shape in the worker. Offline check on the same state: 3/6 graspable, goal T2.
  Pins and the fidelity check are unaffected (pin shape = default).
- Owner b018dcf (spawn at object_set.spawn_z): T now spawns at rest and settles (0.35° tilt) during the 4 post_reset steps.
  The layout formula check therefore compares against the USD-authored poses (4.3e-08).

### Coarse launch 1: throughput (2026-12-11 00:40)
- Wave 1 (single process, 136–195 envs, 28 workers): 0.011–0.024 sim s per wall s per env after 1.4 h. Plan calls
  took 3750 of 4889 s. Each lockstep call waits for its slowest plan, about 1.3 s per call with ~6.6 plans per call,
  against a 120–220 ms median solve. CPUs were about 70 % idle and the GPU used 2.9 of 11 GB at 7 %.
  A 900 s episode (8 goals × 90 s + approach) cannot finish in 4 h at this rate.
- Fix: several lockstep processes per GPU (euler_h1 --procs; sg_vec --part i/P, --skip-done). A plan call then blocks only its own process.
  L007 test: 3 processes × ~43 envs, 18 workers in total → 0.033–0.039 sim s per wall s per env (×2.5–3), ~4.8 vs
  2.2 env-sim-s per wall s per GPU.
- The remaining launches (5, 8–46: 5177 jobs) were split into 74 launches of ≤ 96 jobs (3 processes of ~32 envs each),
  30 CPUs per task (≤ 7 tasks under the 230-CPU cap with the owner's jobs), array 24395699.
  Wave 1 (0–4, 6) runs to its 4 h limit; its unfinished runs are resubmitted in small launches.

### Coarse pass: wave 1 outcome and resubmit (2026-12-11 02:55)
- Wave 1 (L000–L004, L006; single process, 136–195 envs): all TIMEOUT at 4 h, as predicted. 801/1015 runs done
  (L001 193/195, L003 173/175, L006 123/137, L000 127/195, L004 95/137, L002 90/176).
- L007 3-process test (24 CPUs, 136 runs): COMPLETED in 2 h 35 min, 136/136. So launches of ≤ 96 runs with 3 processes
  should fit in 4 h unless their episodes run long.
- Durations of the 971 finished runs: t_end median 156 s, p75 170 s, p90 247 s, max 594 s, budget_hit 0.
  This sample is biased short: the unfinished runs are the long ones.
- The 214 unfinished wave-1 runs were resubmitted with `resubmit --launches 0-4,6 --resub-jobs 24 --procs 3`
  as L121–L130 (array 24405883); about 8 envs per process, so they get the highest per-env rate.
- `resubmit` now takes `--launches` (restrict to those launches' missing runs) and `--resub-jobs` (launch size).
- L049 (array task 24395699_49): process p0 segfaulted at Kit startup (rc 139, crash reporter / telemetry plugin, the
  same transient crash as L005); p1/p2 finished their 60 runs at 0.09–0.10 sim s per wall s per env (30 envs per
  process). The task FAILED with rc 139. Its 31 missing runs were resubmitted as L131 (24408756).
  Fix in the sbatch template: `run_p` retries a process up to twice when it exits 139 within 300 s (logs kept as
  `<log>.crash<t>`, noted in `<L>.node`). Already-queued tasks of 24395699 keep the old script, so a crash there
  is handled with `resubmit --launches <i>`.
- L052 (24395699_52): the same Kit startup segfault in p1, which leaves 3 crashes in about 25 process starts. Its 30 missing
  runs were resubmitted as L196 (24409790). The still-pending tasks of 24395699 (L057–L120, 4313 jobs, none started)
  were cancelled with `scancel --state=PENDING` and re-planned with `split --jobs-per-launch 96` as L132–L195
  (24409785), so every queued launch now uses the retrying script. L047 COMPLETED in 1 h 08 min.
- L050 (24395699_50): the same startup crash in p1, but the task ran until 05:54 because p2 had long episodes
  (571 s sim, 0.051 sim s per wall s per env; a long run keeps its process's lockstep slow). Its 30 missing runs went to L197
  (24416237). All tasks of 24395699 are now finished, so every remaining launch uses the retrying script.
- L125 (24405883_125, a wave-1 leftover launch): p0 **and** p1 crashed at Kit startup. Array 24405883 was submitted
  before the retry fix, so it never retried. Its pending L128–L130 were cancelled and re-planned as L198–L200 (24421200), and L125's 16
  missing runs went to L201 (24421221). From here every queued task has the retry. Startup crashes so far: 6 of about 45
  process starts, on different nodes (eu-lo-g3-042/016/029/028, eu-g3-070), in the telemetry/crash-reporter
  plugin about 3 s after start, so not node-specific.
- L131 (24408756_131): TIMEOUT at 4 h. p0/p2 had finished their runs at 0.13–0.18 sim s per wall s per env (≈10 envs)
  within 30 min, but p1 **hung** at Kit startup (log ends 04:42 after the grpc/protobuf lines, no exit), so the crash retry
  never fired. The retry was already confirmed once (L138 p1, rc 139, retry 1 succeeded).
  Fix: `run_p` now has a startup watchdog. If a process prints no `[sg]` line within 900 s, it is killed and retried like
  a crash (normally `[sg] --skip-done ...` is printed about 1 min after start). Tested locally with a fake hanging command.
  All pending tasks were cancelled again (`scancel --state=PENDING`) and re-planned onto the watchdog script:
  L146–L195 → L202–L251 (24426255), L196–L201 → L252–L259 (24426269), and L131's 10 missing runs → L260 (24426293).

### Retry hygiene, incident tally, interim look (2026-12-11 09:15)
- No trace from killed processes: sg_vec writes a run only at its end (`Job.write`, summary.json last), into one
  dir per run id `<config>/s<seed>`. A process killed mid-run writes nothing; one killed inside write() leaves a dir
  without summary.json, which `--skip-done` reruns, overwriting every file. Scan of all runs on scratch: 2586 complete
  and valid (summary + run_config parse, attempts rows = n_attempts, traj.npz sound), 0 invalid, 0 partial. Executions
  = unique runs (2591 "done at sim" log lines = 2591 run dirs, counted at the same moment), so no run executed twice.
  `collect` now calls `validate_runs` before labelling: invalid dirs go to `runs_invalid/`. Tested with a truncated
  and a missing summary.json.
- `euler_h1 incidents BATCH`: process starts / crashes / hangs / retries from the logs, per config group (object, mass,
  s variant) and marginals. At 09:15: 110 process starts, 10 crashes + 1 hang; the 4 retried ones (try 1) all
  recovered. The crash comes about 3 s into Kit startup, before any config is loaded, so it cannot depend on the config;
  group differences reflect which groups shared a process.
- Interim success table: `~/ci_mpc_runs/vec_env/h1/h1c1/interim_20261211_0914.md` (`interim_table.py`). Flags to
  check at the end: pa_T 12/1773 goals (goal_dist median 138 mm vs 30–35 mm for pin and cube; pos_err_min median
  82 mm); objects tipped at attempt end in 15–35 % of cube attempts below 1 kg (1 % at 1 kg), 32 % for pa_T (tilt up to
  π), 8 % for pin.

### User decisions 2026-12-11 (after the interim table) and queue state
- Pin first: the 8 pending pin launches (L213–L218, L243, L244) stay queued. The 51 pending cube and T tasks
  (24426255 L202–L212, L219–L242, L245–L251; 24426269 L252–L259; 24426293 L260) are on hold (`scontrol hold`, release
  with `scontrol release <jobid_task>`); nothing is cancelled and finished results are kept. Running launches are untouched.
- T (pa_T): results of h1c1 are void (goal distance median 138 mm, 0 % success, 32 % tipping, collider question
  open). No further T launches until the owner has fixed it.
- Tipping breakdown (cube, all masses, and pin) from the finished runs: `scripts/vec_env/tip_events.py` (Euler job
  vec_tip_h1c1, output `$SCRATCH/isaac_runs/vec_env/h1/h1c1/tip/events_{cube,pin}.csv`).
- Rod geometry for that analysis: the logged pusher point is the centre of the capsule's tip hemisphere
  (pusher_offset 0.1704 = ROD_Z1 0.2769 - TCP 0.1034 - r 0.003184), so the rod bottom = pusher z - 3.18 mm.
- First mechanism seen (cube 22.6 g, e0043 r0, 4 of 4 events): during the runner approach
  (`pin_approach.approach_moves`: up to max(z, start_z), then **straight to the start point at start_z = 30 mm**,
  then down to z_push), the move from the retract height (100 mm) to the start is a diagonal descent to a tip centre
  at 30 mm, below a 40 mm cube's top. The rod lands on a cube's top face (rod bottom 39.9 mm vs top 40.0 mm), is
  pressed down by the impedance controller toward 30 mm, slides to the edge and tips the cube. The approach logic is
  shared with single-env (s1_episode + pin_approach), so this is not a vec physics artifact.
- Tipping breakdown (09:30, `~/ci_mpc_runs/vec_env/h1/h1c1/tip/README.md`). Cube: 747 events in 1749 runs; events per
  body-run 0.060 (5 g), 0.135 (22.6 g), 0.145 (50 g), 0.119 (200 g), 0.103 (500 g), 0.002 (1 kg). Phase: reposition
  87 %, descent 10 %, C3 push 2 %, settle 1 %. Rod on the cube's top face 77 % (rod bottom - COM +19.9 mm = top face),
  rod side 6 %, neighbour only 17 % (of which 95/125 had the pusher on that neighbour: push chain). Pin: 35 events in
  187 runs (18 % of runs); reposition 54 %, descent 34 %, C3 push 9 %; mostly the rod on a neighbour pin's top
  (69 % not the target) plus 9 fast side hits on the target at 175–190 mm/s; 14 of 35 end upright again.
  Spikes: 14 at 1.2–1.85 m/s, all neighbours falling off the table; the rest (vz ≈ 0.06 m/s) are the start of the
  tip itself. No sign of depenetration.

### Void marking, follow-up plan (user 2026-12-11)
- h1c1 cube (all masses) and T results are VOID: `euler_h1 void h1c1 --match ... --reason ...` records the rule in
  plan.json "void" and writes runs/VOID.md (local and Euler). `collect` keeps VOID.md; `collect_diag` puts void
  configs' planner calls under `pds2_calls/h1c_sample/VOID/<config>/` with VOID.txt plus a README section; `resubmit`
  skips void configs. Files are kept. The interim table and tip/README are marked too. Valid: the 14 pin configs.
- The held cube/T tasks of h1c1 (51) stay held and will not be released: the follow-up replaces them.
- Pin launches run as they are.
- Waiting for the owner's commit (per-object travel height, uniform push distances for non-pin objects, T box colliders).
  Then: merge, rerun the per-object checks against single-env (cube, T, nut, wrench), prepare ONE follow-up launch
  (cube all masses, T, nut, wrench) and do **not** submit it before the user's OK.

### 2026-12-11 — owner's fix merged (perception-3b 66d5624 at 5f31dc9); per-object checks rerun (objcheck2)
Merged: travel height rule (pin_approach.travel_z: max(configured, tallest top + rod r + 10 mm) in the runner approach
and C3+ repos_height; pins unchanged), plan_push rings 30–100 mm for every shape, pa_T = Push-T box primitives,
explicit collider hulls/offsets (ab18cc7, 81e109c; vec builds through push_scene.add_objects, which authors them),
s1_episode per-phase tip events (n_tip_events, tip_events). Vec needs no own change for these (shared code).
Same procedure as 12-10 (`~/ci_mpc_runs/vec_env/objcheck2/`; pin reference command stream, one body, 60 s; C0 PASS for all):

| object | first contact | moved | vec T1 p95 (floor) | object xy vs pipeline, max (floor max) | verdict |
|---|---|---|---|---|---|
| cube_wood | 12.9 s | 44 mm | 0.14 mm (1.23) | 0.06 mm (1.53) | PASS |
| pa_T (Push-T boxes) | 6.5 s | 8.5 mm | 0.67 mm (2.59) | 2.15 mm at 30 s, 0.94 end (0.37) | borderline: object error 5.8x floor but < 2.2 mm |
| ycb_wrench | 13.6 s | 15 mm | 2.51 mm (1.84) | 1.14 mm (2.83) | PASS (T1 = floor x 1.36: steady 2.6 mm arm deflection in rod contact 20-50 s) |
| **nut_m8** | 23.3 s | 33 mm | 0.08 mm (1.66) | **33.5 mm (1.51)** | **FAIL** (as 12-10; explicit colliders did not change it) |

Next: start-pose sensitivity (pipeline only, PUSH_XY +0.05 mm x / y, PUSH_YAW +0.01 deg; nut + cube control, then
T + wrench): whether the deterministic replay floor understates the noise of these pushes.
Incident: a resubmit after the merge (L261, h1c1) synced the merged code into h1c1's code dir; pending pin tasks
were held, the pre-merge tree (ea4935c) restored within about 2 min (no task had started in between), holds released.
`_push` now pins every batch to one commit (plan.json code_commit).

### h1c2 launched (user 2026-12-11): cube (all masses), wrench, T — 6240 runs, merged code
- `euler_h1 submit h1c2 --launches <87 non-nut launches> --procs 3 --cpus 30 --mem-per-cpu 2900M --time 04:00:00
  --concurrent 7` -> array 24432214; code pinned to 35b5a3d (merged perception-3b 66d5624). Planner-call sample:
  lowest-seed run per config -> pds2_calls/h1c_sample (README_h1c2.md).
- T counts as a pass (user): absolute deviation 2.15 mm max / 0.94 mm end, far below the 5 mm success tolerance.
- Pin first: `scontrol update jobid=24432214 nice=1000` (priority 7765 vs 8765 for the h1c1 pin tasks).
- Nut (launches 51-53, 57-61, 70, 71, 82, 83; 780 runs) held until the sensitivity test: launch without asking if
  a 0.05 mm / 0.01 deg start-pose nudge moves the single-env nut by tens of mm (rule used: any nudge >= 10 mm max
  object xy deviation); otherwise keep it held and report.
- 10:30 pin status: 238/868 done, 304 in running launches (L213-L216), 326 queued (L217, L218, L243, L244, L261).
  Pin incidents: L137 TIMEOUT (62/66; 4 long runs -> L261), L138 p1 crash -> retry OK, **L213 p0 startup hang -> watchdog
  killed it at 900 s, retry OK** (first hang caught in production), L214 p1 crash -> retry OK; no pin run lost.
  Interim pin table: `~/ci_mpc_runs/vec_env/h1/h1c1/interim_pin_20261211_1030.md`.
- Sensitivity (pipeline, start pose +0.05 mm x / y, +0.01 deg): nut 1.25 / 1.63 / 1.66 mm (floor 1.51): not sensitive
  -> nut 33.5 mm gap is a real vec/pipeline difference, nut held. Cube 14.2 / 2.58 / 2.11 mm (floor 1.53).
- Nut: owner replaces its collider by a single convex hexagonal prism (bore filled). On that commit: merge, rerun the
  nut per-object check; PASS -> launch the 780 nut runs pinned to that code, priority after h1c2, without asking;
  FAIL -> option 1 (first step where the contacts differ in the first push), report.
- 10:40 nut: owner commit 66c4c32 (nut_m8 = ONE convex hexagonal prism, 13 mm AF x 6.8 mm, bore filled, 12 vertices;
  sector pieces moved to nut_m8/sector_pieces/) merged at 0d45e0a (only nut files change). Per-object check ->
  `~/ci_mpc_runs/vec_env/objcheck3/`, after the T/wrench sensitivity runs (same local pipeline, same ROS domain).
  Nut launch prepared as its own batch h1c2n (780 runs, 12 launches, pinned to the commit of its first submit = the
  merged prism code); h1c2's 12 nut launches marked superseded (h1c2 is pinned to the old compound collider).
- Sensitivity, T and wrench (pipeline, start pose +0.05 mm x / y, +0.01 deg): **T 0.14 / 0.21 / 0.13 mm** (floor 0.37):
  T's push is NOT sensitive, so vec's 2.15 mm max (0.94 mm end) is about 10x the nudge spread: a small but real
  vec/pipeline difference, not floor understatement. The absolute argument (far below the 5 mm tolerance) still
  holds; T stays in h1c2 per the user's decision, flagged. Wrench 2.14 / 2.36 / 1.71 mm (floor 2.83) vs vec 1.14 mm:
  consistent with noise.
- **Known small systematic vec/single-env difference: pa_T** (user 2026-12-11): object xy deviation ≤ 2.2 mm (max 2.15 mm
  at 30 s, 0.94 mm at the end, open-loop per-object check), about 10x its natural spread (start-pose nudges
  0.13-0.21 mm). Accepted for H1: H1 compares configs within the vec sim, which a small systematic vec/single-env
  offset does not bias, and 2.2 mm is far below the 5 mm success tolerance. Note: the T collider is a two-box
  compound (Push-T boxes), like the nut's old 12-sector compound, which deviated by 33 mm. No investigation during H1.
- Nut prism, open-loop per-object check (objcheck3, merged 66c4c32): **vec object xy max 4.44 mm** (old compound
  33.5 mm), floor 0.33 mm, T1 p95 0.089 mm (floor 1.39). C0 PASS. Step trace (vec `--rec-every 1`): arm equal to
  1e-4 rad throughout; first contact pipeline step 5554 (zero impulse) / vec 5555, forces equal to ~0.005 N, yet
  the nut yaw differs by 5.3 deg within 0.15 s of the first contact (0.48 mm xy), 6.1 deg / 0.64 mm at rest. At
  ~31 s the pipeline nut is touched again and the vec nut is not (its corner sits elsewhere) -> 4.44 mm. So the
  difference is the yaw response of the first corner contact, then a touch / no-touch at the second.
- User 2026-12-11: the deciding nut check is the closed-loop one: vec batch oc1 (OS_decH1s013r0_{cube_wood__m5,
  cube_wood, pa_T, nut_m8, ycb_wrench} x layouts 0-5, 30 runs, code ce716f0 = merge of 66c4c32) vs the owner's
  single-env objchk1 (24429888) / nutchk1 (24432531), incl. tip events per phase; `scripts/vec_env/objchk_compare.py`.
  Nut passes -> submit h1c2n (780 runs, pinned) after h1c2; h1c2 itself unchanged. My pending vec tasks held until
  the owner's objchk1/nutchk1/colprobe6 tasks have started (owner's small jobs first), released automatically.
- 11:50 (user): void cube launches L140, L143 cancelled (L144 had ended on its own).
- **Launch resizing to ~3 h** (user): timing model from all h1c1 progress lines (8173 intervals, timed-out and running
  processes included): lockstep wall per sim second = 4.65 + 0.627 x active pin runs + 0.502 x active cube runs +
  0.215 x active T runs (per process); run lengths per object from the finished runs (censored ones resampled from
  the longer finished ones); per-node speed factor actual/model p10 0.75, p50 1.08, p90 1.82 (82 processes).
  Monte Carlo of 3 processes per launch, launch wall = slowest process, target p90 <= 3 h:
  pin <= 54 jobs (p50 2.2 h, p90 2.95 h; for reference 66 jobs: p90 3.3 h (L137 timed out), 84 jobs: p90 3.8 h),
  cube <= 108, T <= 120 (old approach path). h1c2 uses <= 60 (h1c2 has no timing yet: new travel height and
  30-100 mm rings, wrench unmeasured), re-check after its first launches.
  Same runs, same order (each old launch split into consecutive equal chunks), same code pins (h1c1 ea4935c,
  h1c2 35b5a3d): h1c1 L218, L243, L244 -> L262-L267 (39/38/42x4), array 24434788; L217 had already started
  (kept, 77 jobs, may need a leftover launch), L261 (4 jobs) unchanged; h1c2 all 87 launches -> 149 launches
  (32-59 jobs), array 24434829, nice 1000 (after pin and oc1). Old pending tasks cancelled. Scripts and model:
  `~/ci_mpc_runs/vec_env/h1/sizing/`. Interval fit error is large (p50 42 %): node speed varies 2x.
- **Nut decision rule (user 2026-12-11, written before the closed-loop nut data):** judge vec (oc1) vs single-env
  (nutchk1 24432531), OS_decH1s013r0_nut_m8, layouts 0-5, by the outcome metrics of the fidelity check with its
  thresholds: F2 goal success abs diff <= 0.10 and 0 inside the paired-by-layout bootstrap 95 % interval; F3 time per
  goal medians within 20 %, KS p > 0.05; F4 pos_err_final / yaw_err_final medians within 2 mm / 0.05 rad, KS p > 0.05;
  F5 hand / goal-pose graspable abs diff <= 0.10. Tipping per phase (no earlier threshold; set here before data):
  tip events per attempt abs diff <= 0.10, and no phase with >= 3 events on one side and 0 on the other.
  All pass -> launch the 780 nut runs (h1c2n, code with 66c4c32) after h1c2, record the open-loop trajectory gap
  (4.44 mm, ~13x floor) as a known systematic difference. Any fail -> nut on hold, report the first step where the
  contacts differ. Caveat stated in advance: 6 layouts x ~5 goals is coarse (F2 interval about +-0.2).
- **Closed-loop per-object check (oc1 vs objchk1 / nutchk1), layouts 0-5, 12:00:** results `~/ci_mpc_runs/vec_env/oc1_cmp/`
  (fid_*.json, compare.md). Nut s4 single-env failed in the owner's run (sim 0.0 s), so nut = 5 paired layouts.

  | object | F2 success single / vec (diff, boot 95 %) | F3 time/goal | F4 pos / yaw | F5 hand / goal-pose | tips s/v | verdict |
  |---|---|---|---|---|---|---|
  | nut prism | 27/37 / 22/38 (-0.151, [-0.251, 0.0]) FAIL | 27.8 / 51.2 s (+84 %, KS p 0.20) FAIL | 3.96 / 4.29 mm, 0.088 / 0.082 PASS | 1.0 / 1.0, 1.0 / 0.974 PASS | 2 / 1 (repos) | **FAIL -> hold** |
  | cube 50 g | 18/21 / 21/24 (+0.018) PASS | 37.1 / 32.5 s PASS | PASS | +0.095 / +0.048 PASS | 0 / 0 | PASS |
  | cube 5 g | 19/24 / 22/23 (+0.165, [0.038, 0.304]) FAIL | PASS | PASS | PASS | 0 / 0 | FAIL (F2) |
  | wrench | 2/15 / 5/10 (+0.367, [0.071, 0.79]) FAIL | n 2 / 5 | 12.3 / 8.6 mm FAIL | +0.233 / +0.10 FAIL | 0 / 1 (c3) | FAIL |
  | T | 4/6 / 5/9 (fidelity.py: empty attempts.csv in 5 runs, crashed) | 52.7 / 33.7 s | 4.55 / 4.66 mm | - | 0 / 1 (settle) | too few attempts |

  Nut mechanism: vec needs ~2x the planning cycles per attempt (median 148.5 vs 76) and ~2x the time per reached goal;
  first plan identical 5/5, trajectories differ after ~1.0 s (F1, as in the pin fidelity check). First step where the
  contacts differ (open-loop trace, first push): contact onset 1 step apart (5554 / 5555), contact forces equal to
  ~0.005 N, arm equal to 1e-4 rad, but the nut yaw splits by 5.3 deg within 0.15 s of the first corner contact; the
  second touch at ~31 s happens in single-env only. Nut stays on hold (user rule). Small samples: 6 layouts, 16
  tests; cube 5 g and wrench fails are reported to the user (h1c2 contains them; h1c2 not changed).
- 12:15 (user): all 22 h1c2 WRENCH launches (780 runs: L153-L164, L201-L206, L239, L240, L243, L244 of array
  24434829) held (scontrol hold, still queued, not cancelled) until the owner's diagnosis: the single-env wrench
  times out in 13 of 15 attempts at s = 0.13, possibly a setup problem. Release: `scontrol release 24434829_<idx>`
  (list in this entry). Cube and T launches continue (127 tasks). Nut: FAIL by the pre-registered rule -> on hold.
- 12:30 (user): **wrench = setup problem** (planner / sim / real COM -46.6 / -15 / 0 mm, 40 % of contacts unexpected
  by the planner; single-env 13/15 timeouts). The 780 held h1c2 wrench runs are VOID (plan.json void rule, VOID.md),
  stay held, and are replaced (then cancelled) by batch h1c2w (`~/ci_mpc_runs/vec_env/h1c2w_manifest.json`, 780
  runs, 39 configs) on the owner's one-box wrench (planner = collider, explicit mass properties). On that commit: merge,
  vec per-object closed-loop check (OS_decH1s013r0_ycb_wrench, layouts 0-5) vs the owner's single-env run of the same
  commit, by the nut's pre-registered outcome rule (F2-F5 + tipping per phase). PASS -> submit h1c2w pinned to it,
  after h1c2's cube and T (higher nice). FAIL -> hold, report the first step where the contacts differ.
  perception-3b since 66c4c32 (446cd03, 147762f, fad317f): push height rule max(H/2, r + 2 mm), H1 objects unchanged
  (nut 5.1, cube 20, T 20, wrench 7.33 mm) - no effect on h1c2's cube / T.
- 12:50 wrench: owner commit b4a619a (22 boxes = planner model AND sim collider, IoU 0.9505; explicit mass properties
  from the mesh at uniform density, 252 g, COM at origin, full inertia; planner via ObjectSpec.com / inertia, sim via
  push_scene._mass_props -> MassAPI) merged at 98774bb. Vec builds its scene through push_scene.add_objects, so it
  authors the same MassAPI (checked in the run logs). Vec check batch ocw (job 24440803, wrench layouts 0-5, pinned
  98774bb) vs the owner's single-env wrchk2 (24440760); rule = the nut's pre-registered F2-F5 + tipping.
  Shared code changes for other objects: lcs.ObjectGeometry / push_scene use explicit com / inertia only if the
  object_set entry defines them (wrench only); h1c2 (cube, T) is pinned to 35b5a3d anyway.
- **Wrench one-box closed-loop check (ocw vs wrchk2, layouts 0-5, 13:40): FAIL by the letter of the pre-registered
  rule, on resolution:** F2 6/9 vs 7/9 (+0.111, boot [-0.457, 0.636]); F3 33.1 vs 39.8 s (+20.1 %, KS p 0.78);
  F4 PASS (4.56 / 4.48 mm, 0.068 / 0.071 rad, KS p 0.99); F5 hand +0.111, goal-pose -0.111; tips 0 / 0; F1 1.6 s,
  first plan same 6/6; F6 cycles 83 / 73, c3 / repos 70 / 30 % both. With 9 attempts one attempt is 0.111 > the
  0.10 limit: F2 / F5 can only pass with identical counts, and F3 misses 20 % by 0.1 %. Explicit mass properties
  authored identically on both sides (logs: 0.252 kg, COM (0, 0, -0.095) mm). Per the rule: wrench held, h1c2w not
  submitted; open-loop first-contact trace (objcheck4) running.
- 14:00 (user): wrench (a)+(b). **h1c2w submitted** (array 24446146, 16 launches, 780 runs, pinned 98774bb, nice 2000 =
  after h1c2's cube / T); the 22 held void h1c2 wrench tasks cancelled. **Enlarged check**: vec ocw2 (job 24446098)
  = r0 layouts 6-19 + r1 (replicate) layouts 0-9, pinned 98774bb; owner single-env wrchk4 (24446049) = r0 seeds 6-29
  on 76e50ae (b4a619a + line-buffered logs only). Only 20 H1 layouts exist (object_set_configs LAYOUTS declutter
  0-19; seeds 20-29 raise IndexError in seed_extra on both sides), so the paired set is r0 layouts 0-19 (~30
  attempts per side at ~1.5 per layout); vec r1 0-9 is spare (no single-env counterpart unless the owner runs it).
  Owner's wrchk3 (r0 0-5 again on 76e50ae) vs wrchk2 gives a single-env rerun spread R on 0-5 (reported, not gating).
  Rule: the pre-registered one on layouts 0-19 combined; any outcome metric fails -> cancel h1c2w's unstarted launches.
- **Check sizing rule (user 2026-12-11), for every future per-object / fidelity check:** size it so the pre-registered
  rule can be resolved: >= 30 attempts per side (one attempt then <= 0.033 of a rate, well under the 0.10 limits).
  The 9-attempt wrench check (one attempt = 0.111 > 0.10) could only pass with identical counts.
- Wrench one-box open-loop check (objcheck4, pin reference command stream, 98774bb): vec object xy 10.46 mm at the
  end vs floor (single-env repeat) 5.61 mm (1.9x); T1 p95 3.13 vs floor 2.29 mm; C0 PASS. Step trace: first contact
  pipeline step 3142 / vec 3146; then ~19 N sustained rod force on both sides for 4 s with the wrench nearly still
  (dxy <= 0.02 mm: the pin's command stream wedges the rod against the wrench, not a push the planner would make);
  at 17.6 s the vec contact releases ~1 s earlier than the pipeline's -> 0.5-1.1 mm / 1-2 deg, later touches -> 10 mm.
  Diagnostic only (the floor itself is 5.6 mm here); the decision is the closed-loop rule on layouts 0-19.
- 13:50 pin status: 645/868. **The 3 h sizing was wrong for the pin:** L264 (42 jobs) had 5 done after 2.2 h (sim
  ~400 s, 0.05 sim s / wall s); L213 timed out 49/91, L215 62/84 at 3.8 h, L217 20/77 at 3.2 h. Mechanism: the pin
  run-length distribution was 55 % censored (341/623 unfinished runs), and the long ones were resampled only from
  shorter finished runs; observed pin per-env cost ~1.2 s per sim s (model 0.63). Long pin episodes (> ~600 s sim)
  cannot finish in a 4 h launch with ~14 envs per process. Action: L266 / L267 (15 min in) cancelled; missing runs of
  L213, L266, L267 (107) -> L268-L277 (12 jobs = 4 per process, array 24447374); L215, L217, L264 leftovers are
  resubmitted the same way as each ends (pin_leftovers.sh). Resubmits rerun a run from its start (no checkpoint).
- **Enlarged wrench check (one-box, layouts 0-19 r0; 20-29 do not exist): FAIL on F2 -> h1c2w cancelled** (all 16
  launches were still pending, none started; user rule 14:00). 18 paired layouts with attempts (13 and 17 have no
  goals on both sides; fidelity.py now skips 0-attempt runs and lists them), 31 single-env / 35 vec attempts.

  | metric | single-env | vec | limit | result |
  |---|---|---|---|---|
  | F2 goal success | 18/31 = 0.58 | 27/35 = 0.77 | abs diff <= 0.10, 0 in boot 95 % | +0.19, boot [-0.04, 0.41] FAIL |
  | F3 time per goal | 31.3 s | 31.4 s | 20 %, KS p > 0.05 | +0.4 %, p 0.71 PASS |
  | F4 pos / yaw final | 4.81 mm / 0.057 | 4.65 mm / 0.036 | 2 mm / 0.05, KS | p 0.32 / 0.22 PASS |
  | F5 hand / goal-pose graspable | 0.61 / 0.61 | 0.63 / 0.54 | 0.10 | +0.02 / -0.07 PASS |
  | tips | 0 | 0 | | PASS |

  Diagnostics: first plan same 18/18; F1 1.9 s; cycles per attempt 116 single-env vs 66 vec (single-env needs more
  cycles per attempt and reaches fewer goals: vec is the better pusher here, not the worse). **Single-env rerun spread
  (owner wrchk3 vs wrchk2, same code, layouts 0-5):** 6/9 vs 5/9 (-0.11), time per goal -23 %, cycles 83 vs 112: the
  single-env pipeline fails the same rule against itself at n = 9 (F2, F3, F5), so part of the vec/single-env gap
  is the single-env run-to-run spread; no R exists at n >= 30 to apply the floor rule (threshold 1.5 x R).
- **Partitions (user 2026-12-11, 14:40).** Euler's submit filter IGNORES --partition: jobs are routed by GPU model and
  --time (docs.hpc.ethz.ch: "Don't specify partitions"; request a model with --gpus=<type>:1). euler_h1 got
  `--gpu-type`; A100 nodes stay excluded unless an A100 type is requested. Per-group caps (sacctmgr, es_meboldt):
  gpu/4, gpuhe/4, gpupr/4: 230 CPU / 48 GPU each; gpu/24, gpuhe/24, gpupr/24: 121 / 25; */bulk 576 / 120.
  **bulk tier:** not in the Euler docs; scontrol: PriorityTier 250 (4h / 24h: 1000), PreemptMode REQUEUE, same
  nodes as the family. Reading: a low-priority overflow tier whose jobs can be preempted and requeued; NOT used.
  Feasibility tests (3 pin runs each, PDS2H1_s013 seeds 1011 / 13 / 1024, 1 env per launch, 16 CPUs):

  | partition | GPU | first [sg] line after | sim s per wall s (1 env) | crashes | runs |
  |---|---|---|---|---|---|
  | gpuhe.4h (--gpus=nvidia_geforce_rtx_4090:1) | RTX 4090 | 0:44-3:54 (incl. 20 s stagger, container) | 0.53-0.61 | 0 | 3/3 complete |
  | gpu.24h (--time > 4 h) | RTX 2080 Ti | 1:08-2:07 | 0.40-0.44 | 0 | 3/3 complete |
  | gpupr.4h (--gpus=nvidia_a100_80gb_pcie:1) | A100 | pending (Priority; A100 nodes busy) | - | - | - |

  The same 3 runs differ by GPU type (s13: 2/5 goals on 4090, 5/7 on 2080 Ti): GPU type changes trajectories
  (known: not bit-identical across GPU types), hence the random config-to-partition assignment.
  Every run on code >= 95d5eb8 records run_config.json `exec_env` (partition, Slurm job, array task, GPU); the
  pinned batches (h1c1 ea4935c, h1c2 35b5a3d) get it from logs/Lxxx.node (partition + GPU per launch; tag in args).
  **Spread (14:45):** pending pin leftovers L276-L282 -> gpu.24h (array 24452733, same GPU types as gpu.4h, no
  timeout risk); h1c2's 127 pending launches split 50/50 at random (seed 20261211) -> gpu.4h 63 (24452788) and
  gpuhe.4h RTX 4090 64 (24452820); old pending tasks cancelled (--state=PENDING), same launches / code pins.
- Wrench check re-run on the owner's local copies (~/ci_mpc_runs/collider_probe/wrchk3 for layouts 0-5, wrchk4 for
  6-19; identical to my Euler copies for 6-19): single-env 17/31 = 0.548 vs vec 27/35 = 0.771, F2 +0.223 (boot
  [-0.023, 0.461]) FAIL; F3 +3 %, F4, F5 PASS. Same verdict with wrchk2 for 0-5 (18/31, +0.19). h1c2w stays
  cancelled (all 16 launches cancelled while pending at 14:30; nothing queued). Owner note: wrench C3 solve ~547 ms
  median (22 boxes) -> wrench runs much slower than cube / T in any relaunch timing.
- **Known systematic vec/single-env difference: ycb_wrench (one-box model, b4a619a), user 2026-12-11:** at s = 0.13
  vec over-succeeds by ~0.2 (goal success 27/35 = 0.77 vs 17/31 = 0.55 with wrchk3 for layouts 0-5, +0.22, boot 95 %
  [-0.02, 0.46]; +0.19 with wrchk2); time per goal, final pose error and graspability pass; tipping 0 / 0.
  Single-env's own run-to-run spread is not yet measured at n >= 30 (owner runs it, (b)); when it is in, apply the
  floor rule (threshold 1.5 x R) and update this entry. Accepted for H1 (comparisons between configs inside vec).
  Wrench runs are slow: C3 solve ~547 ms median (22 boxes).
- **h1c2w resubmitted (15:10):** same 780 runs, code pinned 98774bb, old 16 launches split into 74 launches of
  9-12 jobs (4 per process: slow wrench solves), random 7:7:4 split (seed 202612112) -> gpu.4h 29 (24456357),
  gpuhe.4h RTX 4090 29 (24456383), gpu.24h 16 (24456406); nice 2000 (after h1c2's cube / T on the 4 h partitions;
  gpu.24h holds no h1c2, so its wrench launches start once the pin leftovers there are done).
- **Caps are lower now (16:25 sacctmgr, es_meboldt):** gpu/4 and gpuhe/4 and gpupr/4 144 CPU / 36 GPU / 415 GB,
  gpu/24 86 CPU / 22 GPU / 249 GB (were 230 / 121 at 14:40: the group caps move). With 30-CPU tasks that is
  4 concurrent on gpu.4h, 4-5 on gpuhe.4h, 2 on gpu.24h. The 3 pin leftovers on gpu.24h (90 CPU) filled the cap and
  blocked the owner's isaac_wrchk5 tasks there; h1c2w on gpu.24h (24456406) is HELD until wrchk5 has started.
  Measured launch walls so far: h1c2 gpu.4h mean 35 min (7), gpuhe.4h 4090 mean 31 min (13); wrench check ocw2
  ~25 min per ~5-run launch -> h1c2w ~55 min per ~10.5-run launch (estimate).
- **gpupr.4h (A100) test passed (18:15):** 3/3 runs OK, NVIDIA A100 80GB PCIe (eu-a65-06), first [sg] line after
  0:44-0:48, 0.41-0.42 sim s / wall s per env (same as 2080 Ti on gpu.24h, below 4090's 0.53-0.61); but the jobs
  waited ~4 h on Priority before starting. Row for the table above:
  | gpupr.4h | A100 80GB PCIe | 0:44-0:48 | 0.41-0.42 | 0 | 3/3 |
- **h1c2w on A100 (18:20):** 16 of the 58 pending 4 h wrench launches drawn at random from both 4 h partitions
  (seed 202612113): from gpu.4h 16,21,42,44,48,62,77,86; from gpuhe.4h 45,51,60,63,69,74,83,89. Cancelled there and
  resubmitted with --gpu-type nvidia_a100_80gb_pcie as array 24482556 (same pin 98774bb, nice 2000, --concurrent 4).
  Wrench split now: gpu.4h 21, gpuhe.4h 21, gpupr.4h 16, gpu.24h 16.
- **12-12 10:15 — wrench queue stall (my error).** nice 2000 (meant to order h1c2w after h1c2) was never reset
  when h1c2 drained (01:24): the 21 gpuhe.4h and 16 gpupr.4h wrench launches sat on Priority behind other users for
  ~9 h while gpu.4h / gpu.24h wrench finished (21 + 16 launches, 21-68 min each, mean ~37 min). Fix: nice 0 on
  24456383 (4 started at once); the 16 gpupr launches (same random draw) cancelled and resubmitted on gpu.4h as
  24558849 (gpupr never started any; A100 queue wait was the problem). Lesson: a priority offset needs a release
  step tied to the drain of the batch it was ordering against, like the hold/release for the owner's jobs.
- **Nut: known systematic difference, launched (user 2026-12-12, option 1).** Closed-loop check oc1 vs nutchk1
  (layouts 0-5, 5 paired): vec UNDER-succeeds by ~0.15 (27/37 vs 22/38, interval -0.25 to 0.0) and is slower per
  goal (median 27.8 vs 51.2 s, +84 %; vec ~2x planning cycles per attempt, 148 vs 76); final pose error, graspable
  and tipping pass. Mechanism: the nut yaw splits by 5.3 deg within 0.15 s of the first corner contact (arm and
  forces equal before it), and the trajectories diverge after. Sufficient for the coarse pass, which only selects
  the test-stage contenders (user). h1c2n: 780 runs, 12 launches split into 82 of <= 10 jobs (~40 min target),
  code pinned 0b86d17 (nut code identical to the checked ce716f0: the wrench merge only touches objects with
  explicit mass properties); random 33 / 33 / 16 split (seed 202612121): gpu.4h 24559725, gpuhe.4h RTX 4090
  24559752, gpu.24h 24559757; normal priority (nice 0).
- **Wrench: single-env replicate spread (owner, 2026-12-12).** Single-env goal success is stable across
  replicates: r0 0.55, r1 0.47, r2 0.57; pooled 58/109 = 0.53. Vec's ~0.77 is therefore a real systematic
  difference (vec over-succeeds by ~0.2-0.24), not noise; the known-difference entry above stands, now with R
  measured.
- **12-12 ~10:45 — h1c1 leftovers cancelled (user).** The 51 held h1c1 tasks (arrays 24426255 idx 202-212, 219-242,
  245-251; 24426269 idx 252-259; 24426293 idx 260 = launches of voided cube / T runs only, 0 pin runs) cancelled with
  scancel. h1c2 had no queued tasks left (its wrench / nut entries were cancelled earlier and replaced by h1c2w /
  h1c2n). No result directory touched: Euler h1c1/runs 3501 summary.json (incl. all 868 pin runs), h1c2/runs 5460
  (cube 6 masses + T, complete). Queue after: only vec_h1_h1c2n (81) and vec_h1_h1c2w (37) of mine, plus the
  owner's isaac_pl100a / isaac_smk100.
- **12-12 ~11:00 — coarse-pass backup (user).** Euler scratch: "Files older than 15 days will be automatically
  DELETED without prior notice" (elsewhere on the same page: "after 2 weeks"), no backup, timestamp not stated
  (docs.hpc.ethz.ch/hardware/storage/). Oldest H1 results date from 2026-12-10 -> at risk from ~12-24. Project space
  is backed up (hourly / daily snapshots, 90 days retention). `scripts/vec_env/backup_h1.sh` copies every COMPLETE
  run dir (summary.json) of h1c1, h1c2, h1c2w, h1c2n, oc1, ocw, ocw2 (+ runs/ top-level files, plan.json) to
  ~/ci_mpc_runs/vec_env/h1/<batch>/runs/ and /cluster/project/meboldt/vec_env_h1_backup/<batch>/runs/, never deletes,
  and verifies both copies against scratch: run counts + one md5 per run dir (sums.txt in each copy; round reports in
  ~/ci_mpc_runs/vec_env/h1/backup/). Repeats every ~2 h until h1c2w / h1c2n and the local runner are done, then a
  final round.
- **12-12 — vec T coarse runs start displaced (user check; owner found the same, PROGRESS 2026-12-12).** Authored
  layout pose (object_set_configs.seed_extra, h1c2 pin 35b5a3d) vs the first traj frame (t = 1.0 s, after the spawn
  settle, before the robot moves), all 780 h1c2 T runs (4212 bodies): median 10.7 mm, p90 59.6 mm, max 505 mm; 72 % of
  bodies > 5 mm, 56 % > 10 mm; target T (body 0) per layout median 8.6 mm, > 10 mm in 9 of 20 layouts (worst: L2
  77 mm, L4 36, L17 34, L12 34). Cube control (all 6 masses, 4329 bodies each): 0.00 mm. Mechanism: the 20 T tuning
  layouts overlap under the two-box T colliders (layouts made 12-08 with the old footprint) -> PhysX depenetration
  at spawn; the push-out is chaotic (same layout differs by up to 350 mm across configs / GPUs). The owner measures
  median 16.2 mm at the first goal request. User decision (via owner): T coarse results for selection only, flagged,
  no rerun. Script + rows: ~/ci_mpc_runs/vec_env/tspawn/.
- **12-12 — T coarse pass: keep the good layouts, redo the bad ones (user rule).** KEPT iff all 13 configs x 3
  replicates start from the same scene (every body's first-frame xy within 0.3 mm, max pairwise over the 39 runs),
  no body displaced > 50 mm from the authored layout, and goals in every run. Result (h1c2, pin 35b5a3d):
  **kept 0, 8, 9, 10, 16**; void 1-7, 11-15, 17-19 (15 layouts; 19: spread 0.44 mm, 11: spread 71 mm + 27 runs
  without goals; 2 / 7: identical start but a body thrown 505 / 81 mm; 14: identical start, no goal in any run).
  The owner generates 15 clean replacement layouts; those run 13 configs x 3 replicates on the SAME pinned old setup
  as h1c2 (35b5a3d, stop-and-go 240 Hz), alongside wrench / nut. Evaluation: T = kept + replacements; provisional
  until the replacements are done. Table (~/ci_mpc_runs/vec_env/tspawn/keep_layouts.json):

  | layout | start spread mm | yaw spread deg | max displacement mm | runs without goals | |
  |---|---|---|---|---|---|
  | 0 | 0.155 | 0.13 | 10.5 | 0 | KEEP |
  | 1 | 69.221 | 51.85 | 80.4 | 12 | void |
  | 2 | 0.000 | 0.00 | 504.6 | 0 | void |
  | 3 | 35.733 | 14.65 | 47.4 | 39 | void |
  | 4 | 14.094 | 3.95 | 78.8 | 39 | void |
  | 5 | 6.005 | 3.22 | 35.0 | 0 | void |
  | 6 | 49.078 | 17.19 | 57.4 | 0 | void |
  | 7 | 0.000 | 0.00 | 80.8 | 0 | void |
  | 8 | 0.285 | 0.38 | 6.0 | 0 | KEEP |
  | 9 | 0.017 | 0.01 | 3.4 | 0 | KEEP |
  | 10 | 0.115 | 0.07 | 10.8 | 0 | KEEP |
  | 11 | 35.284 | 23.07 | 46.8 | 27 | void |
  | 12 | 350.038 | 60.15 | 362.6 | 36 | void |
  | 13 | 39.255 | 27.87 | 59.0 | 0 | void |
  | 14 | 0.046 | 0.04 | 6.3 | 39 | void |
  | 15 | 11.982 | 10.77 | 47.4 | 39 | void |
  | 16 | 0.146 | 0.15 | 12.7 | 0 | KEEP |
  | 17 | 63.848 | 42.62 | 104.2 | 0 | void |
  | 18 | 3.418 | 1.77 | 16.2 | 0 | void |
  | 19 | 0.444 | 0.28 | 11.0 | 0 | void |
- **12-12 — coarse-pass evaluation, complete batches (pin h1c1, cube 6 masses + T h1c2).** Working copies (hard
  links) of the verified backups in ~/ci_mpc_runs/vec_env/h1/coarse_eval/ (SUMMARY.md, tables.md, figures). 0 invalid
  runs. Selection (select_h1 at 7e4271b): pin 0.13, cube 5 g 0.13, 22.6 g 0.043, 50 g 0.13, 200 g 0.13, 500 g 0.13,
  1 kg 0.4 (final); T 0.13 (provisional, 5 kept layouts); global fixed s 0.13, two-scale c_eta 0.13 (provisional,
  need nut / wrench). Mass sweep: the lower edge of the working s band rises with mass; at 1 kg the optimum is 0.4,
  significantly above 0.13 (+0.117, layout-bootstrap [+0.065, +0.173]). The Push Anything loose box is uninformative
  (59-69 % of goals start inside it).
- **12-12 — test-stage pre-approval (user).** Launch without asking once (1) the coarse pass (wrench, nut, T
  replacements) is complete, collected, validated and the final selection follows the pre-registered rule
  (select_h1.py), and (2) the vec 100 Hz plain-lockstep smoke test passed (goals comparable to the old setup, no
  extra tipping, no objects off the table / penetrating, no mid-episode crashes). Otherwise stop and report.
  Design (user, replaces the power cap): FIXED 150 test scenes per unit (pin, nut, T, wrench, 6 cube masses) = the
  first 150 seeds of the unit's list in scripts/h1/scenes/test_seeds.json, the same scenes for every arm (paired),
  1 replicate; arms pH (part scale), best global fixed s, best per-object s, best two-scale; an arm that equals another
  runs once. No run cap; exact count reported at launch. power_h1.py: achieved power per comparison reported with
  the results. 100 Hz plain-lockstep code; all working partitions + the workstation (one launch at a time, 24 CPUs,
  nice 19; the owner's setup switch is done); normal priority; backup_h1.sh extended to the test batches; final
  selection table to PROGRESS at launch.
- **12-12 — vec 100 Hz plain-lockstep smoke test: PASS (test-stage condition 2).** Code eea093b (sg_vec ported to
  plain lockstep, physics settings = ref 100 Hz) vs old 0b86d17 (240 Hz stop-and-go), same runs, RTX 2080 Ti,
  `--procs 1`. Results: ~/ci_mpc_runs/vec_env/smk100/ (eval/compare.py, compare.txt, compare.json).
  - 16-run smoke (each object's provisional best s, layouts 0 and 1, 1 env / 8 CPU): goals 76/79 (0.96) vs old
    74/86 (0.86); first goals 15/15 vs 15/16; tip events 1 vs 1 (pin s0; runs with a body tipped at the end 0 vs 1);
    no body off the workspace; body height never below its start by more than 0.02 mm (no penetration); all 16
    runs complete, no mid-episode crash (Kit startup crashes, retried, 2 new / 5 old launches). T layout 1 has no goal
    in the new run (0/0 vs 1/2): void layout, its displaced start differs.
  - Packed (cube s013, layouts 0-19, 5 launches of 7/5/3/3/2 jobs, 16 CPU): goals 68/70 vs 68/71, first 20/20 vs
    19/20, 0 tip events, nothing off the table or penetrating.
  - Timing (sim s per wall s, summed over launches): 1 env 0.712 vs 0.427 (x1.67), per CPU 0.089 vs 0.053; packed
    1.917 vs 1.366 (x1.40), per CPU 0.120 vs 0.085. Share of wall, new vs old (1 env): physics 0.49 vs 0.74
    (physics_net 0.36 vs 0.53), controller 0.13 vs 0.21, state 0.15 vs 0.05, planning 0.23 vs 0.14, Episode.step
    0.03 vs 0.02, goal setter 0.03 vs 0.02; packed: physics 0.39 vs 0.68, controller 0.10 vs 0.21, planning 0.35 vs
    0.18. In vec the 100 Hz switch pays (fewer physics steps and controller calls per sim s); the planner is now the
    second-largest share, so packing more jobs per launch gains less than before.
- **12-12 — T replacements h1c2t prepared, held for the owner's spawn-check pass list.** Owner: spawn1* never ran
  physics (solver-intent check, SPAWN configs expected osqp; fixed b445dea), resubmitted as spawn2*; overlap check
  clean (0 overlap, min gap 1.03 mm). Code: branch h1c2t-pin d9bdab3 = 35b5a3d (h1c2's pin) + declutter_layout /
  seed_extra lookup (as 9047da1) + scripts/h1/scenes/tuning_layouts_pa_T_v2.json; seed_extra of seeds 320-339
  identical to vec-env (md5). Plan ~/ci_mpc_runs/vec_env/h1/h1c2t/plan.json (code_commit set to d9bdab3 before the
  first submit): 13 variants x 3 reps x seeds 320-334 = 585 runs, 14 launches. Seeds that fail the spawn check are
  replaced from 335-339 and re-planned before submitting.
- **12-12 14:3x — h1c2n incident: task 24559725_18 (L018, eu-g3-066) FAILED (signal 11 after 41 min).** p0 and p1
  finished (46 progress lines each); p2 segfaulted at Kit startup (carb.tasking, exit 139) before simulating. 1
  missing run -> resubmitted as launch 94, job 24588399 (4090, gpuhe.4h, pinned 0b86d17).
- **12-12 15:2x — h1c2t submitted (T replacements).** Owner spawn check (single-env, 100 Hz, 10 s rest): 14/15 pass
  (every body within 0.0001 mm of its layout pose); seed 329's Euler job died at container start (cluster fault),
  rerun by the owner (24594131), spare 335 replaces it if it fails; spares 335-339 pass. Note: the old T layouts 0-19
  all FAIL this check (3.1-18.3 mm at spawn, the kept 0 / 8 / 9 / 10 / 16 included): the kept layouts start displaced
  but identically across configs (the keep rule), the replacements start on their layout poses. Submitted 320-328 +
  330-334 = 546 runs, 13 launches, code d9bdab3 (verified on Euler: only object_set_configs.py and the v2 layout json
  differ from h1c2's code): 24594173 (gpuhe.4h, RTX 4090, launches 0,2,...,12) and 24594178 (gpu.4h, RTX 2080 Ti,
  1,3,...,11), 30 CPU, --procs 3, %4 each. backup_h1.sh default batches + backup loop + failure watcher include
  h1c2t. Seed 329: 39 runs to add when the owner's result arrives.
- **12-12 — h1c2t seed 329 added.** Owner: 329 passes the spawn check (within 0.00003 mm), so all 15 replacements
  320-334 pass and no spare is used. Its 39 runs were appended as launch 13 (job 24594505, gpuhe.4h, d9bdab3); h1c2t =
  585 runs. T in the final selection = kept 0, 8, 9, 10, 16 (displaced 3.1-18.3 mm at spawn, identically across
  configs) + 320-334 (on their layout poses).
- **12-12 20:37 — h1c2n launch 60 moved to the workstation.** Task 24559725_60 started 18:05 on eu-g3-075 (TITAN
  RTX, node load 18 at start) and ran at 0.05-0.07 sim s / wall s per env (~10x slower than usual): 3/10 runs after
  2.5 h, 4 h limit at 22:05. The 3 finished runs were synced, the task cancelled and the launch rerun locally with
  --skip-done (local_h1.sh FORCE, 0ec253d; executor = local). Final backup + final pipeline wait for it.
- **12-12 ~21:00 — nut / wrench vec 100 Hz smoke (test-stage condition 2), criterion fixed BEFORE the results.**
  The 16-run vec smoke had no nut / wrench runs (no provisional s then); the owner's single-env nut smoke had 1 tip
  event per new run (2/16 attempts vs 0 old). Batch smknw100v (job 24626112, code ad90783, RTX 4090): s013 r0,
  layouts 0-19, nut + wrench = 40 runs. Baseline = the same runs of the old setup (h1c2n / h1c2w s013 r0): nut 11/141
  attempts with a tip (0.078), success 83/141, first 11/20; wrench 0/35, success 25/35, first 12/18 (all 3 reps: nut
  24/417 = 0.058, wrench 0/113). PASS if (a) the share of attempts with a tip event is not higher than the old r0
  share at one-sided Fisher p < 0.05, for nut and wrench separately; (b) goal success within the old r0 rate's
  range of chance: not lower at one-sided Fisher p < 0.05; (c) no body off the table / below its start height by
  > 1 mm; (d) no mid-episode crash (startup crashes retried). Mechanism (old vec nut, all variants): 381/389 tip
  events have the rod within the tipped nut's footprint (median 4.3 mm from its centre) and ~5.6 mm above its pushing
  height, i.e. on the top face during reposition / settle (~/ci_mpc_runs/vec_env/tipmech/): a planner issue present in
  the old setup as well.
- **12-12 21:40 — correction to the launch-60 note:** L060 is slow mainly because of its content, not only the node:
  all 10 jobs are nut pO (released-like osqp, no switch) runs, planner-bound (plan 3008 of 3508 s wall locally;
  0.10-0.13 sim s / wall s per env on the workstation vs 0.05-0.07 on eu-g3-075). Expected done ~22:30-23:00. pO is
  not a selection / test candidate, but the final pipeline still waits for it (coarse pass complete = condition 1).
- **12-12 22:3x — nut / wrench vec 100 Hz smoke: FAIL (condition 2) -> test stage NOT launched, reported to the user.**
  smknw100v (40 runs, all complete, no crash) vs old h1c2n / h1c2w s013 r0 (eval/compare_nw.py, compare_nw.txt):
  - nut PASS: attempts with a tip 5/141 (0.035) vs 11/141 (0.078), one-sided p 0.97; success 105/141 (0.745) vs
    83/141 (0.589); first goals 17/20 vs 11/20; nothing off the table; min height change -0.34 mm.
  - wrench FAIL (object left the table): layout 7, attempt 0 (target body 3, goal 30 mm from its start): during c3
    pushing (clock ~49-52 s) the rod drove the wrench AWAY from the goal in +y, from y 0.27 to 0.39 m and over the
    table edge; it fell 200 mm (to the floor) and the attempt timed out. Tip share 1/37 vs 0/35 (p 0.51); success
    35/37 (0.946) vs 25/35 (0.714); first goals 17/18 vs 12/18. Old setup: 0/780 h1c2w and 0/739 h1c2n runs with a
    body falling > 50 mm (offtable.py); 1/20 here (one-sided Fisher p ~0.025).
  - The 16-run smoke's off-table check (|y| > 0.6 m) was too loose; replaced by the height drop (> 50 mm). Re-checked
    all smoke batches with it: no other fall.
- **12-12 22:45 — H1 coarse pass FINAL (condition 1 met).** Final backup 22:42 VERIFY OK (h1c1 3501, h1c2 5460, h1c2w
  780, h1c2n 780, h1c2t 585 complete runs, 0 mismatches). final_pipeline.sh on hard-linked copies: 0 invalid; labels;
  incidents (crashes / hangs all retried; logs fetched for h1c2 / h1c2w / h1c2n / h1c2t). select_h1: 7888 runs used,
  585 void, complete. Global fixed s 0.13 (0.732), best two-scale c_eta 0.043 (0.541 vs 0.517, decided by the nut);
  per unit 0.13 except cube 22.6 g 0.043 and cube 1 kg 0.4 (ties to the centre: pin 1.49, nut 0.043, cube 200 g
  0.043). Identical to the owner's independent selection (their T s0.005 had 2 runs missing). Sizing (user rule):
  3840 test runs (manifest ~/ci_mpc_runs/vec_env/h1t_manifest.json). Test stage NOT launched (condition 2, wrench
  off the table) -> user decision. ~/ci_mpc_runs/vec_env/h1/coarse_eval/SUMMARY.md.
