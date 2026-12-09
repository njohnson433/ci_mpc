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
