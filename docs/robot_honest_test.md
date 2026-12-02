# Robot test: honest C3+ (PDGls) vs the current robot stack (2026-11-24)

Purpose: first robot A/B of the honest planner (no table-friction variables + exact-rollout plan states, no ForceAdapt)
against the current robot stack (Push Anything's C3+ with ForceAdapt). Background:
- `docs/research/propulsion_artifact_proof.md`;
- push_env: 62 % vs 33 % success;
- Isaac hab1: 88 % pushes reached, 188 s per scene, vs 88 % at 307 s (PDGffa) and 56 % at 388 s (Push Anything without ForceAdapt).

## Before

- **Stop or pause the Isaac queue.** No Isaac or MPC load while the robot runs (CLAUDE.md, communication reflexes). Finished
  runs are kept and the batches resume later.
- **Fake-robot dry run** (`scripts/real/honest_fake_check.py`, result in PROGRESS). It checks the code path only: the fake pin
  has no static friction.
- **Usual session start:** tool grip, `tipcal`, `zedcheck`. The table tilt check (`--table-tilt-max`) is as last time.

## Commands

Both use the last robot settings (pinpush_0937), only the planner changes. Today's tool: `<TOOL>` =
`~/ci_mpc_runs/real/mpc_free/tool_1746/tipcal/tool_tip.yaml` (tool_1746, ruler tip length 269.1 mm; grip countdown 10 s is the default).
Add `--table-tilt-max 1.5` (ZED table tilt 1.03 deg after the 11-24 recalibration).

Current robot stack (baseline):

    mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_1746/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt on

Honest planner (PDGls): same, plus the four model settings, ForceAdapt off:

    mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_1746/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt off \
      --set pp.quasi_dynamic=True --set pp.ground_model=limit_surface --set pp.ls_v_nom=0.1 \
      --set c3.x_from_rollout=True

Optional extra lever, only after the plain honest run: `--set pp.qd_k_ee=2500`. This matches the planner's tip
stiffness to the robot's K. Check it in push_env first.

## Protocol (~1 h)

1. **Single pins** (the clean test of the press):
   - 2 isolated pins, 8 pushes each;
   - alternate honest / baseline on the same starts and goals, so calibration drift cancels.
2. **One declutter scene per stack:** the same layout, re-laid by hand, and the same pin_plan.
3. **Watch on the honest runs:**
   - peak force: the 8 N abort stays on;
   - launches: the plan now drives the tip into the pin, about 9 mm per 0.9 s;
   - any new abort reason.

## Metrics

- per push: reached / not; time; share of near-pin time with the pin static; repositionings; peak force; launch (> 8 mm in 0.6 s);
- per solve: plan vs exact-physics vs real pin travel. `scripts/real/propulsion_page_export.py` on the run gives the same
  replay page as for pinpush_1216.

## Next session (after 2026-11-25): PDGlsRCside on Franka position control, directly in a clutter run

User 11-25: no separate free-space test; position control is checked in the normal run (the session's hold before the
first push is the free-space check). Tool: tool_0856 (11-25 08:56, ZED 266.1 mm vs ruler 266.3 mm). Controller build is current (4118238, built 11-24 20:28; sources unchanged since).

    PARAMS=~/franka_ros2_ws/src/ci_mpc/scripts/real/controller_configs/real_robot_controllers_push_jointpos.yaml \
    mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_0856/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
      --table-tilt-max 1.5 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt off \
      --set pp.quasi_dynamic=True --set pp.ground_model=limit_surface --set pp.ls_v_nom=0.1 \
      --set c3.x_from_rollout=True \
      --set cp.repos_eval_contact=0.001 \
      --set "cp.policy_c=(-1.0,2.0,2.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0)" --set "cp.policy_r=(-1.0,2.0,0.0,0.0,0.0,0.0)" \
      --set "cp.policy_s=(1.26,0.0,0.0)"

- **First minute = position-control check.** Controller log must say `llc_mode joint_position` (not EMULATED). During
  the hold and the first moves: no `discontinuity` / `communication_constraints_violation` / joint-limit reflexes, no
  ringing or buzzing, tip vs set-point < 0.5 mm (impedance: 2.3 mm offset + 1 mm). Any reflex or audible vibration ->
  stop, rerun without `PARAMS=` (impedance); PDGlsRCside does not depend on the LLC.
- **Contact is stiffer now**: position control does not yield like K 2500 impedance, so wrist force on a jammed pin
  rises faster. Keep a hand on the stop for the first pushes; watch f_xy in honest_run_stats (honest runs on
  impedance: median peak |f_xy| 3.1-3.9 N per push).
- **What PDGlsRCside should show** (Isaac 11-25, 2 passes x 22 scenes: 0 timeouts in 245 pushes vs 14 / 274 for
  PDGlsRC, graspable equal, scene time ~1/3 shorter): repos per push (Isaac 4.5) and its time cost; share of repos
  landings BEHIND the pin (robot honest baseline 26 %); static share (honest 30-32 %). Compare with 1757 / 1809 / 1905
  via `scripts/real/honest_run_stats.py`.
- **Pin-tracker drift test** (still open, 5 min, no pushing): park one pin, move the tool at push height 30-60 mm past it
  at 20-50 mm/s in 4 directions, log /perception/tracks. A still pin must not move. src-f1 11-24 (offline, n 124): track
  shifts along the arm motion with Delta = +14 ms [8, 19] (0.4 mm at 30 mm/s, 1.5-3 mm at push onset). Cause: wrist
  Gemini 'system time' stamps -> FK at the wrong time; fix = device timestamps or q_at(stamp - Delta).

## Next session (after 2026-11-25 15:40): recalibrated cameras, tool_1531, measured table height

- Calibration 11-25: ZED moved (~238 mm / 3.6 deg) -> new pose from 3 ChArUco placements (hold-out 0.12-0.71 mm); wrist
  cameras had drifted again (cam-vs-cam 3.5-4.2 mm) -> hand-eye + joint offsets refit (0.39-0.57 mm). Both installed
  (63f6b87). Tool re-gripped: tool_1531, ZED side view 269.4 mm vs ruler 269.3 mm (with table 2.5 mm).
- Table: 2.5 mm in the arm's kinematic frame (ZED + ruler tool lengths agree only there; wrist depth 2.5 mm; no sheet
  under the pins, user: the base stands on the table -> a ~2.5 mm offset of the kinematic zero). Use it explicitly for the
  runner AND the pin tracker (the runner passes it on): --table-z 0.0025. The ZED plane is still printed at startup
  ("ZED table in the region") as a check of the new ZED pose: expect ~2.5 mm, tilt << 1 deg.

    ~/franka_ros2_ws/src/ci_mpc/scripts/real/mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_1531/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
      --table-tilt-max 1.5 --table-z 0.0025 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt off \
      --set pp.quasi_dynamic=True --set pp.ground_model=limit_surface --set pp.ls_v_nom=0.1 \
      --set c3.x_from_rollout=True \
      --set cp.repos_eval_contact=0.001 \
      --set "cp.policy_c=(-1.0,2.0,2.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0)" --set "cp.policy_r=(-1.0,2.0,0.0,0.0,0.0,0.0)" \
      --set "cp.policy_s=(1.26,0.0,0.0)"

- **Planner default from 2026-11-27 (user decision): plain C3+ with a fixed LCS scale (Isaac `PDGc3pN7A16FIX`).**
  Same command as above, but drop the four limit-surface lines (`pp.quasi_dynamic`, `pp.ground_model`, `pp.ls_v_nom`,
  `c3.x_from_rollout`) and use `--admm 16 --set c3.scale_fixed=0.043`. λ stays a decision variable. The fixed scale
  stops the per-mass scaling from making slip ~1/m² stiffer, which kept the pusher back. Isaac s0-21: 80/114 goals vs
  9/166 with scaling on, and 90/109 for the limit-surface stack (PROGRESS 2026-11-26 ~22:45). Not yet run on the robot.

    ~/franka_ros2_ws/src/ci_mpc/scripts/real/mpc_free_space_session.sh pinpush --tool <tool_tip.yaml> --pin-hint auto --admm 16 \
      --table-tilt-max 1.5 --table-z 0.0025 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt off \
      --set c3.scale_fixed=0.043 \
      --set cp.repos_eval_contact=0.001 \
      --set "cp.policy_c=(-1.0,2.0,2.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0)" --set "cp.policy_r=(-1.0,2.0,0.0,0.0,0.0,0.0)" \
      --set "cp.policy_s=(1.26,0.0,0.0)"

  z_push stays at the default 8 mm: with the correct table that is really 8 mm above the table (11-25 0908 was ~11.5 mm).
- camera_2 stalled silently again (15:22, no driver error); replugging fixed it. Both Geminis are on USB bus 2 (one
  controller): if it recurs, move one to another controller.

## Candidate (NOT yet validated in Isaac, 2026-11-30): Push Anything settings + corrected LCS scale (Isaac PDGc3pPAFIX)

Same as the 2026-11-27 FIX command, but with DAIRLab's solver / switching settings: `--admm 3`, rho 3, progress
0.5 over 16 loops, hand switching rules, no `repos_eval_contact`. Run only if the Isaac A/B against FIX holds up.

    ~/franka_ros2_ws/src/ci_mpc/scripts/real/mpc_free_space_session.sh pinpush --tool <tool_tip.yaml> --pin-hint auto --admm 3 \
      --table-tilt-max 1.5 --table-z 0.0025 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set c3.rho_scale=3.0 --set cp.progress_drop=0.5 --set cp.progress_loops=16 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt off \
      --set c3.scale_fixed=0.043

## R1844 (robot setting of 2026-12-01, 33 / 46 pushes over 8 runs; reconstructed from pinpush_1854 args)

Push Anything's parameters + s 0.043, multi-object, object-pair seeding, "prefer behind", our clearances, reach and
descent guards. The session adds the pin defaults (mass, z_push, max force, ...) itself.

    ~/franka_ros2_ws/src/ci_mpc/scripts/real/mpc_free_space_session.sh pinpush --tool <tool_tip.yaml> --pin-hint auto \
      --admm 3 --g-scale 1.0 --multi 1 --table-tilt-max 1.5 --table-z 0.0025 --ff-adapt off \
      --set cp.extra_stay=1.0 --set pp.mu_oo=0.3 --set cp.sample_objects=primary \
      --set c3.rho_scale=3.0 --set cp.w_Q=80.0 --set cp.w_Q_pos=50.0 --set cp.progress_drop=0.5 --set cp.progress_loops=16 \
      --set cp.buffer_distance=0.008 --set cp.sample_clearance=0.0075 --set cp.repos_height=0.1064 \
      --set "cp.sample_parts=()" --set cp.obstacle_clearance=-1.0 --set c3.scale_fixed=0.043 --set c3.seed_oo=True \
      --set "cp.policy_s=(1.26,0.0,0.0)" --set cp.reach_min=0.15 --set cp.c3_vertical_first=0.002
