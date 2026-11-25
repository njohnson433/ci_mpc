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

## Next session (after 2026-11-24): position-control LLC + pin-tracker check

1. **Franka position control (`llc_mode: joint_position`)**, free space only first: hold a pose 10 s, slow lines (10-50 mm/s)
   at push height in x / y, a repositioning-like move. Check: tip vs set-point (expect < 0.5 mm, impedance had 2.3 mm + 1 mm),
   no `discontinuity` / `communication_constraints_violation` reflexes, no ringing. Then gentle single-pin pushes.
2. **Pin-tracker drift test (no pushing)**: park one pin, move the tool at push height 30-60 mm past it at 20-50 mm/s in 4
   directions, log /perception/tracks. A still pin must not move. src-f1 11-24 (offline, untouched push prefixes, n 124):
   the track shifts ALONG the arm motion with a time offset Delta = +14 ms [8, 19] (per run +16..+30 ms in 5/7) =
   0.4 mm at 30 mm/s, 1.5-3 mm at push-onset speeds (50-100 mm/s). (An earlier "pin moves ~20 mm before contact" was an
   onset-detector artefact, retracted.) Cause: wrist Gemini 'system time' image stamps (receive time) -> FK at the wrong
   time. The sweep with camera linear + angular velocity gives Delta; fix = device timestamps or q_at(stamp - Delta).
3. **Clutter pushes with PDGlsRCside** (Isaac 11-25, 2 passes x 22 scenes incl. 11 held-out real clusters: 0 timeouts in
   245 pushes vs PDGlsRC 14 / 274, graspable equal (149 / 148 of 160), scene time ~35 % shorter). On the honest stack add:
   `--set cp.repos_eval_contact=0.001 --set "cp.policy_c=(-1.0,2.0,2.0,2.0,0.0,0.0,0.0,0.0,0.0,0.0)"
   --set "cp.policy_r=(-1.0,2.0,0.0,0.0,0.0,0.0)" --set "cp.policy_s=(1.26,0.0,0.0)"` (policy_c / policy_r = the hand
   rules; policy_s = candidate cost x 0.28 behind the pin, x 3.5 in front). Compare with 1757 / 1809 / 1905 via
   `scripts/real/honest_run_stats.py` (static share, repos/push, tip side).
   Watch (src-f1 11-25): repos per push (Isaac 4.5) and its time cost; share of repos landings BEHIND the pin (robot
   honest baseline 26 %). The preference does not depend on the LLC: run it on impedance if position mode is not ready.
