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
`~/ci_mpc_runs/real/mpc_free/tool_1733/tipcal/tool_tip.yaml` (tool_1733: SAM two-ray + ZED side view, tip z 274.3 mm, ZED spread 1.37 mm; tool grip with
`tool grip tipcal --grip-countdown 10`).

Current robot stack (baseline):

    mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_1733/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
      --set cp.buffer_distance=0.010 --set cp.sample_clearance=0.008 --set cp.eval_workers=4 \
      --set cp.progress_drop=0.1 --set cp.progress_loops=64 \
      --set cp.c3_vertical_first=0.002 --set cp.repos_vertical_descent=True --ff-adapt on

Honest planner (PDGls): same, plus the four model settings, ForceAdapt off:

    mpc_free_space_session.sh pinpush --tool ~/ci_mpc_runs/real/mpc_free/tool_1733/tipcal/tool_tip.yaml --pin-hint auto --admm 8 \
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
