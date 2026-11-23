# Task: make multi-object C3+ work for pins (planar quasi-static, fixed-load table friction)

Handoff spec, written 2026-11-23 by src-f1 for another session. Read `docs/PROGRESS.md` (entries 2026-11-19 .. 11-23
cited below) before starting; `CLAUDE.md` and the user's memory rules apply.

## Goal

Multi-object C3+ (the pushed pin AND its neighbours in one LCS, Push Anything's approach to clutter) must produce
physically honest plans for 22.6 g steel pins (39 x 10 mm) lying flat on a table, so it can be used on the real FR3
declutter task. "Honest" = the planned pin / neighbour motion matches an exact simulation of the plan, untouched
neighbours do not move in the plan, and the solve converges. Today it does not (see Evidence), and the user wants it
fixed because neighbours are exactly the situation on the robot.

## Evidence (all measured; do not re-litigate)

1. 2026-11-19 (PROGRESS "multi-object C3 ..." entries, scripts/sim/multi_pin/): with a 2nd pin in the LCS the C3+
   ADMM does not converge (violation 22-27 at 8 rounds vs 1.2 single pin); plans move the pushed pin BACKWARDS 4 mm and
   an untouched neighbour 16 mm away 9-14 mm (phantom); 16 / 32 rounds -> OSQP primal infeasible. The violation sits
   on the GROUND contacts (pin 27, neighbour 19) and pusher-neighbour; the pin-pin pair converges (0.8).
2. 2026-11-19 ~21:30: DAIRLab's own C3+ (pyc3, ~/ext/c3, run via scripts/sim/multi_pin/dair_compare.py) gives the
   same plans on our exported LCS -> algorithmic, not a port bug. Their settings (ADMM 3, rho 3) equally unconverged.
3. 2026-11-21 (scale_pair_test.py): per-contact LCS scaling does not fix it. Root of the single-pin failure: a dynamic
   22.6 g body is a step function of force (stuck below mu m g = 0.10 N, runaway above), converged C3+ plans "no push".
4. 2026-11-21 (qd_physics / qd_plan / qd_warm / qd_sticky): PlannerParams.quasi_dynamic (pusher impedance, objects
   without carried velocity) gives correct physics and, single pin, cold ADMM 3, an honest push (+20 planned / +16 mm
   true). WARM START LOCKS THE CONTACT MODE (user's point, confirmed) -> keep DAIRLab's cold start (delta = w = 0).
   Multi pin with quasi_dynamic, cold ADMM 3: still 11-21 mm phantom neighbour motion (ground contacts unchanged).
5. 2026-11-23 (plan_honesty_robot.py, 20 logged robot states): single-object plans move the pin 2.5-18 mm toward the
   goal by PHANTOM forces while the planned tip stays / backs off / sits in front. The residual unconverged force is
   ~fixed, the motion it buys scales with 1/m (src-40132: DAIRLab Push-T planner 3.6 mm vs 52 mm pusher travel per
   horizon at 22.6 g vs 1 kg). Push Anything uses 1 kg for every object + planned-force feed-forward; 1 kg without the
   feed-forward failed on the robot (pinpush_1647) and in push_env; with feed-forward src-40132 is testing.
6. 2026-11-23 robot pinpush_1724 (--multi 1, baseline stack): 1/4 pushes, timeouts at 120 s, tip path up to 1.1 m
   for 1-14 mm of pin motion, C3+ believes contact (gap 0.5-2.3 mm), solve 316-346 ms.

## Proposed design (the hypothesis to test)

The table contacts are the problem: every pin rests on 3 support points whose NORMAL forces C3+ must solve as
complementarity variables, although for flat-lying pins the normal load is known (m g). Replace them by
**fixed-load planar friction**:

- Opt-in: `PlannerParams.ground_model = "fixed_load"` (default "contact" = today), meant together with
  `quasi_dynamic = True` (lcs.py). Keep the state layout (19 + 13 m) so controller / costs / executor work unchanged;
  hold z, roll, pitch fixed (zero rows / velocities) in the new branch.
- Per body, table friction with known normal load N = m g split over n support points (n = 2-3 along the pin gives
  torsional friction): for each support point, friction directions d_j (4 in the plane) with
  `0 <= lam_j  _|_  gamma + d_j . v_point >= 0` and `0 <= gamma  _|_  mu N_i - sum_j lam_j >= 0`
  (standard LCP friction with a fixed normal, extra slack gamma per point; fits the LCS form E x + F lam + H u + c,
  the mu N term goes into c). No normal-force variables, no vertical complementarity.
- Tip-pin and pin-pin contacts stay Anitescu cones with horizontal normals as today (`kinds` "ee" / "oo"; C3Options
  has per-type projection weights u_lam_oo).
- Quasi-dynamic objects (velocity from the force balance, eps-regularised, nothing carried) -> mass drops out of the
  physics apart from mu m g; pusher = impedance (existing qd branch).

## Acceptance criteria (set before running; stop and report if they fail)

1. Physics (re-linearised exact LCP rollouts, as qd_physics.py): no motion before contact; tip force while pushing
   ~ mu m g (+-20 %); off-centre push rotates the pin; chain: pin A pushed into pin B moves B only after contact and the
   tip feels ~2 mu m g; an untouched neighbour never moves.
2. C3+ on the 11-19 two-pin case (scripts/sim/multi_pin/, 1345 push-1 start, neighbour 16 mm): cold start, ADMM 3 and 8:
   violation comparable to the single-pin case (<= ~2), no QP failures at 16 / 32 rounds, planned pushed-pin progress
   within 3 mm of the exact rollout of the plan, untouched-neighbour planned motion < 1 mm.
3. Logged robot states (pinpush_1724 multi run; src-40132 has a w_init / w_cycle replay of the runner) : same checks,
   plus solve time (target <= the current multi 0.3-0.35 s wall).
4. Closed loop: push_env (scripts/rl/push_env.py, calibrated plant = quasi-dynamic exact LCP pin + impedance / stiction
   arm; it needs a multi-object planner path) vs single-object + executor on the logged pushes; then an Isaac A/B
   (scripts/isaac/c3plus_batch.py, add a config next to PDGexec / PDGffaMulti) on scenes 0-10; then the robot.

## Code pointers

- ci_mpc_planner/ci_mpc_planner/c3plus/lcs.py: PlannerParams (quasi_dynamic, qd_k_ee, qd_eps), LCSFactory.contacts()
  (pair list, kinds, extras = multi-object bodies), build() (qd branch: mobility W, Vu, A without carried velocity).
- ci_mpc_planner/ci_mpc_planner/c3plus/c3plus.py: ADMM (cold start; `warm` arg exists but must not be used to carry
  modes), scale_vec (opt-in per-contact scaling, refuted as a fix), u_lam_oo.
- controller.py: SamplingC3.set_extras / multi state; exec_pin_motion executor (_pin_motion_path uses the PRIMARY body
  only), exec_filter_candidates, c3_z_measured, start_repos. _rollout_cost (qd branch reads self.fac.pp: pool workers
  have no .pp).
- scripts/real/push_c3plus_real.py --multi K (src-40132), scripts/isaac/push_c3plus.py --multi, c3plus_batch.py
  PDGffaMulti / PDGexec.
- scripts/sim/multi_pin/: pair_test4.py (pair LCS physics), admm_sweep.py, plan_compare.py, dair_compare.py (pyc3),
  export_case.py, scale_pair_test.py, qd_physics.py, qd_plan.py, qd_warm.py, qd_sticky.py, plan_honesty_robot.py,
  exec_check_robot.py.

## Rules that bite (from this project)

- Shared ci_mpc tree with other sessions: stage only your own paths, never `git add -A` / `commit -a` / plain
  `git stash` / checkout / reset; everything new behind flags, default off.
- NO heavy local job while the real robot runs (`franka.launch`): reflex stops happened. Wrap any multi-worker run in a
  guard that SIGSTOPs ALL its processes (parent + every worker) while franka.launch runs, or use <= 4 workers.
- push_env spawn workers import the REPO's ci_mpc_planner (sys.path insert) -> A/B via cp / pp switches in one code
  version, not via package copies. Spawn pools need an `if __name__ == "__main__"` guard.
- Isaac: max ~3-4 instances, compare configs only within one batch (RTF depends on load); runs ~3-5 h for 11 scenes.
- User: no fixed offsets / per-object mass tuning; generalizable fixes; record every result + mechanism in PROGRESS.md;
  honest negative results; commit working states, push only when asked.

## Result (2026-11-23 ~18:05, ci-mpc-e2)

Criterion 1 PASS, criterion 2 FAIL -> stopped. See PROGRESS 2026-11-23 ~18:05. Short: fixed-load table friction gives
correct physics (fl_physics.py) and removes the QP failures, but C3+ plans still move the untouched neighbour 11-35 mm
at ADMM 3 / 8, by the neighbour's own FRICTION variables acting as propulsion (fl_diag.py). The hypothesis "the
normal-force variables are the problem" is refuted; the friction complementarity is. Implementation kept opt-in:
PlannerParams.ground_model="fixed_load", oo_points=2 (line contact, needed for the chain physics).

## Result of option (a), limit-surface mobility (2026-11-23 ~19:30, ci-mpc-e2)

ground_model="limit_surface": physics passes and tracks the Coulomb model; single-pin C3+ now pushes when converged and
no QP fails; two pins: C3+'s predicted states still move the untouched neighbour 10-30 mm at ADMM 3 / 8 (true: 0),
although its inputs are good. Criterion 2 still fails. PROGRESS 2026-11-23 ~19:30 has the table and options.

## Honest states + criterion 3 (2026-11-23 ~21:00, ci-mpc-e2)

limit_surface + C3Options.x_from_rollout (+ C3Plus.relin): criteria 2 and 3 met except "viol <= ~2"; on 20 logged
pinpush_1724 states true pin progress 4-5 mm (Coulomb 6-7) vs 0 for the robot stack, untouched neighbour 0.00 mm,
16/20 within 3 mm of Coulomb, solve 60 ms. Criterion 4 not started (needs src-f1 / src-40132 code paths). PROGRESS ~21:00.
