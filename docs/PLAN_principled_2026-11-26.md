# Principled fixes for the pin-pushing stack (plan, 2026-11-26)

User request (2026-11-25 evening): take the day's learnings and solve the problems with mathematical methods, MPC tuning or
RL instead of heuristics, in simulation first. This document is the plan; results go into `PROGRESS.md`.

## What the robot showed on 2026-11-25 (inputs to this plan)

| Problem | Measured mechanism | Evidence |
|---|---|---|
| Stalls in contact | C3 plans a sub-mm press on a contact it perceives with 1-3 mm error; its model says the 23 g pin slides at ~0.1 N. Impedance adds a ~2.3 mm steady offset that swallows C3's lead | 1819 push 3: tip tracks set-point to 0.1-0.3 mm (jointpos), ee_gap -0.5..+0.7 mm, lead 0.2 mm for 4 s; wrist video shows contact. 1546 lead 1.83 mm, offset 2.48 mm. Integral (`--push-integral on`) halves standoff / push (1848 0.8 s vs 1546 1.3 s) |
| Plan / horizon jumps | Pin estimate jumps under occlusion (single camera, tip near the pin), then two cameras disagree by 10-12 mm and the fused pose flips 2-3 mm / 4-5 deg every 30-50 ms | 1848 replay 117.2-118.8 s: track 19.5 mm / 26 deg in 0.3 s, tip ends 2.1 mm from the tracked centre (impossible) |
| Jerky motion | Plan switches every 55-70 ms, repositioning start / stop, set-point resets at 200 Hz, estimate jumps | user observation; not yet decomposed |
| Bad push sequence | Greedy one-step planner + search only when greedy fails; cost has no risk term | 1848 376.6 s: pin 7 pinched by pins 4 and 5 (clearance 2.3 mm; 6.3 / 4.2 mm with one removed); greedy chose one 70 mm push of pin 7 through the cluster (cost 155) -> neighbour hit |
| Multi-object | 267 ms / cycle with neighbours as bodies; no cost on neighbour motion | pinpush_0946 |

Solved on 2026-11-25 (infrastructure, not part of this plan): 1 kHz link (ksoftirqd/14,15 FIFO 90, NIC IRQ + franka stack on
CPUs 10-15, CM 1001 Hz, robot_time filter clock), plan-check joint-limit start rule.

## Why simulation-based tuning failed so far

push_env calibration failed four times (calibrate_env, replay_calib, robot_replay_calib, honest_replay_calib pass 1-3);
honest CMA gave no gain. Every pass fitted 2-4 parameters of the whole stack at once against pooled push statistics.
Missing from the plant: the impedance offset / dead band / integral, occlusion-dependent perception errors (jumps,
camera disagreement), and stick-slip breakaway. A model that lacks the dominant effects cannot be fitted by any grid.

## Phase 0 - calibrated simulator (prerequisite; gates Phase 1 and all RL)

Principle: identify each subsystem from the data that isolates it, then validate the COMPOSED simulator on held-out runs.
Only parameters that no subsystem experiment isolates are inferred jointly (simulation-based inference).

0.1 **Real push dataset** (`scripts/rl/real_push_dataset.py`): every logged pinpush push (89 runs, 264 pushes on
    2026-11-25) with its settings (controller, ff-adapt, push-integral, planner stack) and per-push statistics computed by
    ONE function shared with the simulator (static share, stall-length distribution, progress, repositions, behind /
    front shares, neighbour stops, landing).
0.2 **Controller model** from robot_state + traj: tip vs set-point in free space and in contact, steady offset and dead
    band per direction, integral dynamics (with `--push-integral`), position-control tracking. Output: a tip model
    (spring-damper + bias + Coulomb + integral) with fitted parameters and residual statistics.
0.3 **Perception model** from pin_tracks: noise vs number of cameras and tool distance, jump rate and size under
    occlusion, two-camera disagreement, latency. Ground truth proxies: static pins (scan vs track), non-penetration of
    the measured tip, scan-to-scan consistency.
0.4 **Contact / friction** (the only jointly inferred block): pin-table static / kinetic friction, tip-pin friction,
    contact compliance, breakaway force. Simulation-based inference (neural posterior estimation, `sbi`) on the push
    statistics of 0.1, with 0.2 / 0.3 fixed. Posterior, not a point estimate.
0.5 **Acceptance (fixed before running)**: fit on runs up to 2026-11-25 18:00, held out pinpush_1819 / 1834_2 / 1842 /
    1848. Pooled static share within 10 points, stall-length median within 50 %, repositions per push within x0.6-1.6,
    neighbour-stop rate within 10 points, for impedance with and without the integral AND jointpos. The simulator must
    reproduce the integral's effect (sign, >= half the size).

## Phase 1 - stalls: estimation + robust MPC

1. Moving-horizon estimator: pin pose, perception gap bias and effective pin friction from tip motion, pin motion and
   wrist force, with complementarity constraints (contact-implicit estimation). C3's model takes the estimates, so a
   stuck pin raises the estimated friction and C3 itself plans a deeper press.
2. Chance-constrained C3: planned contact force >= breakaway with probability p under the estimated gap uncertainty;
   penetration scales with the uncertainty.
3. Tip dynamics in C3's LCS = the identified controller model (0.2), replacing the rigid tip (qd_k_ee=2500 lost:
   stiffness without the bias / dead band).
4. Bayesian optimisation of C3 weights (cost weights, horizon, ADMM rho, contact weights) on the calibrated simulator
   over the Phase-0 posterior; objective Pareto front of success, time, static share, jerk.

## Phase 2 - perception as a probabilistic estimator

Physics-consistent filter (factor graph or constrained UKF): quasi-static pin unless in contact, tip-pin
non-penetration, occlusion-dependent measurement noise (0.3), Mahalanobis gating from the filter covariance,
probabilistic data association for disagreeing cameras. The covariance feeds Phase 1's chance constraints.
Test: replay of logged camera data; no jump at 1848 117.2 s, camera disagreement resolved by contact consistency.

## Phase 3 - smooth motion

3a. Offline jerk decomposition on 1842 / 1848 by source (plan switch, repositioning, estimate jump, set-point reset).
3b. MPC plan continuity: input-rate / set-point jerk cost and continuity of position, velocity, acceleration with the
    previous plan's first segment. Repositioning: jerk-limited time-optimal path parameterisation (TOPP-RA style).

## Phase 4 - push sequence as stochastic planning

MDP over pin layouts with stochastic push outcomes. Outcome model p(outcome | push length, clearance along the path,
contact side, ...) learned from logged real pushes (0.1) and the calibrated simulator. Planning by expected cost-to-go
(MCTS / A* with expected-cost heuristic, 2-3 pushes deep). Offline benchmark against the current planner on the 34
clusters of 2026-11-19 and today's recorded layouts.

## Phase 5 - multi-object C3

Neighbour displacement in C3's cost; speed via contact-pair activation within the horizon's reach, batched (GPU) ADMM and
a learned warm start (`c3_student`, DAgger on C3 solutions from the calibrated simulator). Isaac clutter suite first.

## RL: where it fits

Residual RL on C3's output and RL-chosen MPC parameters, trained with domain randomisation over the Phase-0 posterior;
learned outcome / value models for Phase 4. No end-to-end RL replacement of C3 before Phase 0 passes (lesson of the
honest CMA: learning in an uncalibrated simulator fits its artefacts).

## Order and gates

| # | Work | Robot? | Gate |
|---|---|---|---|
| 0 | calibrated simulator | no (logs) | 0.5 acceptance on held-out runs |
| 3a | jerk decomposition | no | ranked sources |
| 2 | probabilistic tracker | replay | no jumps on logged data |
| 1 | MHE + chance-constrained C3 + BO tuning | sim, then robot | sim static share <= robot's, then robot A/B |
| 4 | stochastic sequence planner | no | beats the current planner offline |
| 3b | plan-continuity MPC + TOPP | sim, then robot | jerk down, success not lower |
| 5 | multi-object C3 | Isaac, then robot | neighbours displaced less, < 50 ms / cycle |
