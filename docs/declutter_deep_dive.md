# Declutter deep dive: why the plans are bad and why they are not followed (2026-11-25)

User, after pinpush_0908 / 0931: "the high level planner gives bullshit plans, and then the tracking of the plan" - no
more patches; find the mechanism, formulate it, prove it, solve it.

## 1. What the stack is today: three layers, three different worlds

| layer | code | world model | uncertainty | how neighbours enter |
|---|---|---|---|---|
| run plan (high level) | `scripts/real/pin_plan.py`, `ci_mpc_planner/declutter.py` | kinematic: a step TELEPORTS the pin to its target pose; the path is the straight sweep start -> target | none (point estimates; pin sigma is computed by pin_update but not used) | geometric checks with fixed margins: path sweep >= min(2 mm, start gap), tool strip tool_r + 2 mm, grasp margin 12 mm, reach map |
| C3+ (low level) | `c3plus/controller.py` + LCS | quasi-static contact dynamics of the tip and ONE pin, cost on the final pose only | none | not in the dynamics (`pp.n_obstacle = 0`); only a touch-down keep-out for the sampler; a hard stop at 1.5 mm (neighbour guard) |
| pin tracker | `scripts/real/pin_tracker.py` | none (frame-by-frame image fit) | none (fixed gates 15 mm / 45 deg) | masked out of the image |

Every guarantee one layer computes is about its own world, and nothing makes the other layers stay inside it.

## 2. Evidence (robot + Isaac, all from logs)

- **Plans need precision the system does not have.** 0931 replan: pin #1 pushed 100 mm between #4 and #6 with a swept
  footprint gap of 1.6 / 2.8 mm (path_clear accepts >= 2 mm or the start gap). Pin pose sigma in the same list: up to 6 mm.
- **Executed paths leave the certified line by far more than the margin.** Max sideways deviation of the pushed pin
  from the straight line: robot (31 honest pushes) median 16 mm, 0.5-0.7 mm sideways per mm moved; Isaac
  (245 PDGlsRCside pushes, ideal perception) median 8.9 mm, p90 14.2 mm, yaw change 22 deg, while every push "reaches".
  The run plan certified 2 mm.
- **C3+ cannot see neighbours.** 0908 push_2: the horizons predict the pin ending 1.5-4 mm from #4 / #6 (current gap
  8-9 mm); the push was stopped by the guard. The cost is identical for paths through a neighbour and around it.
- **The tracker breaks where it matters most.** 0931 (tip 3 mm lower): no accepted fit for 1.0-1.5 s at the pin, then
  11-17 mm jumps -> false neighbour stops; near-pin states with track age > 0.25 s: 26 % (8 mm push height: 0-1 %).
  0908: jumps of 10-20 mm / 30-45 deg near the tip.
- **The accumulated fixes are symptoms of the same gap.** pin_plan / declutter.py carry ~20 dated incident patches
  (access strip head-only, close start, path_clear min(2 mm, start gap), fragility, REALISTIC, W_LEFT, reach map,
  blocker stop rules, re-check-on-execute, ...). Each moves a threshold for one observed failure.

## 3. The formal gap (what has to hold for a plan to be executable)

Let the run plan certify step k with the swept set S_k (straight sweep of the pin footprint) and margin m. Execution is
collision-free and as planned only if the executed sweep E_k stays inside S_k (+) m, i.e.
`sup_t d(p_exec(t), path_k) + e_est(t) <= m`, with p_exec the real pin pose and e_est the estimation error.
Measured: sup d ~ 9 mm (Isaac) / 16 mm (robot), e_est 1-6 mm (sigma) with 10-20 mm outliers, m = 2 mm. The inequality
fails by a factor 5-10 in the typical push, so the plan's validity is not a property of the executed push - the
outcome is decided by C3+ + physics + perception, which the plan does not model. That is the same structure as the
propulsion artefact: an optimiser's model (here: teleport + straight sweep; there: phantom force) admits motions the
plant cannot or will not do, and the optimiser exploits exactly those.

## 4. Principled formulation (no fixed margins)

One model, used by all three layers: quasi-static multi-body pushing (the honest C3+ model, extended to all pins near
the push), with explicit uncertainty.

1. **State = belief.** Pin poses as mean + covariance from a model-based estimator (prediction: the push model with
   the known tip trajectory - a pin only moves when touched, as the contact allows; correction: wrist + ZED fits with
   their measured noise; outlier rejection by Mahalanobis distance; occlusion = prediction with growing covariance).
2. **Actions = push primitives the low level can execute faithfully**, not target poses: (pin, contact face / point,
   push direction, length). The feasible set comes from the mechanics (motion cone of the contact; Isaac data: drift
   grows with misalignment to the stable directions, rho 0.32), not from a strip test.
3. **Transition = the same model**, including the neighbours as contact bodies (they can block, slide or rotate), rolled
   out over samples of the belief and of friction -> a distribution over outcomes, incl. the tip-tracking error
   measured in Isaac / on the robot.
4. **Objective** = expected task value (graspable pins, time); **constraint** = P(unwanted contact / neighbour moved >
   delta) <= epsilon, evaluated on that distribution. Margins become a consequence of sigma and epsilon.
5. **Receding horizon at both levels**: plan a few primitives, execute one, update the belief, replan. The low level
   (C3+ with neighbours in the LCS) tracks the primitive's reference (contact + pin path), so its deviations are the
   ones the high level already predicted.

## 5. Plan of proof / experiments (one lever at a time, each falsifiable)

- E1 (done): the guarantee gap above (deviation vs margin), robot and Isaac.
- E2 (offline, CPU): counterfactual C3+ re-solves on the logged robot states (0908, 0931) with the neighbours in the
  LCS (fixed and movable): do horizons stop entering neighbours while still progressing? (11-17 "walls lose" was on the
  pre-honest phantom-force stack.)
- E3 (offline, CPU): score every run-plan step the robot executed (all logged plans) by rolling it out in the
  multi-body model under the logged pin sigma: P(contact with a neighbour) per step. Prediction: the steps that failed
  on the robot are the high-risk ones; the 0931 #1 push is far above any sane epsilon.
- E4 (offline replay): model-based estimator on the logged tracks + tip trajectories: removes the 10-20 mm jumps and
  bridges the 0931 occlusions?
- E5 (Isaac, 2 passes, both scene sets): PDGlsRCside vs C3+ with neighbours in the LCS; then the primitive-based high
  level vs pin_plan. Metrics: neighbour disturbance, sideways drift per mm, reached, graspable, time.
- Robot only after E2-E5 show the gain in Isaac.

## 6. Results

### E2 (2026-11-25, `scripts/sim/multi_pin/e2_neighbours_robot.py`, pinpush_0908, 48 C3 states, one C3+ solve each)
Honest model, K = 2 nearest neighbours; every plan's inputs rolled out in the multi-body model (truth).

| config | true min gap median | gap < 1 mm | gap closes > 0.5 mm | progress median | neighbour moved max | solve |
|---|---|---|---|---|---|---|
| single (as on the robot) | 9.9 mm | 17 % | 35 % | +10.5 mm | 10.2 mm | 19 ms |
| multi (neighbours free) | 10.4 mm | 17 % | 29 % | +10.0 mm | 5.6 mm | 82 ms |
| multi + stay cost (1:1 per mm) | 10.0 mm | 17 % | 35 % | +4.9 mm | 8.7 mm | 107 ms |

- In push_2 (the 98.7 s case) all three drive the pin into the neighbour (gap 0); multi predicts the neighbour's motion
  physically (moves 2-6 mm instead of 9-10 mm in truth for the single plan) and gains progress, but does NOT avoid it.
  With the stay cost it still trades a few mm of neighbour motion for ~10 mm progress - exactly what that cost says.
- Mechanism: from the contact C3+ has, the straight-line target (planned sweep gap 5.6 mm, start gap 8.3 mm) is only
  reachable through the neighbour, because a single contact cannot translate the pin straight (it drifts / rotates).
  A one-solve horizon can modulate the push, not change the contact; avoiding the neighbour is a choice of contact (the
  sampler / repositioning) and, before that, of the target (the run plan).
- So multi-object C3+ is necessary for CONSISTENT predictions (the horizon then shows what the neighbour will do, and
  the cost can price it), but not sufficient: the infeasibility originates in the run plan's target and in the
  contact choice. Next: closed loop with sampling in Isaac (multi changes candidate ranking), and E3 on the run plan.

### High-level planner: why it chose "#5 through the gap" (pinpush_0946 scan_1, replay of declutter.plan_push)
- Greedy score of a push = 100 x pins_left (on the TELEPORTED end state) + 1000 x length [m] + 10 x |yaw change| +
  inner_cost. 156 valid candidates (rejected: 1075 target < 12 mm from a pin, 567 no tool access, 156 not graspable,
  62 path < 2 mm).
- Winner: #5, 100 mm, min footprint gap along the path 2.7 mm, pins left 4 -> score 589. Next: #3 / #1 30 mm pushes with
  12-15 mm path gaps, pins left 6 -> 630. 150 valid candidates had >= 5 mm path clearance.
- Mechanism (exact, from the formula): (1) risk-neutral and certainty-equivalent - the score of a push does not depend
  on its clearance at all once it passes the 2 mm gate, so a 2.7 mm gap and a 15 mm gap are worth the same, while the
  measured execution deviation is 9 mm (Isaac) / 16 mm (robot) median and pin sigma up to 6 mm; (2) the outcome is the
  teleported end state, so "frees 2 more pins" is credited with certainty; (3) "pushed pin graspable at its target"
  (12 mm margin to every pin) can in a dense cluster only be met far away -> long pushes; (1)+(2)+(3) = long pushes
  through gaps win by construction. Crossing arrows (#3 / #4): steps are checked one by one against the teleported list,
  so paths may cross the area earlier pushes disturbed; their interaction is never predicted.

### C3+ horizon: what it can and cannot decide
- N 12 x dt 0.075 s = 0.9 s: at 10-30 mm/s the horizon predicts 9-27 mm of a 30-100 mm push. Beyond it the cost-to-go
  is the plain distance to the goal pose (no path, no neighbours), and contact spots come from a sampler ranked by that
  same short-horizon cost (+ policy_s, repos_eval_contact, ...). So C3+ cannot know that a push which reduces the
  distance now leads into a neighbour or into a rotated pin later; the information that would tell it (the planned
  path, the neighbours) is not in its problem.

## 7. Deep-dive plan (user 2026-11-25: high-level planner + C3+ tracking / horizon / where to push)

A. One push model, validated. A fast planar quasi-static multi-body push model (the honest C3+ dynamics on all nearby
   pins, exact LCP rollout) that predicts the outcome of a push primitive. Validate it against the logged robot pushes
   (predicted vs tracked end pose, neighbour motion) and Isaac. Everything below is evaluated with it.
B. High level = decision under uncertainty, not geometry gates. Actions = push primitives the low level can execute
   (pin, head face / contact point, direction inside the motion cone, length 15-50 mm). Outcome = distribution from
   model A over the pin belief (scan sigma) and friction. Objective = expected (time + lambda x pins left + mu x
   neighbour disturbance); constraint P(collision / jam) <= epsilon. Search over sequences (beam / MCTS with model
   rollouts), receding horizon (replan after each push from the new belief). No fixed margins: margins follow from
   sigma and epsilon.
C. Low level = track the chosen primitive. C3+ gets the primitive's contact face and pin path as reference (path cost
   over the horizon, terminal cost = remaining path length), neighbours in the LCS with a stay cost priced by B's mu,
   contact sampling restricted to the primitive's face. This replaces the sampler heuristics (policy_s,
   repos_eval_contact, cheaper-sample rules) with the high level's decision.
D. Proof steps: (1) model A error on robot / Isaac logs; (2) offline: B vs pin_plan on all logged scans (expected cost,
   P(collision) per step; predict the robot failures of 0908 / 0931 / 0946); (3) Isaac A/B 2 passes, both scene sets:
   (B + C) vs (pin_plan + PDGlsRCside); (4) robot.

### Where "graspable in one push" comes from, and the multi-push search (2026-11-25)
- 27a7b60 (11-17, first planner): greedy, one push at a time, score = 100 x pins left + mm + yaw; a candidate is valid
  only if the pushed pin is graspable at its target (or frees another). Reason: a greedy step needs visible progress,
  and "pins left" only changes when a pin becomes graspable, so a loosening push scores nothing and could never win.
  The rule is an artefact of greedy search on a count objective.
- 6fa132d (11-19): plan_search (beam search over sequences; intermediate pushes only legal; clearance deficit as the
  dense progress term) after pinpush_1321's dense core had no valid single push. But pin_plan "best" runs greedy first
  and uses the search only when greedy leaves pins blocked, so on every scan where greedy finishes, its one-push plan
  runs. DECLUTTER_SELECT=centroid also uses the one-push plan_push.
- Today's scans (first scan, every push's tightest swept gap, earlier pushes applied):
  | scan | greedy (ran) | outside first | search |
  | 0946 | 4 pushes, min gaps 2.7 / 13.8 / 12.4 / 5.6 | 6, ends #4 100 mm / 1.9 | 6, all >= 10.7 mm; #4 = 15 mm / 22.0 |
  | 0931 | 5, first 4.6 | 6, all >= 14.2 | 6, all >= 8.9 |
  | 0908 | 4, one 5.6 | 5, all >= 9.1 | 4, all >= 8.1 |
  The search plans are safe on all three without any risk term; the 0946 #4 problem disappears. Page:
  https://claude.ai/artifact/9eFjqXYn2m6FBN78My2or1

### Same-pin sequences and pivots (2026-11-25, ef02ceb + this commit)
- plan_search: c_push = new approach (~16 s on the robot); continuing the previous pin costs c_cont (same direction) or
  c_turn (local repositioning); pin_plan --seq moves a later push of a pin behind its earlier one when the whole plan
  stays legal (strict improvement the beam misses) and groups them into one step with 'segments'; the runner pushes
  segments as successive goals (graspable stop on the last leg only, any other stop ends the sequence).
  0931: #0 50 + 15 mm in one approach (5 approaches instead of 6); 0946: #3 50 + 15 mm.
- Pivots about the head (--search-rot 30,60,90): the shank hangs, so a sideways push at the shank end swings the pin
  about its head; tip travel ARM x |angle| (ARM 29 mm), own access strip + swept check. On the 3 scans 6-23 of 42
  pivots are legal, 1-4 make their pin graspable, but none improves a plan (same plans as without pivots).
- Yaw execution (user: near the goal C3+ must track yaw): the robot runs used --declutter-cost position, i.e. C3+
  ignores yaw - the planner's +-30 deg target yaws were never executed. --declutter-cost phased exists (position cost,
  then the pose cost within 0.2 x 39 mm = 7.8 mm of the goal; a pivot starts inside that radius). Catch: the runner's
  PLANNER_DEFAULTS set cp.ang_tol=0.05 BEFORE the preset's setdefault, so phased runs with a 3 deg yaw tolerance; pass
  --set cp.ang_tol=0.35 explicitly. Not run in Isaac or on the robot yet.

### C3+ horizon vs the goal: the horizon follows the contact, the contact is wrong (2026-11-25)
Every C3 plan that moves the pin > 2 mm (robot logs, honest stack):

| run | moving horizons | angle(pin motion, goal) median | > 45 deg off | angle(pin motion, tip -> pin) median | angle(tip -> pin, goal): bad / good horizons |
|---|---|---|---|---|---|
| 0908 | 439 | 29 deg | 31 % | 5 deg | 70 / 18 deg |
| 1809 | 251 | 69 deg | 58 % | 5 deg | 86 / 21 deg |
| 1757 | 104 | 38 deg | 40 % | 2 deg | 64 / 24 deg |
| 1905 | 99 | 66 deg | 69 % | 5 deg | 74 / 11 deg |

- The predicted pin motion is along the tip -> pin line within 2-5 deg: the horizon is the physics of the current
  contact, not a bad optimisation. The off-goal horizons are exactly the ones pushed from a tip sitting 64-86 deg off
  the goal direction.
- C3+ keeps pushing from such contacts because the position cost still falls (cos 70 deg = 0.34 of the motion is
  progress) and none of the switching rules looks at the contact direction (push_cos has weight 0). The price is
  sideways motion: tan(angle) mm sideways per mm of progress (70 deg: 2.7 mm) - the drift into neighbours.
- Derived admissibility (no tuning): a push from contact angle a (tip -> pin vs pin -> goal) over the remaining length L
  moves the pin L tan(a) sideways; the run plan certifies a corridor of half width w (its swept clearance). The contact
  is admissible iff L tan(a) <= w, i.e. a <= atan(w / L) (e.g. 10 mm room over 30 mm: 18 deg). Outside it, C3+ must
  reposition behind the pin (target inside the cone), not push. This replaces cheaper-sample / push_cos / policy_s.

### Cost-to-go derivation, first proof attempt (2026-11-25): premise NOT validated, method failed its own sanity check
- Proposition (to prove): under quasi-static pushing where the pin moves along the contact normal, pushing from a
  contact whose closest approach to the goal misses the goal tolerance (D sin a > eps) is never time-optimal: any push
  s followed by the unavoidable repositioning costs s + D'(s) >= D (triangle inequality) versus repositioning first. C3+'s
  terminal cost (remaining distance) lacks the repositioning term, so it keeps pushing from such contacts.
- Model side (C3's own predictions, contact normal from the pin outline): predicted pin motion vs contact normal median
  10 deg (p75 19); off-goal horizons come from contacts whose normal is 80 deg (median) off the goal, on-goal ones 35 deg.
  The earlier "64-86 deg" table used tip -> pin ORIGIN, wrong for a 39 mm pin - corrected here.
- Reality side (does the real pin follow the contact normal?): the material point at the contact moves against the
  normal in 36 % of robot cases (physically impossible while in contact) - but also in 23 % of Isaac cases with the TRUE
  pose (scripts/sim/multi_pin/contact_kinematics_check.py, C3's ObjectGeometry). So inferring contact from logged
  poses (contact changes / separation inside the 6 mm window, pose conventions) is not a valid measurement; the premise
  is neither confirmed nor refuted. Next: measure contact normals and pin motion from Isaac's contact reporting (ground
  truth), test the proposition there, then the robot.

### Who decides repositioning, and why it fails (user: the sampling layer is responsible) - 2026-11-25
- Correct: in C3+ (Approximating Global CI-MPC via Sampling and Local Complementarity) the outer level samples tip
  positions, scores each with C3Cost (the finite-horizon C3 cost (4), 0.9 s here) + travel, and switches with hysteresis
  + a progress check. The paper names our failure itself: "Ineffectiveness: the controller remains in the contact-rich
  mode even though the robot is not poised to manipulate the object towards the goal", remedied by thresholds.
- Robot logs (0908 1809 1757 1905, 3667 C3 plans with the tip within 4 mm of the pin, contact normal from C3's own
  geometry): best sample cost / current cost, median by contact angle to the goal:
  0-30 deg 0.97 (p10 0.52) | 30-60 deg 0.98 (p10 0.74) | 60-90 deg 1.00 (p10 0.81) | 90-180 deg 1.00 (p10 0.92).
  The cheaper-sample rule (switch if best < 0.3 x current, c3_to_repos_frac_pos 0.7) fires in 0 % of them.
- Mechanism: the truncated cost is dominated by the distance-to-goal terms summed over 12 knots, and in 0.9 s the
  honest model moves the pin only a few mm from ANY contact, so every candidate (good or bad side) costs about the same.
  The sampling layer's comparison cannot tell contacts apart; what actually switches is the progress check (a
  threshold over 16-64 loops) and the patches added on top (repos_eval_contact, policy_s, ...).
- Principled fix: score each candidate (and the current contact) by an estimate of its cost-to-go, i.e. a rollout of the
  quasi-static push from that contact to the end of the planned push (or to its closest approach + the repositioning
  that then follows), instead of the 0.9 s C3 cost. Then the comparison discriminates by construction and the
  hysteresis only has to cover noise. To validate in Isaac with contact ground truth (previous section).

### Premise test on Isaac GROUND TRUTH contacts (2026-11-25, contact_gt, PDGlsRCsideCL s0 / s11 / s16)
- PhysX contact reports of the pushed pin (PUSH_CONTACT_LOG; the launcher's env -i had to pass it through first - the
  first run logged nothing). scripts/sim/multi_pin/contact_gt_check.py. 575 physics steps with tool contact, 70 pose
  windows (33 ms) with sustained contact and motion.
- Premise HOLDS in simulation: the pin's material point at the contact moves along the true contact normal, median
  10.7 deg (p75 20, p90 37), against it in only 1.4 % (the pose-inferred method gave 23 % "impossible" - it was the
  method). Pin origin velocity vs normal: median 9.8 deg. Yaw rate while pushed: median 20 deg/s, p90 190 deg/s.
- The pin goes where the contact normal points: contact normal 0-30 / 30-60 / 60-90 / 90-180 deg off the goal ->
  pin motion 10 / 53 / 81 / 135 deg off the goal. Only 4 of 70 contact windows were within 30 deg of the goal:
  C3+ pushes mostly from poor contacts in Isaac too, as on the robot.
- Caveats: 3 scenes, 70 windows; Isaac only (the robot premise needs the same with real contact geometry, which we
  cannot observe directly); the yaw p90 of 190 deg/s shows fast spins the cost-to-go model must include.

### Rollout cost-to-go: first offline validation (2026-11-25, scripts/sim/multi_pin/ctg_rollout.py, ctg_predict_check.py)
- V = rollout of the honest quasi-static LCS (re-linearised, exact LCP) with the tip moving along the contact normal at
  40 mm/s until the pin stops approaching the goal; + 2.1 s repositioning + remaining distance / v if it ends outside
  5 mm. Speed and repositioning time measured in Isaac PDGlsRCside (median pin speed 40 mm/s, repos phase 2.1 s).
- Against the ACTUAL time to the goal at 231 in-contact states of reached goals (contact_gt s0 / s11 / s16):
  Spearman V 0.52, C3's 0.9 s cost 0.61, distance / v 0.56; with distance held fixed V 0.13 vs C3 cost 0.32. But the
  contacts V says need a repositioning (165) took 16.9 s longer than distance / v (median), the others (66) 4.2 s.
- Model check: 0.6 s ahead, V's rollout predicts the pin's direction within 17 deg (median, p75 35), magnitude 11 mm
  predicted vs 4 mm actual (n 17 - strict filters).
- Read: this offline test cannot validate V's ranking - the actual times come from the CURRENT controller, which lingers at
  bad contacts (the behaviour V is meant to change); V estimates the cost-to-go of a different policy (reposition
  promptly, push along the normal). What holds offline: premise (ground truth), direction prediction, V's
  "needs repositioning" flag separates outcomes 4x. Not shown: that choosing contacts by V improves outcomes - that
  needs the closed loop (opt-in scoring in the sampling layer, Isaac A/B, 2 passes).

### Isaac A/B: rollout cost-to-go scoring (cp.ctg_score) - NO effect (2026-11-25, ctg_ab1, 1 pass, s0-21, unloaded)
| config | reached | graspable /160 | all graspable /22 | median scene | repos/push | sideways / moved | timeouts | planner wall ms med / p90 |
|---|---|---|---|---|---|---|---|---|
| PDGlsRCside | 114/115 | 141 | 15 | 56 s | 4.7 | 0.26 | 1 | 84 / 110 |
| PDGlsRCsideCTG | 126/128 | 146 | 17 | 57 s | 4.8 | 0.26 | 2 | 85 / 118 |
Paired graspable +0.23 pins/scene (5 better / 3 worse / 14 equal) - within the ~1 pin/scene pass noise; drift, repositioning
rate and push time unchanged; planning time unchanged (+1 ms median, +8 ms p90). Read: better contact SELECTION inside
the same structure does not change how pushes go - consistent with the user's point that C3+ does not plan the pin's
path at all (it reacts locally from whatever contact it has). Track stopped; next: step A (can C3 track a given pin
reference?) and the enhanced outer level of Push Anything (contact sequences scored by multi-object rollouts, C3
tracking their reference), with the real-time budget (C3 cycle <= today's, outer replans async, budgeted).

### Tracking root cause, pass 1 (2026-11-25, track1: 6 scenes s0-2 / s11-13, all configs log the horizon)
| KPI | PDGlsRCside (mu 0.2) | MU6 (tip-pin mu 0.6, sim + model) | REF (plan line 10 mm/s) |
|---|---|---|---|
| pushes / reached | 45 / 45 | 40 / 40 | 31 / 31 |
| neighbour displacement (median) | 2.0 mm | 0.1 mm | 0.6 mm |
| push time / repositionings | 8.5 s / 5.6 | 7.2 s / 4.7 | 9.9 s / 6.5 |
| path ratio / tip per mm progress | 1.31 / 8.3 | 1.20 / 8.5 | 1.25 / 8.4 |
| max sideways / drift per mm | 9.6 mm / 0.29 | 6.6 mm / 0.20 | 8.4 mm / 0.26 |
| extra rotation | 79 deg | 59 deg | 85 deg |
| tip jerk RMS | 8.2 | 6.1 | 5.3 |
| horizon: heading error / planned progress per horizon | 30 deg / 7.4 mm | 26 deg / 11.4 mm | 32 deg / 7.3 mm |
- Friction 0.6 (steering cone +-31 instead of +-11 deg) improves every execution KPI together: drift -31 %, sideways
  -3 mm, rotation -20 deg, fewer repositionings, shorter pushes, neighbours barely touched; C3's horizons plan 54 %
  more progress. -> the contact mechanics (point contact, low friction) is a real limit on tracking, C3 unchanged.
- REF: no consistent gain (this pass worse on time / repositionings than the end goal; stepA1 was slightly better) ->
  a reference alone does not fix tracking.
- Caveat: one pass, 6 scenes, 31-45 pushes per config. Confirmation: full 22 scenes (doubles as the 6-instance
  scaling test).
