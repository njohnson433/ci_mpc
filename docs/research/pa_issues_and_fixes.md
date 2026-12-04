# Push Anything (released C3+) on arbitrary objects: issues, why they matter, what we did

State 2026-12-03. Joint list from the ci_mpc sessions (ci-mpc-6d, src-pa / src-99, src-4881 "C3+ heuristics", src-f1,
ci-mpc-e2). Push Anything (PA) = DAIRLab sampling-based C3+, `dairlib` branch `push_anything_dev` @9d988c8, docker image
`xuanhien070594/push-anything-env`, parameters in `docs/research/dairlib_anything_params/`. Every number comes from a
`docs/PROGRESS.md` entry (date given) or the file named. Older list for the pin task: `push_anything_on_pins.md`.

**Evidence rule (user, 2026-12-03): only claims backed by a derivation, a simulation or a measurement are stated.**
Each item carries its evidence level and n. Mechanisms we have not tested, and hypotheses, are listed only in
§7 "Not established".

Evidence levels:
- **Derivation**: closed form or proof (`docs/research/propulsion_artifact_proof.md`, `pa_scale.py`, paper Sec. IV).
- **PA-sim**: PA's own code, sim and launch script (`scripts/sim/dairlib/run_pa_sim.py`), closed loop, only the named
  lever changed.
- **PA-replay**: PA's solver re-run offline on logged PA solves (`pa_replay.py`, 200/200 plans reproduced within 1 mm).
- **Isaac**: our C3+ port in Isaac, 22 clutter scenes (s0-21) x 1-3 passes, closed loop.
- **Replay**: our planner re-solved offline on logged robot states (single solves, not closed loop).
- **Robot**: real FR3, 22.6 g steel pins, 3 mm tool tip, closed loop.

## 0. Result

1. **The failure we saw on the robot also happens in PA's own closed loop** (PA-sim).
   - Push-T with the true 22.6 g mass in PA's planner model: 0 goals in both full runs (843 s and 865 s).
   - The same T with PA's default 1 kg model: 35 and 36 goals.
   - A 1 kg simulated T with a 22.6 g model also gets 0 goals (879 s, 245 s). So success follows the *model* mass,
     not the simulated object's mass.
   - PA's stack on our pin: 0 goals in all 7 pin runs (1 kg model; tip, inertia and aspect variants), with 97-100 %
     phantom plans. A T of the same scale gets 8-20 goals.
2. **The mechanism is derived, not a tuning slip** (Derivation, checked by Replay and PA-replay).
   - The ADMM split lets support (table) forces move the object in the plan against Coulomb friction ("phantom
     propulsion").
   - The LCS scaling s = ‖A‖/‖D‖ sets the penalty on that slip as G/s², and s grows with the model mass.
3. **Measured differences between PA's demo setting and ours.** Only the first was tested as a cause.
   - Model mass: 1 kg for every PA object. Tested as a cause in PA-sim (mass matrix, §1 I2).
   - Planned pusher path: in PA's plans the actual object motion correlates with the actual pusher path (0.80), not
     with the planned object motion (0.31). PA-replay; correlation only.
   - Replanning: PA replans every 24-28 ms and executes ~4 % of each plan. We replanned every 237-351 ms and executed
     53-78 %. Measured; not isolated as a cause.
4. **Conditions under which we measured failure.** Each one maps to a requirement in §5.
   - Mass-dependent s (I2).
   - Plans whose inputs do not produce the planned motion (I1, I4).
   - Narrow support model (I5).
   - All-closed cold start (I6).
   - Demo-sized distances (§3).

| Failure seen in | Setting | Number |
|---|---|---|
| Robot, our stack, per-mass s | 17,778 logged C3 plans | 74 % phantom (plan > 2 mm, pin < 1 mm) |
| Isaac, plain C3+, per-mass s | 22 scenes, 1 pass | 9/166 goals (5 %); s fixed at its 1 kg value: 80/114 (70 %) |
| PA-sim, Push-T, true 22.6 g model | 2 full runs | 0 goals (1 kg model: 35, 36) |
| PA-sim, our pin, PA's 1 kg model | 7 runs | 0 goals, 97-100 % phantom; same-scale T: 8-20 goals |
| Robot, PA settings + fixed s | pinpush_0937_2 | phantom 61-79 % of plans per push (PA-sim on the pin: 98 %) |

## 1. Issues in the method

### I1. Phantom propulsion: support friction moves the object in the plan
- **Where:** C3+ ADMM. The QP has no λ ≥ 0. The projection keeps η only if η > √(U_λ/U_η)·λ = 31.6 λ (PA's u_lambda
  1000 / u_eta 1). The QP enforces η = 0 only through G.
- **Evidence:**
  - Derivation (`propulsion_artifact_proof.md`, Lemmas 1-3, Prop. 2), checked on 51 replayed robot states:
    - both table-friction edges stay in the λ branch in 100 % of sliding knots;
    - releasing one needs a slip > 0.7 m/s, so friction acts as a soft penalty (0.009 μN against the slip);
    - the plan's own inputs move the pin 0.000 mm in exact physics.
  - PA-replay (11-26), 200 Push-T solves: the table supplies ~87 % of the planned forward force at the first knot,
    and friction is -0.42 of physical (it propels). In PA-sim, 32 % of 12,427 plans are phantom.
  - Robot (11-24): 74 % of 17,778 plans are phantom (median planned 4.9 mm vs actual 0.11 mm).
  - Robot (12-02, `phantom_annotate.py`, exact split by cause, residual 0.0 mm): the table pushes the forecast pin
    forward in 40-75 % of plans, per push.
- **Why it matters (measured):** the switching layer ranks contact spots by the planner's own rollout. On the robot,
  that rollout cost does not predict real progress: Spearman -0.20 over 186 C3 phases (12-02 ~18:00).
- **What we did:**
  - (a) *Honest stack* (11-23/24): plan states = exact LCP rollout of the planned inputs (`c3.x_from_rollout`), and
    table friction taken out of the complementarity as a limit-surface mobility (`pp.ground_model=limit_surface`,
    `pp.quasi_dynamic`). The phantom table force is then absent by construction. Results:
    - push_env: success 33 → 62 % (+29 points, 95 % CI [17, 40]), time-outs 39 → 12 %;
    - Isaac: 90/109 goals (83 %), the best arm of that batch;
    - robot: phantom share ~1 % in runs 1754/1757/1809.
  - (b) Contact-level options on plain C3+ (Replay, 112-168 robot states, 12-02):
    - `lam_nonneg`: forward table force 53 → 24 % of plans, but the phantom share is unchanged (45 vs 48 %);
    - `lam_off_gap` (neighbour pairs only): neighbour force 2.7 → 0 mm, but the table term takes over;
    - `ground_dissipative`: forward table force 49 → 19 %, solve 21 → 49 ms.
    In every case the fake force moves to another contact. Real pushes from the robot's own tip spots stay at
    8-11 % (`contact_bounds_test.py`).

### I2. The LCS scaling makes the slip penalty ∝ 1/s², and s ∝ model mass
- **Where:** `LCS::ScaleComplementarityDynamics`, s = ‖A‖/‖D‖, PA option `scale_lcs: true`. The solver works on λ/s
  and η/s with a fixed G, so the physical consensus weight is G/s².
- **Evidence:**
  - Derivation (11-26 ~13:45, `pa_scale.py`):
    - PA's T: s = 0.278 at 1 kg and 0.0064 at 22.6 g, so the weight is 12.5 vs 24,500 (x1900);
    - our pin: s 9.7e-4 vs 0.043 with a 1 kg model (x1950).
  - PA-replay grid (7 masses x 6 goal distances x 50 solves):
    - the share of plans with the pusher moving forward is ~0 for m ≤ 0.05 kg;
    - it does not depend on mass above ~0.25 kg;
    - with scale_lcs off, the mass effect is gone.
  - PA-sim closed loop, 22.6 g simulated T (12-01, 12-02), goals per minute by model mass:

    | model mass | 0.0226 kg | 0.05 kg | 0.1 kg | 0.25 kg | 1 kg |
    |---|---|---|---|---|---|
    | goals / min | 0 (0/843 s, 0/865 s) | 0.52 (3/343 s) | 1.39 (8/345 s) | 2.08 (31/893 s) | 2.41 (35/887 s, 36/895 s) |

    - Intermediate masses: n = 1 each, two of those runs cut short.
    - 1 kg simulated T with a 22.6 g model: 0/879 s and 0/245 s.
    - 22.6 g model with scale_lcs off: 23/886 s and 9/690 s.
  - Isaac (11-26, 22 scenes): goals per arm:
    - per-mass s: 9/166;
    - s fixed at 0.043: 80/114;
    - scaling off: 70/115.
- **Why it matters (measured):** with per-mass s, PA's success on the same object goes from 0 to 2.4 goals/min as
  only the model mass changes. PA's configs give every object a 1 kg model (`dairlib_anything_params`: book, eraser,
  tape, letters all 1.0 kg; the sim letters weigh 0.05 kg).
- **What we did:**
  - `c3.scale_fixed`: s becomes a stated design parameter. Robot and Isaac default 0.043, the 1 kg value.
  - Robot, R1844 family (PA settings + s 0.043 + our sampler settings): 33/46 pushes ok, 0 stalls ≥ 1 s next to the
    pin, 8 runs.
- **Watch: fixed s has a window, and its optimum depends on the stack.**
  - Below the window: plans stick. PA-sim at 22.6 g: knot-1 jump 0.01 w, 0 goals.
  - Above the window (robot): PA model, s 1.49, gives knot-1 forecast jumps of 12-20 mm and 2/6 pushes (2 runs).
  - Isaac sweeps, reached per push or share of goals:
    - plain C3+ FIX stack: s 0.02 / 0.043 / 0.09 → 39 / 69 / 66 % of goals;
    - PAMR stack: per-mass s 0.12 (22/63 runs hit the 90 min limit); fixed s 0.043 / 0.13 / 0.4 → 0.33 / 0.22 / 0.10;
    - S1 on R1844 (final, 62-65 runs per arm, s0-21 x 3): s 0.005 / 0.015 / 0.043 / 0.13 / 0.4 / 1.49 → 0.27 / 0.34 /
      0.58 / 0.67 / 0.71 / 0.58. Paired vs 0.043: s 0.4 +0.143 (se 0.037), scenes done 40 vs 24, 17 better / 1 worse;
      s 1.49 +0.038 (se 0.041). Optimum 0.4, both sides fall (PROGRESS 2026-12-03 S1 final).
  - Not shown on the right side: PA-sim's 40 mm T still reached 23 goals at s = 1 (2.6 w jump).
  - By construction: without support complementarity pairs (I1a) there is no support slip penalty G/s². The tool
    pairs are still scaled.

- **Direct test (12-03, s set in PA's code, model mass unchanged):** 22.6 g model + s 0.278 → 15, 16 goals in 8.4 /
  8.7 min (truncated runs); a third run 6 goals in 6.2 min; 1 kg model + s 0.0064 → 1, 1 goals in 11.9 / 13.5 sim min. Details: PROGRESS 2026-12-03 ~13:40.

### I3. More ADMM rounds remove the fake force but converge to "no push"
- **Where:** PA ships ADMM 3, rho 3.
- **Evidence (Derivation + Replay; our robot states, not PA-sim):**
  - Proof §5: ADMM 3 / 8 / 16 / 32 → planned pin 23 / 5.5 / 0.09 / 0.00 mm.
  - 20 robot states, R1844 settings (12-02, `support_test.py`):
    - phantom share 55 / 5 / 0 % at ADMM 3 / 8 / 16;
    - with 8+ rounds the plans retreat the tip by 9-15 mm;
    - ADMM 16 gives non-finite solves in 6/20 states.
  - 168 states (12-02 ~13:00): even with the tip touching, converged (8-round) plans push in 1 %.
- **Why it matters (measured on our states):** at PA's 3 rounds the forecast motion comes from leftover
  non-complementary forces. Converged solves are honest and plan no push.
- **What we did:** in the honest stack (I1a), converged plans do push. Replay, two-pin case (11-23 ~19:30): Coulomb
  rollout +22-25 mm of a 30 mm goal at ADMM 3/8.
- Not tested: ADMM count in PA-sim.

### I4. PA's own plans are not physical either
- **Where:** `end_on_qp_step false`. The published λ/u = projection delta; x = LCS rollout with the last QP λ.
- **Evidence (PA-replay + PA-sim, 11-26):**
  - The plan's own inputs move the T 0.00 mm in exact physics (200/200 solves).
  - Actual object motion correlates with the actual pusher path (0.80), not with the planned object motion (0.31).
  - 65 % of plans drive the EE > 5 mm forward; the OSC tracks that path (set-point lead 0.13 mm).
  - 4-object run: on the two letters where PA got stuck (A, S), planned EE > 5 mm in only 21/14 % of plans and
    phantom plans 78/82 %. A was stuck for 26 min.
- **Robot analogue (11-27, measured):** in the stall the set-point sat 2.29 mm ahead of the tip, on the perceived pin
  face, with planned force 0. The tip lagged by the impedance's static error, so it never pressed. This is the
  execution fixed point of `propulsion_artifact_proof.md` Prop. 4.

### I5. Ground support as 3 point contacts: with the pin's narrow spacing, PA's planner fails on a working object
- **Where:** PA's push_t controller model hard-codes 3 ground spheres. Within a 10 mm footprint they sit ±4 mm apart
  laterally.
- **Evidence (PA-sim, S3-S3e, 12-01/02; 22.6 g sim, 1 kg model, 15 min each):**

  | object (planner model) | runs | goals | phantom plans |
  |---|---|---|---|
  | T k 0.25 (40 x 10 mm bars), spheres ±20 mm | 4 (k025, k025_b, k025_low, k025_low_b) | 20, 8, 18, 17 | 64-65 % |
  | the same T, spheres ±4 mm (model only) | 2 | 3, 1 | 89-92 % |
  | pin 39 x 10 mm, ±4 mm | 7 (incl. tip r 4.9 mm, izz x5.1, 20 mm bar, true mass) | 0 in all | 97-100 % |

  - Ruled out (pin stays at 0 goals): tip radius and height, yaw inertia x5.1, 2:1 aspect ratio, tilt.
  - Object size: at T scale k = 0.25 / 0.5 / 1, PA reaches goals with knot-1 jumps of 0.4-0.66 w.
  - Reverse test failed: the pin with ±20 mm spheres hung PA's planner 3/3 at 6-10 s.
  - In our own LCS, on robot states (Replay), the support layout matters little: best / corners / all → phantom 55 /
    45 / 45 %.
- **Why it matters (measured):** changing only the planner's support spacing turns a working object (18, 17 goals)
  into a failing one (3, 1). The support model is part of the object model; PA's is fixed for the T.
- **What we did:** identified in PA-sim. Our LCS uses a 3-point "best triangle" from the pin's head footprint
  (±5 mm). The honest stack (I1a) has no support contacts. Mechanism inside the LCS: §7.

### I6. The cold start assumes every contact closed; knot 1 closes gaps by moving the object
- **Where:** cold start δ = 0, w = 0 every solve (= DAIRLab).
- **Algebra:** targeting η = 0 for every pair asks for φ/dt + Jv = 0 at knot 1 (75 ms), for the tool pair and for
  object-object pairs.
- **Evidence:**
  - Robot plans starting ≥ 3 mm from the pin (12-01 ~14:10) close the gap in knot 1, and 75-79 % of the closing is
    the pin moving:

    | run | gap before → after knot 1 | share closed by the pin |
    |---|---|---|
    | 1352 | 7.9 → 0.9 mm | 79 % |
    | 1147 | 11.0 → 0.7 mm | 77 % |
    | 1225 | 4.5 → 0.4 mm | 75 % |

  - PA-sim has a first-knot jump too (12-01 ~13:00). On working runs it is 0.4-0.66 of the object half width.
  - Object-object pairs, robot (12-01):
    - 1604: the knot-1 forecast points toward the neighbour (cos +1.00) and away from the goal (cos -0.51);
    - with `c3.seed_oo`: cos to the goal +0.75..+0.94;
    - pushes 0/3 → 5/6, different layouts (confounded).
- **What we did:**
  - `c3.seed_oo` (object pairs start at their measured gap): kept.
  - `lam_off_gap` on neighbour pairs: kept.
  - `final_lock_all`: phantom gone, but the plans do not push.
  - Tool-object gap: open.

### I6b. Projection weights U_λ : U_η = 1000 : 1 make every table contact project as sticking
- **Where:** PA c3 options u_lambda / u_eta (w_U 0.5 x 1000 / 1). Sliding enters the plan only through the projection.
- **Evidence (Replay only, 112 robot states, `contact_bounds_test.py` set 8, 12-02 ~18:00):**
  - At s 0.043, 0-1 % of table contact-knots are projected as sliding.
  - With a table-only ratio of 1 (`c3.u_lam_ground`), real pushes from behind the pin's middle go 23 → 49 % (s 0.043,
    ADMM 3) and 24 → 50 % (s 0.13, ADMM 8).
  - No gain from the robot's actual tip spots at the pin end (4-17 %).
- **Status:** closed loop untested. The one robot run (1341, 2/4) is confounded (stale tool calibration, old timing).
  Isaac arm PDGc3pR1844U is pending.

### I7. The 1000x final-QP tool lock makes the tip follow the forecast object
- **Where:** `final_augmented_cost_contact_scaling` 1000 on the tool λ.
- **Evidence:**
  - PA-replay (11-27), 66 gap-open plans: the planned gap rate is < 1 mm from knot 1 on in 100 % of 22.6 g plans,
    so the tip follows the planned object.
  - Robot, measured:
    - stick side: set-point on the face, no press (I4);
    - glide side, 1708/1718: knot-1 jumps 12-20 mm with the tip held at the forecast pin;
    - 1433 push 4: the forecast pin jumps 8-10 mm onto the tip while the real pin stays.
- **What we did:** no change to the lock.

### I7b. Contact geometry and friction are hand-set and never checked against measurement
- **Where:** PA uses fixed μ (0.42 tool / 0.46 table) and nominal geometry. Our tool tip's μ is 0.2.
- **Evidence:**
  - Robot (12-02 ~16:50): pins start moving at a tip-to-outline gap of p50 +6.0 to +7.2 mm (4 runs, 13-32 onsets
    each). This gap should be ~0; the cause is not established (§7).
  - A tool re-grip shifted the tip 3.6 mm (tool_1325 vs tool_1404).
  - Cited, not ours: adaptive C3 (arXiv 2310.09893) reports plain C3 failing with 5 mm geometry error.
- **What we did:** the tool is recalibrated after every re-grip. An offline fit of the gap offset and friction to 9
  robot runs is running (`scripts/real/model_fit.py`, user decision 12-03); no result yet.

## 2. Closed-loop issues (how much of each plan is executed)

### I8. Replanning period vs horizon, and the start-state clamp
- **Evidence (measured, 12-02 ~14:30 / ~14:45):**
  - PA-sim: a new plan every 24-28 ms, 0.675 s horizon, ~4 % of each plan executed.
  - Robot: a new plan every 237-351 ms, 0.45 s horizon, 53-78 % executed.
  - `predict_x0` (PA `ResolvePredictedEEState`) clamps the new plan's start to the measured tip ± 2 dt², with dt =
    min(0.1, solve time). That is ±20 mm at our solve times and ±1.25 mm at PA's 25 ms. Measured plan start vs real
    tip: p90 4.7-4.9 mm, max 13-24 mm.
- **What we did:** `cp.eval_workers 4` (period 137-196 ms) and `cp.predict_clamp_dt 0.025` (PA's effective clamp).
  - After the fix: plan start vs tip p90 1.6-2.7 mm.
  - Robot runs after: 1433 5/5, 1451 6/6, 1536 6/6, 1619_2 6/7 pushes.
  - Before (1409, already with s 0.13 + dissipative + lam_off_gap): push 1 neighbour stop, then the runner crashed (rclpy error).
  - The two fixes went in on different runs: `eval_workers 4` alone in 1425_2 (period 137-160 ms): 1/5 pushes, but the
    failures were the neighbour-guard loop (pushes 2-4) and a tracker swap (push 5), not timing. `predict_clamp_dt` was
    added in 1433 together with `--neighbour-overlap` (which removed that loop).
  - Not isolated: the clamp and the neighbour rule changed together; one run per setting; layouts differ. The
    plan-start measurement (p90 4.7-4.9 → 1.6-2.7 mm) is attributable to the clamp; the push counts are not.

### I9. The switching layer
- **Evidence (measured):**
  - PA-sim:
    - 288 "unproductive in C3" → reposition switches in 15 min (Push-T), 402 in 30 min (4 objects);
    - all goal progress happens in C3 mode (+3.3 m vs -0.02 m while repositioning).
  - Robot, 12-02:
    - 55-77 % of push time is spent repositioning in the air;
    - C3 phases last 0.7-1.8 s (p50);
    - 142/186 C3 phases start 3-8 mm from the pin: progress p50 0.0 mm, ≥ 2 mm in 15 %;
    - 7 phases in contact, behind the pin, on the push line through the COM: ≥ 2 mm in 57 %;
    - spot cost vs real progress: Spearman -0.20.
- **What we did:**
  - learned "prefer behind" weight `policy_s`: Isaac 29 → 51/66 scenes done;
  - `repos_height` 0.03 m (P6);
  - analysis tools `cand_audit.py` and `sampler_audit.py`.

## 3. Parameters set for PA's demo objects

| # | PA setting | Measured effect on other objects or scenes | Evidence | What we use / status |
|---|---|---|---|---|
| P1 | 1 kg model, inertia diag(0.003, 0.003, 0.006), for every object | success follows the model mass (I2) | PA params; PA-sim mass matrix | fixed s; honest stack; model fit running |
| P1b | μ 0.42 tool / 0.46 table | our tip is 0.2; μ 0.42 in the planner raises the pusher share (x3.9) but not the number of carrying edges | Replay 11-30 | measured μ |
| P1c | goal tolerance 2 cm, sampler grid and retention radii for ~15 cm objects | larger than the pin's half length | PA-sim pin runs scaled them x0.25 | scaled to the object |
| P2 | sample clearance 27 mm / landing buffer 35 mm (pusher centre, set for a 19.5 mm sphere) | in clutter: PA applies the 27 mm clearance to every other pin too (obstacle_clearance -1 = sample_clearance), so at both push starts 400/400 valid samples lie in front of the pin (behind 48-53/400 with 4 mm to the other pins) | robot 1225/1229 (`pa_sampler_sides.py`); Isaac ladder: +clearance 0.19 → 0.24, +buffer 0.24 → 0.45 | tip radius + 3σ pose error: 7.5 / 8 mm centre |
| P3 | position/pose cost switch at 5 cm | a 39 mm pin with 3 cm goals is in the pose phase in 1289/1289 cycles; front spots cost 81-88 vs behind 387-457 | robot 1438 | open (scaling the switch alone did not fix it) |
| P4 | tool contact with the nearest object only | the contact goes to a neighbour: real-pin reach 9 % (nearest) vs 100 % (all) in replay; 15/18 states of 1501 p2 | Replay; robot | open (`pp.ee_contacts=all` 1/5 on the robot, 1544) |
| P5 | 4 samples per cycle over the whole perimeter | 9.8 % of accepted samples are good push spots; good spot offered in 19-27 % of cycles, taken in 64-72 % when offered | `sampler_audit.py` (223 states), `cand_audit.py` | open. Internal faces (16 % of proposals) were our port's issue: fixed b4cd0b7, no gain |
| P6 | repos_height 0.1064 m | 3.9 s vertical travel per reposition at 0.05 m/s | robot 12-02 | 0.03 m (1619_2: peak 33 mm) |
| P7 | workspace annulus [0.28, 0.75] m as a DRAKE_DEMAND abort | ends the run: 2 of 4 unchanged 1 kg Push-T runs (224-240 s), m005 (inner), k100_b (outer) | PA-sim, `PMD_PRINTF` | robot: reach map on samples and start spot, reach_min 0.15 |
| P8 | PA planner hangs | pin with ±20 mm spheres 3/3 at 6-10 s; 5 mid-run "silent" stops (mass_matrix2 m010 / heavy_lightmodel_r2 / light_true_noscale_r2, S3 k050 / k025_low_r49); no assertion printed | PA-sim | cause not established (§7) |
| P9 | `travel_cost_per_meter` 0 in every shipped config | tip effort R 10⁻³-10⁻¹, 3-6 orders below the other cost terms | PA-replay 11-27 | not changed |
| P10 | push_t controller hard-codes the T's two links | a single-link object aborts the controller at start (3/3) | PA-sim `s3pin/crashed_single_link` | pin modelled as two joined halves |

## 4. Scene-level failures of PA-style arms (Isaac pas_p1-3, robot)

| Issue | Evidence | Status |
|---|---|---|
| Pushes starting with objects touching | best PA arm RSOCL: touching 22/116 = 0.19 (69 % time out) vs free 0.54; FIX 0.62 vs 0.75; robot R1844 0/3. S1 (R1844 + reach map): s 0.043 touching 0.28 vs free 0.70; s 0.4 0.55 vs 0.78. S8 R1844T (live neighbour poses, s 0.043): touching 50/116 = 0.43 vs free 0.66 (R1844 0.28 / 0.70) | two partial levers: s 0.4 (0.28 → 0.55) and live neighbour poses (0.28 → 0.43, unpaired push-level z ≈ 2.5); residual gap to free open; R1844T overall +0.043 (se 0.034, n.s.) |
| Long goals (> 3 cm) | RSOCL ≤ 3 cm 0.65 vs > 3 cm 0.38; FIX 0.76 / 0.74; robot R1844 0.86 / 0.27 (3/11) | C3 stall share 0.12 in both arms, so not stalls; cause not established |
| PA's sampler options are needed in clutter | ladder PASR 0.02 → +policy_s 0.17 → +seed_oo 0.19 → +clearance 0.24 → +buffer 0.45; FIX 0.74 | best PA arm 0.45 vs 0.74 |

## 5. What the evidence says CI-MPC needs to generalize, and what to watch

| Requirement | Backed by |
|---|---|
| The slip penalty must not depend on the object's mass: fixed and reported s, or no support complementarity | I2: PA-sim 0 → 2.4 goals/min with the model mass alone; Isaac 9/166 → 80/114 |
| Plans checked against the exact contact model; score progress on the exact rollout | I1, I4: plan inputs move the object 0.00 mm (ours and PA's); honest stack 33 → 62 % (push_env), phantom ~1 % on the robot |
| The support model must follow the object footprint | I5: support spacing alone takes PA's T from 18/17 to 3/1 goals |
| Cold start from measured gaps, at least for object pairs | I6: knot-1 forecast toward the neighbour, cos +1.00 → toward the goal +0.75..+0.94 |
| Distances and heights from geometry and sensing error, not from demo objects | P2, P3, P6 measurements |
| Log the executed fraction of each plan and the start clamp | I8: measured 4 % (PA) vs 53-78 % (ours). Not isolated as a cause, so a diagnostic, not a requirement |

Diagnostics to log on every run:

| Diagnostic | Measured when working | Measured when failing |
|---|---|---|
| phantom share (plan ≥ 2 mm, actual < 1 mm) | ~1 % (honest stack, robot); 32 % (PA-sim Push-T, 1 kg) | 74 % robot; 97-100 % PA-sim pin |
| table share of the planned forward force, first knot | ≤ 0 under Coulomb friction | 85 % ours FIX, 87 % PA 1 kg |
| knot-1 forecast jump / object half width | 0.34-0.66 w (PA-sim working runs) | 0.01 w (PA-sim 22.6 g model); 2.4-4 w (robot, PA model) |
| plans with planned pusher > 5 mm forward | 71 % (PA-sim Push-T) | 14 % (PA-sim pin), 18 % (PA-sim 22.6 g model) |
| executed fraction of each plan | ~4 % (PA-sim), ~35 % (robot 1433) | 53-78 % (robot before the fix) |
| C3 phases starting 3-8 mm from the object | - | 142/186, progress p50 0.0 mm (robot 12-02) |

## 6. Consequence for the paper (`docs/paper_rss/main.tex`)

Superseded later on 2026-12-03 by the restructure into an analysis paper (variants B / F / C, s sweep, both sides of
the consistent planner; see PROGRESS). First pass, 2026-12-03 (main.tex, still 5 pages + refs): abstract + intro + contribution "What generalization requires";
H2 restated as "collapses when s is set by a light model mass" (right side of the window only in Limitations, as open);
new Sec. VII paragraphs "The released planner in closed loop" (mass matrix inline, pin 0/7 vs T 8-20, support
spacing 8-20 → 3/1), "Other demo-object choices" (I6 cold start, I6b labelled offline, I8 as not isolated),
"Requirements"; E4 now = ADMM rounds / replan rate in PA-sim (not done). Cut for space: Table I (first-knot table;
released velocities kept in text), the single-state 16-round fixed-s example, wording.

- E4/H4 in closed loop on the released code: the mass matrix (I2) and the pin-vs-T / support-spacing result (I5).
  This answers "is it your implementation?" with PA's own code and sim.
- H2 needs both sides: per-mass s puts the light object below the window (PA-sim 0 goals; Isaac 5 %). Isaac and robot
  show a decline above an optimum (S1 final: 0.71 at s 0.4 → 0.58 at 1.49; PAMR; robot s 1.49), and the optimum
  differs between stacks (0.043 vs 0.4). The s window was swept on evaluation seeds s0-21.
- Method-level findings with evidence: I5 (support spacing), I6 (all-closed cold start), I6b (offline only, label
  it), I8 (as a measured difference, not a cause).
- Keep out (engineering of our setup): reach guards, tool calibration, tracker gates, P6.

## 7. Not established (do not claim)

- Why a narrow support makes "object moves, pusher does not" plans cheap (I5); untested idea: small friction
  moment about the long axis.
- Whether PA's fast replanning is *why* it tolerates bad late knots (I8); no PA-sim run at a slow replan rate.
- Whether PA's success depends on its unconverged ADMM (I3); ADMM count not varied in PA-sim.
- The cause of the +6-7 mm tip-to-pin gap at motion onset (I7b); candidate calibration offset, overlay check not
  done.
- The cause of the PA planner hangs (P8); candidate: rejection-sampling loops in `generate_samples.cc`, not verified.
- The touching-start failure (§4): frozen neighbour poses in our LCS (`--multi-static`) explain part of it (R1844T touching 0.43 vs 0.28, S8 2026-12-04), s explains more (s 0.4: 0.55); neither closes the gap to free starts (0.66-0.78). Do not claim a single cause.
- The long-goal failure (§4).
- Whether learned switching rules transfer (paper H7); no experiment yet.
- `u_lam_ground` in closed loop (I6b).
