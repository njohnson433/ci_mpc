# Pin-declutter pipeline review (2026-11-23): real issues vs patches, SotA, simpler options

Sources:
- full patch inventory: `docs/research/pin_patch_inventory_2026-11-23.md` (~145 patches, commit, default, trigger run, evidence, root cause)
- literature memo: `docs/research/pin_pushing_sota_2026-11-23.md` (~35 papers checked; its rolling hypothesis is refuted, see the note at its top)

## 0. Update 2026-11-24 (after night2): option A already exists and was already tested, and the user already chose C3+

- The user decided on 2026-11-19 that C3+ stays (contact-implicit MPC, contact forces in the plan). The line pusher is a **reference only** (PROGRESS 11-20 00:00).
- A line executor exists (`push_c3plus.py --executor line`, batch config PDGc8L, `declutter_e2e --executor line`). It pushes through the centre along pin → target, steers back onto the line, and lifts / comes down 3 cm behind when beside or past the pin. That is close to option A minus the speed cap and the static-pin prior.
- Isaac exec1, scenes 0–10, cap 8:

  | executor | scenes done | pushes reached | repos per push | median sim time |
  |---|---|---|---|---|
  | line (PDGc8L) | 9/11 | 50/52 | 2.2 | 45 s |
  | C3+ (PDGc8) | 6/11 | 14/68 | 19 | 590 s |

- night2's best C3+ config (PDGffa) reaches 56/67 pushes but needs 367 s.
- So the fork in section 4 is resolved toward its second branch: C3+ fixed at the root (option C), measured against the existing line executor. The line executor has never run on the robot (push_c3plus_real.py has no `--executor`). Porting it would give the robot baseline.

## 1. Bottom line

- **~145 patches, but only 5 real problems.** About 80 % of them compensate for two physical facts:
  1. **The C3+ plan is not physical for a 22.6 g pin** (RC1 + RC2, ~44 patches).
     - ADMM leaves table friction at ~0.5 % of the real value, so the plan believes the pin slides on a ~0.003 N nudge: 5.4 mm planned vs 0.1 mm actual per 0.9 s.
     - The set-point therefore parks on the pin outline and nothing presses.
     - Converged, the model has a dead zone: no push below μmg, runaway above it.
  2. **Near contact, the tip's position relative to the pin is uncertain, and the approach is not designed** (RC3 + RC5, ~38 patches).
     - Track jitter, swaps and occlusion by the tool.
     - Set-point jumps and diagonal descents land on the pin top.
- The other three real problems:
  - the high-level planner has no model of execution risk (RC8, ~16);
  - the ZED mount and the tool grip drift (RC4, ~10);
  - our sim and env cannot show the real failures (RC10).
- **The patches stack.** Each new patch fixes a side effect of the previous one:
  - executor: exec_pin_motion → candidate filter → push cone → approach speed cap (4 deep);
  - graspable stop rules: 5 deep;
  - tracker relocation gates: 3 rounds;
  - neighbour guard → close-start fix → repos_target_check → debounce;
  - descent: 6 runner guards, removed 11-20; 4 controller guards added 11-23 (they tainted night1, now opt-in).
  - This stacking is the sign of a missing model, not of missing tuning.
- **Only one patch has a repeated closed-loop win: ForceAdapt** (Isaac 9/11 vs 7/11 scenes twice; robot 1549 8/8). The physics explains why:
  - with K = 2500 N/m, moving a pin needs 0.04–0.4 mm of set-point penetration (μmg ≈ 0.1 N);
  - ForceAdapt is effectively a slow integrator that pushes the set-point into the pin, which the plan never does;
  - it fixes the plan's error at the force layer.
- **SotA verdict.** No published singulation or decluttering system uses contact-implicit MPC.
  - Danielczuk 2018, Dong 2019 (ClusterPush), Dogar & Srinivasa, Eitel 2017, VPG and Kiatos all use the same recipe: a straight push primitive, then re-observe, scored by separation or grasp quality.
  - Push Anything targets larger objects with pose goals (2–5 cm tolerance). It gets its robustness from end-effector sampling. Its 1000× pusher-force weight is DAIRLab's own band-aid for the same artefact.
  - Pushing one sliding pin with a point tip is the textbook Lynch & Mason / Hogan & Rodriguez case: a known stable push cone, solved with kinematic pushing.

## 2. The five real issues, and what the field does instead

| # | Real issue (our patches) | What SotA does | Robust and general? |
|---|---|---|---|
| 1 | **The plan doesn't encode the press.** Phantom table friction; dead zone when converged; warm start locks the contact mode; cold start stays out of contact. (~44: ADMM 8, cost ×100, progress_loops ×5 values, switch fractions, executor chain, ForceAdapt, CMA-ES tuning) | **Kinematic pushing:** the pusher path is commanded *through* the object along a stable push direction (Lynch & Mason stable pushing, the limit-surface push cone, Hogan's FOM with a fixed sticking mode). If MPC is wanted: quasi-static plus fixed sticking mode, Pang/Suh smoothing, or sampling MPC through an exact contact sim (MJPC, Arruda MPPI). Whatever the solver, add a **plan honesty check**: re-simulate the planned pusher path with an exact LCP and reject plans whose pin motion differs. | Kinematic stable pushing: yes, decades of real use. Honesty check: yes, cheap, any solver. C3+ as is: no, its failure is structural for light objects. |
| 2 | **Unreliable tip/pin geometry near contact, and no designed approach.** Jitter 0.9 mm/axis, 0.25 jumps of >3 mm per s within 30 mm of the tip; landings on the pin top (most of the 8 force aborts); impact launches at 5–8 mm set-point jumps. (~38) | **Push-primitive approach:** pre-push standoff 12–15 mm behind the pin on the push line, landing spot checked free, vertical descent at the standoff, then a horizontal approach capped at 2–3 cm/s within ~10 mm of the pin. The pin leaves at ≈ (1+e)·v_tip whatever the gains, so the speed cap is a physics bound. **Tracking:** pins nobody is touching are assumed static, the pin count is known, the tool tip is used as a measurement while in contact (Yu & Rodriguez, tactile SLAM), and the tool is retracted out of the camera view before each look. | Yes. Geometry and physics bounds, nothing tuned to a run. |
| 3 | **The planner has no execution-risk model.** It assumes each push lands exactly; the ideal executor gets 8/8 where C3+ gets 2/8 on the same plan; inner pins fail more. (~16) | Score candidate pushes with **10–20 randomised rollouts** in a 2D physics engine: expected gain in graspable pins minus risk (ClusterPush with Box2D, King's UMCP, Danielczuk), with a hard workspace limit. Or **fit push risk from our own logs**. | Yes. Data-driven risk calibrates itself as data comes in. |
| 4 | **Calibration drift.** The ZED was re-installed 7 times in 8 days (up to 6.6°); the tool shifts 3–7 mm per re-grip; plan start vs measured tip is 1.8–2.1 mm off. (~10 + manual work) | A rigid camera mount; an **online extrinsic check** each look (reproject the known table plane or a fixed marker; refuse if off). Tip found by a touch-off or a wrist-camera check before each session (we have that). | Yes. The fix is hardware plus a check, not more patches. |
| 5 | **Validation gap.** The env never swaps tracks; push_env stall share is biased by 14 points; Isaac flips 6/11 scenes between repeats. | Identify 3–4 friction / impact parameters from ~30 real pushes; use the sim to **rank** candidates, not as truth; A/B on fixed layouts with repeats. Bauza: learned models beat analytic ones after fewer than 100 pushes. | Yes. |

Things already settled (not re-litigated here):
- mass is retracted (1 kg: 45 vs 43 %; 1 kg + ff_plan: 47 vs 45 %);
- per-contact LCS scaling is refuted;
- quasi-dynamic C3+ ties or loses closed loop (58 vs 56 %; 59/69 vs 61/69);
- "LLC too soft" is refuted: the tip reaches its set-point within 0.1 mm along the push direction;
- the warm start locks the mode;
- multi-object C3+ is unconverged, with phantom neighbour motion (DAIRLab's pyc3 gives the same plans);
- rolling pins: refuted by the geometry. The square head carries the COM and the shank hangs 1 mm above the table, so a lying pin slides.

## 3. Simpler pipeline options (ranked by expected robustness / effort)

| Rank | Pipeline | What it removes | Effort | Risk |
|---|---|---|---|---|
| **A** | **Push primitives + re-observe.** pin_plan already gives the pin, direction and distance. The executor becomes a 5-state script: standoff behind the head face on the push line → check landing free → vertical descent to push height → approach ≤ 2–3 cm/s → straight push of planned distance + 3–5 mm (the set-point travels through the pin, so position control presses with ~10× surplus force) → retract out of the ZED's view → look. Pins nobody touched keep their pose. | RC1, RC2, RC5 and most of RC6 / RC7 (the executor chain, progress rules, switching fractions, ForceAdapt, descent guards) | Low: 1–2 days on our runner, and the same primitive runs in Isaac and push_env | Point contact on a 10 mm head can make the pin spin if the push line misses the COM: push on the head face through the COM, and keep pushes short |
| **A′** | A + a 2–4 cm **flat paddle** tip | Line contact is stable over a wide push cone and tolerates 3 mm tracking error (Lynch & Mason; Dong reports edge pushes beat point pushes by ~13 %) | New tool + tip calibration | Hits neighbours more easily; needs room |
| **B** | A + **feedback during the push**: keep the push line through the tracked pin COM (Zhou & Mason, Hogan FOM-style with a fixed sticking mode) | Like A, plus recovery from small spins | Medium | Needs the tracker to be reliable during contact (RC3) |
| **C** | Keep MPC, but honest: C3+ with a quasi-static model and fixed sticking mode (or the limit-surface ground model + x_from_rollout from src-f1, offline only so far), plus an honesty check, plus the speed-capped approach | Keeps the CI-MPC research story | High | Not expected to beat A on this task; only the offline criteria are met so far |

Independent of the choice (all cheap, all general):
1. **Speed cap near the pin** (2–3 cm/s within ~10 mm): a physics bound against launches. We have 8 mm/s approach in the executor stack only.
2. **Standoff + vertical descent** for every first contact, not only for short repos moves.
3. **Static-pin prior + pin count + retract before look** in the tracker. This attacks the RC3 thrash at the source instead of debouncing it.
4. **Push-risk term from the logs** in pin_plan, or a rollout score.
5. **Online ZED extrinsic check** at each look.

## 4. The fork (the user's call)

- If the **goal is reliable decluttering**:
  - build A as a new executor (it reuses pin_plan, the scan / verify loop and the runner);
  - A/B it against the current C3+ executor stack on the same Isaac layouts (night batch), then on the robot.
  - Expected: most RC1 / RC2 / RC5 patches become unnecessary.
- If the **goal is a C3+ result** (thesis): use A as the honest baseline, and fix C3+ at the root (option C plus the honesty check), measured against A.
  - The patch stack on top of a non-physical plan is not a result that will hold up.
- Either way, items 1–5 above pay off.

## 5. Cheap experiments before deciding (no new infrastructure)

1. **Primitive vs C3+ in Isaac:** 10 fixed clutter layouts × 2 repeats, same pin_plan; metric = graspable pins and pushes per layout.
2. **Approach-speed sweep** on the robot with one isolated pin (1, 2, 4, 8 cm/s): measure launch distance; this checks the (1+e)·v bound.
3. **Push-height / contact-point sweep** on the head face (centre vs ±3 mm off the COM line): spin rate per mm of push; this sets how accurate the push line must be.
4. **Tracker with a static prior** replayed on 1826 / 1749 logs: jumps per s within 30 mm of the tip, before vs after.
