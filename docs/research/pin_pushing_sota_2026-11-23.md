# SotA memo: robust pushing for pin singulation (FR3 + point pusher + C3+)

> **Correction (2026-11-23, main session):** the rolling hypothesis in this memo is refuted by the pin geometry (PROGRESS 2026-11-17 11:20): the pin has a 10x10 mm square head that carries the COM, and the shank hangs 1 mm above the table, so a lying pin slides and does not roll. Ignore the rolling arguments and the rolling experiment.


Date: 2026-11-23. Scope: published work up to 2026, read against our nine problems.
Status of the citations: the arXiv IDs and venues below were checked against search results while writing. Items marked *(mem)* are cited from memory and were not re-checked.

---

## 0. Bottom line

1. **Nobody in the literature uses contact-implicit MPC for singulation or decluttering.** The singulation and pre-grasp literature (Dogar & Srinivasa, Danielczuk et al., Dong et al., Eitel et al., Hermans et al., Zeng et al., Sarantopoulos/Kiatos et al.) uses discrete straight-line push primitives. Each push is executed open-loop or with light feedback, the scene is re-observed between pushes, and a push is chosen by how much it improves graspability or separation. These systems work on real robots with far coarser perception than ours.
2. **Push Anything (C3+) solves a different problem.** It drives objects to pose goals (2 cm / 0.1 rad single-object, 5 cm / 0.4 rad multi-object) on larger household and 3D-printed objects. It models every object with the same mass and inertia and gives no masses. It tracks with FoundationPose + XMem, and the authors themselves say tracking degrades under occlusion. Its global behaviour comes from a **sampling layer** over end-effector positions (Venkatesh et al. 2025). That paper's own project page says plain C3 "essentially always fails" because of geometric local minima. **The contact-implicit part is the fragile local refiner. The robust part is sampling plus re-planning.**
3. **The physics of our task is unusual, and that explains several of our problems.**
   - Table friction on a 22.6 g pin is μmg ≈ 0.04–0.09 N (μ = 0.2–0.4). That is 10–50× smaller than the force from 1 mm of impedance set-point error (K = 500–3000 N/m gives 0.5–3 N). It is also below the FR3's external-force estimate noise floor *(mem: typically ~0.5–1 N)*.
   - So "the LLC doesn't press" (problem 3) **cannot be a force-magnitude problem**. Either the set-point never gets behind the pin (a planner issue, i.e. problem 1), or the tip meets the pin at the wrong height.
   - A cylinder lying on its side **rolls** when pushed across its axis. Rolling resistance is about 10–100× lower than sliding friction. A sliding-friction LCS (dynamic *or* quasi-static) is therefore the wrong model for transverse pushes, and it plausibly causes the "stuck below μmg, runs away above it" behaviour. **This is a hypothesis.** Verify it with ten transverse and ten axial pushes on the real table.
   - A pin pushed axially (end-on) slides, so it is quasi-static. The stopping distance v²/(2μg) is 0.4 mm at 5 cm/s.
4. **Recommended direction.** Replace C3+ for this task with a **primitive-based singulation loop**: an analytic or sampled push selector, a guarded straight-line push at capped speed, then retract and re-observe. Optionally add a simple geometric feedback law during the push. Keep C3+ as a research comparison, not as the production path. Section 11 gives three architectures, ranked.

---

## 1. Propulsion artefact / unresolved complementarity (problem 1)

**What we see.** ADMM returns plans in which the pin moves although no pusher force is applied. The tip hovers and the mode switch never fires. With the dynamic LCS, the pin is stuck below μmg and runs away above it. With the quasi-dynamic LCS, plans are honest, but cold ADMM sits in the no-contact minimum and a warm start locks the contact mode.

**Mechanism.** C3/C3+ is an ADMM *heuristic* on a non-convex mixed-integer problem.
- In Push Anything, C3+ runs a fixed **3 ADMM iterations** and returns the **quadratic-step** iterate, because that "empirically worked better" ([Bui et al. 2025, arXiv 2510.19974](https://arxiv.org/abs/2510.19974)). It also puts a **weight of 1000 on end-effector–object contact forces** in the final QP.
- The QP iterate is not guaranteed to satisfy complementarity. So "object moves without pusher force" is an expected output whenever the QP finds that cheaper than real contact. The 1000× weight is DAIR's own tuned hack against exactly this artefact.
- With a 22 g object, the friction term is numerically tiny next to the robot-force and tracking costs. This makes the trade-off worse.

**How SotA handles it.**

| Approach | Paper | How it avoids the artefact | Robust / general? |
|---|---|---|---|
| Sampling over contact locations plus a local CI-MPC, choosing the lowest cost | [Venkatesh et al. RA-L 2025, arXiv 2505.13350](https://arxiv.org/abs/2505.13350), [project](https://approximating-global-ci-mpc.github.io/) | Sampling puts the tip next to a useful face, so the local solver starts near contact | Partly. Global search fixes the local minimum, but the local plan can still be inconsistent |
| Fix the contact mode (sticking) during the push and enumerate mode schedules | Hogan & Rodriguez "Family of Modes" [arXiv 1611.08268](https://arxiv.org/abs/1611.08268); [convex hybrid MPC, arXiv 1710.05724](https://arxiv.org/abs/1710.05724) | No complementarity on the pusher contact: each mode is a convex QP | **Yes** for single-contact pushing. It needs a known contact geometry, which we have for a cylinder |
| Exact complementarity via MPCC / NLP | Moura et al. ICRA 2022 [arXiv 2109.13145](https://arxiv.org/abs/2109.13145) | Solves the complementarity to tolerance (no ADMM early stop) | Moderately robust. It needs NLP warm starts, and it is about 10–100 ms for a planar pusher |
| Quasi-dynamic convex model plus **smoothing** (log-barrier κ / randomized) | Pang, Suh, Yang, Tedrake T-RO 2023 [arXiv 2206.10787](https://arxiv.org/abs/2206.10787) | Smoothing gives "force at a distance". The gradient points toward making contact, which removes the no-contact local minimum. Anneal κ toward 0 | **Yes**, in principle. This is exactly the remedy for "cold ADMM stays in no-contact". It costs a different solver |
| Contact Trust Region MPC on the CQDC model | Suh, Pang, Zhao, Tedrake IJRR 2025 [arXiv 2505.02291](https://arxiv.org/abs/2505.02291) | The trust region respects unilateral contact instead of using a Taylor ellipsoid | Robust on planar iiwa-bimanual hardware. It is a heavy stack |
| Complementarity-free contact model | W. Jin, RSS 2025 [arXiv 2408.07855](https://arxiv.org/abs/2408.07855) | Closed-form, differentiable time-stepping, so there is no complementarity to leave unresolved. CI-MPC runs at 50–100 Hz | Promising. It is validated on dexterous hands, not on light objects |
| Bundled / randomized-smoothing gradients | Suh, Pang, Tedrake RA-L 2022 [arXiv 2109.05143](https://arxiv.org/abs/2109.05143) | Averaged gradients across modes, which helps iLQR through contact | General idea. It adds noise and samples |
| Sampling MPC with a full simulator (exact LCP each step) | MuJoCo MPC / Predictive Sampling [arXiv 2212.00541](https://arxiv.org/abs/2212.00541); MPPI pushing [Arruda et al. 2017, arXiv 1710.04005](https://arxiv.org/abs/1710.04005) | Rollouts go through a real contact solver, so a plan cannot "cheat" physics, only exploit simulator errors | **Robust** to the artefact class. It depends on simulator fidelity for rolling and thin contact |

**General-purpose fix (independent of solver): a plan honesty check.** Before executing, forward-simulate the planned pusher trajectory through an exact LCP or simulator step. Reject or replan if the predicted pin displacement differs from the plan's by more than a few mm. This is cheap (one LCP per step) and turns a silent artefact into a detectable event. Nothing in the C3 papers does this. It is standard practice in sampling-based MPC, because there the rollout *is* the check.

**Light-object specific findings.** No paper reports C3/C3+ on objects under 50 g. Push Anything gives no masses and uses identical inertias. Mason-style quasi-static pushing assumes friction dominates inertia, which is very true for an axially pushed pin at ≤5 cm/s. That makes a quasi-static or kinematic model the *physically correct* choice. A dynamic LCS for a 22 g object is ill-conditioned (forces ~0.05 N against costs on N-scale inputs).

## 2. Phantom neighbour motion in multi-object C3+ (problem 2)

**Mechanism.** This is the same unresolved-complementarity issue, now on pin–pin contacts. Every neighbour with an unresolved λ/gap pair can "move for free" in the QP iterate. Push Anything's multi-object success is 92.5%, and it shortened the horizon to 7 for 3–4 objects. It also reports occlusion-degraded tracking.

**SotA handling.**
- Singulation planners **do not plan neighbour motion with an approximate model**. They either (a) score candidate pushes by rolling them out in a full 2D physics engine ([Dong et al. CASE 2019, ClusterPush, Box2D](https://goldberg.berkeley.edu/pubs/2019-CASE-zisu-singulating.pdf); [King et al. physics-based rearrangement](https://h2t.iar.kit.edu/pdf/King2015.pdf)), or (b) treat neighbours as obstacles and push into free space ([Danielczuk et al. CASE 2018](https://goldberg.berkeley.edu/pubs/CASE2018-mike-linear-push-policies-final.pdf)).
- Robust choice: model only the target pin dynamically, and keep neighbours as collision constraints or as cost on predicted contact. Use a real simulator for candidate *selection*, where exact contact resolution matters.

## 3. Position-controlled LLC "doesn't press"; ForceAdapt feed-forward (problem 3)

**Physics check.** The needed push force is 0.04–0.09 N for sliding and less for rolling. A 1 mm set-point penetration at K ≥ 500 N/m already gives ≥ 0.5 N. **A position or impedance controller has 10× surplus force as soon as the set-point is behind the pin.** If the pin doesn't move, the cause is one of three things:
- (a) the planned set-point is not behind the pin (the propulsion artefact);
- (b) tip-height or contact geometry: the tip rides over the pin or presses down on it (see §5);
- (c) a set-point deadband or saturation in the LLC.

**SotA practice.**
- Hogan & Rodriguez and Zhou & Mason push with **stiff position-controlled industrial arms** (ABB IRB 120) using a kinematic pusher velocity input.
- Push Anything uses an OSC with an end-effector force as the MPC input. Its objects are heavier.
- [Cufino et al. 2026, "Compliant Non-Prehensile Pushing", arXiv 2605.25672](https://arxiv.org/abs/2605.25672) is the most relevant recent work. An MPC adjusts the *position/velocity set-point* of an impedance controller, and an **energy-tank passivity filter** limits force build-up from tracking error. Note that force is produced through the set-point, not through a feed-forward term.

**Verdict.** ForceAdapt is treating a symptom of problem 1. For a 22 g pin, force feed-forward adds a bias that becomes an *impulse* when contact is lost or gained, which feeds problem 4. The robust approach is kinematic set-point pushing at moderate stiffness, with force used only as a safety threshold. Optionally use Cufino-style passivity if pushing into clutter that can jam.

## 4. Impact launches when the set-point jumps at contact (problem 4)

**Mechanism.** The robot's effective mass (a few kg) is much larger than 0.0226 kg. So the pin sees a moving rigid wall, and its post-impact speed is about (1+e)·v_tip, whatever the impedance gains. Compliance only helps if it sits *at the tip* (a soft sleeve), not in the controller.
- Sliding distance after launch is v²/(2μg). At v_tip = 0.1 m/s it is ~2–7 mm. At 0.3 m/s it is ~15–60 mm.
- If the pin rolls (transverse push), the distance is roughly 10× longer.

**SotA practice.**
- Guarded moves: approach at a capped speed until contact or a distance threshold, then switch behaviour *(mem: Will & Grossman 1975; standard in industrial assembly)*.
- Quasi-static push primitives assume and enforce slow execution (Dogar & Srinivasa [IROS 2010](https://ri.cmu.edu/publications/push-grasping-with-dexterous-hands-mechanics-and-a-method); [RSS 2011 framework](https://roboticsproceedings.org/rss07/p09.html)).
- MPC set-points are smoothed by a jerk-limited trajectory generator *(mem: Ruckig, arXiv 2105.04830)*.

**Robust fix (general, not tuned).** Cap tip speed inside a contact zone, e.g. within 10 mm of any pin surface, at ≤ 2–3 cm/s. That gives a launch of ≤ 1 mm, below tracker noise. Add a jerk-limited interpolator between every planner set-point. This bounds the impulse from physics alone and needs no per-object tuning.

## 5. Descents landing on top of the pin (problem 5)

**Mechanism.** Tracker jitter (~3 mm) is comparable to the pin radius (~3–4 mm). Descending close to the pin has a high chance of landing on it.

**SotA practice.** Every push-primitive paper uses a **pre-push pose at a standoff** behind the object, a vertical descent in verified free space, then a **horizontal** approach (Danielczuk 2018; Dogar 2011; Eitel 2017 [arXiv 1707.08101](https://arxiv.org/abs/1707.08101)).
- Choose the standoff as r_tip + r_pin + 3σ_track + margin, about 12–15 mm here.
- Check that the landing disc is free in the latest depth or point cloud from the wrist cameras before descending.
- Tip height: contact slightly *above* the pin axis (h ≈ 1.2–1.5 r) gives a contact normal with a small downward component, which presses the pin into the table. Contact below the axis lifts a light pin and helps it hop or launch. **This is a mechanics argument, not a cited result; verify it on the robot.** Tip height comes from robot kinematics plus table calibration, not from the jittery tracker, so it can be controlled to < 1 mm.

## 6. Tracker jitter, occlusion, touching pins, rescans (problem 6)

**SotA handling.**
- **FoundationPose** ([arXiv 2312.08344](https://arxiv.org/abs/2312.08344)) and **BundleSDF** *(mem: arXiv 2303.14158)* are what Push Anything uses: multiple FoundationPose instances, XMem mask re-registration, and symmetry-flip correction. They still report occlusion degradation. A thin, featureless, symmetric steel cylinder is close to the worst case for render-and-compare trackers.
- **Physics-prior filters.**
  - Koval et al.'s manifold particle filter samples on the contact manifold during pushing ([IJRR 2015](https://ri.cmu.edu/publications/pose-estimation-for-contact-manipulation-with-manifold-particle-filters/)).
  - Yu & Rodriguez fuse vision (global, noisy) with contact (local, precise) in an iSAM factor graph at 100 Hz ([arXiv 1709.09694](https://arxiv.org/abs/1709.09694)).
  - Recent Leeds work on tracking objects in clutter during non-prehensile pushing ([Xu et al. 2025](https://eprints.whiterose.ac.uk/id/eprint/227494/)).
- **Pusher proprioception as a measurement.** While in contact, the tip position constrains the pin surface along the contact normal (pin axis at tip + (r_pin + r_tip)·n). This is the Yu & Rodriguez idea without a tactile sensor. We know the tip pose to well under 1 mm, which beats 3 mm vision.

**Cheap, general fixes, in order of value.**
1. **"Untouched pins don't move" prior.** Give zero process noise to pins not in contact with the tool or a moving pin, and process noise only to the pushed pin. This removes jitter on all static pins and turns "pins confused when touching" into a data-association problem over a *fixed count N*.
2. Use the contact constraint from the tool tip during pushes (above).
3. Retract the tool out of the ZED view between pushes. This removes occlusion by construction, and it is what open-loop primitive pipelines do.
4. For touching pins: use geometric line or cylinder fitting (RANSAC on top-down depth) with a known pin count and known length and diameter, instead of a learned instance mask. Known-geometry fitting is far more stable on identical thin cylinders.

## 7. High-level push order without an execution-risk model (problem 7)

**SotA.**
- Danielczuk et al. score each candidate push by **grasp quality before and after** a simulated push and pick the best expected improvement. On a YuMi, this gave +24% grasp quality and about 2× a quasi-random baseline.
- Dong et al. maximise singulation distance with ClusterPush. That is 2000× faster than brute force and reaches about 70% of its singulation distance.
- King et al. plan under physics uncertainty with an unobservable MCTS ([ICRA 2017](https://personalrobotics.cs.washington.edu/publications/king2017unobservable.pdf)).
- Arruda et al. penalise predictive uncertainty in MPPI.
- Dogar & Srinivasa use provably conservative primitives.

**Robust, general recipe.**
- For each candidate push (pin, side, direction, length; a few hundred candidates), run K = 10–20 rollouts in a cheap 2D simulator. Randomise μ, rolling resistance, 3 mm pose noise, and push-direction error.
- Score E[Δ graspable-count] − λ·P(new contact, leaves reach, or off table).
- Push Anything's multi-object failures were *all* objects leaving the workspace. Add a hard workspace constraint.

## 8. Sim-to-real gap (Isaac vs robot) (problem 8)

**SotA.**
- Domain randomisation plus simple models transfers for pushing: Push-Net was trained fully in sim and succeeded on Fetch and Kinova ([RSS 2018](https://www.roboticsproceedings.org/rss14/p24.html)); Eitel; Sarantopoulos/Kiatos [arXiv 1909.08105](https://arxiv.org/abs/1909.08105).
- Data-driven models beat analytic ones quickly:
  - Bauza & Rodriguez: GP models outperform analytic models with < 100 pushes ([arXiv 1704.03033](https://arxiv.org/abs/1704.03033));
  - a data-efficient GP-MPC works with < 10 data points ([arXiv 1807.09904](https://arxiv.org/abs/1807.09904)).
- Residual models on top of physics generalise better than pure learning: Ajay et al. [arXiv 1808.03246](https://arxiv.org/abs/1808.03246); Kloss, Schaal, Bohg [arXiv 1710.04102](https://arxiv.org/abs/1710.04102).
- Yu et al.'s million-push dataset shows real friction is variable and anisotropic *(mem: arXiv 1604.04038)*.

**Task-specific caution.** Physics engines represent cylinders as convex hulls or capsules. Rolling of thin cylinders and point-tip contact on a curved surface are where simulators differ most from reality *(mem / engineering knowledge, not a cited result)*.

**Robust approach.**
- System-identify the 3–4 parameters that matter from about 30 real pushes: μ_table, rolling resistance, μ_pin-pin, μ_tip-pin.
- Validate push *outcome distributions* (displacement and rotation per push), not trajectories.
- Treat the simulator only as a candidate *ranker* (§7), where errors are averaged out by re-observing after each push.

## 9. Hand heuristics for repositioning vs contact pushing (problem 9)

**SotA.**
- Push Anything / Venkatesh choose between "move to new sample" and "keep pushing" by comparing local CI-MPC cost plus travel cost. That is still a set of hyperparameters (sample counts, travel weight, thresholds).
- Hogan's FOM makes the mode schedule explicit.
- **Primitive pipelines remove the question.** A push is a fixed state machine (pre-push pose → guarded descent → horizontal guarded approach → push distance L along a line → retract). Transitions fire on *geometry and proprioception* (tip reached pose, distance pushed, force or deviation limits), not on what an MPC believes about contact.

**Verdict.** Our heuristics exist to compensate for an MPC whose contact belief is unreliable (problem 1). With honest primitives, a 4-state FSM replaces them.

---

## 10. Planar pushing background (for reference)

- **Limit surface:**
  - Goyal, Ruina, Papadopoulos 1991 *(mem)*;
  - Howe & Cutkosky ellipsoid approximation, IJRR 1996 *(mem)*;
  - Zhou et al. convex polynomial model [arXiv 1602.06056](https://arxiv.org/abs/1602.06056);
  - stochastic contact model [arXiv 1705.10664](https://arxiv.org/abs/1705.10664).
  - For a rod on a table, the limit surface is strongly anisotropic: sliding along the axis versus rolling across it. None of these models covers rolling.
- **Stable pushing:** Lynch & Mason IJRR 1996 ([DOI 10.1177/027836499601500602](https://doi.org/10.1177/027836499601500602)). Line contact gives stable "sticking" push directions that need no feedback. Zhou & Mason ["Pushing revisited"](https://par.nsf.gov/biblio/10046035) show that sticking pushing with an ellipsoidal limit surface is differentially flat, so it reduces to Dubins curves. They report 1.67 mm / 0.5° average error, with two-point contact acting as mechanical feedback.
- **Feedback pushing:**
  - Hogan & Rodriguez FOM and MIQP hybrid MPC (above);
  - Moura MPCC;
  - Graesdal et al. GCS / SDP global plans with optimality bounds ([arXiv 2402.10312](https://arxiv.org/abs/2402.10312)). These run offline-ish, with ~90 s solves for Push-T;
  - 2026 reduced-order "Push, Press, Slide" maps rear pushing to a Dubins bicycle with closed-form force allocation ([arXiv 2603.12399](https://arxiv.org/abs/2603.12399)).
- **CI-MPC family:**
  - C3 [arXiv 2304.11259](https://arxiv.org/abs/2304.11259); ADMM MPC [arXiv 2109.07076](https://arxiv.org/abs/2109.07076);
  - Le Cleac'h et al. [arXiv 2107.05616](https://arxiv.org/abs/2107.05616), T-RO 2024;
  - Kurtz et al. IDTO, >100 Hz on hardware ([arXiv 2309.01813](https://arxiv.org/abs/2309.01813));
  - MJPC; Jin's complementarity-free model; CTR.
  - Known failure modes: local minima and no-contact solutions (Venkatesh), plus the need for good models and inertias (Push Anything limitations). None is reported on sub-50 g objects.
- **Learned:**
  - Push-Net; Bauza GP; residuals (Ajay, Kloss);
  - VPG ([arXiv 1803.09956](https://arxiv.org/abs/1803.09956));
  - survey: Stüber, Zito, Stolkin 2020 ([arXiv 1905.05138](https://arxiv.org/abs/1905.05138)).
- **Singulation:**
  - Hermans et al. guided pushing ([IROS 2012](https://users.cs.utah.edu/~thermans/papers/hermans-iros2012.pdf));
  - Eitel et al. push proposal CNN, up to 8 objects on a PR2;
  - Danielczuk linear push policies; Dong ClusterPush (edge or multi-point pushes improve singulation by ~13% / 7% over single-point pushes);
  - Sarantopoulos/Kiatos split-DQN singulation; Kiatos & Malassiotis push-grasping in dense clutter (RA-L 2022, [site](https://mkiatos.github.io)).
  - We found **no paper specifically on singulating thin rods or pins by pushing**. That is a gap, and it means rolling has not been addressed in this literature.

---

## 11. What a simpler, more robust pipeline would look like

### Where C3+ is overkill
For one point pusher and one cylinder, the decision per push is essentially **(which pin, contact side/point, push direction, push length)**: 3–4 continuous parameters plus one discrete choice.
- That can be enumerated exhaustively (hundreds of candidates) and scored in a 2D simulator in milliseconds.
- C3+ earns its keep when it must *discover* multi-contact sequences on dynamic objects toward precise pose goals.
- Singulation needs only "gap ≥ finger width + margin" around each pin. That is a coarse, set-valued goal, ideal for discrete primitives and re-observation.
- Even Push Anything's global behaviour comes from sampling plus re-planning. On a 22 g rolling cylinder, the CI-MPC layer adds the failure modes behind problems 1–4 and 9.

### Ranked alternatives

| Rank | Architecture | Expected robustness | Effort | Fixes problems |
|---|---|---|---|---|
| **A** | **Open-loop primitive singulation with re-observation** | Highest | Low (1–2 weeks) | 1, 2, 3, 4, 5, 6, 9; 7 with risk scoring |
| **B** | A plus closed-loop geometric push controller during each push | High | Medium (2–4 weeks) | Adds accuracy on long pushes |
| **C** | Sampling MPC (MPPI / predictive sampling) through a calibrated simulator, or C3+ restricted to a fixed sticking mode | Medium | High | Keeps the MPC research line, but honest |

**A. Primitive singulation loop (recommended first).**
1. Observe with the tool retracted. Use the ZED averaged over ~1 s plus a wrist scan, fit N known cylinders, and apply the "static unless touched" prior.
2. Generate candidates for each non-graspable pin:
   - push through the centroid perpendicular to the axis (rolling) or along the axis (sliding);
   - directions toward the largest free space (Danielczuk "free space" policy) and away from the cluster centroid (Danielczuk "cluster diffusion", Dong ClusterPush);
   - lengths of 2–5 cm.
3. Score each candidate by K randomised rollouts in a sys-ID'd 2D simulator: E[Δ graspable-count] − risk (§7).
4. Execute:
   - pre-push pose at a 12–15 mm standoff;
   - descend after a depth free-space check;
   - horizontal guarded approach at ≤ 2–3 cm/s with a jerk-limited interpolator;
   - push length L at constant low speed, with tip height just above the pin axis;
   - abort on force or deviation limits, then retract.
5. Re-observe. Grasp as soon as any pin is graspable (VPG-style "grasp when you can").

Support: Danielczuk 2018, Dong 2019, Dogar & Srinivasa 2010/2011, Hermans 2012, Eitel 2017, Lynch & Mason 1996.

**A′ (cheap variant).** Replace the point tip with a **flat paddle or edge** about 2–4 cm wide.
- Line contact on a cylinder gives Lynch–Mason stable pushing.
- It tolerates 3 mm tracking error.
- It suppresses rotation during transverse (rolling) pushes.
- Dong et al. report edge pushes give about 13% better singulation than point pushes.

The cost is less selectivity in dense clutter. Keep the screwdriver for end-on pushes.

**B. A plus feedback during the push.** Use the tracker at 9 Hz, fused with tool-contact constraints, and steer the tip to keep the push line through the pin centroid toward the target. This is a pure-pursuit or Dubins-style law: Zhou & Mason flatness, Hogan & Rodriguez FOM with a sticking-only mode, and "Push, Press, Slide" reduced-order rear pushing. It is only needed if open-loop push outcomes prove too variable on sys-ID data.

**C. Honest MPC.** If a CI-MPC line is kept for research value:
- (i) Replace ADMM-on-LCS with sampling MPC through an exact contact simulator (MJPC predictive sampling / MPPI), so plans cannot cheat physics;
- or (ii) keep C3+ but fix the pusher contact to sticking during the push phase, which removes the complementarity on it, and use a quasi-dynamic model;
- or (iii) use Pang-style smoothing with annealed κ to escape the no-contact minimum.
- In all cases add the **plan honesty check** (§1) and the speed cap (§4).

This is the most effort, and on this task it is not expected to beat A.

### Cheap experiments to run before deciding
1. Ten transverse plus ten axial pushes. Measure rolling vs sliding, and the displacement per push length. This settles whether the friction model is wrong.
2. Tip-height sweep (0.8 r, 1.2 r, 1.6 r) at 2 cm/s. Measure hop or launch rate.
3. Speed sweep of impact launch (1, 3, 10 cm/s) to confirm the v²/(2μg) scaling.
4. Head-to-head on the same 10 clutter layouts: C3+ pipeline vs architecture A, comparing pushes-to-all-graspable, timeouts, and rescans.
