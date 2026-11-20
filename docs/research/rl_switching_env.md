# RL / policy search over C3+'s decision rules: environment design (2026-11-20, src-f1)

Goal: learn the hand-written decision rules of our sampling-based C3+ (mode switching, sample choice, progress rule,
optionally the force adaptation) while C3+ itself keeps doing the contact planning. Not end-to-end RL.

## Prior work it builds on (read 2026-11-20)

| paper | what transfers | numbers |
|---|---|---|
| Venkatesh et al., *Approximating Global CI-MPC via Sampling and Local Complementarity* (arXiv 2505.13350) | the rules we want to learn: n_s = 3 samples (incl. current EE), sample cost = C3Cost + w_travel·dist, buffer pruned by object displacement, mode choice = lowest cost with hysteresis h_free→rich / h_rich→free (large) / h_free→free, forced switch after no progress, goal truncated to 15 cm / 2 rad, 8-12 Hz | NO numeric hysteresis / progress / buffer / w_travel values published, no ablation of them, learning them not mentioned -> ours is new. Their reported failure: "sample behind the goal unhelpful -> switches forever without moving the object" (= what we saw) |
| *Where to Touch, How to Contact* hierarchical RL-MPC (arXiv 2601.10930) | RL picks discrete contact keypoint + subgoal (or MPC terminal weights from a discrete grid) every T MPC steps; object-frame keypoint observations with goal flow and per-keypoint clearance; abstract robot (EE = mass-spring-damper point) for training speed; zero-shot sim-to-real with a few stiffness/mass params tuned | PPO (SB3), 32 envs, MPC multi-threaded on CPU; 15K-100K RL steps to 96-100 % (end-to-end RL: 83 % after 600K); ~10 RL decisions per task, episodes 64 RL steps; DR mass x[0.75, 1.25], friction x[0.5, 1.5], actuation Kp [80, 120], Kd [0, 10]; reward = dense goal-flow + success bonus + feasibility / workspace penalties; ablation: no clearance feature 98.8 -> 75 % |
| Zarrouki et al., *Safe RL-driven Weights-varying MPC* (arXiv 2402.02624) | policy chooses among a CATALOG of pre-validated parameter sets (from multi-objective BO + pruning) every T_sw instead of outputting continuous parameters -> every action is safe; untrained agent already Pareto-level | ~26 sets, T_sw 1.6 s, PPO 1.5M steps, 16 envs, ~3 h on one CPU; Gaussian reward on normalized errors against reward hacking ("stand still"); obs = state + performance over the last interval + future reference |
| Gros & Zanon, *Data-driven economic NMPC using RL* (IEEE TAC 2020) | use the MPC itself as the policy parameterization; adapt cost/decision parameters, not the model | - |

## Design

**Prerequisite.** Train only with the force adaptation (or whatever wins its Isaac A/B) in the loop: today's switching
rules partly compensated the force-scale stall (PROGRESS patch audit 9b85f78); a policy trained on the stall would
learn to "kick" and break once the force is fixed.

**Policy levels (in this order).**
1. *Global θ* (CMA-ES, cheapest, interpretable): θ = {c3_to_repos_frac(_pos), repos_to_c3_frac(_pos),
   repos_to_repos_frac(_pos), progress_drop, progress window [s], buffer_distance, sample_clearance, repos_height,
   ForceAdapt up / tau / v_lo / v_hi}. Start at the current defaults.
2. *Catalog switching* (RL-WMPC style): offline CMA-ES / BO gives K ~ 8-16 pre-validated θ sets (incl. the defaults);
   a PPO policy picks one every T_sw (~1-2 s = 5-10 C3+ solves). Safe by construction; evaluate the untrained
   (random / fixed-default) agent as baseline.
3. *Direct decisions* (hierarchical RL-MPC style): every decision, {stay in C3, reposition to candidate k} over C3+'s
   sampled candidates (discrete, like their keypoint choice). Only if 1-2 leave measurable losses.

**Observation (object frame, normalized).** Pin keypoints (head corners, shank end) + their goal flow; per C3+
candidate: C3 cost, travel distance, clearance to neighbours (the clearance feature was worth 24 points in the
hierarchical paper's ablation), contact gap; current mode, time in mode, progress over the last interval (graspable
shortfall + goal distance), adapted force k, neighbour gaps of the pushed pin, tracker confidence (camera disagreement,
one-camera share; src-e1's signal).

**Reward (per RL step).** -dt (time to graspable) + w_d · (decrease of the graspable shortfall over all pins) +
success bonus when the push's stop rule fires "graspable" - penalties: neighbour contact / guard stop, force abort,
workspace exit, unconverged-plan execution. Shape the dense term as a bounded / Gaussian function (RL-WMPC) so
"standing still" is never optimal.

**Episode.** One push (pin to graspable / target), cap ~64 RL steps (hierarchical paper) or the push timeout; pushes
sampled from declutter scenes (real scans 1016/1106/1142/1216/1244/1257/1335/1549 + random), held-out scenes kept apart.

**Environment.** C3+ unchanged in a CPU process pool (32 envs). Robot = *abstract* pusher like the hierarchical paper,
but with OUR actuator: impedance tracking (K 2500 N/m, half damping) + the identified residual breakaway ~0.8 N at the
tip (push_ci_mpc F_s) + feed-forward channel; perception = tracker jitter 0.7 mm / 1 deg, 10 Hz, 80 ms latency, swaps,
tool offset; pin physics = QSPin (as declutter_e2e). Calibrate this env against the robot BEFORE training: stall share
(57-76 % pre-fix), push times, repositions per push, push-landing error (13-39 mm). Isaac (real controller + joint
friction) for validation of the trained policy, then the robot.

**Domain randomization (per episode).** Pin mass x[0.5, 2] and ground friction x[0.5, 1.5] (no object mass is needed
by the policy), tip friction 0.15-0.35, arm breakaway 0.5-1.2 N, impedance K x[0.8, 1.2], tracker noise x[0.5, 2] +
swap rate, tool-tip offset +-3-7 mm, latency 50-150 ms. Same spirit as the paper's mass / friction / actuation ranges.

**Throughput.** One RL step = T_sw of C3+ (~1-2 s wall per env at ~0.2 s / solve) -> 32 envs ~ 20 RL steps/s ->
100K steps ~ 1.5 h. The hierarchical paper needed 15K-100K steps: feasible without porting C3+ to GPU.

**Algorithm.** CMA-ES for level 1 (population 16 x 8 scenes / generation); PPO (SB3, discrete) for levels 2-3,
hyperparameters from the two papers as a start (n_envs 32, clip 0.2-0.3, gamma 0.99, lambda 0.95).

**Validation ladder.** env calibrated vs robot statistics -> held-out scenes in the env (vs defaults, per scene) ->
Isaac A/B -> robot (one change per run). Report θ vs defaults; keep the catalog safe (every set validated in Isaac).

## Open questions
- T_sw: 1-2 s (RL-WMPC 1.6 s; hierarchical paper 15-20 MPC steps) vs every solve.
- Whether the env's abstract actuator reproduces the stall without the full arm (calibration decides).
- Objects beyond pins (boxes, shapes) in the scene mix, so θ does not overfit to one object.
