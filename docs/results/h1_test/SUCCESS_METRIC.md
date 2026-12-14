# How H1 success is measured

From one simulated scene to the success numbers in `SUMMARY.md`, the figures and `PA_CRITERION.md`. Everything
here is in the code that produced the test-stage results (episode module `ci_mpc_planner/s1_episode.py` and
`episode_rules.py` at 69642f9990 on vec-env; evaluation `summary_h1.py`, `off_table.py`, `eval_test.py` in this
folder). Values are the test-stage settings (`run_config.json` of every run).

## 1. Scene, run, goal, attempt

- **Scene:** one table layout of 4-8 copies of one object (e.g. 6 M8 nuts), cluttered, drawn from a seed. Test-stage scenes
  are new seeds, disjoint from the seeds the coarse pass tuned on.
- **Run:** one scene simulated with one arm (part scale, s = 0.13, two-scale, own best s). Every arm runs the same
  scenes (paired design), one replicate. 3840 runs in total.
- **Goal:** the high-level goal setter (`PlanPushGoalSetter`, the declutter push planner) looks at the true object
  poses and picks one object and a goal pose (x, y, yaw) that makes the scene more graspable. Goals in the test stage
  are 30-70 mm from the object's start (median 30 mm; 5th-95th percentile 30-70 mm); no goal starts within 20 mm.
  When an attempt ends (success or timeout), the setter picks the next goal from the new poses, up to 8 goals per
  run; it stops earlier when every object is graspable or no valid push is left. A failed push is remembered, and
  goals within 15 mm of it are skipped for that object.
- **Attempt:** C3+ pushing one object towards one goal. One row in `attempts.csv`. The **first goal** of a run is
  its attempt 0: same start state in every arm, so it is the unit of the paired test.
- **Scenes without goals:** 15 of the 1180 scenes (49 runs over the arms), where the goal setter found nothing to push, have no attempts; they are left out
  identically in every arm (3791 runs with goals, 14583 attempts).

## 2. Clock and time limit

- The arm moves to the push start (pre-roll, 4 s) before the first goal and between goals approaches the next push
  and retracts afterwards (1.5 s). **None of this counts.**
- The **attempt clock** runs only while C3+ executes its plans: simulated time, 100 Hz physics, one physics step per
  control step (plain lockstep). Planning takes no simulated time: physics is frozen until the plan is back, so the
  result does not depend on how fast the planner or the GPU is.
- An attempt **times out** when its clock reaches **90 s**.

## 3. Goal reached

At every control step (100 Hz) the episode compares the **true** pose of the target (simulator ground truth, not the
noisy observation the planner sees: 0.7 mm / 1 deg Gaussian noise) with the goal:

- position error = distance in the table plane between the object's origin and the goal (x, y)
- yaw error = |yaw - goal yaw|, wrapped, and reduced by the object's rotational symmetry (pin, T, wrench: none;
  nut: 60 deg; cube: 90 deg). Yaw = heading of the body x axis projected on the table, defined for tilted or
  upside-down parts too.

The attempt **succeeds** at the first step with **position error <= 5 mm and yaw error <= 0.1 rad (5.7 deg)**. The
attempt then ends (no dwell: the object only has to get there once, within the 90 s). Otherwise it times out.

## 4. off_table

Evaluation adds one failure rule (user rule 2026-12-13): an attempt is **off_table** if any part (the target or
a neighbour) drops more than 50 mm below its start height during the attempt (it fell off the table). An off_table
attempt **counts as a failure** even if the target reached its goal. Bodies that had already fallen in an earlier
attempt are not counted again. 38 of 14583 test attempts are off_table, 24 of them on the T with two-scale.

## 5. From attempts to the reported numbers

Per unit (object, or cube mass) x arm:

- **Goal success (all goals)** = successful attempts / all attempts, pooled over the runs. The attempts of one run
  are not independent (same scene, same history), so the 95 % CI is a **run-cluster bootstrap**: resample whole
  runs with replacement within unit x arm, 4000 resamples, percentile interval. This is the bar in Fig. A.
- **First-goal success** = fraction of runs whose first goal succeeded; 95 % Clopper-Pearson CI. One binary outcome
  per scene, so the arms can be compared paired.
- **Comparison X - s 0.13** (Fig. B): first-goal success on the same scenes. Pairs where only X succeeds (b) or only
  s 0.13 succeeds (c) decide it: difference = (b - c) / n, **exact McNemar test** (two-sided binomial on b vs c),
  exact 95 % CI (Clopper-Pearson on b / (b + c), scaled to the discordant share). p-values are **Holm-corrected over
  all 22 comparisons**; a comparison is significant if Holm p < 0.05.
- **Time per goal** = attempt clock at success; median over successful attempts only.

## 6. Two tolerances: ours and Push Anything (PA)

| criterion | position | yaw | time | dwell | off_table |
|---|---|---|---|---|---|
| **ours (primary)** | **5 mm** | 0.1 rad | 90 s | none | failure |
| Push Anything "tight" | 20 mm | 0.1 rad | 90 s | none | failure |

PA is evaluated after the fact on the logged target trajectory (`traj.npz`, every physics step) over each
attempt's clock window, with the same code that, at 5 mm, reproduces the logged success on 14582 of 14583 attempts
(one float32 boundary case: 4.9995 mm). Results: `PA_CRITERION.md`. With goals 30-70 mm away, 20 mm means getting
the object roughly half way or more; 5 mm means placing it.

## 7. Checks behind the numbers

- All 3840 planned runs present and complete; GPU model per run recorded (`gpu_check.txt`).
- Paper figures and `PA_CRITERION.md` are recomputed from the per-run files and asserted equal to `SUMMARY.md` /
  `summary_data.json`.
- Coarse-pass numbers (`../h1_coarse/`) used stop-and-go coupling at 240 Hz and are not comparable to the test stage
  in absolute terms.
