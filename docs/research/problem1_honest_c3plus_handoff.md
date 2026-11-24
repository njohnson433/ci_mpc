# Task: problem 1 - does an honest C3+ close the gap to a designed push? (handoff, 2026-11-24)

Written by src-f1 for another session. Context: `docs/PIPELINE_REVIEW_2026-11-23.md` (problem 1 = "the C3+ plan does not
encode the press" for a 22.6 g pin) and `docs/PROGRESS.md` entries 2026-11-19 .. 11-24. The user decided (11-19) that
C3+ stays as the main controller; the line executor is a reference. Problem 2 (designed approach near contact) is worked
on in src-f1's session in parallel - do not change the approach / descent / repos-path code (controller._repos_path,
_command's descent logic, runner start / descent); coordinate with src-f1 before touching controller.py.

## Question

On the same scenes, with identical approach handling, how do these compare?
1. **PDGffa** (baseline: C3+ + ForceAdapt; night2: 8/11 scenes, 56/67 pushes reached, 367 s median),
2. **C3+ fixed at the root**: ci-mpc-e2's limit-surface ground model + exact-rollout plan states (honest plans; offline:
   true pin progress 3.8 mm median vs 0.0 for the robot stack, untouched neighbour 0.00 mm, solve 60 ms), with and without
   ForceAdapt,
3. **line executor** (PDGc8L; exec1 11-20: 9/11, 50/52 reached, 45 s; never on the robot - src-40132 is porting it).

If (2) reaches the line executor's level, C3+ stays without the ~44 compensating patches. If not, the 11-19 decision
needs revisiting with this data (user's call).

## What exists

- controller / c3plus (opt-in): `PlannerParams.quasi_dynamic`, `ground_model="limit_surface"`, `ls_v_nom` (default
  0.03; ci-mpc-e2 measured 0.1 better on one run), `C3Options.x_from_rollout` (+ `c3.relin = fac.build`, wired in
  SamplingC3 and the pool workers, commit 71d8c12). In qd the controller sets u bounds as displacements.
- runner / Isaac flags: `--set pp.quasi_dynamic=True --set pp.ground_model=limit_surface --set pp.ls_v_nom=0.1
  --set c3.x_from_rollout=True`, ADMM 8. `scripts/isaac/c3plus_batch.py` has PDGffa, PDGc8L, PDGexec, PDGffaMulti.
- push_env planner keys (ci-mpc-e2): ground_model, ls_v_nom, x_rollout, multi; `scripts/rl/exec_env_multi.py`.

## Steps

1. Smoke test the honest-C3+ config in push_env on logged robot push starts (`scripts/rl/cma_exec.logged_pushes`) and
   one Isaac scene; check the plan's predicted pin motion vs the executed one (honesty) and that pushes happen.
2. Add configs to c3plus_batch.py: PDGls (PDGc8d1p64 + the four pp/c3 flags), PDGlsffa (+ --ff-adapt on).
3. One Isaac batch, ALONE on the machine (no robot, no other heavy job; thread caps are in the batch ENV since df377ee):
   PDGffa, PDGls, PDGlsffa, PDGc8L on scenes 0-10, **2 seeds** (Isaac flips 6/11 scenes between repeats). Report scenes
   cleared, pushes reached, repos / push, sim time, collateral motion, ADMM violation, plus per-push honesty (planned vs
   executed pin progress over the horizon).
4. Write the result + mechanism to PROGRESS; no robot command before the user has seen it.

## Rules

- Shared tree: stage only your own paths; no `git add -A` / stash / reset; everything new opt-in.
- No heavy jobs while `franka.launch` runs (wrap multi-worker runs in a guard that SIGSTOPs the whole process group).
- Every controller change gets a closed-loop check on logged starts before any robot command (two robot runs broke on
  11-23 without one). Defaults must stay unchanged (night1 was tainted by default-on guards).
- Record results with mechanisms; honest negatives.
