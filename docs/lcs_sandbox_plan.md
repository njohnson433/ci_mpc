# Plan: 2D LCS / C3 sandbox — finger pushes a cube along a table

**Goal (learning tool, not a benchmark):** an interactive 2D simulation where every term of the LCS and of the
C3 cost can be changed live, and you can see what changes: the contact modes, the forces, the planned trajectory
and the plant's motion. That shows what each term does and how the terms interact.
No ROS, no Isaac, CPU only.

## 1. System (side view, x horizontal, z up)
- **Table:** z = 0.
- **Cube:** edge w = 50 mm, mass m.
  - Pose (x_c, z_c, θ) with velocities.
  - Contacts with the table: its 2 bottom corners.
- **Finger:** a point actuated by the robot at (x_f, z_f), with velocities.
  - Contact with the cube: the finger point vs the cube's left face.
- **State:** x = [x_c, z_c, θ, x_f, z_f, and their velocities] (10 states).
- **Input:** u = finger force, or the impedance set point; selectable, see §2.
- **Contacts:** 3 (finger–face, left corner–table, right corner–table).
  - Each contact has a normal force, 2 friction directions (Stewart–Trinkle), and a slack γ.
  - That gives 3 × 4 = 12 complementarity pairs.
  - The cube can stay still, slide, tip onto its front corner, or the finger can slip on the face. The interplay
    between these modes is what the tool should show.

## 2. LCS in the standard C3 / dairlib form
```
x_{k+1} = A x_k + B u_k + D λ_k + d
0 ≤ λ_k ⊥ E x_k + F λ_k + H u_k + c ≥ 0
```
- **Formulation:** velocity-level time stepping (Anitescu / Stewart–Trinkle), linearized about the current state.
  - Rebuild the LCS at every solve (as `c3.py` does).
- **Optional quasi-static impedance variant:** the finger is a spring K around the set point u, which is our
  stack's model (`peg_hole.py`, `push_ci_mpc.py`). Use it as a toggle so both views can be compared.
- **What each term holds and the knob that drives it** (one central `build_lcs(state, params)` returns
  A, B, D, d, E, F, H, c plus a labelled row/column map):

  | Term | Contents | Knobs |
  |---|---|---|
  | A, B | free dynamics, actuation | dt, mass / inertia, damping, impedance K |
  | D | contact impulses → state (M⁻¹ Jᵀ dt) | contact geometry, mass |
  | d | gravity | g |
  | E | state → gap / slip rate (J, φ rate) | contact geometry |
  | F | λ–λ coupling | μ_table, μ_finger, cone rows; contact softness / regularization (a diagonal term) |
  | H | input → gap | nonzero only in the impedance variant |
  | c | current gaps φ, offsets | — |

## 3. Plant (truth simulator)
- Step the full nonlinear system by solving the LCP at each step:
  - Lemke (small, about 60 lines) when it converges;
  - otherwise fall back to the Anitescu convex QP (as in `peg_hole.step`).
- **Separate plant parameters** (μ, mass, cube size): "model ≠ plant" is one of the experiments.

## 4. Controller
- Reuse the C3+ ADMM pattern from `ci_mpc_planner/c3.py`: OSQP QP, closed-form projection, **dual rescale on**,
  ρ schedule.
  - Write it against the general (A … c) LCS rather than copying the peg-specific layout.
- **Cost:** Q on the cube pose to its goal (x target, θ = 0), R on u, Q_f terminal, an optional penalty on the
  finger–cube gap.
- **Knobs:** horizon N, Q, R, Q_f, ρ₀, ρ growth, ADMM iterations, dual rescale on/off.
  - Dual rescale off reproduces the 2026-10-26 bug, which is instructive.

## 5. GUI (matplotlib, TkAgg)
- **Scene:**
  - the cube and finger;
  - ghosts of the plan over the horizon;
  - contact force arrows coloured by mode: open grey, stick green, slide orange.
- **Time plots:** cube x / θ, contact forces (normal / tangential per contact), complementarity violation per solve,
  solve time.
- **LCS view:** heat maps of D, E, F (and H) with labelled rows / columns. Clicking a contact highlights its rows.
- **Mode strip:** each contact's mode over the horizon at the current solve, showing which mode the solver chose.
- **Sliders** for every knob in §2–§4, plus model-vs-plant μ and the push height z_f.
- **Buttons:** run / pause / step / reset, and "freeze LCS" to show one LCS solve without stepping.
- **Headless mode:** `--sweep param=v1,v2,…` prints a table per value: final cube x error, max tilt, finger slip,
  modes seen, solve time.

## 6. Checks before using it to build intuition (pass/fail, run in a short test script)
1. **LCS = plant for one step:** with model = plant, one LCS step matches the plant step to 1e-6.
2. **Coulomb:** a cube pushed slowly at a low height slides once the push force exceeds μ_table·m·g, within 2 %.
3. **Tipping threshold:** for a frictionless finger pushing at height h on a cube of width w, quasi-static
   tipping happens when μ_table > w / (2h). Sweep h and check the slide → tip switch lands within one sweep step of
   the analytic value.
4. **Finger slip:** pushing at an angle α to the face normal slips when tan α > μ_finger.
5. **Controller:** C3 pushes the cube 100 mm to its goal with |θ| < 2° in the default settings.

## 7. Guided experiments (the point of the tool; record each result in PROGRESS with the mechanism)
1. μ_table × push height: slide vs tip. Does C3 choose a lower push height by itself when tipping is costly?
2. μ_finger: when does the finger slip along the face, and does C3 use sliding contact on purpose?
3. Contact softness (F diagonal): the planner "feels" contact before touch. Effect on modes and forces.
4. Model ≠ plant μ (e.g. 0.3 vs 0.5): which errors the closed loop recovers from and which it does not.
5. ρ₀ / ρ growth / ADMM iterations / dual rescale: how the mode choice and violation change.
6. Horizon and Q / R: when does C3 break contact and reposition instead of pushing?

## 8. Practicalities
- **Environment:** `~/ci_mpc_viz_venv`, already made, with system site packages plus matplotlib 3.10.9
  (NumPy 2.2.6, OSQP 1.1.3, tk OK).
  - The system matplotlib 3.5.1 is broken under NumPy 2, so always run with
    `~/ci_mpc_viz_venv/bin/python`.
- **Files:**
  - `ci_mpc_planner/ci_mpc_planner/lcs_toy.py`: model, `build_lcs`, plant, general C3;
  - `scripts/lcs_sandbox.py`: GUI and `--sweep`;
  - `scripts/test_lcs_toy.py`: the §6 checks.
- **Resources:** CPU only, not pinned to cores (light). Ask the coordinator (src-5a) before any heavy sweeps:
  cores 0–11 = stage B, 12–15 = src-0b.
- **Git:** commit the verified steps and stage your own paths only (no `commit -a` / `add -A`). Add a PROGRESS
  entry. Don't push.
- **Order:**
  1. 1D version first (finger and cube in x only, 2 contacts) with the GUI. Show it to the user.
  2. Then add z / θ and the table corners (tipping).
  3. Then the impedance variant.
