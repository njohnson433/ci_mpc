# Why C3+ moves a 22.6 g pin with phantom table forces, and why executing those plans does not push it

2026-11-24. Problem 1 of `docs/PIPELINE_REVIEW_2026-11-23.md`. Code: `ci_mpc_planner/c3plus/c3plus.py` (C3+, a line-by-line
port of DAIRLab `c3_plus.cc`) and `lcs.py` (the Anitescu LCS). Checks:
- `scripts/sim/multi_pin/propulsion_proof.py`: every lemma, measured on the final QP of plans replayed from 51 logged
  robot states (pinpush_1216 p5, 1257 p4, 1335 p7, 1549 p1, p3), using each run's planner settings.
- `scripts/real/phantom_log_sweep.py`: all logged C3 plans of 40 runs vs what the tracked pin and the measured tip did.

## 0. Result

- The artefact is a property of the C3+ ADMM, not of the pin, the cost, or the tuning. It follows from three facts of
  the algorithm:
  1. the QP has no λ ≥ 0;
  2. the projection decides contact by a ratio test, η·√U_η > λ·√U_λ;
  3. the QP only enforces η = 0 through the consensus weight G.
- **Two regimes, and the physical one is unreachable.**
  - At finite G (ADMM 3–8, the robot runs) the table friction pair of each support point stays *balanced*: both cone
    edges carry force, the net friction is ≈ 0, and sliding costs only a quadratic penalty. The plan's pin glides on
    almost no friction. Measured: friction against the slip = 0.009 of μN (Coulomb: 1).
  - At large G (ADMM ≥ 16) the same branch becomes *stick*. The pin cannot move whatever the pusher does, so the plan
    does not push (planned pin travel 0.09 mm at ADMM 16, 0.00 at 32).
  - The physical mode needs the pusher at ≥ μmg and the edge facing the motion at λ = 0, so that kinetic friction acts.
    The projection would only pick that mode at a slip of ≈ 0.7 m/s, 5× the 0.14 m/s velocity limit.
- **Why the executed tip does not press.** The executor sends the plan's pusher *positions* as impedance set-points
  (`controller.py:989`). The real pin moves only when K·(set-point penetration) > μmg = 0.10 N, i.e. a sustained 40 µm
  at K = 2500 N/m.
  - In the plan the pin moves on its own, so the pusher has no reason to advance into it. In 93 % of the phantom plans
    taken near and behind the pin, the planned pin travel exceeds the planned pusher travel, which no pushing contact
    can produce.
  - The set-point parks at the pin outline, the pin stays put, and the MPC re-plans from the same state: a closed-loop
    fixed point. The phantom share grows from 35 % in the first 5 s of a push to 57 % after 30 s.
- **Why Push Anything still works: open. The mass explanation is RETRACTED (user review, 11-24).** Their plans carry
  the same artefact: in DAIRLab's own code the table friction is 4–10 % of physical, and the exact rollout of the
  plan's inputs moves the object 0 mm. A heavier model mass makes the plan glide the object further and moves the
  planned pusher path further (§6, offline). But our closed-loop tests with a 1 kg planner mass do not push:
  - push_env (mass_ab.py, n = 60 per setting): success 45 % vs 43 %; timeouts 35 → 50 %;
  - Isaac nm1: PDGM1 0/8 pushes reached.
  So mass is not what makes Push Anything work, at least not in a form that transfers to us. What does is not
  established (§6).
- **The fix follows from the proof.** Take table friction out of the complementarity (`ground_model="limit_surface"`),
  so lemmas 1–3 have nothing to act on. Use plan states that are the exact rollout of the plan's inputs
  (`x_from_rollout`), so the plan is honest by construction.
  - In the plan the pin then moves only where the pusher moves into it, and position tracking turns that into press.
  - Both exist (opt-in). A closed-loop check is running (§8).

Figure: `docs/figures/propulsion_influence.png` (`scripts/real/propulsion_figure.py`):
- A: planned vs actual pin travel per plan;
- B: planned travel vs the tip–pin gap;
- C: ADMM regimes;
- D: share of the C3 time near the pin spent in phantom stalls, 66 % in successful pushes and 83 % in failed ones
  (21 pushes stopped by the neighbour guard are left out).

## 1. Model and algorithm (as implemented)

State x = [p_e, q_o, p_o, v_e, ω_o, v_o] (19). Discrete dynamics, frozen at the solve state:
x⁺ = A x + B u + D λ + d. Each contact pair has 4 cone edges c_j = n + μ d_j. For a table support point the normal is
n = z and the edges are d ∈ {+x, −x, +y, −y} (`lcs.py` build: t1 = x, t2 = y). λ_j ≥ 0 is the force on edge j, so the
force on the pin is Σ_j λ_j c_j, i.e.

- normal force N = Σ_j λ_j,
- tangential force along x: F_x = μ (λ₊ₓ − λ₋ₓ), and likewise along y.

Complementarity (Anitescu), per edge:

  0 ≤ λ_j ⊥ η_j = φ/dt + c_jᵀ v⁺_point ≥ 0,   so for the x pair:   η_± = a ± μ v,   a := φ/dt + v_z,  v := slip along x.

Hence, exactly,

  (E1)  η₊ − η₋ = 2 μ v,      η₊ + η₋ = 2a.

Physics: when the point slides at v > 0, the edge whose force points along the motion has η₊ = 2μv > 0, so λ₊ = 0, and
the friction is −μN (kinetic friction, opposing the slip).

**C3+ ADMM** (`c3plus.py`; DAIRLab c3.cc / c3_plus.cc):

1. The LCS is scaled by one scalar s = ‖A‖_F/‖D‖_F. The solver works in λ̃ = λ/s and η̃ = η/s.
2. Each round solves a QP over (x, u, λ̃, η̃) with the dynamics and η̃ = Ẽx + Fλ̃ + H̃u + c̃ as equalities, and **no sign
   constraints on λ̃ or η̃**. The cost is the task cost plus the consensus term Σ G (z − (δ − w))², with G_λ = 0.4·g and
   G_η = 0.2·g, where g = g_scale.
3. Projection, per edge (`project`): keep η (set λ = 0) iff η̃·√U_η > λ̃·√U_λ, else keep λ (set η = 0); then clamp both
   at 0. U_λ/U_η = 1000, so κ := √(U_λ/U_η) = 31.6.
4. w ← (w + z − δ)/ρ and G ← ρG. The robot runs use ρ = 1.73 and 8 rounds, so G_η ends at 1.6.
5. The final QP pulls z toward δ, with ×1000 only on the 4 pusher-pin edges. The returned plan is that QP's x, u, λ.

## 2. Lemma 1: a supported object's friction pair starts and stays in the "both edges in contact" branch

The pin's weight must be carried at every knot. Without it, v_z < 0, η < 0, and the consensus term penalises it. Among
all edge forces that carry a normal N and a tangential table force F_x, the minimum-norm one is

  λ_± = N/4 ± F_x/(2μ)   (the y edges carry N/4 each),

which is **strictly positive on both x edges whenever |F_x| < μN/2**. The QP's λ cost is G‖λ̃‖², a minimum-norm
objective. Starting cold (δ = w = 0), the first QP therefore spreads the weight over all edges, every λ_j > 0, and
η ≈ 0 (pulled to 0 by G). The projection compares η̃√U_η with λ̃√U_λ, and with λ > 0 and η ≈ 0 it keeps λ on **both**
edges and sets the η target to 0. Warm-started rounds inherit that δ.

Measured: on sliding pair-knots, both edges are in the λ branch in **100 %** (ADMM 8), 99 % (ADMM 3) and 99 % (ADMM 16).

## 3. Lemma 2: the edge that must release is released only at an absurd slip speed

The scale s cancels in the projection test: η̃√U_η > λ̃√U_λ ⇔ η > κλ. The QP holds the opposite edge near its target η = 0, which by (E1)
means a = μ|v|, so the edge facing a slip v has η = 2μ|v|. It is released only if

  (E2)  |v| > v* = κ λ / (2μ).

For the pin, λ on that edge is 20 mN (median), which gives **v\* = 0.70 m/s** (p10 0.24 m/s), against the plan's
velocity limit of 0.14 m/s. The release ratio r = η/(κλ) measures **0.004** (p90 0.02). Release would need r > 1, and the
share with r > 1 is **0 %**. λ ∝ m g, so v* ∝ m: 3 m/s at 0.1 kg, 31 m/s at 1 kg. **No mass makes the physical mode
reachable.**

## 4. Lemma 3: in that branch, friction is a viscous penalty, not Coulomb friction

With δ_η = 0 on both edges, the QP's only link between slip and friction is the consensus term on η:

  G_η/s² · [(a + μv)² + (a − μv)²] = G_η/s² · (2a² + 2μ²v²)  ≥  c_slip v²,   c_slip := 2 G_η μ² / s².

The net tangential force μ(λ₊ − λ₋) is tied to v only through the λ consensus, which pulls both λ toward their previous
δ (both ≈ N/4). The plan therefore picks the pin velocity by trading the goal cost against c_slip·v². It does not apply
Coulomb's law, F = −μN·sign(v) for v ≠ 0, which would need the pusher to supply ≥ μN.

**Proposition 1 (phantom propulsion).** At finite G, the planned pin can slide with zero net table friction, and a
nudge of a few mN accelerates it with nothing braking it. Its speed is set by the goal cost vs c_slip, not by the pusher.

Measured at ADMM 8, sliding knots:

| quantity | measured | Coulomb physics |
|---|---|---|
| friction against the slip / μN | **0.009** (p10 −0.07, p90 0.06) | 1.0 |
| slip | 5.2 mm/s (ADMM 3: 13 mm/s, ADMM 16: 1.3 mm/s, ∝ 1/G as Lemma 3 predicts) | — |
| planned pin travel per 0.9 s horizon | 5.5 mm | — |
| exact LCP rollout of the plan's own inputs | **0.000 mm** (in every plan) | — |

This matches yesterday's force budget (propulsion_budget.py: table friction 0.005 μmg; the table supplies 98–108 % of
the forward force).

## 5. Proposition 2: converged ADMM is a "stick" fixed point, so no push is planned

As G → ∞ (more rounds), the QP enforces η = 0 on all 4 edges of every support point. By (E1), v = 0 along x and along y,
and a = 0. The pin's planar position is then a constant of the plan, independent of u, so ∂x_pin/∂u = 0. The goal cost
has no gradient with respect to the pusher, and the minimiser takes the cheapest u (R‖u‖², no motion into the pin). With
the pin static, every λ_j stays positive (weight split), the projection reproduces the same δ, and the iteration has
converged to "stick".

To escape, a QP iterate would need η_j > κλ_j on one edge, i.e. a slip above v* (Lemma 2), while G drives η_j → 0. That
never happens.

Measured, planned pin travel per horizon vs ADMM rounds:

| ADMM rounds | 3 | 8 | 16 | 32 |
|---|---|---|---|---|
| planned pin travel (mm) | 23.3 | 5.5 | 0.09 | 0.00 |
| sliding pair-knots | 91 % | 76 % | 2 % | 0 % |
| last-round violation | 33 | 5.1 | 0.03 | 3e-6 |

This is the "dead zone when converged" of the review, now with its mechanism: the converged branch is stick, and the
physical sliding branch cannot be reached through the projection. ADMM count is not a knob that can fix this. Fewer
rounds give more phantom; more rounds give stick.

## 6. Mass changes the plan offline, not the closed-loop outcome

‖D‖_F is dominated by the object's angular-velocity rows, dt·I⁻¹·[r]×. For the pin they are 4740 of ‖D‖ = 4743; the
pin rows (v_o) are 15 and the pusher rows 2.7. The inertia comes from the geometry with the mass's density, so

  s = ‖A‖/‖D‖ ∝ I ∝ m:   pin s = 9.7·10⁻⁴,  0.1 kg 4.3·10⁻³,  0.3 kg 1.3·10⁻²,  1 kg 4.3·10⁻² (measured; exactly linear).

By Lemma 3, c_slip ∝ 1/s², so phantom sliding is **(0.043/0.00097)² ≈ 1950× more expensive** for the pin than for a
1 kg model object. The artefact is in both (Lemmas 1–2 hold at every mass: both-λ 94–100 %, r ≪ 1). What changes is how
far the plan lets the object glide, and with it how far the pusher path moves:

| model mass (ADMM 8, same 51 states) | planned object travel | planned pusher travel (along goal) | exact rollout of the plan's inputs |
|---|---|---|---|
| 22.6 g (pin) | 5.5 mm | 4.8 mm | 0.0 mm |
| 0.1 kg | 23.6 | — | 0.0 |
| 1 kg (Push Anything's model mass) | 28.9 | 14.3 (p90 55) | 0.0 |

DAIRLab's own Push-T planner (their plant and code, `pa_pusht.py`, 11-23) shows the same: at 1 kg it plans a pusher
velocity of 195 mm/s next to an object velocity of 211 mm/s, 52 mm of pusher travel per 0.75 s, at the velocity limit.
At the pin's mass it plans 3.6 mm.

**RETRACTED (user review, 11-24): "Push Anything works because the long planned pusher path runs the set-point
through the object".** This was inferred from offline plans only. Our closed-loop tests contradict it:
- **push_env** (scripts/rl/mass_ab.py, planner mass only, plant pin 22.6 g, n = 60 per setting, ±6 points):

  | setting | success | timeouts | tip parked static near the pin |
  |---|---|---|---|
  | 22.6 g | 43 % | 35 % | 63 % |
  | 1 kg | 45 % | 50 % | 7 % |
  | 1 kg + ForceAdapt | 47 % | 48 % | 10 % |

  The predicted behaviour change does happen: the tip no longer parks next to the pin. But it does not produce pushes:
  the tip keeps moving without landing on the pin, and more pushes time out.
- **Isaac nm1:** PDGM1 0/8 pushes reached (scene 0 only), 90 progress switches vs 39.

What stands:
- s ∝ I ∝ m;
- the plan's glide length and pusher path grow with the model mass;
- the artefact is present at every mass.

Why Push Anything succeeds on hardware is open. Candidate differences, none tested:
- larger objects with wide faces;
- pose tolerances of 2–5 cm;
- their real objects' mass and friction;
- a 19.5 mm sphere pusher;
- their OSC gains and loop rate;
- end-effector sampling.

What we did reproduce of theirs:
- **Planner, exactly.** DAIRLab's own c3 code (pyc3, 11-19) gives the same plans as our port on our pin problem.
- **Planner, open loop on their task.** Their Push-T planner and plant (pa_pusht.py, 11-23) carries the artefact.
- **Full controller, closed loop.** A MuJoCo port of their controller (C3+, sampling, their OSC; 11-03) on Push-T,
  their setup (0.05 kg real object, 1 kg model):
  - 3/9 goals at 2 cm / 0.1 rad;
  - 8/9 with 0.4 kg real = model, 0/9 with 1 kg real = model;
  - later benchmark 2–4 / 14.

Not reproduced: their Drake simulation (franka_sim.cc, SAP) closed loop, and their hardware. So the claim stays
limited to "the artefact is in their plans too". In our closed-loop reproduction their recipe succeeds only partly and
depends on the real-vs-model mass.

## 7. Proposition 4: the execution fixed point

The executor sends the plan's pusher states X_e (`controller.py` `_command`: `P = plan_curr["X"][:N, IPE]`). The plan's
force does not reach the set-point:

- in the dynamic model it lives only in λ, a few mN, unconverged;
- in the quasi-dynamic model it is u − Δx_e = λ/K_plan, which `_command` drops as well.

The real pin (static friction) moves only if

  K · e_n > μ m g = 0.102 N  ⇔  e_n > 41 µm sustained (K = 2500 N/m),   e_n = (set-point − pin face) · n.

In a phantom plan the pin moves without help (Prop. 1). The pusher is only required not to penetrate (η_ee ≥ 0), so it
may trail the pin. Its cost (R, velocity, cost on pusher motion) favours staying put or backing off. So e_n stays ≤ 0 on
average. From the logs:

- planned pin travel > planned pusher travel in **93 %** of the phantom plans taken near (gap < 6 mm) and behind
  (cos > 0.7) the pin, and the planned pusher moves backwards in 23 %;
- LLC chain (11-23): set-point velocity 0.31 mm/s, plan gap to the outline −0.63 mm, tip error along the push −0.09 mm.
  The tip reaches its set-point, so the force along the push is ≤ 0, and the zero-mean ±5 mm/s jitter is below the
  stiction threshold.

The MPC re-anchors every solve to the measured state. The pin did not move, so the next state is the same and the next
plan is the same: **the stall is a fixed point of the closed loop**, and the plan's own cost never registers it (it keeps
predicting progress). ForceAdapt leaves the fixed point because it integrates force from measured progress, outside the
plan. That is why it is the only patch with a repeated win.

## 8. When it happens: all logged robot plans (phantom_log_sweep.py)

17 778 C3 plans, 152 pushes, 40 runs (pinpush_0853 .. 1749), 0.9 s horizons, along pin → goal.
- phantom = planned > 2 mm and actual < 1 mm;
- honest = planned > 2 mm and actual ≥ 1 mm;
- idle = planned ≤ 2 mm.

| slice | n | phantom | honest | idle | planned pin (median) | actual pin (median) |
|---|---|---|---|---|---|---|
| **all plans** | 17 778 | **74 %** | 20 % | 6 % | 4.94 mm | 0.11 mm |
| gap < −1 mm (tip overlaps the tracked outline) | 5 231 | 73 % | 22 % | 6 % | 4.67 | 0.14 |
| gap −1 .. 1 mm (contact) | 5 198 | 70 % | 21 % | 9 % | 4.49 | 0.15 |
| gap 3 .. 6 mm | 1 877 | 82 % | 17 % | 1 % | 7.50 | 0.01 |
| gap ≥ 15 mm (no contact possible) | 735 | 80 % | 18 % | 2 % | **11.30** | 0.03 |
| near, tip behind the pin | 3 612 | 46 % | 41 % | 12 % | 4.27 | 0.72 |
| near, beside | 2 953 | 77 % | 16 % | 7 % | 4.74 | 0.10 |
| near, in front | 6 383 | 92 % | 7 % | 1 % | 5.10 | −0.03 |
| near + behind, ForceAdapt off | 2 263 | 49 % | 39 % | 12 % | 4.34 | 0.60 |
| near + behind, ForceAdapt on | 1 349 | 42 % | 44 % | 13 % | 4.20 | 0.90 |
| near + behind, first 5 s of a push | 841 | 35 % | 61 % | 4 % | 4.80 | 2.34 |
| near + behind, after 30 s | 1 070 | 57 % | 22 % | 21 % | 3.26 | 0.21 |

Reading:

- **It happens everywhere, independent of contact.** Plans with the tip ≥ 15 mm from the pin predict the *most* pin
  travel (11 mm). That is direct evidence that the planned pin motion does not come from the pusher (Prop. 1).
- Even the "honest" share mostly over-claims: near and behind, the planned motion is 4.3 mm and the actual 0.7 mm (17 %).
- It gets worse the longer a push lasts (35 → 57 %): the closed-loop fixed point of Prop. 4. The early successes are
  the first contact, where the approach motion itself carries the tip into the pin.
- In front of / beside the pin, 77–92 % of plans are phantom. The cost rates those tip positions as good because the
  plan moves the pin without the pusher. This also explains why problem 2's repositioning sampler picks wrong-side
  spots (approach taxonomy: wrong side 28 %).
- ForceAdapt shifts 7 points from phantom to honest. It is a force integrator outside the plan and does not remove the
  cause.
- Per run: 46–100 % phantom; no run is free of it.

## 9. The fix, derived from the proof

Each ingredient of the proof points to a change:

| ingredient | consequence | change | status |
|---|---|---|---|
| table friction as an Anitescu cone pair in the ADMM (Lemmas 1–3) | balanced phantom glide, or stick | **no table complementarity**: planar limit-surface mobility, V = v_nom f_max A F (`pp.ground_model="limit_surface"`, needs `pp.quasi_dynamic`) | exists, opt-in. Physics checks pass (fl_physics.py), ±1.6 mm / 3.7° vs Coulomb on 18 pushes |
| plan states from the QP, which may violate complementarity | plan predicts motion its inputs cannot produce | **plan states = exact LCP rollout of its inputs** (`c3.x_from_rollout`, re-linearised) | exists, opt-in. On the 51 states above: plan = rollout by construction. 20 states of 1724: true pin progress 4.4 mm vs 0.0 for the robot stack |
| executor sends positions only (Prop. 4) | plan force lost | none needed once the plan is honest: in the plan the pin moves only if the pusher moves into it, so the tracked set-point path advances into the pin and K·e supplies the press (Push Anything's mechanism, now by design). Refinement: send X_e + λ/K for the qd press (dropped today, µm-scale) | to measure |
| s ∝ I sets the slip penalty (Prop. 3) | mass-dependent behaviour of the same planner | vanishes with the limit-surface model (no ground λ / η left to scale) | — |

Why not tune instead: ADMM count trades phantom for stick (§5), the mass changes only the pusher path (§6), and the
projection's ratio test is dimensionally inconsistent (it compares m/s with N; `u_lam_mode="F"` makes it consistent,
but on multi-pin it did not converge at ADMM 3 / 8, 11-23). No setting of the existing algorithm makes the physical
sliding mode an attainable branch.

**Closed-loop prediction P1** (push_env, `scripts/rl/honest_check.py`, robot push starts of 7 runs, robot settings, 2 seeds):
the robot stack needs ForceAdapt (S off ≪ S on); the honest stack pushes without it (SL off ≈ SL on, SL off ≫ S off).
Result (41 robot push starts × 2 seeds, success; paired bootstrap 95 %):

| | S robot stack | SL honest stack |
|---|---|---|
| ForceAdapt off | 33 % | **62 %** |
| ForceAdapt on | 46 % | 65 % |

- SL off − S off: +29 points [+17, +40].
- SL off − S on: +16 [+5, +27].
- SL on − SL off: +2 [−1, +7].
- Timeouts: 39 % (S off) → 12 % (SL off).

P1 is met. The env is pessimistic for C3+ in absolute terms, so compare variants with each other, not with the robot. After that comes handoff step 3 (Isaac, alone on the machine:
PDGffa vs PDGls vs PDGlsffa vs PDGc8L, 2 seeds).

## Caveats

- The proof is for the model as configured: Anitescu cones with 4 edges, C3+'s projection with U_λ/U_η = 1000, and a
  QP without λ ≥ 0. With `lam_nonneg` (λ ≥ 0 in the QP) Lemma 1 still holds, since the balanced split is non-negative.
- Lemma 1's "minimum-norm" step describes the cold first QP. Later rounds are tied to it through w and the warm start;
  the 94–100 % both-λ share is the measured statement.
- §6's "s ∝ I" holds because the inertia comes from the geometry (`inertia=None` in the runner). With DAIRLab's fixed
  inertia diag(0.003, 0.003, 0.006), s is set differently, but their plans still show the artefact (measured 11-23).
- §8's phantom / honest labels use tracked pin motion (σ ≈ 1–3 mm near the tip), so the 1 mm threshold has some noise.
  The medians are robust.
