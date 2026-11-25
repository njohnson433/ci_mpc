# Batched C3+ on GPU (design, 2026-11-25, src-f1)

Goal: run C3+ for hundreds to thousands of environments at once (one GPU, or a few), with plans that match today's
OSQP C3+ closely enough that anything learned or tuned on top of it transfers. Uses: (1) Isaac Lab vectorized pin
pushing with C3+ in the loop (thousands of envs per process instead of one Isaac process per env), (2) push_env with
thousands of episodes per GPU, (3) multi-object C3+ fast enough for the robot (Phase 5 of PLAN_principled_2026-11-26,
267 ms / cycle today). Nothing here changes what C3+ computes; it replaces how the QPs are solved and batches the rest.

## 1. What C3+ costs today (measured, honest stack, push_env, 2026-11-25)

| item | value |
|---|---|
| share of a push_env episode spent in C3+ | 88 % (the 1 kHz plant loop is negligible) |
| samples per replan | 5 (`SamplingC3._evaluate_all`, one `C3Plus.solve` each) |
| QPs per solve | 9 = 8 ADMM iterations + the final QP (`admm_iter` 8) |
| QP size | 379 variables = (N+1) nx + N (nu + 2 nl), N 12, nx 19, nu 3, nl 4; 295 equality rows + box rows |
| complementarity pairs | nl = 4 (the tip-pin contact; the limit-surface ground model has no ground complementarity) |
| OSQP iterations per QP | median 100 (max 300) |
| time per solve / per replan | median 20 ms / ~180 ms (5 samples) on a 13900K P-core |
| non-solve controller work | ~14 ms per replan (LCS build, rollout cost, switching logic; Python) |

Per replan: 5 x 9 = 45 sequential small QPs, each solved from scratch by OSQP (setup reused within a solve, values
updated). A batched solver amortizes over environments and samples, which today run one after another.

## 2. The algorithm being batched (c3plus.py, unchanged semantics)

Per sample (LCS A, B, D, d, E, F, H, c from `LCSFactory.build`, cost Q, R, QN, goal xg, warm start delta / w):

1. **QP step** (OSQP): min over z = (x_0..N, u_k, lam_k, eta_k) of sum (x-xg)'Q(x-xg) + u'Ru + (lam, eta - target)'G(...)
   s.t. x_0 = x0, x_k+1 = A x_k + B u_k + D lam_k + d, eta_k = E x_k + F lam_k + H u_k + c, box bounds on u, on
   knot states 1..N-1 (workspace, EE velocity), optional lam >= 0 / lam = 0 when the gap is large (`lam_off_gap`),
   optional face slab. Between the 9 QPs only G (a diagonal on lam / eta) and the linear term change.
2. **Projection** (elementwise, c3_plus.cc SolveSingleProjection): (lam, eta) <- complementarity projection of
   z + w with weights u_lam / u_eta. Trivially batched.
3. **Dual / penalty update**: w <- (w + z - delta) / rho_scale, G <- G * rho_scale.
4. **Final QP** with `final_scaling` on the active / inactive side of each pair, then (honest stack) an **exact LCP
   rollout** of the planned inputs (`x_from_rollout`, Lemke per step, re-linearized each knot via `relin`).

## 3. Design

### 3.1 Eliminate eta, solve the QP by Riccati-ADMM (the core change)

eta is affine in (x, lam, u): substitute eta_k = E x_k + F lam_k + H u_k + c into the consensus cost. The QP becomes
an LQ problem with augmented input v_k = (u_k, lam_k) (7 per knot), stage cost quadratic in (x_k, v_k) with cross
terms, dynamics x_k+1 = A x_k + [B D] v_k + d, and box constraints on v (u limits, lam >= 0 / fixed lam) and on the
knot states. This is exactly equivalent to today's QP (same minimizer), with 295 fewer equality rows.

Solve it with an ADMM on the box constraints whose linear solve is a Riccati recursion (TinyMPC-style; Nguyen et al.
2024): equality-constrained LQ by a backward Riccati pass (O(N nx^3) ~ 0.1 MFLOP) and forward rollout, box
constraints by projection of a slack copy, dual update. Within one C3 outer iteration G is fixed, so the Riccati
gains are computed once per outer iteration and only the linear terms are recomputed per inner iteration
(O(N nx^2)). Per C3+ solve: 9 x (one Riccati factorization + ~50-100 cheap inner passes) ~ 5 MFLOP.

Why not alternatives:
- Batched OSQP / cuOSQP: OSQP's CUDA backend parallelizes ONE QP's sparse algebra; for 379 variables the GPU is idle.
- Dense batched interior point (qpth / OptNet): dense 379 x 379 KKT per iteration; ~100x the FLOPs of Riccati and
  numerically fragile in FP32.
- ProxQP / proxsuite `solve_in_parallel` (CPU threads, dense or sparse): a cheap intermediate (batched over CPU cores, no
  algorithm work), but keeps the Python / per-problem overhead and does not reach GPU scale. Fallback if 3.1 stalls.

### 3.2 Batched C3 outer loop
Tensors with a batch dimension b = env x sample: LCS (b, nx, nx) ..., x0, Q / R / xg, warm (delta, w), G. Projection,
dual update, rho schedule, final scaling and fallback (`SetFallbackSolution` when a QP fails) are elementwise / masked.
Per-env options that change the problem STRUCTURE (slab on / off, lam_off_gap pattern) become masks, not branches.

### 3.3 Batched exact LCP rollout
For nl = 4 (single contact): enumerate the 2^4 = 16 complementarity active sets per step in a batch, pick the one
satisfying the LCP (exact, branch-free). For larger nl (multi-object, Phase 5): batched Lemke is awkward on GPU ->
batched projected Gauss-Seidel / Fischer-Burmeister Newton with a residual check, and a CPU Lemke fallback for the
few that fail (counted). The re-linearization (`relin` = LCS build at each rollout knot) uses 3.4.

### 3.4 Batched LCS factory
Port `LCSFactory.build` for the pin (head + shank boxes, tip disc, limit-surface ground model, obstacle discs) to
torch: contact distance / normal / Jacobian as batched geometry, then the same A..c assembly. This is the largest
port by code volume; verified per env against the numpy build (matrices equal to ~1e-12).

### 3.5 What stays per environment on the CPU (first version)
SamplingC3's decision logic (candidate generation, progress rule, switching, policy features, executor filters) is
branchy Python, ~14 ms per replan. Version 1 keeps it per env and batches only the solves: each replan cycle gathers
all envs' sample problems, does ONE batched GPU solve, scatters results back. With a process pool for the logic this
scales to a few hundred envs per node; vectorizing the logic (masks instead of branches) is a later step if the logic
becomes the bottleneck.

### 3.6 Precision and implementation
- FP64 first (OSQP runs in double; the LCS is scaled with `scale_lcs`). The RTX 4090 runs FP64 at 1/64 rate
  (~1.3 TFLOPS): estimate for 1000 envs x 5 samples x 5 MFLOP = 25 GFLOP per replan cycle ~ 20 ms. Try FP32 only once
  parity holds in FP64 (an A100's FP64 is 9.7 TFLOPS: the Euler A100s are good for this solver, unlike for Isaac).
- Many tiny sequential steps (N 12 knots x inner iterations x 9) -> kernel-launch bound unless fused: torch with
  CUDA graphs / torch.compile, or JAX (vmap + lax.scan + jit). Recommendation: torch (Isaac Lab and
  `ci_ctrl_torch.py` are torch; Isaac tensors stay on the GPU), CUDA graphs over a fixed iteration count.
- Fixed iteration counts (no early termination per env) keep the batch synchronous; report the residuals.

## 4. Validation plan (each phase has a gate; nothing proceeds on "looks right")

| phase | work | gate |
|---|---|---|
| P0 | Regression set: dump 10^4 `C3Plus.solve` calls (inputs + outputs) from push_env episodes and from Isaac / robot logs (honest stack + multi-object) | set covers c3 / repos / contact / no contact, warm and cold starts |
| P1 | Batched Riccati-ADMM QP (torch, CPU and GPU, FP64) vs OSQP on every QP of P0 | objective within 1e-4 relative, constraint violation <= OSQP's eps, first-knot u within 0.1 mm-equivalent in >= 99 % |
| P2 | Batched outer ADMM + final QP + LCP rollout = drop-in `C3Plus.solve` | the sampling layer's chosen mode / candidate identical in >= 98 % of P0 replans; plan endpoints within 1 mm |
| P3 | Batched LCS factory + push_env driver (B envs in one process, lockstep replans, one GPU solve per cycle) | push_env held-out (14 pushes x 8 seeds, common random numbers) success / time / repos / static share statistically equal to OSQP C3+; throughput measured vs 4.5 sim-s / wall-s on 32 CPU workers |
| P4 | Isaac Lab vectorized pin pushing: the batched impedance controller exists for the peg (`ci_ctrl_torch.py`, `factory_fr3.py`), pin scene + declutter scenes, batched C3+ in the loop | **fidelity vs the ros2_control Isaac pipeline on s0-21 before any use** (the peg's vectorized env FAILED this check, ROADMAP 9 step 4: batched arm slip / press force) |
| P5 | Multi-object C3+ (neighbours as bodies, nl grows) on the robot PC GPU | < 50 ms per cycle; Isaac clutter suite, then robot |

## 5. Effort and payoff (estimates, not measured)

| phase | effort | payoff |
|---|---|---|
| P0 | 0.5 day | also useful as a C3+ regression test for any planner change |
| P1 + P2 | 3-5 days | C3+ solves batched; on its own a CPU-batched version already removes most per-QP overhead |
| P3 | 2-3 days | push_env: thousands of envs per GPU (estimate 10-100x the 32-core box), CMA / sbi in minutes |
| P4 | 4-7 days + fidelity work | Isaac with thousands of envs per GPU and C3+ in the loop -> PPO-scale RL becomes possible |
| P5 | after P2 | multi-object C3+ in real time on the robot (the reason to do this even without RL) |

Risks: (1) parity with OSQP's approximate solutions (OSQP stops at eps; small plan differences can flip mode
decisions near thresholds -> judge by closed-loop statistics, not bitwise equality); (2) FP64 throughput on consumer
GPUs; (3) the Isaac Lab vectorized fidelity gap (already failed once for the peg); (4) the CPU-side logic becoming the
bottleneck past a few hundred envs.

## 6. Recommendation

Start when either PPO-scale RL is chosen or multi-object C3+ needs real-time speed (Phase 5). Order: P0 -> P1 -> P2
(useful on their own: faster C3+ everywhere, a regression set), then P3; P4 only after P3 shows the batched C3+ is
statistically equivalent in closed loop. Until then, CPU push_env on Euler (linear in cores) and 16-32 GPUs of the
current Isaac pipeline cover calibration, CMA over the switching rules and the A/B suite.
