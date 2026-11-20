# Batched GPU C3+ for thousands of RL environments: scope and estimate (2026-11-20, src-f1)

Why: the RL push env (scripts/rl/push_env.py) runs C3+ unchanged on CPU (numpy + OSQP), ~0.2 s per decision
(4-6 candidate contact spots, each an LCS build + C3+ solve + rollout) -> ~32 envs on 32 cores. GPU-vectorized RL
(Isaac Lab / Brax style, 10^3-10^4 envs) needs every piece batched; physics (Isaac Lab, ROADMAP 9) and the impedance
controller (scripts/isaac/ci_ctrl_torch.py) already are; C3+ is the only CPU piece.

## What one C3+ decision does (c3plus/c3plus.py, controller.py, lcs.py)
Per env and per candidate (B = envs x candidates, ~5x envs):
1. LCS build at the candidate state (lcs.py LCSFactory.build): contact geometry (nearest points pusher-object,
   object-ground support points), Jacobians, friction-cone edges, matrices A, B, D, d, E, F, H, c. Sizes: nx 19,
   nu 3, n_lam 16 (+4 per extra pair); N = 12 knots.
2. C3+ ADMM, admm_iter = 8: QP over z = (x, lam, u, eta) per knot (~12 x (19+16+3+16) ~ 650 vars) with dynamics /
   complementarity equalities, the augmented G weights, and BOX constraints (|u_xy| <= 10, |u_z| <= 3,
   |v_ee| <= 0.14, workspace); then the closed-form projection (eta kept iff eta sqrt(U_eta) > lam sqrt(U_lam),
   clamp at 0); dual update; final QP.
3. Rollout cost: the plan is rolled out on a finer LCS (dt / 4) with a true LCP solve per step (Lemke, fallback PGS)
   and scored with the object-only cost.
4. Mode switching (cheap, CPU-side, per env).

## Batched design
- LCS build: per-env geometry is vectorizable (nearest point to boxes / discs, small matrix assembly) in torch;
  object geometry shared per object kind. Effort: medium (lcs.py ~570 lines, many branches: pad pusher, extras,
  obstacles -> port only the pin/box single-object path first).
- QP: two options.
  (a) Batched ADMM QP (OSQP-like) on GPU with one dense KKT factorization per env (~650^2 floats = 1.7 MB per
      problem in fp32 -> B = 4000 problems ~ 7 GB: fits the 24 GB 4090; cheaper with the block-banded structure).
  (b) Treat the box constraints as soft penalties and solve the equality-constrained QP by a batched Riccati / LQR
      recursion over the 12 knots (O(N n^3) per env, tiny; trivially batched). Changes C3+'s behaviour slightly;
      needs a check against the CPU C3+ (the bounds are rarely active at pin scale).
  Recommendation: (b) first, measure against CPU C3+ on logged states (same plans within tolerance?), (a) if not.
- Projection, dual updates: elementwise, trivial.
- Rollout LCP: batched projected Gauss-Seidel / Jacobi on GPU (fixed iteration count), replacing Lemke; check the
  rollout costs keep the same candidate ranking as on CPU.
- Mode switching: stays on CPU (per env, cheap) or simple torch logic.

## Effort / risk / payoff
- Effort: ~4-7 days to a validated single-object (pin / box) version: LCS build 1.5-2 d, Riccati QP + ADMM 1-1.5 d,
  batched PGS rollout 1 d, equivalence tests vs CPU C3+ on logged real states 1-2 d.
- Risk: equivalence (soft bounds, PGS vs Lemke) -> candidate rankings / switching may differ; must be validated
  before any RL result is trusted. Contact-geometry branches beyond pin / box add effort.
- Payoff: B ~ 4000 problems per batch at an estimated few-ms-to-tens-of-ms per ADMM iteration on the 4090 ->
  10^3+ envs at several Hz; also speeds up Isaac A/Bs and the e2e sim. Needed only if RL levels 1-2 (32 CPU envs,
  15K-100K steps per the hierarchical RL-MPC paper) prove sample-limited.
