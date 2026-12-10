"""C3+ (Push Anything, Bui et al. 2026), ported line by line from DAIRLab/c3 @ 5c08cb2 (the commit dairlib
push_anything_dev pins): core/c3.cc (Solve, ADMMStep, ScaleLCS) and core/c3_plus.cc (eta slack, AddAugmentedCost,
SolveSingleProjection).

    min  sum_{i<N} (x_i - xd_i)' Q_i (x_i - xd_i) + u_i' R_i u_i + (x_N - xd_N)' Q_N (x_N - xd_N)
    s.t. x_0 = x0,  x_{i+1} = A x_i + B u_i + D lam_i + d,  eta_i = E x_i + F lam_i + H u_i + c
         (+ the sampling controller's bounds: |u_xy| <= 10, |u_z| <= 3, |v_ee| <= 0.14, workspace)
No lam >= 0 / eta >= 0 constraints in the QP: complementarity and signs come from the projection only.

scale_lcs (lcs.cc ScaleComplementarityDynamics): s = ||A||_F / ||D||_F; D *= s, E /= s, c /= s, H /= s (lam and eta
are solved in units of 1/s); lam is multiplied by s on output.

ADMM (c3.cc Solve / ADMMStep), z = (x, lam, u, eta) per knot, only lam / eta carry G weight in C3+:
    for iter < admm_iter:
        z     = QP(  + sum_i (z_i - (delta_i - w_i))' G_i (z_i - (delta_i - w_i))  )
        delta = Proj_U(w + z)                                  (closed form, c3_plus.cc SolveSingleProjection)
        w     = (w + z - delta) / rho_scale ;  G *= rho_scale
    final QP: augmented target = delta (not delta - w); for each pusher-object index j: if delta_lam_j == 0 (or
              <= final_zero_tol x max |delta_lam| when that option is > 0) the lam_j weight is x final_scaling, else the eta_j weight is (pins whichever the projection zeroed).
    end_on_qp_step = false: the returned x / u / lam plan is the final QP's.
Projection: eta kept iff eta sqrt(U_eta) > lam sqrt(U_lam) (strict), then both clamped at 0.
OSQP settings: dairlib examples/sampling_c3/shared_parameters/sampling_c3_qp_settings.yaml.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import osqp
import scipy.sparse as sp

from .lcs import LCS, NU, NX


@dataclass
class C3Options:
    N: int = 7
    admm_iter: int = 3
    rho_scale: float = 3.0
    # convergence-based ADMM stop (opt-in, src-f1 2026-11-26; c3_replay.sensitivity: at the robot's slow C3 approach
    # states ADMM 8 had not converged and planned spurious contact, 16 / 32 planned the free approach). admm_tol > 0:
    # after at least admm_min_iter rounds, stop when the primal consensus residual max|z_c - delta| < admm_tol AND the
    # dual residual max|G (delta_k - delta_k-1)| < admm_tol_dual (0 = not checked); admm_iter stays the cap. 0 = off.
    admm_tol: float = 0.0
    admm_tol_dual: float = 0.0
    admm_min_iter: int = 2
    scale_lcs: bool = True
    # fixed scalar LCS scale (src-pa 2026-11-26): > 0 replaces s = ||A||/||D|| (only with scale_lcs). DAIRLab analysis:
    # s ∝ object mass, so the ADMM weights act as 1/s^2 ∝ 1/m^2 physically (pin ~1900x stiffer than 1 kg). 0.043 = the
    # pin LCS's s at a 1 kg model (PROGRESS 11-24) = 1 kg penalty weighting with the true pin mass. 0 = off (default).
    scale_fixed: float = 0.0
    # two-scale rule (2026-12-07, paper Sec. "A One-Step Example", consequence C3): > 0 = the gap variables eta are solved
    # in units of 1 / scale_eta (a constant, the same for every object) while the forces lam keep s_lam = ||A|| / ||D||
    # (or scale_fixed if set): lam = s_lam lam~, eta = s_eta eta~ -> D s_lam, E / s_eta, F s_lam / s_eta, H / s_eta,
    # c / s_eta. Physical weights: G_lam / s_lam^2 on forces (mass-free with s_lam ~ m), G_eta / s_eta^2 on gaps (constant).
    # The projection weights U_lam, U_eta are NOT compensated: its physical threshold becomes
    # eta > (s_eta / s_lam) sqrt(U_lam / U_eta) lam; with lam ~ m and s_lam ~ m that is mass-free too (the single-s rule
    # has v_rel ~ m). scale_eta = s_lam reproduces the single-s solve exactly. 0 = off (default, unchanged behaviour).
    # A former version (c3.scale_split, 12-01, eta at scale_fixed) was removed after two robot runs (PROGRESS 12-01).
    scale_eta: float = 0.0
    # ablation of the threshold choice above (2026-12-07): True = compensate the projection, U_lam *= (s_lam / s_eta)^2,
    # so its physical rule stays eta > sqrt(U_lam / U_eta) lam as with one scale; only the G weights see two scales.
    scale_eta_comp: bool = False
    # seed_oo (src-pa 2026-12-01, re-added after the policy_s robot runs): the cold start (delta = 0 = eta 0 = "pair closed")
    # also asked the pin-NEIGHBOUR pair to close, so the first QP moved the forecast pin toward the neighbour (1604 push 1:
    # knot-1 forecast toward the neighbour cos +1.00, toward the goal -0.51). True: object-object / object-obstacle pairs
    # start at their measured gap (delta eta = E x0 + c where > 0, lam 0); the tool pair keeps the cold start (its "close the
    # gap" target is what drives the tip to the pin). Off = PA.
    seed_oo: bool = False
    # per-contact LCS scaling (src-f1, 2026-11-21, light-pin conditioning experiment): a positive (n_lam,) vector S used
    # INSTEAD of the single scalar s = ||A||/||D||: lam = S lam~, eta~ = S^-1 eta -> D S, S^-1 E, S^-1 F S, S^-1 H,
    # S^-1 c (complementarity is invariant under a positive diagonal scaling). None = the scalar rule (C3 default).
    scale_vec: object = None
    g_lam: float = 0.4               # w_G 0.2 x g_lambda 2
    g_eta: float = 0.2               # w_G 0.2 x g_eta 1
    u_lam: float = 500.0             # w_U 0.5 x u_lambda 1000
    u_eta: float = 0.5               # w_U 0.5 x u_eta 1
    final_scaling: float = 1000.0
    final_idx: tuple = (0, 1, 2, 3)  # lam indices of the pusher-object pair
    # final_zero_tol (user 2026-12-10, our config family only; 0 = released rule, bit-identical): the final QP weights
    # test "delta_lam_j == 0" (c3_plus.cc). With lam >= 0 in the QP (lam_nonneg) the pusher lam sits on its bound and the
    # solver's rounding (OSQP eps 1e-5: +-1e-6, interior point 1e-14, tight OSQP 1e-23) decided which side of 0 it lands
    # on, i.e. whether the x final_scaling weight goes on lam or eta (plans up to 33 mm apart between solvers).
    # > 0: delta_lam_j counts as 0 iff delta_lam_j <= final_zero_tol x max |delta_lam| (all knots and contact indices of
    # this solve, scaled units): relative to the plan's own force scale, so solver independent. See final_lam_zero.
    final_zero_tol: float = 0.0
    u_xy_max: float = 10.0
    u_z_max: float = 3.0
    ee_v_max: float = 0.14
    face_slab: bool = False          # limit the pusher's tangential offset (relative to the object) at knots 1..N to the
                                     # extent of the face its contact linearization was built on (2026-11-18, pinpush_1214:
                                     # the frozen contact plane let the plan push the 10-20 mm pin faces past their ends)
    face_slab_margin: float = 0.0    # shrink the face extent by this [m] at each end
    # multi-object convergence (2026-11-19): the QP has no lam >= 0 (signs come only from the projection), so every
    # contact pair is a free (even pulling / across-a-gap) force until ADMM removes it; a second pin 17 cm away
    # raised the last-round violation 1.2 -> 388. lam_nonneg: lam >= 0 in the QP; lam_off_gap > 0: OBJECT-OBJECT /
    # object-obstacle pairs ("oo", "obs") whose gap phi exceeds it get lam = 0 in the QP. Neighbours barely move within
    # the 0.5 s horizon, so such a pair cannot close during the plan (pinpush_0937_2: a neighbour 15 mm away pulled the
    # pushed pin back 5 mm in the forecast). Pusher and ground pairs are never cut: C3 starts with the tip > 10 mm from
    # the pin in 17-51 % of robot plans and must be able to plan into contact (user 2026-12-02: neighbour pairs only).
    lam_nonneg: bool = False
    # u_lam_ground (src-pa 2026-12-02, user; restored after the 16:20 cleanup: its one robot test 1341 was confounded by a
    # 3.6 mm tool shift and the pre-timing-fix stack): projection weight u_lam of the object-TABLE pairs only; 0 = u_lam.
    # The projection keeps eta (lam = 0, open / sliding away) iff eta sqrt(u_eta) > lam sqrt(u_lam): PA's 500 : 0.5 needs
    # eta > 31.6 lam, so every table edge is projected active (= sticking, and a forward edge stays a propelling force).
    # A smaller table ratio lets a clearly sliding edge open. Scaling s does not change this ratio. Offline (tip behind
    # the pin's middle): ratio 1 doubles real pushes at s 0.043 (23 -> 49 %) and at s 0.13 / ADMM 8 (24 -> 50 %).
    u_lam_ground: float = 0.0
    u_lam_oo: float = 0.5            # projection weight u_lam of object-object ("oo") and object-obstacle ("obs", their
                                     # object-wall group) pairs; 0 = u_lam. DAIRLab Push Anything (sampling_c3plus_options
                                     # u_lambda_list): 1 (x w_U 0.5) there vs 1000 on pusher-object / object-ground.
                                     # Default 0.5 since 2026-11-27 (was 0 = 1000:1 everywhere); inert without such pairs
    lam_off_gap: float = 0.0
    # ground_dissipative (src-pa 2026-12-02, user: "the pin should only move in the plan because the tip pushes it"):
    # maximum dissipation for the object-table friction, linearized. Table-friction edges >= 0 in the QP, and after each
    # ADMM round, per (knot, table contact): the total friction force may not point along that contact's planned
    # sliding direction (sum_j lam_j dv_j . s_hat <= 0, s_hat from the round's plan; normal support stays free). Kept for
    # the remaining rounds and the final QP. First version (ban single edges) removed the support -> 80-99 % failed QPs.
    # Real friction only resists sliding; pinpush_0937_2: the forecast pin was
    # carried / swung onto the tip by forward table friction (forecast 4-17 mm, real 0 mm).
    ground_dissipative: bool = False
    diss_v_min: float = 1e-4         # [m/s] contact-point speeds below this are not judged (sign undefined)
    # per-index projection weight from the LCS (2026-11-23, planar_multi_pin_c3plus follow-up): "const" = u_lam for every
    # index (DAIRLab); "F" = u_lam_i = u_lam_kappa * u_eta * F_ii^2, so the projection's switching line
    # eta sqrt(u_eta) = lam sqrt(u_lam_i) is eta = sqrt(kappa) F_ii lam (the pair's own response: units consistent). With
    # the constant 1000:1 weights on a 22 g limit-surface pin (F_ii ~0.3 m/s/N) a pair 16 mm from contact was projected
    # ACTIVE (lam 0.22 N). Tested 2026-11-23 (fl_plan.py ls+F*): does NOT remove the phantom neighbour motion at ADMM 3 / 8
    # (10-22 mm for kappa 1-1000); only kappa 100 at ADMM 32 was honest (0.55 s). Kept opt-in. Overrides u_lam_oo.
    u_lam_mode: str = "const"
    u_lam_kappa: float = 1.0
    # honest states (2026-11-23, multi-pin follow-up, agreed with src-f1): C3+ supplies the inputs; X / Lam are replaced
    # by the exact LCP rollout of U through the (frozen, unscaled) LCS, X_full / Lam_full by that of U_full. The ADMM
    # result is kept as X_admm / X_full_admm. C3+'s own states moved an untouched neighbour 10-30 mm at ADMM 3 / 8 while
    # every exact rollout of its inputs moved it 0 (fl_plan.py).
    x_from_rollout: bool = False
    # workspace_limits x [0.23, 0.8], y [-0.507, 0.507], z [-0.04, 0.3] (dairlib frame, table at -0.029)
    # widened by workspace_margins 0.03, z shifted by +0.029 to our frame (table at 0); EE and object xyz
    ws_lo: np.ndarray = field(default_factory=lambda: np.array([0.20, -0.537, -0.041]))
    ws_hi: np.ndarray = field(default_factory=lambda: np.array([0.83, 0.537, 0.359]))
    # QP solver of every ADMM round + final QP (gpu-c3 2026-12-10, docs/HPIPM.md): "osqp" = this file (OSQP, default, the
    # released baseline); "hpipm" = c3plus_hpipm.solve_hpipm (structure-exploiting Riccati IPM, pinned binaries; same algorithm,
    # exact QP optimum instead of OSQP's eps 1e-5 answer; fallback per QP: HPIPM balance -> robust -> OSQP with these settings)
    qp_solver: str = "osqp"
    # sampling_c3_qp_settings.yaml
    osqp: dict = field(default_factory=lambda: dict(max_iter=2000, warm_starting=True, scaling=1, adaptive_rho=True,
                                                    adaptive_rho_interval=0, polishing=False, polish_refine_iter=1,
                                                    scaled_termination=True, check_termination=100, rho=0.1,
                                                    sigma=1e-5, eps_abs=1e-5, eps_rel=1e-5, eps_prim_inf=1e-5,
                                                    eps_dual_inf=1e-5, alpha=1.6, delta=1e-6,
                                                    adaptive_rho_tolerance=5, adaptive_rho_fraction=0.4))


def final_lam_zero(dl_lam, o):
    """(N, len(final_idx)) bool: which pusher-pair delta_lam entries the final QP treats as 0 (-> x final_scaling on lam,
    else on eta). dl_lam: (N, nl) projected delta_lam (scaled). final_zero_tol <= 0: the released exact test == 0."""
    d = dl_lam[:, list(o.final_idx)]
    tol = getattr(o, "final_zero_tol", 0.0)
    if tol <= 0:
        return d == 0
    return d <= tol * float(np.abs(dl_lam).max())


FINAL_MARGIN_REF = 1e-4      # reference threshold for the near-miss count when final_zero_tol is 0 (PDS2's value)


def final_margin(dl_lam, o, fz):
    """margin of the final-QP zero test (user 2026-12-10), as fractions of max |delta_lam| of this solve: the smallest
    pusher delta_lam counted as NON-zero, and the largest one counted as zero (sub-threshold residue; 0 = exact zeros).
    near: a real force within 3x of the threshold (final_zero_tol, or FINAL_MARGIN_REF when the option is 0)."""
    d = np.asarray(dl_lam)[:, list(o.final_idx)]
    m = float(np.abs(dl_lam).max()) if np.size(dl_lam) else 0.0
    if m <= 0:
        return dict(min_nonzero=float("nan"), max_sub=float("nan"), near=False)
    nz, z = d[~fz], d[fz]
    mn = float(nz.min()) / m if nz.size else float("nan")
    tol = getattr(o, "final_zero_tol", 0.0)
    return dict(min_nonzero=mn, max_sub=float(z.max()) / m if z.size else float("nan"),
                near=bool(nz.size and mn < 3 * (tol if tol > 0 else FINAL_MARGIN_REF)))


def project(a, b, u_lam, u_eta):
    """c3_plus.cc SolveSingleProjection (eq. 12), elementwise; a = lam + w, b = eta + w."""
    eta_larger = b * np.sqrt(u_eta) > a * np.sqrt(u_lam)
    lam = np.maximum(np.where(eta_larger, 0.0, a), 0.0)
    eta = np.maximum(np.where(eta_larger, b, 0.0), 0.0)
    return lam, eta


def scale_lcs_terms(D, E, F, H, c, s, s_eta):
    """Two-scale change of variables of an LCS  x+ = A x + B u + D lam + d,  eta = E x + F lam + H u + c,
    0 <= lam  _|_  eta >= 0:   lam = s lam~,  eta = s_eta eta~   ->   (D s, E / s_eta, F s / s_eta, c / s_eta, H / s_eta)
    returned as (D~, E~, F~, c~, H~). Exact: (lam~, eta~) solves the scaled LCS iff (s lam~, s_eta eta~) solves the
    original one, with the same x+. s_eta = s is the single-scale rule (F unchanged)."""
    return D * s, E / s_eta, F * (s / s_eta), c / s_eta, H / s_eta


class C3Plus:
    def __init__(self, opts: C3Options | None = None):
        self.o = opts or C3Options()
        self.relin = None        # x_from_rollout: optional x -> LCS (e.g. LCSFactory.build) to re-linearize every step

    def solve(self, lcs: LCS, x0, Q, R, QN, xg, slab=None, warm=None, final_eq=None):
        """Q / R may be (N, nx, nx) / (N, nu, nu) stacks or single matrices; xg (nx,) or (N+1, nx).
        slab: optional (a (nx,), lo, hi): lo <= a . x_k <= hi at knots 1..N (face_slab).
        final_eq: optional (a (nx,), value): a . x_N = value in the FINAL QP only (diagnostics, 2026-11-24: the final
        QP's objective as a function of a fixed planned pin travel, with the ADMM's own delta / G; None = unchanged)."""
        if getattr(self.o, "qp_solver", "osqp") != "osqp":
            if self.o.qp_solver != "hpipm":
                raise ValueError(f"C3Options.qp_solver must be 'osqp' or 'hpipm', not {self.o.qp_solver!r}")
            from .c3plus_hpipm import solve_hpipm
            return solve_hpipm(self, lcs, x0, Q, R, QN, xg, slab=slab, warm=warm, final_eq=final_eq)
        t0 = time.perf_counter()
        o = self.o
        N, nx, nu = o.N, lcs.A.shape[0], NU
        nl = lcs.D.shape[1]
        A, B, D, d, E, F, H, c = (lcs.A, lcs.B, lcs.D, lcs.d, lcs.E, lcs.F, lcs.H, lcs.c)
        s = 1.0
        s_eta = None                      # None = eta at the same scale as lam (single-scale paths)
        if o.scale_vec is not None:
            assert not getattr(o, "scale_eta", 0.0) > 0, "scale_eta is not defined together with scale_vec"
            s = np.asarray(o.scale_vec, float)
            assert s.shape == (nl,) and np.all(s > 0), "scale_vec must be a positive (n_lam,) vector"
            D, E, F, c, H = D * s[None, :], E / s[:, None], F * s[None, :] / s[:, None], c / s, H / s[:, None]
        elif o.scale_lcs:
            s = np.linalg.norm(A) / np.linalg.norm(D)
            if getattr(o, "scale_fixed", 0.0) > 0:           # diagnostics / multi-object: a fixed LCS scale
                s = o.scale_fixed
            if getattr(o, "scale_eta", 0.0) > 0:              # two-scale rule: lam at s, eta at scale_eta
                s_eta = float(o.scale_eta)
                D, E, F, c, H = scale_lcs_terms(D, E, F, H, c, s, s_eta)
            else:
                D, E, c, H = D * s, E / s, c / s, H / s
        elif getattr(o, "scale_eta", 0.0) > 0:
            raise ValueError("scale_eta needs scale_lcs")
        s_e = s if s_eta is None else s_eta
        nb = nu + 2 * nl
        nX = (N + 1) * nx
        n = nX + N * nb
        xs = lambda k: slice(k * nx, (k + 1) * nx)                       # noqa: E731
        us = lambda k: slice(nX + k * nb, nX + k * nb + nu)             # noqa: E731
        ls = lambda k: slice(nX + k * nb + nu, nX + k * nb + nu + nl)    # noqa: E731
        es = lambda k: slice(nX + k * nb + nu + nl, nX + (k + 1) * nb)   # noqa: E731
        Qs = Q if np.ndim(Q) == 3 else [Q] * N
        Rs = R if np.ndim(R) == 3 else [R] * N
        xg = np.asarray(xg)
        xgs = xg if xg.ndim == 2 else np.tile(xg, (N + 1, 1))

        blocks = [Qs[k] for k in range(N)] + [QN]
        for k in range(N):
            blocks += [Rs[k], sp.csc_matrix((2 * nl, 2 * nl))]
        P0 = sp.block_diag(blocks, format="csc") * 2.0
        q0 = np.zeros(n)
        for k in range(N + 1):
            W = QN if k == N else Qs[k]
            q0[xs(k)] = -2.0 * W @ xgs[k]
        # consensus entries (lam, eta per knot) in a flat (N, 2, nl) layout
        cons = np.concatenate([np.r_[np.arange(ls(k).start, ls(k).stop), np.arange(es(k).start, es(k).stop)]
                               for k in range(N)])
        G = np.tile(np.r_[np.full(nl, o.g_lam), np.full(nl, o.g_eta)], N)

        # equality rows (initial state, dynamics, complementarity slack) filled densely, then one CSC conversion: the
        # same matrix (values, sparsity pattern, index order) as the former per-row lil_matrix build, which dropped
        # zeros the same way, at ~1/10 of the cost (src-59, 2026-11-16: lil was ~25 ms of a 162 ms cycle)
        ne = nx + N * (nx + nl)
        Ad = np.zeros((ne, n))
        Ad[0:nx, xs(0)] = np.eye(nx)
        lo, hi = [x0], [x0]
        for k in range(N):
            r0 = nx + k * (nx + nl)
            blk = Ad[r0:r0 + nx]
            blk[:, xs(k + 1)] = np.eye(nx)
            blk[:, xs(k)] = -A
            blk[:, us(k)] = -B
            blk[:, ls(k)] = -D
            lo.append(d); hi.append(d)
            blk = Ad[r0 + nx:r0 + nx + nl]
            blk[:, es(k)] = np.eye(nl)
            blk[:, xs(k)] = -E
            blk[:, ls(k)] = -F
            blk[:, us(k)] = -H
            lo.append(c); hi.append(c)
        rows = [sp.csc_matrix(Ad)]
        bl = np.full(n, -np.inf)
        bh = np.full(n, np.inf)
        for k in range(N):
            bl[us(k)] = [-o.u_xy_max, -o.u_xy_max, -o.u_z_max]
            bh[us(k)] = [o.u_xy_max, o.u_xy_max, o.u_z_max]
        if o.lam_nonneg or o.lam_off_gap > 0:
            off = np.zeros(nl, bool)
            if o.lam_off_gap > 0 and getattr(lcs, "phi", None) is not None and len(lcs.phi) > 0:
                per = nl // len(lcs.phi)
                kinds = getattr(lcs, "kinds", None) or [""] * len(lcs.phi)
                nbr = np.array([k_ in ("oo", "obs") for k_ in kinds])
                off = np.repeat((np.asarray(lcs.phi) > o.lam_off_gap) & nbr, per)[:nl]
            for k in range(N):
                ix = np.arange(ls(k).start, ls(k).stop)
                if o.lam_nonneg:
                    bl[ix] = 0.0
                bl[ix[off]] = 0.0
                bh[ix[off]] = 0.0
        for k in range(1, N):              # c3.cc AddLinearConstraint(STATE): knots 1 .. N-1 (x_N unconstrained)
            st = xs(k).start
            bl[st + 10:st + 13] = -o.ee_v_max
            bh[st + 10:st + 13] = o.ee_v_max
            bl[st:st + 3] = o.ws_lo
            bh[st:st + 3] = o.ws_hi
            bl[st + 7:st + 10] = o.ws_lo
            bh[st + 7:st + 10] = o.ws_hi
        bsel = np.where(np.isfinite(bl) | np.isfinite(bh))[0]
        rows.append(sp.csc_matrix((np.ones(len(bsel)), (np.arange(len(bsel)), bsel)), shape=(len(bsel), n)))
        lo.append(bl[bsel]); hi.append(bh[bsel])
        if slab is not None:
            a_s, lo_s, hi_s = slab
            nzs = np.flatnonzero(a_s)
            Sr = np.zeros((N, n))
            for k in range(1, N + 1):
                Sr[k - 1, xs(k).start + nzs] = a_s[nzs]
            rows.append(sp.csc_matrix(Sr))
            lo.append(np.full(N, lo_s)); hi.append(np.full(N, hi_s))
        if final_eq is not None:                   # free (-inf, inf) in the ADMM QPs, set before the final QP
            a_f = np.asarray(final_eq[0], float)
            Fr = np.zeros((1, n))
            Fr[0, xs(N).start + np.flatnonzero(a_f)] = a_f[np.flatnonzero(a_f)]
            rows.append(sp.csc_matrix(Fr))
            lo.append(np.array([-np.inf])); hi.append(np.array([np.inf]))
        diss = None
        if (o.ground_dissipative and getattr(lcs, "kinds", None) and getattr(lcs, "pair_b", None)
                and getattr(lcs, "pts", None) is not None):
            from .lcs import body_slices
            per_ = nl // len(lcs.kinds)
            gpairs = [i for i, k_ in enumerate(lcs.kinds) if k_ == "ground" and lcs.pair_b[i] is not None]
            if gpairs:
                # (1) every table-friction edge >= 0 (a negative edge force = the opposite edge's force)
                ent = [ls(k).start + 4 * i + j for k in range(N) for i in gpairs for j in range(per_)]
                r_nn = sum(r.shape[0] for r in rows)
                rows.append(sp.csc_matrix((np.ones(len(ent)), (np.arange(len(ent)), ent)), shape=(len(ent), n)))
                lo.append(np.zeros(len(ent))); hi.append(np.full(len(ent), np.inf))
                # (2) per (knot, pair): sum_j lam_j (dv_cp,j . s_hat) <= 0, s_hat = planned sliding direction at the
                # contact (previous ADMM round), dv_j = edge j's friction direction. Inactive (upper bound +inf) until judged.
                # edge j's friction direction on the object = the LCS's tangent t1, -t1, t2, -t2 (lcs.py: edge = n + mu t,
                # force on body b of a table pair). Not the velocity change at the contact: the normal part of every
                # edge also tips the body, which made every edge look "forward" (98 % infeasible QPs, 12-02)
                dv = {}
                for i in gpairs:
                    nrm = np.asarray(lcs.normals[i], float)
                    t1 = np.cross(nrm, [0, 0, 1.0])
                    t1 = np.array([1.0, 0, 0]) if np.linalg.norm(t1) < 1e-6 else t1 / np.linalg.norm(t1)
                    t2 = np.cross(nrm, t1)
                    dv[i] = np.array([t1[:2], -t1[:2], t2[:2], -t2[:2]])[:per_]
                rws = [(k, i) for k in range(N) for i in gpairs]
                r_dis = r_nn + len(ent)
                ri, ci = [], []
                for r_, (k, i) in enumerate(rws):
                    for j in range(per_):
                        ri.append(r_); ci.append(ls(k).start + 4 * i + j)
                rows.append(sp.csc_matrix((np.full(len(ri), 1e-9), (ri, ci)), shape=(len(rws), n)))
                lo.append(np.full(len(rws), -np.inf)); hi.append(np.full(len(rws), np.inf))
                diss = dict(rws=rws, r0=r_dis, dv=dv, per=per_, active=0)
        Acon = sp.vstack(rows, format="csc")
        l_, u_ = np.concatenate(lo), np.concatenate(hi)
        if diss is not None:
            Acon.sort_indices()
            idx = {}
            for col in range(n):
                for p_ in range(Acon.indptr[col], Acon.indptr[col + 1]):
                    r_ = Acon.indices[p_] - diss["r0"]
                    if 0 <= r_ < len(diss["rws"]):
                        idx[(r_, col)] = p_
            diss["idx"] = idx

        solver = osqp.OSQP()
        state = {"setup": False}
        self.qp_status = []                       # (OSQP status_val, iterations) per QP of this solve (diagnostics)
        qp_ms = []                                # wall time per QP [ms] (S1 cycle log, 2026-12-10)

        def qp(Gv, target):
            Pd = np.zeros(n)
            Pd[cons] = 2.0 * Gv
            Pm = sp.triu((P0 + sp.diags(Pd + 1e-12)).tocsc(), format="csc")
            Pm.sort_indices()
            q = q0.copy()
            q[cons] += -2.0 * Gv * target
            if not state["setup"]:
                solver.setup(Pm, q, Acon, l_, u_, verbose=False, **o.osqp)
                state["setup"] = True
            else:
                solver.update(Px=Pm.data, q=q)
            t_q = time.perf_counter()
            res = solver.solve(raise_error=False)
            qp_ms.append((time.perf_counter() - t_q) * 1e3)
            self.qp_status.append((int(res.info.status_val), int(res.info.iter)))
            if res.x is None or not np.all(np.isfinite(res.x)) or res.info.status_val not in (1, 2):
                return None
            return res.x

        ul = np.full(nl, o.u_lam)                  # per-index projection weight (u_lam_oo on object-object / -obstacle)
        if o.u_lam_oo > 0 and getattr(lcs, "kinds", None):
            per = nl // len(lcs.kinds)
            ul[np.repeat(np.array([k_ in ("oo", "obs") for k_ in lcs.kinds]), per)[:nl]] = o.u_lam_oo
        if o.u_lam_ground > 0 and getattr(lcs, "kinds", None):
            per = nl // len(lcs.kinds)
            ul[np.repeat(np.array([k_ == "ground" for k_ in lcs.kinds]), per)[:nl]] = o.u_lam_ground
        if s_eta is not None and getattr(o, "scale_eta_comp", False):
            ul = ul * (s / s_eta) ** 2
        if o.u_lam_mode == "F":
            ul = o.u_lam_kappa * o.u_eta * np.maximum(np.abs(np.diag(F)), 1e-9) ** 2
        nc = len(cons)
        delta = np.zeros(nc)
        w = np.zeros(nc)
        if warm is not None and len(warm[0]) == nc:          # warm start (dairlib C3 warm_start): previous delta / w
            delta, w = np.array(warm[0], float), np.array(warm[1], float)
        elif o.seed_oo and getattr(lcs, "kinds", None):
            eta0 = E @ x0 + c                                 # scaled units, zero force / input: the open gaps at x0
            per_ = nl // len(lcs.kinds)
            sel = np.repeat(np.array([k_ in ("oo", "obs") for k_ in lcs.kinds]), per_)[:nl]
            dl0 = delta.reshape(N, 2, nl)
            dl0[:, 1, :] = np.where((eta0 > 0) & sel, eta0, 0.0)[None, :]
            delta = dl0.reshape(-1)
        viol = []
        dec_contact, dec_k0 = [], []      # per round: share of knots / knot 0 projected to pusher contact (lam > 0)
        pidx = list(o.final_idx)
        ok = True
        delta_prev = None
        self.admm_rounds = o.admm_iter
        for it in range(o.admm_iter):
            z = qp(G, delta - w)
            if z is None:                         # c3.cc SetFallbackSolution: x0, zero lam / u
                ok = False
                z = np.zeros(n)
                for k in range(N + 1):
                    z[xs(k)] = x0
            zc = z[cons]
            a = (w + zc).reshape(N, 2, nl)
            lam_p, eta_p = project(a[:, 0], a[:, 1], ul, o.u_eta)
            delta = np.stack([lam_p, eta_p], axis=1).reshape(-1)
            if getattr(self, "debug", False):            # diagnostics: pre-projection (w + z) per round, scaled units
                self.dbg_pre = self.dbg_pre + [a.copy()] if it else [a.copy()]
                self.dbg_ul = ul
            if diss is not None:
                from .lcs import body_slices
                ax_i, ax_v = [], []
                for r_, (k, i) in enumerate(diss["rws"]):
                    _, sp_, sw_, sv_ = body_slices(lcs.pair_b[i])
                    xk = z[xs(k + 1)]
                    rr = np.asarray(lcs.pts[i], float) - x0[sp_]
                    vcp = (xk[sv_] + np.cross(xk[sw_], rr))[:2]
                    sn = np.linalg.norm(vcp)
                    if sn < o.diss_v_min:
                        continue
                    coef = diss["dv"][i] @ (vcp / sn)
                    for j in range(diss["per"]):
                        ax_i.append(diss["idx"][(r_, ls(k).start + 4 * i + j)]); ax_v.append(float(coef[j]) or 1e-12)
                    u_[diss["r0"] + r_] = 0.0
                if ax_i and state["setup"]:
                    Acon.data[np.array(ax_i)] = np.array(ax_v)
                    solver.update(Ax=Acon.data, l=l_, u=u_)
                self.diss_active = int(np.sum(np.isfinite(u_[diss["r0"]:diss["r0"] + len(diss["rws"])])))
            on = (lam_p[:, pidx] > 0).any(axis=1)
            dec_contact.append(float(on.mean()))
            dec_k0.append(bool(on[0]))
            u_delta = np.stack([z[us(k)] for k in range(N)])    # delta_u = (w + z)_u, w_u stays 0 (G_u = 0)
            viol.append(float(np.abs(zc - delta).max()))
            self.viol_by = np.abs(zc - delta).reshape(N, 2, nl).max(axis=(0, 1))   # per lam index (diagnostics)
            if o.admm_tol > 0:
                dual_r = float(np.abs(G * (delta - delta_prev)).max()) if delta_prev is not None else np.inf
                delta_prev = delta.copy()
                self.admm_rounds = it + 1
                if (it + 1 >= o.admm_min_iter and viol[-1] < o.admm_tol
                        and (o.admm_tol_dual <= 0 or dual_r < o.admm_tol_dual)):
                    w = (w + zc - delta) / o.rho_scale
                    G = G * o.rho_scale
                    break
            w = (w + zc - delta) / o.rho_scale
            G = G * o.rho_scale
        # final QP (c3_plus.cc AddAugmentedCost, is_final_solve)
        Gf = G.copy().reshape(N, 2, nl)
        dl = delta.reshape(N, 2, nl)
        fz = final_lam_zero(dl[:, 0], o)
        fmargin = final_margin(dl[:, 0], o, fz)
        for k in range(N):
            for jj, j in enumerate(o.final_idx):
                if fz[k, jj]:
                    Gf[k, 0, j] *= o.final_scaling
                else:
                    Gf[k, 1, j] *= o.final_scaling
        if final_eq is not None and state["setup"]:
            l2, u2 = l_.copy(), u_.copy()
            l2[-1] = u2[-1] = float(final_eq[1])
            solver.update(l=l2, u=u2)
        z = qp(Gf.reshape(-1), delta)
        t = time.perf_counter() - t0
        if z is None:
            ok = False
            z = np.zeros(n)
            for k in range(N + 1):
                z[xs(k)] = x0
        X = np.stack([z[xs(k)] for k in range(N + 1)])
        U = np.stack([z[us(k)] for k in range(N)])
        Lam = np.stack([z[ls(k)] for k in range(N)]) * s
        Eta = np.stack([z[es(k)] for k in range(N)])
        cost = sum((X[k] - xgs[k]) @ Qs[k] @ (X[k] - xgs[k]) + U[k] @ Rs[k] @ U[k] for k in range(N))
        cost += (X[N] - xgs[N]) @ QN @ (X[N] - xgs[N])
        # GetFullSolution with end_on_qp_step = false: x from the final QP, (lam, u) from the last projection delta
        dl = delta.reshape(N, 2, nl)
        lam_full = dl[:, 0] * s
        u_full = u_delta if o.admm_iter > 0 else U
        x_full_N = lcs.A @ X[N - 1] + lcs.B @ u_full[N - 1] + lcs.D @ lam_full[N - 1] + lcs.d
        X_full = np.vstack([X[:N], x_full_N])
        out_extra = {}
        if o.x_from_rollout:
            out_extra = {"X_admm": X, "X_full_admm": X_full, "Lam_admm": Lam}
            X, Lam = lcs_rollout(lcs, x0, U, self.relin)
            X_full, lam_full = lcs_rollout(lcs, x0, u_full, self.relin)
            Eta = np.stack([lcs.E @ X[k] + lcs.F @ Lam[k] + lcs.H @ U[k] + lcs.c for k in range(N)])
            cost = sum((X[k] - xgs[k]) @ Qs[k] @ (X[k] - xgs[k]) + U[k] @ Rs[k] @ U[k] for k in range(N))
            cost += (X[N] - xgs[N]) @ QN @ (X[N] - xgs[N])
            t = time.perf_counter() - t0
        return {**out_extra, "ok": ok, "X": X, "U": U, "Lam": Lam, "Eta": Eta, "cost": float(cost), "viol": viol,
                "warm": (delta.copy(), w.copy()),
                "X_full": X_full, "U_full": u_full, "Lam_full": lam_full,
                "comp": float(np.abs(Lam / s * Eta).max()), "scale": s, "scale_eta": s_e, "time": t,
                "dec_contact": dec_contact, "dec_k0": dec_k0,
                "qp_iters": [it for _, it in self.qp_status], "qp_ms": qp_ms, "admm_rounds": int(o.admm_iter),
                "warm_start": warm is not None, "final_margin": fmargin}


def lcs_rollout(lcs: LCS, x0, U, relin=None):
    """exact LCP rollout of inputs U (N, nu): through the frozen LCS, or re-linearized each step with relin(x) -> LCS
    (quaternions renormalized; lam then from the step's own LCS, same size as long as the contact list size is fixed).
    Returns (X (N+1, nx), Lam (N, n_lam))."""
    X, L = [np.asarray(x0, float).copy()], []
    for k, u in enumerate(U):
        x = X[-1]
        if relin is not None and k > 0:
            lcs = relin(x)
        lam = solve_lcp(lcs.F, lcs.E @ x + lcs.H @ u + lcs.c)
        L.append(lam)
        xn = lcs.A @ x + lcs.B @ u + lcs.D @ lam + lcs.d
        if relin is not None:
            nb = 1 + (len(xn) - 19) // 13
            for b in range(nb):
                q0 = 3 if b == 0 else 19 + 13 * (b - 1)
                xn[q0:q0 + 4] /= np.linalg.norm(xn[q0:q0 + 4])
        X.append(xn)
    return np.stack(X), np.stack(L)


# --------------------------------------------------------------------------------------------- LCP for rollouts
def _lcp_ok(M, q, z, tol=1e-6):
    w = M @ z + q
    sc = 1.0 + np.abs(q).max()
    return bool(np.isfinite(z).all() and w.min() > -tol * sc and np.abs(z * w).max() < tol * sc * (1.0 + np.abs(z).max()))


def solve_lcp(M, q, max_iter=200, tol=1e-12):
    """0 <= z _|_ M z + q >= 0. Lemke with 1e-9 I; if that result fails the residual check (F can be singular,
    cond ~1e18, and Lemke then returns a non-solution), retry with M + 10^k I, k = -8 .. 1, like Drake's
    SolveLcpLemkeRegularized (which dairlib's traj_eval.cc uses). Last resort: projected Gauss-Seidel."""
    n = len(q)
    if n == 0 or (q >= -tol).all():
        return np.zeros(n)
    for reg in [1e-9] + [10.0 ** k for k in range(-8, 2)]:
        z = _lemke(M + reg * np.eye(n), q, max_iter, tol)
        if z is not None and _lcp_ok(M + reg * np.eye(n), q, z):
            return z
    return _pgs(M + 1e-6 * np.eye(n), q)


def _lemke(M, q, max_iter, tol):
    n = len(q)
    T = np.hstack([np.eye(n), -M, -np.ones((n, 1)), q.reshape(-1, 1)]).astype(float)
    basis = np.arange(n)
    z0 = 2 * n

    def pivot(r, e):
        T[r] /= T[r, e]
        col = T[:, e].copy()
        col[r] = 0.0
        T[:] -= np.outer(col, T[r])

    r = int(np.argmin(q))
    pivot(r, z0)
    leaving = basis[r]
    basis[r] = z0
    for _ in range(max_iter):
        entering = leaving + n if leaving < n else leaving - n
        colv = T[:, entering]
        rows = np.where(colv > 1e-12)[0]
        if len(rows) == 0:
            break
        ratios = T[rows, -1] / colv[rows]
        cand = rows[ratios <= ratios.min() + 1e-12]
        zr = cand[basis[cand] == z0]
        r = int(zr[0]) if len(zr) else int(cand[0])
        pivot(r, entering)
        leaving = basis[r]
        basis[r] = entering
        if leaving == z0:
            z = np.zeros(n)
            m = (basis >= n) & (basis < 2 * n)
            z[basis[m] - n] = T[m, -1]
            return np.maximum(z, 0.0)
    return None


def _pgs(M, q):
    n = len(q)
    z = np.zeros(n)
    dg = np.diag(M)
    for _ in range(500):
        for i in range(n):
            z[i] = max(0.0, z[i] - (M[i] @ z + q[i]) / dg[i])
    return z
