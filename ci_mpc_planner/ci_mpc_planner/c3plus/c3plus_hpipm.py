"""C3+ with HPIPM as the QP solver: C3Options.qp_solver = "hpipm" (default "osqp" = c3plus.C3Plus.solve unchanged).

Same algorithm and outputs as C3Plus.solve (scaling incl. scale_fixed / scale_eta, seed_oo, per-type projection weights,
ADMM rounds, G schedule, projection, final-QP weights, GetFullSolution, x_from_rollout, admm_tol); only each round's QP is
solved differently:
  - eta substituted out (exact): stage input v_k = (u_k, lam_k), cost with cross terms; x_0 eliminated (stage 0 has no
    state, b_0 = A x0 + d); u box -> input bounds, tip pos / pin pos / tip vel boxes at knots 1..N-1 -> state bounds.
  - HPIPM (Riccati IPM, pinned binaries: hpipm_lib) in mode "balance" (eq / ineq / comp tol 1e-8, stationarity tol
    max(1e-8, 1e-14 x max |diag Hessian|), mu0 10, 100 iterations); a QP that does not
    converge is solved again in mode "robust", then by OSQP with the configured settings (cold) -> three-stage fallback.
    If all fail: c3.cc SetFallbackSolution as in C3Plus.solve (ok False).
  - The QP structure (dimensions, bounds, workspaces) is built once per process; per C3+ solve only A, B, b change, per QP
    only the stage costs (vectorised over the knots).
Result vs OSQP C3+ (gpu-c3 benchmark, 16k replayed solves): HPIPM finds the exact optimum; OSQP stops at eps 1e-5, so plans
differ by OSQP's tolerance error (pusher path p99 0.045 mm, max 0.074 mm); projection decisions and candidate choices were
identical. docs/HPIPM.md.
Options with an exact HPIPM form (2026-12-10, PDS2 / robot config pinpush_1706):
  - lam_nonneg: lam >= 0 -> lower input bounds on the lam entries of v (upper bound disregarded: HPIPM mask).
  - lam_off_gap: the cut pairs' lam = 0 -> their columns of D and F are zeroed, so those lam entries are decoupled from
    the dynamics and eta (only their own consensus cost is left) and are set to 0 in the solution: the remaining QP is
    exactly the OSQP QP with lam_off fixed at 0, without equal bounds (which stall an IPM).
  - ground_dissipative: table-friction edges >= 0 -> lower input bounds; the per (knot, table pair) dissipation row
    sum_j lam_j (t_j . s_hat) <= 0 -> one HPIPM general constraint per (knot, pair) on v_k, upper bound disregarded until the
    pair is judged after an ADMM round (then ug = 0, coefficients of that round), as in C3Plus.solve.
  SNAP: an interior-point solution is never exactly on a bound (lam ~ 1e-14 where the exact optimum has lam = 0), but
    C3+ reads exact zeros: the final QP puts final_scaling on lam iff the projected delta_lam == 0 (final_idx = pusher
    pair), and the projection keeps max(lam + w, 0). So every lam whose lower bound is active (bound multiplier > slack,
    HPIPM's own active-set signal) is set to exactly 0, as the exact optimum has it. Without this, PDS2 replays put the
    x1000 weight on eta instead of lam in ~half the final QPs (pusher path off by up to 12.7 mm from the exact C3+).
Not supported (raises): face_slab / slab, final_eq, scale_vec.
"""
from __future__ import annotations

import time

import numpy as np

from .c3plus import final_lam_zero, final_margin, lcs_rollout, project, scale_lcs_terms

NU = 3
BOX_X = np.array([0, 1, 2, 7, 8, 9, 10, 11, 12])     # tip pos, pin pos, tip vel (x indices with a box at knots 1..N-1)
TOL = 1e-8                                              # HPIPM tolerances (eq / ineq / comp absolute; stationarity: below)
TOL_STAT_REL = 1e-14                                    # stationarity tolerance = max(TOL, TOL_STAT_REL x max |diag Hessian|)
_QP = {}                                                # (N, nx, nv) -> hpipm_lib.OcpQP, per process
_BOUNDS = {}


def _check(o, slab, final_eq):
    bad = [n for n, v in (("slab / face_slab", slab is not None or o.face_slab), ("final_eq", final_eq is not None),
                          ("scale_vec", o.scale_vec is not None)) if v]
    if bad:
        raise NotImplementedError(f"qp_solver hpipm does not support {', '.join(bad)} (use qp_solver osqp)")


def _ocp(N, nx, nv, lam_box=False, ng=0):
    """the cached structure; lam_box: input bounds on every lam entry too (enforced per entry by the lbu mask); ng general
    constraints per stage (ground_dissipative rows)."""
    key = (N, nx, nv, lam_box, ng)
    if key not in _QP:
        from .hpipm_lib import OcpQP
        _QP[key] = OcpQP(N, nx, nv, idxbu=np.arange(nv if lam_box else NU), idxbx=BOX_X, tol=TOL, ng=ng)
    return _QP[key]


def _lam_options(o, lcs, nl):
    """(lam lower-bound mask (nl,), off mask (nl,), dissipation data or None) as C3Plus.solve builds them."""
    lo = np.zeros(nl, bool)
    off = np.zeros(nl, bool)
    if o.lam_nonneg or o.lam_off_gap > 0:
        if o.lam_off_gap > 0 and getattr(lcs, "phi", None) is not None and len(lcs.phi) > 0:
            per = nl // len(lcs.phi)
            kinds = getattr(lcs, "kinds", None) or [""] * len(lcs.phi)
            nbr = np.array([k_ in ("oo", "obs") for k_ in kinds])
            off = np.repeat((np.asarray(lcs.phi) > o.lam_off_gap) & nbr, per)[:nl]
        if o.lam_nonneg:
            lo[:] = True
    diss = None
    if (o.ground_dissipative and getattr(lcs, "kinds", None) and getattr(lcs, "pair_b", None)
            and getattr(lcs, "pts", None) is not None):
        per_ = nl // len(lcs.kinds)
        gpairs = [i for i, k_ in enumerate(lcs.kinds) if k_ == "ground" and lcs.pair_b[i] is not None]
        if gpairs:
            for i in gpairs:                      # (1) every table-friction edge >= 0
                lo[[4 * i + j for j in range(per_)]] = True
            dv = {}                               # (2) friction direction of each edge (C3Plus.solve)
            for i in gpairs:
                nrm = np.asarray(lcs.normals[i], float)
                t1 = np.cross(nrm, [0, 0, 1.0])
                t1 = np.array([1.0, 0, 0]) if np.linalg.norm(t1) < 1e-6 else t1 / np.linalg.norm(t1)
                t2 = np.cross(nrm, t1)
                dv[i] = np.array([t1[:2], -t1[:2], t2[:2], -t2[:2]])[:per_]
            diss = dict(gpairs=gpairs, dv=dv, per=per_)
    return lo, off, diss


class _OSQPForm:
    """the QP in c3plus.py's OSQP form (z = (x, u, lam, eta) + equality rows + box rows), built lazily for the fallback."""

    def __init__(self, M, x0, Qs, Rs, QN, xgs, o, lam_lo=None):
        import scipy.sparse as sp
        N, nx, nl = o.N, M["A"].shape[0], M["D"].shape[1]
        nb = NU + 2 * nl
        nX = (N + 1) * nx
        n = nX + N * nb
        self.dims = (N, nx, nl, nb, nX, n)
        xs = lambda k: slice(k * nx, (k + 1) * nx)                       # noqa: E731
        us = lambda k: slice(nX + k * nb, nX + k * nb + NU)             # noqa: E731
        ls = lambda k: slice(nX + k * nb + NU, nX + k * nb + NU + nl)    # noqa: E731
        es = lambda k: slice(nX + k * nb + NU + nl, nX + (k + 1) * nb)   # noqa: E731
        self.sl = (xs, us, ls, es)
        blocks = [Qs[k] for k in range(N)] + [QN]
        for k in range(N):
            blocks += [Rs[k], sp.csc_matrix((2 * nl, 2 * nl))]
        self.P0 = sp.block_diag(blocks, format="csc") * 2.0
        self.q0 = np.zeros(n)
        for k in range(N + 1):
            self.q0[xs(k)] = -2.0 * (QN if k == N else Qs[k]) @ xgs[k]
        self.cons = np.concatenate([np.r_[np.arange(ls(k).start, ls(k).stop), np.arange(es(k).start, es(k).stop)]
                                    for k in range(N)])
        Ad = np.zeros((nx + N * (nx + nl), n))
        Ad[0:nx, xs(0)] = np.eye(nx)
        lo = [x0]
        for k in range(N):
            r0 = nx + k * (nx + nl)
            blk = Ad[r0:r0 + nx]
            blk[:, xs(k + 1)] = np.eye(nx)
            blk[:, xs(k)] = -M["A"]
            blk[:, us(k)] = -M["B"]
            blk[:, ls(k)] = -M["D"]
            blk = Ad[r0 + nx:r0 + nx + nl]
            blk[:, es(k)] = np.eye(nl)
            blk[:, xs(k)] = -M["E"]
            blk[:, ls(k)] = -M["F"]
            blk[:, us(k)] = -M["H"]
            lo += [M["d"], M["c"]]
        bl, bh = np.full(n, -np.inf), np.full(n, np.inf)
        for k in range(N):
            bl[us(k)] = [-o.u_xy_max, -o.u_xy_max, -o.u_z_max]
            bh[us(k)] = [o.u_xy_max, o.u_xy_max, o.u_z_max]
            if lam_lo is not None:
                bl[ls(k).start + np.flatnonzero(lam_lo)] = 0.0
        for k in range(1, N):
            st = xs(k).start
            bl[st + 10:st + 13], bh[st + 10:st + 13] = -o.ee_v_max, o.ee_v_max
            bl[st:st + 3], bh[st:st + 3] = o.ws_lo, o.ws_hi
            bl[st + 7:st + 10], bh[st + 7:st + 10] = o.ws_lo, o.ws_hi
        bsel = np.where(np.isfinite(bl) | np.isfinite(bh))[0]
        self.A = sp.vstack([sp.csc_matrix(Ad), sp.csc_matrix((np.ones(len(bsel)), (np.arange(len(bsel)), bsel)),
                                                             shape=(len(bsel), n))], format="csc")
        eq = np.concatenate(lo)
        self.l, self.u = np.r_[eq, bl[bsel]], np.r_[eq, bh[bsel]]
        self.settings = dict(o.osqp)

    def solve(self, Gv, target, gen=None):
        """gen = (Dg (N, ng, NU + nl), active (N, ng)): the enforced dissipation rows Dg[k, r] v_k <= 0."""
        import osqp
        import scipy.sparse as sp
        N, nx, nl, nb, nX, n = self.dims
        Acon, lo_, hi_ = self.A, self.l, self.u
        if gen is not None and gen[1].any():
            us_ = self.sl[1]
            rr, cc, vv = [], [], []
            for r_, (k, g) in enumerate(zip(*np.nonzero(gen[1]))):
                row = gen[0][k, g]
                for j in np.flatnonzero(row):
                    rr.append(r_); cc.append(us_(k).start + j); vv.append(row[j])   # u and lam are contiguous in z
            m = int(gen[1].sum())
            Acon = sp.vstack([Acon, sp.csc_matrix((vv, (rr, cc)), shape=(m, n))], format="csc")
            lo_, hi_ = np.r_[lo_, np.full(m, -np.inf)], np.r_[hi_, np.zeros(m)]
        Pd = np.zeros(n)
        Pd[self.cons] = 2.0 * Gv
        Pm = sp.triu((self.P0 + sp.diags(Pd + 1e-12)).tocsc(), format="csc")
        q = self.q0.copy()
        q[self.cons] += -2.0 * Gv * target
        s = osqp.OSQP()
        s.setup(Pm, q, Acon, lo_, hi_, verbose=False, **self.settings)
        res = s.solve(raise_error=False)
        st, it = int(res.info.status_val), int(res.info.iter)
        if res.x is None or not np.all(np.isfinite(res.x)) or st not in (1, 2):
            return None, st, it
        z = res.x
        xs, us, ls, es = self.sl
        return (np.stack([z[xs(k)] for k in range(N + 1)]), np.stack([z[us(k)] for k in range(N)]),
                np.stack([z[ls(k)] for k in range(N)]), np.stack([z[es(k)] for k in range(N)])), st, it


def solve_hpipm(self, lcs, x0, Q, R, QN, xg, slab=None, warm=None, final_eq=None):
    """drop-in for C3Plus.solve (self = the C3Plus instance); same return dict and attributes (qp_status, viol_by,
    admm_rounds, dbg_pre / dbg_ul with self.debug) + "qp_solver_used" per QP ("hpipm", "hpipm_robust", "osqp", "fail")."""
    t0 = time.perf_counter()
    o = self.o
    _check(o, slab, final_eq)
    N, nx = o.N, lcs.A.shape[0]
    nl = lcs.D.shape[1]
    A, B, D, d, E, F, H, c = (lcs.A, lcs.B, lcs.D, lcs.d, lcs.E, lcs.F, lcs.H, lcs.c)
    s, s_eta = 1.0, None
    if o.scale_lcs:
        s = np.linalg.norm(A) / np.linalg.norm(D)
        if getattr(o, "scale_fixed", 0.0) > 0:
            s = o.scale_fixed
        if getattr(o, "scale_eta", 0.0) > 0:
            s_eta = float(o.scale_eta)
            D, E, F, c, H = scale_lcs_terms(D, E, F, H, c, s, s_eta)
        else:
            D, E, c, H = D * s, E / s, c / s, H / s
    elif getattr(o, "scale_eta", 0.0) > 0:
        raise ValueError("scale_eta needs scale_lcs")
    s_e = s if s_eta is None else s_eta
    nv = NU + nl
    Qs = np.asarray(Q) if np.ndim(Q) == 3 else np.repeat(np.asarray(Q)[None], N, 0)
    Rs = np.asarray(R) if np.ndim(R) == 3 else np.repeat(np.asarray(R)[None], N, 0)
    xg = np.asarray(xg)
    xgs = xg if xg.ndim == 2 else np.tile(xg, (N + 1, 1))

    # ---- constant per C3+ solve: dynamics, bounds, the eta map
    lam_lo, off, diss = _lam_options(o, lcs, nl)
    lam_box = bool(lam_lo.any())
    ng = len(diss["gpairs"]) if diss is not None else 0
    if off.any():                                         # lam_off_gap: decouple the cut lam entries (= 0 in the QP)
        D, F = D.copy(), F.copy()
        D[:, off] = 0.0
        F[:, off] = 0.0
    qp = _ocp(N, nx, nv, lam_box, ng)
    BD = np.hstack([B, D])
    qp.set("B", 0, BD)
    qp.set("b", 0, A @ x0 + d)
    for k in range(1, N):
        qp.set("A", k, A)
        qp.set("B", k, BD)
        qp.set("b", k, d)
    bkey = (N, tuple(o.ws_lo), tuple(o.ws_hi), o.ee_v_max, o.u_xy_max, o.u_z_max, lam_lo.tobytes())
    skey = (N, nx, nv, lam_box, ng)
    if _BOUNDS.get(skey) != bkey:
        lb = np.r_[o.ws_lo, o.ws_lo, -np.full(3, o.ee_v_max)]
        ub = np.r_[o.ws_hi, o.ws_hi, np.full(3, o.ee_v_max)]
        for k in range(1, N):
            qp.set("lbx", k, lb)
            qp.set("ubx", k, ub)
        lbu = np.array([-o.u_xy_max, -o.u_xy_max, -o.u_z_max])
        ubu = np.array([o.u_xy_max, o.u_xy_max, o.u_z_max])
        if lam_box:                                       # lam >= 0 where lam_lo, no upper bound (masks)
            lbu, ubu = np.r_[lbu, np.zeros(nl)], np.r_[ubu, np.zeros(nl)]
            lbm, ubm = np.r_[np.ones(NU), lam_lo.astype(float)], np.r_[np.ones(NU), np.zeros(nl)]
        for k in range(N):
            qp.set("lbu", k, lbu)
            qp.set("ubu", k, ubu)
            if lam_box:
                qp.set("lbu_mask", k, lbm)
                qp.set("ubu_mask", k, ubm)
        _BOUNDS[skey] = bkey
    Dg = act = None
    if ng:                                                # dissipation rows: all disregarded at the start of a solve
        Dg = np.zeros((N, ng, nv))
        act = np.zeros((N, ng), bool)
        for k in range(N):
            qp.set("D", k, Dg[k])
            qp.set("ug_mask", k, np.zeros(ng))
    Nv = np.hstack([H, F])                                # eta_k = E x_k + Nv v_k + c
    Hx2 = 2.0 * Qs                                        # (N, nx, nx)
    qx0 = -2.0 * np.einsum("kab,kb->ka", Qs, xgs[:N])
    QN2, qN = 2.0 * QN, -2.0 * QN @ xgs[N]
    qp.set("Q", N, QN2)
    qp.set("q", N, qN)
    osqp_form = None
    self.qp_status = []
    qp_ms, used = [], []

    def qp_solve(Gv, target):
        """one C3 QP: G weights / targets (N, 2, nl) flattened as in c3plus -> (X, U, Lam, Eta) scaled units, or None."""
        nonlocal osqp_form
        tq = time.perf_counter()
        G = Gv.reshape(N, 2, nl)
        T = target.reshape(N, 2, nl)
        gl, ge = G[:, 0], G[:, 1]
        ce = c[None, :] - T[:, 1]                                       # (N, nl)
        geN = ge[:, :, None] * Nv[None]                                 # (N, nl, nv)
        geE = ge[:, :, None] * E[None]                                  # (N, nl, nx)
        Hvv = 2.0 * np.matmul(Nv.T[None], geN)                          # (N, nv, nv)
        Hvv[:, :NU, :NU] += 2.0 * Rs
        Hvv[:, NU:, NU:] += 2.0 * np.einsum("ki,ij->kij", gl, np.eye(nl))
        if off.any():                                   # decoupled entries (set to 0 below): keep them strictly convex
            io = NU + np.flatnonzero(off)
            Hvv[:, io, io] += 1.0
        S = 2.0 * np.matmul(Nv.T[None], geE)                            # (N, nv, nx)
        Hxx = Hx2 + 2.0 * np.matmul(E.T[None], geE)
        r = 2.0 * np.einsum("ia,ki->ka", Nv, ge * ce)
        r[:, NU:] += -2.0 * gl * T[:, 0]
        q = qx0 + 2.0 * np.einsum("ia,ki->ka", E, ge * ce)
        # stationarity tolerance relative to the QP's Hessian scale: the final QP (final_scaling 1000 x rho_scale^rounds) has
        # Hessian diagonals up to ~4e9; there the residual stalls at ~1e-16 x that (FP64 floor, eq / ineq / comp at 1e-14) and an
        # absolute 1e-8 is unreachable (s 0.043: 20 % of final QPs fell through to cold OSQP). Converged QPs reach <= 2e-14 x h.
        h = max(float(np.abs(np.diagonal(Hvv, axis1=1, axis2=2)).max()), float(np.abs(np.diagonal(Hxx, axis1=1, axis2=2)).max()),
                float(np.abs(np.diag(QN2)).max()))
        qp.set_tol_stat(max(TOL, TOL_STAT_REL * h))
        qp.set("R", 0, Hvv[0])
        qp.set("r", 0, r[0] + S[0] @ x0)                               # x_0 fixed: cross term -> linear in v_0
        for k in range(1, N):
            qp.set("R", k, Hvv[k])
            qp.set("S", k, S[k])
            qp.set("Q", k, Hxx[k])
            qp.set("r", k, r[k])
            qp.set("q", k, q[k])
        out = None
        it_sum = 0
        for mode in ("balance", "robust"):
            st, it = qp.solve(mode)
            it_sum += it
            if st == 0:
                X1, V = qp.solution()
                if np.all(np.isfinite(X1)) and np.all(np.isfinite(V)):
                    X = np.vstack([x0, X1])
                    U, Lam = V[:, :NU], V[:, NU:].copy()
                    Lam[:, off] = 0.0
                    if lam_box:                         # lam at an active lower bound -> exactly 0 (see SNAP above)
                        ML = qp.lam_lbu()[:, NU:]
                        Lam[(ML > Lam) & lam_lo[None, :]] = 0.0
                    Eta = np.einsum("ij,kj->ki", E, X[:N]) + np.einsum("ij,kj->ki", F, Lam) \
                        + np.einsum("ij,kj->ki", H, U) + c
                    out = (X, U, Lam, Eta)
                    used.append("hpipm" if mode == "balance" else "hpipm_robust")
                    self.qp_status.append((1, it_sum))
                    break
        if out is None:
            if osqp_form is None:
                osqp_form = _OSQPForm(dict(A=A, B=B, D=D, d=d, E=E, F=F, H=H, c=c), x0, list(Qs), list(Rs), QN, xgs, o,
                                      lam_lo=lam_lo if lam_box else None)
            out, st, it = osqp_form.solve(Gv, target, gen=(Dg, act) if ng else None)
            if out is not None:
                out[2][:, off] = 0.0
            used.append("osqp" if out is not None else "fail")
            self.qp_status.append((st, it_sum + it))
        qp_ms.append((time.perf_counter() - tq) * 1e3)
        return out

    # ---- ADMM (c3plus.C3Plus.solve)
    ul = np.full(nl, o.u_lam)
    kinds = getattr(lcs, "kinds", None)
    if o.u_lam_oo > 0 and kinds:
        per = nl // len(kinds)
        ul[np.repeat(np.array([k_ in ("oo", "obs") for k_ in kinds]), per)[:nl]] = o.u_lam_oo
    if o.u_lam_ground > 0 and kinds:
        per = nl // len(kinds)
        ul[np.repeat(np.array([k_ == "ground" for k_ in kinds]), per)[:nl]] = o.u_lam_ground
    if s_eta is not None and getattr(o, "scale_eta_comp", False):
        ul = ul * (s / s_eta) ** 2
    if o.u_lam_mode == "F":
        ul = o.u_lam_kappa * o.u_eta * np.maximum(np.abs(np.diag(F)), 1e-9) ** 2
    nc = N * 2 * nl
    delta, w = np.zeros(nc), np.zeros(nc)
    if warm is not None and len(warm[0]) == nc:
        delta, w = np.array(warm[0], float), np.array(warm[1], float)
    elif o.seed_oo and kinds:
        eta0 = E @ x0 + c
        per_ = nl // len(kinds)
        sel = np.repeat(np.array([k_ in ("oo", "obs") for k_ in kinds]), per_)[:nl]
        dl0 = delta.reshape(N, 2, nl)
        dl0[:, 1, :] = np.where((eta0 > 0) & sel, eta0, 0.0)[None, :]
        delta = dl0.reshape(-1)
    G = np.tile(np.r_[np.full(nl, o.g_lam), np.full(nl, o.g_eta)], N)
    fallback = (np.tile(x0, (N + 1, 1)), np.zeros((N, NU)), np.zeros((N, nl)), np.zeros((N, nl)))
    viol, dec_contact, dec_k0 = [], [], []
    pidx = list(o.final_idx)
    ok = True
    delta_prev = None
    u_delta = None
    self.admm_rounds = o.admm_iter
    for it in range(o.admm_iter):
        r_ = qp_solve(G, delta - w)
        if r_ is None:
            ok = False
            r_ = fallback
        X, U, Lam, Eta = r_
        zc = np.stack([Lam, Eta], 1).reshape(-1)
        a = (w + zc).reshape(N, 2, nl)
        lam_p, eta_p = project(a[:, 0], a[:, 1], ul, o.u_eta)
        delta = np.stack([lam_p, eta_p], axis=1).reshape(-1)
        if getattr(self, "debug", False):
            self.dbg_pre = self.dbg_pre + [a.copy()] if it else [a.copy()]
            self.dbg_ul = ul
        if ng:                                             # judge each (knot, table pair) on this round's plan
            from .lcs import body_slices
            chg = set()
            for k in range(N):
                xk = X[k + 1]
                for g, i in enumerate(diss["gpairs"]):
                    _, sp_, sw_, sv_ = body_slices(lcs.pair_b[i])
                    rr = np.asarray(lcs.pts[i], float) - x0[sp_]
                    vcp = (xk[sv_] + np.cross(xk[sw_], rr))[:2]
                    sn = np.linalg.norm(vcp)
                    if sn < o.diss_v_min:
                        continue
                    coef = diss["dv"][i] @ (vcp / sn)
                    for j in range(diss["per"]):
                        Dg[k, g, NU + 4 * i + j] = float(coef[j]) or 1e-12
                    act[k, g] = True
                    chg.add(k)
            for k in chg:
                qp.set("D", k, Dg[k])
                qp.set("ug_mask", k, act[k].astype(float))
            self.diss_active = int(act.sum())
        on = (lam_p[:, pidx] > 0).any(axis=1)
        dec_contact.append(float(on.mean()))
        dec_k0.append(bool(on[0]))
        u_delta = U.copy()
        viol.append(float(np.abs(zc - delta).max()))
        self.viol_by = np.abs(zc - delta).reshape(N, 2, nl).max(axis=(0, 1))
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
    r_ = qp_solve(Gf.reshape(-1), delta)
    if r_ is None:
        ok = False
        r_ = fallback
    X, U, Lam, Eta = r_
    Lam = Lam * s
    t = time.perf_counter() - t0
    cost = sum((X[k] - xgs[k]) @ Qs[k] @ (X[k] - xgs[k]) + U[k] @ Rs[k] @ U[k] for k in range(N))
    cost += (X[N] - xgs[N]) @ QN @ (X[N] - xgs[N])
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
            "qp_iters": [it_ for _, it_ in self.qp_status], "qp_ms": qp_ms, "admm_rounds": int(o.admm_iter),
            "warm_start": warm is not None, "qp_solver_used": used, "final_margin": fmargin}
