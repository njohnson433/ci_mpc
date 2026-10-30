"""LCS / C3 sandbox: a finger pushes a cube along a table (learning tool, docs/lcs_sandbox_plan.md).

LCS in the C3 / dairlib form, rebuilt at every solve about the current state x0:
    x_{k+1} = A x_k + B u_k + D lam_k + d
    0 <= lam_k  _|_  eta_k = E x_k + F lam_k + H u_k + c  >= 0
Velocity-level time stepping (Anitescu / Stewart-Trinkle), semi-implicit Euler, lam = contact forces [N],
state x = [q, v]:
    v+ = v + dt M^-1 (f0 - Bd v + Bq u + J^T lam),    q+ = q + dt v+
Rows of (lam, eta) per contact i (labels "<contact>.<kind>"):
    n    lam_n  _|_  (phi_i + Jn_i (q - q0)) / dt + Jn_i v+ + soft lam_n   gap at the next step / dt [m/s]
    t+   lam_t+ _|_  gam_i + Jt_i v+                                       Stewart-Trinkle: gam = slip speed
    t-   lam_t- _|_  gam_i - Jt_i v+
    gam  gam_i  _|_  mu lam_n - lam_t+ - lam_t-                             a contact with a fixed normal load
                                                                           N0 (no Jn) uses mu N0 (in c)
Models: Push1D (finger and cube in x only; contacts finger-face (normal) and cube-table (friction, load m g)).

Plant: an independent implementation of the same time stepping in impulse units (its own LCP assembly from the
contact list), solved with Lemke, Anitescu convex QP as fallback. Model and plant take separate Params.

C3 (general, any LCS): C3+ ADMM as ci_mpc_planner/c3.py (OSQP QP, closed-form projection per (lam, eta) pair,
scaled dual with rescale, rho schedule), the projection weighted lam : eta = 1 : w_eta.
"""
from dataclasses import dataclass, field, replace
import time

import numpy as np
import osqp
import scipy.sparse as sp


# ----------------------------------------------------------------------------------------------------------- params
@dataclass
class Params:
    dt: float = 0.02         # [s]
    w: float = 0.05          # cube edge [m]
    m_cube: float = 0.2      # [kg]
    m_finger: float = 0.5    # effective finger mass [kg]
    g: float = 9.81
    mu_table: float = 0.4
    mu_finger: float = 0.5   # unused in 1D (no tangential direction at the face)
    soft: float = 0.0        # contact softness: diagonal of F on the normal rows [(m/s)/N]
    b_cube: float = 0.0      # viscous damping [N s/m]
    b_finger: float = 2.0


@dataclass
class Contact:
    name: str
    phi: float = 0.0               # gap [m]
    Jn: np.ndarray = None          # (nq,) gap rate per generalized velocity; None: fixed normal load
    Jt: np.ndarray = None          # (nq,) slip rate; None: frictionless
    mu: float = 0.0
    load: float = 0.0              # fixed normal force [N] when Jn is None
    point: np.ndarray = None       # world point (x, z) for drawing
    normal: np.ndarray = None      # world direction of the force on the cube (x, z) for drawing
    tangent: np.ndarray = None


# ----------------------------------------------------------------------------------------------------------- models
class Push1D:
    """Finger and cube on a line. q = [x_c, x_f] (cube centre, finger point), u = finger force [N]."""
    name = "1D"
    nq, nu = 2, 1
    x_labels = ["x_c", "x_f", "v_c", "v_f"]
    u_labels = ["u_f"]

    def mass(self, p):
        return np.diag([p.m_cube, p.m_finger])

    def forces(self, p):
        """(f0, Bd, Bq): constant generalized force, damping matrix, input map."""
        return np.zeros(2), np.diag([p.b_cube, p.b_finger]), np.array([[0.0], [1.0]])

    def contacts(self, q, p):
        xc, xf = q
        return [
            Contact("finger", phi=xc - p.w / 2 - xf, Jn=np.array([1.0, -1.0]),
                    point=np.array([xc - p.w / 2, p.w / 2]), normal=np.array([1.0, 0.0])),
            Contact("table", Jt=np.array([1.0, 0.0]), mu=p.mu_table, load=p.m_cube * p.g,
                    point=np.array([xc, 0.0]), normal=np.array([0.0, 1.0]), tangent=np.array([1.0, 0.0])),
        ]

    def x0(self, p, gap=0.02):
        return np.array([0.0, -p.w / 2 - gap, 0.0, 0.0])

    def cube_pose(self, x):
        """(x_c, z_c, theta) for drawing."""
        return x[0], None, 0.0

    def finger_xz(self, x, p):
        return x[1], p.w / 2

    def cost(self, cc, p):
        """Quadratic cost: Q, Qf, x_goal, R, linear residual terms [(a, b, weight)] for weight (a.x - b)^2."""
        Q = np.diag([cc.q_x, 0.0, cc.q_v, cc.q_vf])
        xg = np.array([cc.goal, 0.0, 0.0, 0.0])
        lin = [(np.array([1.0, -1.0, 0.0, 0.0]), p.w / 2, cc.q_gap)] if cc.q_gap > 0 else []
        return Q, Q * cc.qf_scale, xg, np.diag([cc.r] * self.nu), lin


MODELS = {"1D": Push1D}


# ----------------------------------------------------------------------------------------------------------- LCS
@dataclass
class LCS:
    A: np.ndarray
    B: np.ndarray
    D: np.ndarray
    d: np.ndarray
    E: np.ndarray
    F: np.ndarray
    H: np.ndarray
    c: np.ndarray
    x_labels: list
    u_labels: list
    lam_labels: list               # "<contact>.<kind>", kind in n, t+, t-, gam
    eta_labels: list
    contact_idx: dict              # contact name -> list of lam / eta indices
    contacts: list                 # Contact objects at x0
    x0: np.ndarray = None


ETA_NAME = {"n": "gap", "t+": "slip+", "t-": "slip-", "gam": "cone"}


def lam_layout(contacts):
    """[(contact index, kind)] in lam order: n (if Jn), then t+, t-, gam (if Jt)."""
    lay = []
    for i, ct in enumerate(contacts):
        if ct.Jn is not None:
            lay.append((i, "n"))
        if ct.Jt is not None:
            lay += [(i, "t+"), (i, "t-"), (i, "gam")]
    return lay


def build_lcs(model, x, p):
    """LCS (A, B, D, d, E, F, H, c) of `model` linearized at x with params p, plus the row / column map."""
    nq = model.nq
    q, v = x[:nq], x[nq:]
    dt = p.dt
    Minv = np.linalg.inv(model.mass(p))
    f0, Bd, Bq = model.forces(p)
    cts = model.contacts(q, p)
    lay = lam_layout(cts)
    nl = len(lay)
    J = np.zeros((nq, nl))  # generalized force per unit lam
    for j, (i, kind) in enumerate(lay):
        if kind == "n":
            J[:, j] = cts[i].Jn
        elif kind == "t+":
            J[:, j] = cts[i].Jt
        elif kind == "t-":
            J[:, j] = -cts[i].Jt
    I = np.eye(nq)
    Av = I - dt * Minv @ Bd
    Bv = dt * Minv @ Bq
    Dv = dt * Minv @ J
    dv = dt * Minv @ f0
    Z = np.zeros((nq, nq))
    A = np.block([[I, dt * Av], [Z, Av]])
    B = np.vstack([dt * Bv, Bv])
    D = np.vstack([dt * Dv, Dv])
    d = np.concatenate([dt * dv, dv])
    E = np.zeros((nl, 2 * nq))
    F = np.zeros((nl, nl))
    H = np.zeros((nl, model.nu))
    c = np.zeros(nl)
    col = {(i, kind): j for j, (i, kind) in enumerate(lay)}
    for j, (i, kind) in enumerate(lay):
        ct = cts[i]
        if kind == "n":
            E[j] = np.concatenate([ct.Jn / dt, ct.Jn @ Av])
            F[j] = ct.Jn @ Dv
            F[j, j] += p.soft
            H[j] = ct.Jn @ Bv
            c[j] = (ct.phi - ct.Jn @ q) / dt + ct.Jn @ dv
        elif kind in ("t+", "t-"):
            s = 1.0 if kind == "t+" else -1.0
            E[j] = np.concatenate([np.zeros(nq), s * ct.Jt @ Av])
            F[j] = s * ct.Jt @ Dv
            F[j, col[(i, "gam")]] += 1.0
            H[j] = s * ct.Jt @ Bv
            c[j] = s * ct.Jt @ dv
        else:  # gam: friction cone
            F[j, col[(i, "t+")]] = -1.0
            F[j, col[(i, "t-")]] = -1.0
            if ct.Jn is not None:
                F[j, col[(i, "n")]] = ct.mu
            else:
                c[j] = ct.mu * ct.load
    lam_labels = [f"{cts[i].name}.{kind}" for i, kind in lay]
    eta_labels = [f"{cts[i].name}.{ETA_NAME[kind]}" for i, kind in lay]
    cidx = {}
    for j, (i, _) in enumerate(lay):
        cidx.setdefault(cts[i].name, []).append(j)
    return LCS(A, B, D, d, E, F, H, c, list(model.x_labels), list(model.u_labels), lam_labels, eta_labels, cidx,
               cts, x.copy())


# ----------------------------------------------------------------------------------------------------------- LCP
def lemke(M, q, max_iter=500, tol=1e-12):
    """Solve 0 <= z _|_ M z + q >= 0 by Lemke's complementary pivoting (covering vector e).
    Returns (z, ok)."""
    n = len(q)
    if n == 0 or (q >= -tol).all():
        return np.zeros(n), True
    T = np.hstack([np.eye(n), -M, -np.ones((n, 1)), q.reshape(-1, 1)]).astype(float)
    basis = list(range(n))       # basic variable per row: 0..n-1 = w, n..2n-1 = z, 2n = z0
    z0 = 2 * n

    def pivot(r, e):
        T[r] /= T[r, e]
        for i in range(n):
            if i != r:
                T[i] -= T[i, e] * T[r]

    r = int(np.argmin(q))
    pivot(r, z0)
    leaving, basis[r] = basis[r], z0
    for _ in range(max_iter):
        entering = leaving + n if leaving < n else leaving - n
        colv = T[:, entering]
        rows = np.where(colv > tol)[0]
        if len(rows) == 0:
            return np.zeros(n), False  # ray termination
        ratios = T[rows, -1] / colv[rows]
        rmin = ratios.min()
        cand = rows[ratios <= rmin + 1e-12]
        zr = [i for i in cand if basis[i] == z0]
        r = int(zr[0]) if zr else int(cand[0])
        pivot(r, entering)
        leaving, basis[r] = basis[r], entering
        if leaving == z0:
            z = np.zeros(n)
            for i, b in enumerate(basis):
                if n <= b < 2 * n:
                    z[b - n] = T[i, -1]
            return z, True
    return np.zeros(n), False


def lcp_residual(M, q, z):
    w = M @ z + q
    return max(np.abs(np.minimum(z, 0)).max(initial=0), np.abs(np.minimum(w, 0)).max(initial=0),
               np.abs(z * w).max(initial=0))


# ----------------------------------------------------------------------------------------------------------- plant
class Plant:
    """Truth simulator: same time stepping as the LCS, assembled independently in impulse units p = dt lam."""

    def __init__(self, model, params, substeps=1):
        self.model, self.p, self.substeps = model, params, substeps
        self.n_fallback = 0

    def _step(self, x, u, p):
        mdl, nq, dt = self.model, self.model.nq, p.dt
        q, v = x[:nq], x[nq:]
        M = mdl.mass(p)
        Minv = np.linalg.inv(M)
        f0, Bd, Bq = mdl.forces(p)
        vstar = v + dt * Minv @ (f0 - Bd @ v + Bq @ np.atleast_1d(u))  # explicit damping (same as the LCS)
        cts = mdl.contacts(q, p)
        lay = lam_layout(cts)
        nl = len(lay)
        G = np.zeros((nq, nl))
        for j, (i, kind) in enumerate(lay):
            G[:, j] = {"n": cts[i].Jn, "t+": cts[i].Jt, "t-": -cts[i].Jt if cts[i].Jt is not None else None,
                       "gam": np.zeros(nq)}[kind]
        # rows: W = Rm (vstar + Minv G pimp) + r (+ coupling), in impulse units
        Rm = np.zeros((nl, nq))
        Mlcp = np.zeros((nl, nl))
        r = np.zeros(nl)
        idx = {(i, k): j for j, (i, k) in enumerate(lay)}
        for j, (i, kind) in enumerate(lay):
            ct = cts[i]
            if kind == "n":
                Rm[j] = ct.Jn
                r[j] = ct.phi / dt
                Mlcp[j, j] += p.soft / dt
            elif kind in ("t+", "t-"):
                s = 1.0 if kind == "t+" else -1.0
                Rm[j] = s * ct.Jt
                Mlcp[j, idx[(i, "gam")]] += 1.0
            else:
                Mlcp[j, idx[(i, "t+")]] -= 1.0
                Mlcp[j, idx[(i, "t-")]] -= 1.0
                if ct.Jn is not None:
                    Mlcp[j, idx[(i, "n")]] += ct.mu
                else:
                    r[j] = ct.mu * ct.load * dt
        Mlcp += Rm @ Minv @ G
        qlcp = Rm @ vstar + r
        pimp, ok = lemke(Mlcp, qlcp)
        if not ok or lcp_residual(Mlcp, qlcp, pimp) > 1e-7:
            pimp = self._anitescu(cts, lay, Minv, vstar, dt)
            self.n_fallback += 1
            ok = False
        vplus = vstar + Minv @ G @ pimp
        qplus = q + dt * vplus
        return np.concatenate([qplus, vplus]), pimp / dt, ok

    def _anitescu(self, cts, lay, Minv, vstar, dt):
        """Convex fallback: impulses on the friction-pyramid generators Jn +- mu Jt (Anitescu), box friction for
        fixed-load contacts; minimizes 1/2 b^T Gm^T Minv Gm b + b^T (Gm^T vstar + r). Mapped back to lam layout."""
        gens, r, lo, hi, owner = [], [], [], [], []
        for i, ct in enumerate(cts):
            if ct.Jn is not None:
                dirs = [ct.Jn] if ct.Jt is None else [ct.Jn + ct.mu * ct.Jt, ct.Jn - ct.mu * ct.Jt]
                for k, g in enumerate(dirs):
                    gens.append(g); r.append(ct.phi / dt); lo.append(0.0); hi.append(np.inf); owner.append((i, k))
            elif ct.Jt is not None:
                gens.append(ct.Jt); r.append(0.0)
                lim = ct.mu * ct.load * dt
                lo.append(-lim); hi.append(lim); owner.append((i, "box"))
        Gm = np.array(gens).T
        P = Gm.T @ Minv @ Gm + 1e-12 * np.eye(len(gens))
        qv = Gm.T @ vstar + np.array(r)
        s = osqp.OSQP()
        s.setup(sp.csc_matrix(np.triu(P)), qv, sp.eye(len(gens), format="csc"), np.array(lo), np.array(hi),
                verbose=False, eps_abs=1e-10, eps_rel=1e-10, polishing=False, max_iter=20000)
        b = s.solve(raise_error=False).x
        b = np.zeros(len(gens)) if b is None else b
        pimp = np.zeros(len(lay))
        idx = {(i, k): j for j, (i, k) in enumerate(lay)}
        vplus = vstar + Minv @ Gm @ b
        for bj, (i, k) in zip(b, owner):
            ct = cts[i]
            if k == "box":
                pimp[idx[(i, "t+")]] += max(bj, 0.0)
                pimp[idx[(i, "t-")]] += max(-bj, 0.0)
            else:
                pimp[idx[(i, "n")]] += bj
                if ct.Jt is not None:
                    pimp[idx[(i, "t+" if k == 0 else "t-")]] += ct.mu * bj
        for i, ct in enumerate(cts):
            if ct.Jt is not None:
                pimp[idx[(i, "gam")]] = abs(ct.Jt @ vplus) * dt
        return pimp

    def step(self, x, u):
        """Advance one control period (p.dt) with zero-order-hold u. Returns (x+, lam of the last substep, ok)."""
        ps = replace(self.p, dt=self.p.dt / self.substeps)
        ok_all = True
        for _ in range(self.substeps):
            x, lam, ok = self._step(x, u, ps)
            ok_all &= ok
        return x, lam, ok_all


# ----------------------------------------------------------------------------------------------------------- C3
@dataclass
class C3Config:
    N: int = 15                 # horizon
    rho0: float = 0.1           # 1.0: stalls short on light / heavy cubes (strong rho locks the "no push" mode)
    rho_growth: float = 1.6
    admm_iters: int = 10
    dual_rescale: bool = True   # omega /= rho_growth when rho grows (off reproduces the 2026-10-26 bug)
    w_eta: float = 1.0          # projection weight of eta relative to lam
    eta_nonneg: bool = True     # eta >= 0 as a convex constraint in the QP
    u_max: float = 10.0         # |u| bound [N]


@dataclass
class CostConfig:
    goal: float = 0.10          # cube x target [m]
    q_x: float = 1000.0         # on cube x error [1/m^2] (100: stalls 20 mm short in the friction deadband)
    q_v: float = 1.0            # on cube velocity
    q_vf: float = 0.1           # on finger velocity
    qf_scale: float = 10.0      # Q_f = qf_scale * Q
    r: float = 0.01             # on u [1/N^2]
    q_gap: float = 0.0          # on (finger-cube gap)^2


class C3:
    def __init__(self, cfg=None):
        self.cfg = cfg or C3Config()

    def solve(self, lcs, x0, cost):
        """cost = (Q, Qf, x_goal, R, lin terms). Returns (u0, info) with the plan X (N+1), U, Lam, Eta (N),
        per-iteration violation, solve time."""
        t0 = time.perf_counter()
        cfg = self.cfg
        Q, Qf, xg, R, lin = cost
        A, B, D, d, E, F, H, c = lcs.A, lcs.B, lcs.D, lcs.d, lcs.E, lcs.F, lcs.H, lcs.c
        nx, nu, nl, N = A.shape[0], B.shape[1], D.shape[1], cfg.N
        nv = nx + nu + 2 * nl
        n = N * nv
        ix = lambda k: k * nv                    # noqa: E731  x_{k+1}
        iu = lambda k: k * nv + nx               # noqa: E731
        il = lambda k: k * nv + nx + nu          # noqa: E731
        ie = lambda k: k * nv + nx + nu + nl     # noqa: E731
        P = np.zeros((n, n))
        qv = np.zeros(n)
        for k in range(N):
            W = Qf if k == N - 1 else Q
            s = slice(ix(k), ix(k) + nx)
            P[s, s] += 2 * W
            qv[s] += -2 * W @ xg
            for a, b, wgt in lin:
                P[s, s] += 2 * wgt * np.outer(a, a)
                qv[s] += -2 * wgt * b * a
            su = slice(iu(k), iu(k) + nu)
            P[su, su] += 2 * R
        rows, lo, hi = [], [], []

        def add(row, l_, h_):
            rows.append(row); lo.append(l_); hi.append(h_)

        for k in range(N):
            for i in range(nx):  # x_{k+1} - A x_k - B u_k - D lam_k = d
                row = np.zeros(n)
                row[ix(k) + i] = 1.0
                row[iu(k):iu(k) + nu] = -B[i]
                row[il(k):il(k) + nl] = -D[i]
                rhs = d[i]
                if k == 0:
                    rhs += A[i] @ x0
                else:
                    row[ix(k - 1):ix(k - 1) + nx] = -A[i]
                add(row, rhs, rhs)
            for i in range(nl):  # eta_k - E x_k - F lam_k - H u_k = c
                row = np.zeros(n)
                row[ie(k) + i] = 1.0
                row[il(k):il(k) + nl] -= F[i]
                row[iu(k):iu(k) + nu] = -H[i]
                rhs = c[i]
                if k == 0:
                    rhs += E[i] @ x0
                else:
                    row[ix(k - 1):ix(k - 1) + nx] = -E[i]
                add(row, rhs, rhs)
            for i in range(nl):
                row = np.zeros(n); row[il(k) + i] = 1.0
                add(row, 0.0, np.inf)
                if cfg.eta_nonneg:
                    row = np.zeros(n); row[ie(k) + i] = 1.0
                    add(row, 0.0, np.inf)
            for i in range(nu):
                row = np.zeros(n); row[iu(k) + i] = 1.0
                add(row, -cfg.u_max, cfg.u_max)
        Acon = sp.csc_matrix(np.array(rows))
        lo, hi = np.array(lo), np.array(hi)
        lam_i = np.concatenate([np.arange(il(k), il(k) + nl) for k in range(N)])
        eta_i = np.concatenate([np.arange(ie(k), ie(k) + nl) for k in range(N)])
        sel = np.concatenate([lam_i, eta_i])
        g = np.concatenate([np.ones(len(lam_i)), np.full(len(eta_i), cfg.w_eta)])
        Dg = np.zeros(n)
        Dg[sel] = g
        P[sel, sel] += 1e-9
        rho = cfg.rho0
        Pk = sp.triu(sp.csc_matrix(P + rho * np.diag(Dg))).tocsc()
        Pk.sort_indices()
        solver = osqp.OSQP()
        solver.setup(Pk, qv, Acon, lo, hi, verbose=False, eps_abs=1e-6, eps_rel=1e-6, polishing=False,
                     max_iter=10000, warm_starting=True)
        delta = np.zeros(n)
        omega = np.zeros(n)
        z = None
        viol_hist = []
        for it in range(cfg.admm_iters):
            qk = qv - rho * Dg * (delta - omega)
            if it > 0:
                Pn = sp.triu(sp.csc_matrix(P + rho * np.diag(Dg))).tocsc()
                Pn.sort_indices()
                solver.update(Px=Pn.data, q=qk)
            else:
                solver.update(q=qk)
            res = solver.solve(raise_error=False)
            if res.x is None:
                break
            z = res.x
            a = z[lam_i] + omega[lam_i]
            b = z[eta_i] + omega[eta_i]
            costA = np.minimum(a, 0) ** 2 + cfg.w_eta * b ** 2      # keep lam, eta = 0
            costB = a ** 2 + cfg.w_eta * np.minimum(b, 0) ** 2      # lam = 0, keep eta
            keepA = costA <= costB
            delta = np.zeros(n)
            delta[lam_i] = np.where(keepA, np.maximum(a, 0), 0.0)
            delta[eta_i] = np.where(keepA, 0.0, np.maximum(b, 0))
            omega[sel] += z[sel] - delta[sel]
            viol_hist.append(float(np.abs(z[sel] - delta[sel]).max()))
            rho *= cfg.rho_growth
            if cfg.dual_rescale:
                omega /= cfg.rho_growth
        dt_solve = time.perf_counter() - t0
        if z is None:
            return np.zeros(nu), {"status": "failed", "time": dt_solve, "viol_hist": viol_hist}
        X = np.vstack([x0] + [z[ix(k):ix(k) + nx] for k in range(N)])
        U = np.array([z[iu(k):iu(k) + nu] for k in range(N)])
        Lam = np.array([z[il(k):il(k) + nl] for k in range(N)])
        Eta = np.array([z[ie(k):ie(k) + nl] for k in range(N)])
        Lam_p = np.array([delta[il(k):il(k) + nl] for k in range(N)])  # projected (complementary) forces
        return U[0].copy(), {"status": "ok", "X": X, "U": U, "Lam": Lam, "Eta": Eta, "Lam_proj": Lam_p,
                             "viol": viol_hist[-1] if viol_hist else np.nan, "viol_hist": viol_hist,
                             "comp": float(np.abs(Lam * Eta).max()), "time": dt_solve}


# ----------------------------------------------------------------------------------------------------------- modes
MODE_COLORS = {"open": "0.6", "stick": "tab:green", "slide": "tab:orange", "contact": "tab:green"}
MODE_CODE = {"open": 0, "stick": 1, "contact": 1, "slide": 2}


def contact_modes(lcs, lam, f_tol=1e-3, v_tol=1e-3):
    """Mode per contact from a lam vector: open (no normal force), stick, slide (gam > v_tol); a frictionless
    normal contact in touch reads 'contact'."""
    out = {}
    for ct in lcs.contacts:
        idx = lcs.contact_idx[ct.name]
        kinds = {lcs.lam_labels[j].split(".")[1]: j for j in idx}
        fn = lam[kinds["n"]] if "n" in kinds else ct.load
        if fn < f_tol:
            out[ct.name] = "open"
        elif "gam" not in kinds:
            out[ct.name] = "contact"
        else:
            out[ct.name] = "slide" if lam[kinds["gam"]] > v_tol else "stick"
    return out


def contact_forces(lcs, lam):
    """(normal, tangential) force per contact [N]."""
    out = {}
    for ct in lcs.contacts:
        kinds = {lcs.lam_labels[j].split(".")[1]: j for j in lcs.contact_idx[ct.name]}
        fn = lam[kinds["n"]] if "n" in kinds else ct.load
        ft = lam[kinds["t+"]] - lam[kinds["t-"]] if "t+" in kinds else 0.0
        out[ct.name] = (fn, ft)
    return out


# ----------------------------------------------------------------------------------------------------------- loop
class Sandbox:
    """Closed loop: plant + C3 on a model LCS rebuilt at every step. Shared by the GUI, --sweep and the tests."""

    def __init__(self, model="1D", p_model=None, p_plant=None, c3=None, cost=None, substeps=1):
        self.model = MODELS[model]() if isinstance(model, str) else model
        self.p_model = p_model or Params()
        self.p_plant = p_plant or Params()
        self.c3cfg = c3 or C3Config()
        self.cost = cost or CostConfig()
        self.substeps = substeps
        self.reset()

    def reset(self, x0=None):
        self.x = self.model.x0(self.p_plant) if x0 is None else np.asarray(x0, float)
        self.t = 0.0
        self.hist = {k: [] for k in ("t", "x", "u", "lam", "modes", "viol", "comp", "time", "plan_modes")}
        self.last = None
        self.lcs = None

    def solve(self):
        """Build the model LCS at the current state and run C3 (no stepping)."""
        self.lcs = build_lcs(self.model, self.x, self.p_model)
        u, info = C3(self.c3cfg).solve(self.lcs, self.x, self.model.cost(self.cost, self.p_model))
        info["u0"] = u
        if info["status"] == "ok":
            info["plan_modes"] = [contact_modes(self.lcs, lam) for lam in info["Lam_proj"]]
        self.last = info
        return u, info

    def step(self):
        u, info = self.solve()
        plant = Plant(self.model, replace(self.p_plant, dt=self.p_model.dt), self.substeps)
        lcs_plant = build_lcs(self.model, self.x, self.p_plant)  # for labels / modes of the truth forces
        xn, lam, ok = plant.step(self.x, u)
        h = self.hist
        h["t"].append(self.t); h["x"].append(self.x.copy()); h["u"].append(np.atleast_1d(u).copy())
        h["lam"].append(contact_forces(lcs_plant, lam)); h["modes"].append(contact_modes(lcs_plant, lam))
        h["viol"].append(info.get("viol", np.nan)); h["comp"].append(info.get("comp", np.nan))
        h["time"].append(info["time"])
        self.x = xn
        self.t += self.p_model.dt
        return info

    def run(self, T):
        for _ in range(int(round(T / self.p_model.dt))):
            self.step()
        return self.summary()

    def summary(self):
        h = self.hist
        modes = sorted({f"{c}:{m}" for d in h["modes"] for c, m in d.items()})
        X = np.array(h["x"]) if h["x"] else self.x[None]
        return {"x_err_mm": 1000 * (self.x[0] - self.cost.goal), "max_tilt_deg": 0.0, "finger_slip_mm": 0.0,
                "modes": " ".join(modes), "solve_ms_med": 1000 * float(np.median(h["time"])) if h["time"] else 0.0,
                "viol_med": float(np.nanmedian(h["viol"])) if h["viol"] else np.nan,
                "x_c_max_mm": 1000 * float(X[:, 0].max())}
