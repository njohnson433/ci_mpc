"""Contact-implicit MPC for planar pushing (stage-B style, as sdf_mpc.py for the peg): smooth quasi-static plant on an
analytic SDF of the box, Levenberg-Marquardt over the pusher set-points. No contact mode is fixed: stick, slide and
separation come out of the smooth model, and the solver chooses where on the face to push.

Geometry (from dimensions): box = rounded square of edge `a` (corner radius `rho`) on the table; pusher = the closed
gripper's finger block at the TCP, a rectangle (half extents `pusher_half` = (along base x, along base y)), sampled
on its outline. Planar: everything at the push height, yaw of the hand fixed.

State z = [p_x, p_y, s_x, s_y, s_theta] (pusher TCP xy, box pose), input u = pusher set-point xy. One plant step
(duration dt) solves for z+ (5 equations, damped Newton, finite-difference Jacobian):
    pusher:  K (u - p+) + f_arm(p+ - p) + F_c = 0
    box:     -W_c + w_g(s+ - s) = 0
  F_c   contact force on the pusher: per outline point i with box SDF gap phi_i and outward normal n_i
        f_n = k_c eps softplus(-phi_i / eps) along n_i, friction -mu f_n v_t / sqrt(|v_t|^2 + v_eps^2) (v_t: the
        point's tangential displacement relative to the box's material point over the step); W_c = its wrench on the
        box about the box centre (sign flipped on the box).
  w_g   ground friction on the box, regularized Coulomb on an ellipsoidal limit surface (m_max = c f_max):
        -f_max [d_xy; c^2 d_theta] / sqrt(|d_xy|^2 + c^2 d_theta^2 + v_g^2)
  f_arm the arm's stiction band per axis, -F_s tanh(dp / d_eps) (as SdfPlant).
Derivatives of a step by the implicit function theorem (dz+/dz, dz+/du from the residual Jacobians at the solution),
so the MPC's Jacobian over the horizon is exact up to the residual finite differences (no rollout differencing).
MPC residuals per stage: box pose to the reference (mm / deg scale), push force above `F_max` (hinge), command rate
about the reference speed; terminal weight on the box pose. Warm start: shift.
Observer (`track`): the box from the measured pusher motion through the same box equation (3 unknowns), for the
part of the push the wrist camera cannot see.
"""
from dataclasses import dataclass, field

import numpy as np


def rot2(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


@dataclass
class PushPlantParams:
    a: float = 0.05                    # box edge [m]
    rho: float = 0.002                 # box corner rounding [m]
    pusher_half: tuple = (0.010, 0.010)  # finger block half extents (base x, base y) [m]
    n_pts: int = 8                     # outline points per side
    K: np.ndarray = field(default_factory=lambda: np.array([2500.0, 2500.0]))   # arm translational stiffness [N/m]
    F_s: np.ndarray = field(default_factory=lambda: np.array([0.90, 0.74]))     # real FR3 breakaway x / y, hybrid
    d_eps: float = 2e-4                # arm stiction band [m]
    k_c: float = 5e3                   # contact stiffness [N/m]
    eps: float = 5e-4                  # softplus width [m] (planning smoothing: contact felt ~1 mm before touch)
    mu: float = 0.3                    # pusher-box friction
    f_max: float = 0.5                 # mu_g m g [N]
    c: float = 0.028                   # m_max / f_max [m] (0.56 a, the Isaac fit ratio)
    v_eps: float = 1e-4                # contact friction regularization [m per step]
    v_g: float = 1e-4                  # ground friction regularization [m per step] (creep below breakaway)
    skin: float = 0.0                  # contact offset [m]: the force law acts on phi + skin, so a wide smoothing (eps)
                                       # still carries ~f_max at zero gap instead of 1-2 mm before touch (planner only)
    max_du: float = 0.0                # substep set-point changes larger than this [m] (0 = off; truth plant)


class PushPlant:
    def __init__(self, prm: PushPlantParams = PushPlantParams()):
        self.prm = prm
        hx, hy = prm.pusher_half
        t = np.linspace(-1, 1, prm.n_pts, endpoint=False)
        self.P = np.vstack([np.c_[hx * t, -hy + 0 * t], np.c_[hx + 0 * t, hy * t],
                            np.c_[-hx * t, hy + 0 * t], np.c_[-hx + 0 * t, -hy * t]])  # outline about the TCP

    def box_sdf(self, W, s):
        """gap (> 0 outside) and outward unit normal (world) of points W (n x 2) to the box at pose s."""
        prm = self.prm
        R = rot2(s[2])
        L = (W - s[:2]) @ R                       # box frame
        h = prm.a / 2 - prm.rho
        q = np.abs(L) - h
        qp = np.maximum(q, 0.0)
        out = np.sqrt((qp ** 2).sum(1) + 1e-14)
        inside = np.minimum(q.max(1), 0.0)
        phi = out + inside - prm.rho
        nl = np.where((q.max(1) > 0)[:, None], qp / out[:, None],
                      (q == q.max(1, keepdims=True)).astype(float))
        nl *= np.sign(L) + (L == 0)
        return phi, nl @ R.T

    def contact(self, z, z_prev):
        """force on the pusher (2), wrench on the box about its centre (3), normal forces."""
        prm = self.prm
        p, s, pp, sp = z[:2], z[2:], z_prev[:2], z_prev[2:]
        W = p + self.P
        phi, n = self.box_sdf(W, s)
        fn = prm.k_c * prm.eps * np.logaddexp(0.0, -(phi + prm.skin) / prm.eps)
        r = W - s[:2]
        # relative tangential displacement: pusher point minus the box material point now under it
        r_prev = rot2(sp[2] - s[2]) @ r.T  # where that material point was (box frame motion), world, about sp
        dW = (W - (pp + self.P)) - ((s[:2] + r) - (sp[:2] + r_prev.T))
        vt = dW - (dW * n).sum(1, keepdims=True) * n
        ft = -prm.mu * fn[:, None] * vt / np.sqrt((vt * vt).sum(1, keepdims=True) + prm.v_eps ** 2)
        f = fn[:, None] * n + ft                   # on the pusher
        F_p = f.sum(0)
        F_b = -F_p
        m_b = -(r[:, 0] * f[:, 1] - r[:, 1] * f[:, 0]).sum()
        return F_p, np.array([F_b[0], F_b[1], m_b]), fn  # np.r_ was a third of the solve time

    def ground(self, ds):
        prm = self.prm
        v = np.array([ds[0], ds[1], prm.c * ds[2]])
        nrm = np.sqrt(v @ v + prm.v_g ** 2)
        return -prm.f_max * np.array([ds[0], ds[1], prm.c ** 2 * ds[2]]) / nrm

    def residual(self, zn, z, u):
        prm = self.prm
        F_p, W_b, _ = self.contact(zn, z)
        dp = zn[:2] - z[:2]
        r_p = prm.K * (u - zn[:2]) - prm.F_s * np.tanh(dp / prm.d_eps) + F_p
        r_b = W_b + self.ground(zn[2:] - z[2:])
        rp = r_p / prm.K
        return np.array([rp[0], rp[1], r_b[0] / prm.f_max * 1e-3, r_b[1] / prm.f_max * 1e-3,
                         r_b[2] / (prm.c * prm.f_max) * 1e-3])

    def residual_b(self, ZN, Z, U):
        """residual for a batch (B x 5, B x 5, B x 2): one vectorized call for the finite-difference Jacobians
        (6 sequential residual calls per Jacobian were ~85 % of the solve)."""
        prm = self.prm
        p, sb, pp, sp = ZN[:, :2], ZN[:, 2:], Z[:, :2], Z[:, 2:]
        c, s_ = np.cos(sb[:, 2]), np.sin(sb[:, 2])
        R = np.stack([np.stack([c, -s_], -1), np.stack([s_, c], -1)], -2)  # B x 2 x 2
        W = p[:, None] + self.P[None]
        r = W - sb[:, None, :2]
        L = np.einsum("bni,bij->bnj", r, R)
        h = prm.a / 2 - prm.rho
        q = np.abs(L) - h
        qp = np.maximum(q, 0.0)
        out = np.sqrt((qp ** 2).sum(-1) + 1e-14)
        qm = q.max(-1)
        phi = out + np.minimum(qm, 0.0) - prm.rho
        nl = np.where((qm > 0)[..., None], qp / out[..., None], (q == qm[..., None]).astype(float))
        nl *= np.sign(L) + (L == 0)
        n = np.einsum("bnj,bij->bni", nl, R)
        fn = prm.k_c * prm.eps * np.logaddexp(0.0, -(phi + prm.skin) / prm.eps)
        dth = sp[:, 2] - sb[:, 2]
        cd, sd = np.cos(dth), np.sin(dth)
        Rd = np.stack([np.stack([cd, -sd], -1), np.stack([sd, cd], -1)], -2)
        r_prev = np.einsum("bij,bnj->bni", Rd, r)
        dW = (W - (pp[:, None] + self.P[None])) - ((sb[:, None, :2] + r) - (sp[:, None, :2] + r_prev))
        vt = dW - (dW * n).sum(-1, keepdims=True) * n
        ft = -prm.mu * fn[..., None] * vt / np.sqrt((vt * vt).sum(-1, keepdims=True) + prm.v_eps ** 2)
        fc = fn[..., None] * n + ft
        F_p = fc.sum(1)
        m_b = -(r[..., 0] * fc[..., 1] - r[..., 1] * fc[..., 0]).sum(1)
        ds = sb - sp
        nrm = np.sqrt(ds[:, 0] ** 2 + ds[:, 1] ** 2 + (prm.c * ds[:, 2]) ** 2 + prm.v_g ** 2)
        g = -prm.f_max * np.stack([ds[:, 0], ds[:, 1], prm.c ** 2 * ds[:, 2]], -1) / nrm[:, None]
        r_p = prm.K * (U - p) - prm.F_s * np.tanh((p - pp) / prm.d_eps) + F_p
        r_b = np.stack([-F_p[:, 0], -F_p[:, 1], m_b], -1) + g
        return np.stack([r_p[:, 0] / prm.K[0], r_p[:, 1] / prm.K[1], r_b[:, 0] / prm.f_max * 1e-3,
                         r_b[:, 1] / prm.f_max * 1e-3, r_b[:, 2] / (prm.c * prm.f_max) * 1e-3], -1)

    def _jac_b(self, zn, z, u, h, wrt):
        """finite-difference Jacobian of residual(zn, z, u) wrt "zn" | "z" | "u", in one batched call."""
        x = {"zn": zn, "z": z, "u": u}[wrt]
        X = np.vstack([x, x + np.diag(h)])
        args = {k: np.broadcast_to(v, (len(X), len(v))) for k, v in (("zn", zn), ("z", z), ("u", u))}
        args[wrt] = X
        Rb = self.residual_b(args["zn"], args["z"], args["u"])
        return ((Rb[1:] - Rb[0]) / h[:, None]).T

    def _jac(self, f, x, h):
        r0 = f(x)
        J = np.zeros((len(r0), len(x)))
        for k in range(len(x)):
            e = np.zeros(len(x)); e[k] = h[k]
            J[:, k] = (f(x + e) - r0) / h[k]
        return J

    def step(self, z, u, iters=25, tol=1e-9, grads=False):
        """z+ for set-point u held over one step; with grads also dz+/dz (5x5) and dz+/du (5x2)."""
        if self.prm.max_du > 0 and not grads:
            n = int(np.ceil(np.linalg.norm(u - z[:2]) / self.prm.max_du))
            if n > 1:  # stiff contact: Newton diverged on 10 mm set-point jumps (offline 2026-10-29)
                for j in range(1, n + 1):
                    z = self._step(z, z[:2] + (u - z[:2]) / (n + 1 - j), iters, tol)
                return z
        return self._step(z, u, iters, tol, grads)

    def _step(self, z, u, iters=25, tol=1e-9, grads=False):
        zn = z.copy()
        zn[:2] = z[:2] + 0.5 * (u - z[:2])
        h = np.array([1e-7, 1e-7, 1e-7, 1e-7, 1e-6])
        f = lambda x: self.residual(x, z, u)  # noqa: E731
        r = f(zn)
        for _ in range(iters):
            if np.linalg.norm(r) < tol:
                break
            J = self._jac_b(zn, z, u, h, "zn")
            dz = np.linalg.lstsq(J, -r, rcond=None)[0]
            a, n0 = 1.0, np.linalg.norm(r)
            while a > 1e-4:
                rn = f(zn + a * dz)
                if np.linalg.norm(rn) < n0:
                    break
                a *= 0.5
            zn, r = zn + a * dz, rn
        if not grads:
            return zn
        Jn = self._jac_b(zn, z, u, h, "zn")
        Jz = self._jac_b(zn, z, u, h, "z")
        Ju = self._jac_b(zn, z, u, h[:2], "u")
        Jinv = np.linalg.pinv(Jn)
        return zn, -Jinv @ Jz, -Jinv @ Ju

    def track(self, s, p_prev, p_now):
        """observer: box pose after the pusher moved p_prev -> p_now (measured)."""
        z = np.r_[p_prev, s]
        f = lambda x: self.residual(np.r_[p_now, x], z, p_now)[2:]  # noqa: E731
        sn, h = s.copy(), np.array([1e-7, 1e-7, 1e-6])
        for _ in range(25):
            r = f(sn)
            if np.linalg.norm(r) < 1e-10:
                break
            J = self._jac(f, sn, h)
            ds = np.linalg.lstsq(J, -r, rcond=None)[0]
            a = 1.0
            while a > 1e-4 and np.linalg.norm(f(sn + a * ds)) >= np.linalg.norm(r):
                a *= 0.5
            sn = sn + a * ds
        dp = p_now - p_prev
        if not np.all(np.isfinite(sn)) or np.linalg.norm(sn[:2] - s[:2]) > np.linalg.norm(dp) + 1e-3 or \
                abs(sn[2] - s[2]) > 0.1:  # Newton ran off (offline ci_cam, latency 0.1 s: estimate 1e12 m after a
            sn = np.r_[s[:2] + dp, s[2]]   # 10 mm / 0.2 s catch-up); quasi-static box cannot outrun the pusher: stick
        sn[2] -= np.round(sn[2] / (np.pi / 2)) * np.pi / 2  # square box: keep the estimate's yaw in [-45, 45) deg
        return sn


@dataclass
class PushMpcConfig:
    H: int = 10
    dt: float = 0.1
    w_pos: float = 1.0          # per (2 mm)^2
    w_th: float = 0.3           # per (3 deg)^2
    w_term: float = 5.0
    w_force: float = 1.0        # hinge above F_max, per (1 N)^2
    F_max: float = 5.0
    w_rate: float = 0.02        # per (5 mm)^2 of set-point step (plain damping; relative to the reference step it
                                # stalled the catch-up once the reference was held: box 95 of 100 mm, offline 2026-10-29)
    w_speed: float = 10.0       # hinge per mm: set-point step above v_max dt (catch-up jumps of ~10 mm in 0.4 s drove
    v_max: float = 0.03         # the pusher to the corner, box -21 deg) [m/s]
    w_face: float = 1.0         # hinge per mm: pusher lateral offset from the box centre beyond a/2 - face_margin
    face_margin: float = 0.005
    w_gap: float = 1.0          # hinge per mm: front gap above gap_max (keeps the contact; no gradient once it is lost)
    gap_max: float = 0.001
    push_dir: tuple = (0.0, 1.0)
    w_nom: float = 0.1          # per (5 mm)^2: pusher to the nominal contact point (behind the box centre along
                                # push_dir); without it the cost is flat once the box is on the reference and LM wandered
                                # off the face (retreat, sideways jumps, contact lost: 24-29 mm short, offline 2026-10-29)
    lm_iters: int = 3
    lam0: float = 1e-2
    du_max: float = 0.004       # per LM step and stage [m]


class PushCiMpc:
    def __init__(self, plant: PushPlant, cfg: PushMpcConfig = PushMpcConfig()):
        self.plant, self.cfg = plant, cfg
        self.U = None

    def rollout(self, z0, U, grads=False):
        zs, Gz, Gu = [], [], []
        z = z0
        for u in U:
            if grads:
                z, dz, du = self.plant.step(z, u, grads=True)
                Gz.append(dz); Gu.append(du)
            else:
                z = self.plant.step(z, u)
            zs.append(z)
        return (zs, Gz, Gu) if grads else zs

    NR = 11  # residuals per stage

    def stage_res(self, k, z, u, u_prev, S_ref):
        """stage k: box pose to the reference (terminal weight on the last), push force hinge, set-point rate,
        contact on the face (lateral hinge) and kept (gap hinge)."""
        cfg, prm = self.cfg, self.plant.prm
        w = np.sqrt(cfg.w_term if k == cfg.H - 1 else 1.0)
        e = z[2:] - S_ref[k + 1]
        e[2] -= np.round(e[2] / (np.pi / 2)) * np.pi / 2  # square box: yaw mod 90 deg (80 deg = -10 deg; unwrapped,
        # the plan tried to turn an estimate at 80 deg back by 80 deg: offline ci_cam, latency 0.1 s, diverged)
        F = np.linalg.norm(prm.K * (u - z[:2]))
        perp = np.array([-cfg.push_dir[1], cfg.push_dir[0]])
        d = np.array(cfg.push_dir)
        nom = z[2:4] - d * (prm.a / 2 + np.abs(self.plant.P @ d).max())
        return np.r_[w * np.sqrt(cfg.w_pos) * e[:2] / 0.002, w * np.sqrt(cfg.w_th) * e[2] / np.radians(3),
                     np.sqrt(cfg.w_force) * max(F - cfg.F_max, 0.0),
                     np.sqrt(cfg.w_rate) * (u - u_prev) / 0.005,
                     np.sqrt(cfg.w_speed) * max(np.linalg.norm(u - u_prev) - cfg.v_max * cfg.dt, 0.0) / 1e-3,
                     np.sqrt(cfg.w_face) * max(abs((z[:2] - z[2:4]) @ perp) - (prm.a / 2 - cfg.face_margin), 0.0) / 1e-3,
                     np.sqrt(cfg.w_gap) * max(self.plant.box_sdf(z[:2] + self.plant.P, z[2:])[0].min() - cfg.gap_max,
                                              0.0) / 1e-3,
                     np.sqrt(cfg.w_nom) * (z[:2] - nom) / 0.005]

    def residuals(self, z0, U, S_ref, zs):
        prevs = [z0[:2]] + list(U[:-1])
        return np.concatenate([self.stage_res(k, z, u, up, S_ref) for k, (z, u, up) in enumerate(zip(zs, U, prevs))])

    def jacobian(self, z0, U, S_ref, zs, Gz, Gu):
        """d residuals / d U: forward sensitivities dz_k/dU through the plant (IFT), times the stage residuals'
        local derivatives (finite differences on the cheap stage map, no plant solves)."""
        H, nr, h = len(U), self.NR, 1e-7
        prevs = [z0[:2]] + list(U[:-1])
        r = np.zeros(H * nr)
        J = np.zeros((H * nr, 2 * H))
        S = np.zeros((5, 2 * H))  # dz_k / dU
        for k in range(H):
            S = Gz[k] @ S
            S[:, 2 * k:2 * k + 2] += Gu[k]
            r0 = self.stage_res(k, zs[k], U[k], prevs[k], S_ref)
            r[k * nr:(k + 1) * nr] = r0
            Dz = np.zeros((nr, 5))
            for j in range(5):
                e = np.zeros(5); e[j] = h
                Dz[:, j] = (self.stage_res(k, zs[k] + e, U[k], prevs[k], S_ref) - r0) / h
            rows = slice(k * nr, (k + 1) * nr)
            J[rows] = Dz @ S
            for j in range(2):
                e = np.zeros(2); e[j] = h
                J[rows, 2 * k + j] += (self.stage_res(k, zs[k], U[k] + e, prevs[k], S_ref) - r0) / h
                if k > 0:
                    J[rows, 2 * (k - 1) + j] += (self.stage_res(k, zs[k], U[k], prevs[k] + e, S_ref) - r0) / h
        return r, J

    def solve(self, z0, S_ref, U_init=None):
        """z0: [pusher xy, box pose]; S_ref: (H+1) x 3 box reference (S_ref[0] = now). -> U (H x 2), info."""
        cfg = self.cfg
        if U_init is not None:
            U = U_init.copy()
        elif self.U is None:
            U = np.tile(z0[:2], (cfg.H, 1)) + np.cumsum(np.diff(S_ref[:, :2], axis=0), axis=0)
        else:
            U = np.vstack([self.U[1:], self.U[-1:] + (S_ref[-1, :2] - S_ref[-2, :2])])
        lam = cfg.lam0
        zs, Gz, Gu = self.rollout(z0, U, grads=True)
        r, J = self.jacobian(z0, U, S_ref, zs, Gz, Gu)
        c0 = float(r @ r)
        for _ in range(cfg.lm_iters):
            step = np.linalg.solve(J.T @ J + lam * np.eye(J.shape[1]), -J.T @ r).reshape(U.shape)
            step = np.clip(step, -cfg.du_max, cfg.du_max)
            zs_n = self.rollout(z0, U + step)
            r_n = self.residuals(z0, U + step, S_ref, zs_n)
            if r_n @ r_n < r @ r:
                U = U + step
                lam *= 0.3
                zs, Gz, Gu = self.rollout(z0, U, grads=True)
                r, J = self.jacobian(z0, U, S_ref, zs, Gz, Gu)
            else:
                lam *= 10.0
        self.U = U
        return U, {"cost0": c0, "cost": float(r @ r), "Z": np.array(zs)}


def line_ref(s0, d, speed, length, t, H, dt):
    """box reference (H+1) x 3 from time t: s0 moved along unit d at speed, held at length, yaw constant."""
    tt = t + dt * np.arange(H + 1)
    L = np.minimum(speed * tt, length)
    return np.c_[s0[0] + d[0] * L, s0[1] + d[1] * L, np.full(H + 1, s0[2])]
