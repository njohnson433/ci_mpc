#!/usr/bin/env python3
"""(src-pa 2026-12-03) Causal offline replay of ONLINE residual learning (Huang, Aydinoglu, Jin, Posa 2024,
arXiv 2310.09893, "Adaptive CI-MPC with online residual learning") on real pinpush logs.

Model: the planner's LCS (R1844 model: pin 22.6 g, Anitescu cones, nearest neighbour as a second free body) at the log
rate dt = 0.05 s, with the paper's regularizer eps_c I added to F, plus a learned complementarity residual
    0 <= lam  _|_  E x + (F + eps_c I) lam + H u + c + r >= 0,     r = M theta
theta (8): one offset per friction-cone edge row of the tip-pin pair (4) and of the pin-table pairs (4, shared by the 3
support points). A constant r on all 4 tip-pin rows = a gap offset of dt * r; unequal edge rows = a directional bias.

Learning (paper Alg. 1): every valid sample (C3 mode, tip at push height, fresh track, no jump) enters a buffer of the
last n_b samples; per sample one Adam step on the implicit loss
    l = min_{lam >= 0, eta >= 0} 1/2 (D lam + z)' Qd (D lam + z) + lam' eta / eps + |q + F lam + r - eta|^2 / (2 gamma)
    z = A x_k + B u_k + d - x_{k+1},  q = E x_k + H u_k + c;  Qd only on the pin's planar velocity (paper: object vel.)
eta is eliminated in closed form (eta_i = max(0, s_i - gamma lam_i / eps), s = q + F lam + r), the lam problem is solved
with L-BFGS-B, and dl/dr = (s - eta) / gamma at the optimum (envelope theorem). The pusher input u_k is the force that
gives the measured tip velocity change (the real pusher is impedance-controlled; a 22 g pin barely deflects it).
Pin velocities: finite differences of the 3-sample centred moving average of the track (so the sample k -> k+1 is
learned only once k + 2 is in, i.e. causally one sample late).

Scoring: the 0.3 s windows of model_fit.py. At each window start the CURRENT theta (learned only from earlier samples of
the same run, theta reset per run) and theta = 0 predict the pin motion with the measured tip path (tip prescribed via
the same u). Output: per-window predictions, theta history.

    residual_replay.py OUT.json RUN_DIR [RUN_DIR ...] [--nb 10] [--lr 1e-3] [--gamma 1e-2] [--eps 1e-4]
    residual_replay.py --selftest       (synthetic data from the model with a known gap offset: is it recovered?)
"""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import model_fit as MF  # noqa: E402
from ci_mpc_planner import declutter as MF_DC  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (G, IPE, IPO, IQ, IVE, IVO, IW, NX, LCSFactory, ObjectGeometry,  # noqa: E402
                                       PlannerParams, quat_yaw, yaw_of)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

DT = 0.05
# which residual entries learn: all 8 | tip (4 tip-pin edge rows) | gap (one shared offset on the tip-pin rows = a
# pure gap offset, the paper's ball-radius case)
MASK = {"all": np.ones(8), "tip": np.r_[np.ones(4), np.zeros(4)], "gap": np.r_[np.ones(4), np.zeros(4)]}
NTH = 8
EPS_C = 0.01


def make_fac():
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=MF.R0)
    pp.n_obstacle = 0
    pp.mu_oo = 0.3
    pp.dt = DT
    pp.m_ee = 5.0      # the real tip is impedance-driven along its path (a 22 g pin barely deflects it): a heavy
                       # model pusher + the velocity-matching input u_for = prescribed tip motion (57 g stops at contact)
    geo = ObjectGeometry(make_object("pin", pp.m_obj), pp.n_ground, pp.ground_support)
    fac = LCSFactory(geo, pp)
    fac.extras = [geo]
    return fac, geo, pp


def r_map(L):
    """nl x 8 map theta -> r: tip-pin pair (kind 'ee' with the pushed pin, body 0) rows 0-3, pin-table rows 4-7."""
    nl = L.F.shape[0]
    M = np.zeros((nl, NTH))
    for i, (k, b) in enumerate(zip(L.kinds, L.pair_b)):
        if k == "ee" and b == 0:
            M[4 * i:4 * i + 4, 0:4] = np.eye(4)
        elif k == "ground" and b == 0:
            M[4 * i:4 * i + 4, 4:8] = np.eye(4)
    return M


def state(o, ov, tip, tv, nb, geo):
    x = np.zeros(NX + 13)
    x[IQ] = quat_yaw(o[2])
    x[IPO] = [o[0], o[1], geo.h]
    x[IPE] = tip
    x[IVE] = tv
    x[IVO] = [ov[0], ov[1], 0.0]
    x[IW] = [0.0, 0.0, ov[2]]
    x[NX:NX + 4] = quat_yaw(nb[2])
    x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
    return x


def u_for(pp, v_now, v_next):
    return pp.m_ee * (np.asarray(v_next) - np.asarray(v_now)) / DT + np.array([0.0, 0.0, pp.m_ee * G])


def step(L, x, u, r):
    lam = solve_lcp(L.F + EPS_C * np.eye(len(L.c)), L.E @ x + L.H @ u + L.c + r)
    x = L.A @ x + L.B @ u + L.D @ lam + L.d
    x[IQ] = x[IQ] / np.linalg.norm(x[IQ])
    return x


def qd_weights(nx):
    Q = np.zeros(nx)
    Q[IVO.start:IVO.start + 2] = 1e5                 # pin planar velocity [m/s]
    Q[IW.start + 2] = 1e5 * 0.0195 ** 2              # yaw rate as arc speed at the half length
    # the pin stays flat on the table (measured: no tilt / lift; the state carries v_z = roll = pitch rate = 0): without
    # these rows the table residual and the tip's vertical friction edges are unobservable and drift (selftest)
    Q[IVO.start + 2] = 1e5
    Q[IW.start:IW.start + 2] = 1e5 * 0.0195 ** 2
    return Q


def implicit_grad(L, x, u, xn, r, eps, gamma, Qd):
    """(loss, dl/dr) of the paper's implicit loss for one sample."""
    F = L.F + EPS_C * np.eye(len(L.c))
    z = L.A @ x + L.B @ u + L.d - xn
    q = L.E @ x + L.H @ u + L.c
    D = L.D
    nl = len(q)
    k_ = gamma / eps

    def fg(lam):
        e = D @ lam + z
        s = q + F @ lam + r
        eta = np.maximum(0.0, s - k_ * lam)
        w = (s - eta) / gamma
        val = 0.5 * e @ (Qd * e) + lam @ eta / eps + (s - eta) @ (s - eta) / (2 * gamma)
        g = D.T @ (Qd * e) + F.T @ w + eta / eps
        return val, g

    lam0 = solve_lcp(F, q + r)
    res = minimize(fg, np.maximum(lam0, 0.0), jac=True, method="L-BFGS-B", bounds=[(0, None)] * nl,
                   options=dict(maxiter=200, ftol=1e-12, gtol=1e-10))
    lam = res.x
    s = q + F @ lam + r
    eta = np.maximum(0.0, s - k_ * lam)
    return float(res.fun), (s - eta) / gamma


class Adam:
    def __init__(self, n, lr):
        self.m, self.v, self.t, self.lr = np.zeros(n), np.zeros(n), 0, lr

    def step(self, th, g, b1=0.9, b2=0.999, e=1e-8):
        self.t += 1
        self.m = b1 * self.m + (1 - b1) * g
        self.v = b2 * self.v + (1 - b2) * g * g
        mh, vh = self.m / (1 - b1 ** self.t), self.v / (1 - b2 ** self.t)
        return th - self.lr * mh / (np.sqrt(vh) + e)


def predict(fac, geo, pp, o, tip, nb, theta):
    x = state(o, [0, 0, 0], tip[0], (tip[1] - tip[0]) / DT, nb, geo)
    for k in range(len(tip) - 1):
        L = fac.build(x)
        vref = (tip[k + 1] - tip[k]) / DT
        x = step(L, x, u_for(pp, x[IVE], vref), r_map(L) @ theta)
    return [float(x[IPO][0] - o[0]), float(x[IPO][1] - o[1]), float(yaw_of(x[IQ]) - o[2])]


def run_stream(args):
    run, W, a = args
    fac, geo, pp = make_fac()
    pds = sorted((p for p in glob.glob(os.path.join(run, "push_*")) if re.search(r"push_\d+$", p)
                  and os.path.exists(os.path.join(p, "traj.npz")) and os.path.exists(os.path.join(p, "summary.json"))),
                 key=lambda p: int(re.findall(r"\d+$", p)[0]))
    theta, opt, buf = np.zeros(NTH), Adam(NTH, a.lr), []
    Qd = qd_weights(NX + 13)
    out, hist = [], []
    win = {}
    for w in W:
        win.setdefault(w["pd"], {})[w["i"]] = w
    for pd in pds:
        z = np.load(os.path.join(pd, "traj.npz"), allow_pickle=True)
        s = json.load(open(os.path.join(pd, "summary.json")))
        others = np.array(s.get("others") or [[9, 9, 0]], float)
        t, O, Y, E, Mo, Ag = z["t"], z["obj"], np.unwrap(z["yaw"]), z["ee"], z["mode"], z["track_age"]
        if O.ndim < 2 or len(t) < 5:                             # empty push log (e.g. aborted before the loop)
            continue
        P = np.c_[O[:, :2], Y]
        Ps = P.copy()
        Ps[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3
        ok = (Mo == 0) & (E[:, 2] < 0.015) & (Ag < 0.15)
        jump = np.r_[np.linalg.norm(np.diff(O[:, :2], axis=0), axis=1) > 0.012, False]
        for i in range(len(t)):
            w = win.get(pd, {}).get(i)
            if w is not None:                                    # score with theta learned from samples < i - 1
                tip = np.array([E[j] for j in range(i, i + int(round(a.W / DT)) + 1)])
                pr = predict(fac, geo, pp, w["o"], tip, w["nb"], theta)
                p0 = predict(fac, geo, pp, w["o"], tip, w["nb"], np.zeros(NTH))
                out.append(dict(pd=pd, i=i, real=w["real"], pred=pr, pred0=p0, theta=theta.tolist()))
            k = i - 2                                            # learn sample k -> k+1 (needs k+2 for the smoothing)
            if k < 1 or not (ok[k - 1:k + 3].all() and not jump[k - 1:k + 2].any()):
                continue
            if abs(t[k + 1] - t[k] - DT) > 0.015 or abs(t[k] - t[k - 1] - DT) > 0.015:
                continue
            o = Ps[k]
            if np.linalg.norm(E[k, :2] - o[:2]) > 0.03:          # tip far from the pin: no information
                continue
            if a.contact_gate > 0:                               # robust: learn only near contact (measured gap)
                gk = MF_DC.point_outline_dist(E[k, :2].astype(float), (float(o[0]), float(o[1]), float(o[2]))) - MF.R0
                if gk > a.contact_gate:
                    continue
            nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
            if np.linalg.norm(nb[:2] - o[:2]) < 0.004:
                nb = np.array([9.0, 9.0, 0.0])
            ov = (Ps[k] - Ps[k - 1]) / DT
            ovn = (Ps[k + 1] - Ps[k]) / DT
            tv, tvn = (E[k] - E[k - 1]) / DT, (E[k + 1] - E[k]) / DT
            x = state(o, ov, E[k], tv, nb, geo)
            xn = state(Ps[k + 1], ovn, E[k + 1], tvn, nb, geo)
            L = fac.build(x)
            if a.dead_zone > 0:                                  # robust: skip samples the model already explains
                xp = step(L, x, u_for(pp, tv, tvn), r_map(L) @ theta)     # to within the tracker noise
                if np.linalg.norm(xp[IPO][:2] - xn[IPO][:2]) < a.dead_zone:
                    continue
            buf.append((L, x, u_for(pp, tv, tvn), xn, r_map(L)))
            buf = buf[-a.nb:]
            g, lsum = np.zeros(NTH), 0.0
            for (L_, x_, u_, xn_, M_) in buf:
                l_, gr = implicit_grad(L_, x_, u_, xn_, M_ @ theta, a.eps, a.gamma, Qd)
                g += M_.T @ gr
                lsum += l_
            g = g * MASK[a.params]
            if a.params == "gap":                              # one shared offset on the 4 tip rows
                g[:4] = g[:4].mean()
            theta = opt.step(theta, g / len(buf))
            if a.leak > 0:                                       # robust: sigma-modification, leak to the prior 0
                theta = (1 - a.leak) * theta
            if a.proj > 0:                                       # robust: projection, |gap offset| <= proj
                theta = np.clip(theta, -a.proj / DT, a.proj / DT)
            hist.append(dict(pd=pd, i=i, loss=lsum / len(buf), theta=theta.tolist()))
    return run, out, hist


def selftest(a):
    """Data generated by the model itself with a known tip-pin gap offset delta (r = -delta / DT on the 4 tip rows,
    i.e. contact starts delta EARLIER): the learner starts at 0 and should move theta[0:4] toward -delta / DT."""
    fac, geo, pp = make_fac()
    rng = np.random.default_rng(0)
    delta = 0.003
    th_true = np.r_[np.full(4, -delta / DT), np.zeros(4)]
    theta, opt, buf = np.zeros(NTH), Adam(NTH, a.lr), []
    Qd = qd_weights(NX + 13)
    for ep in range(40):
        o = np.array([0.5, 0.0, rng.uniform(-np.pi, np.pi)])
        ang = o[2] + np.pi / 2 + rng.uniform(-0.3, 0.3)
        d = np.array([np.cos(ang), np.sin(ang), 0.0])
        tip = np.array([o[0], o[1], 0.008]) - 0.011 * d
        x = state(o, [0, 0, 0], tip, d * 0.02, [9, 9, 0], geo)
        for k in range(16):
            L = fac.build(x)
            u = u_for(pp, x[IVE], d * 0.02)
            xn = step(L, x, u, r_map(L) @ th_true)
            buf.append((L, x.copy(), u, xn.copy(), r_map(L)))
            buf = buf[-a.nb:]
            g = np.zeros(NTH)
            for (L_, x_, u_, xn_, M_) in buf:
                g += M_.T @ implicit_grad(L_, x_, u_, xn_, M_ @ theta, a.eps, a.gamma, Qd)[1]
            theta = opt.step(theta, g / len(buf))
            x = xn
        if ep % 5 == 4:
            print(f"episode {ep + 1}: tip-pin theta {np.round(theta[:4], 3)} (true {-delta / DT:.3f}) = gap offset "
                  f"{1e3 * DT * -theta[:4].mean():+.2f} mm (true {1e3 * delta:+.1f}); table theta {np.round(theta[4:], 3)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--nb", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=1e-2)
    ap.add_argument("--eps", type=float, default=1e-4)
    ap.add_argument("--W", type=float, default=0.3)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--contact-gate", type=float, default=0.0, help="learn only with the measured tip gap <= this [m]")
    ap.add_argument("--dead-zone", type=float, default=0.0, help="skip samples whose 1-step pin error < this [m]")
    ap.add_argument("--leak", type=float, default=0.0, help="theta *= 1 - leak per update (sigma-modification)")
    ap.add_argument("--proj", type=float, default=0.0, help="clip theta to +-proj / DT (gap offset bound [m])")
    ap.add_argument("--params", default="all", choices=list(MASK))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest(a)
    jobs = []
    for r in a.runs:
        pds = [p for p in sorted(glob.glob(os.path.join(r, "push_*"))) if re.search(r"push_\d+$", p)
               and os.path.exists(os.path.join(p, "traj.npz")) and os.path.exists(os.path.join(p, "summary.json"))]
        jobs.append((r, [w for pd in pds for w in MF.windows(pd, a.W, a.every)], a))
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for run, out, hist in ex.map(run_stream, jobs):
            res[run] = dict(windows=out, hist=hist)
            print(f"{run}: {len(out)} windows, {len(hist)} learning steps, final theta "
                  f"{np.round(hist[-1]['theta'], 3) if hist else None}", flush=True)
    json.dump(res, open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
