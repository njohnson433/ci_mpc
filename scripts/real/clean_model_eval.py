#!/usr/bin/env python3
"""(src-88 2026-12-03) Model-error test on the CLEAN window set (clean_pushes.py): which model / correction predicts
REAL pin pushes better, with push-clustered bootstrap CIs and leave-one-run-out (LORO) fits.

Evaluation windows: lab == push (straight net moves >= 4 mm / 0.3 s with the tip advancing, 103 windows, 28 pushes) and
lab == still (tip within 3 mm of the outline, pin not moving: 481 windows, the false-positive side). Target = the
3-sample-smoothed track displacement (d_s; --target fg: the factor-graph smoother's track, a sensitivity check).
Error = |pred - target|^2 in mm^2 over (x, y, yaw arc at 19.5 mm).

Predictors (all driven by the measured tip path of the window, pin starting at the tracked pose):
  none          the pin does not move
  lcs           the planner's LCS, tip prescribed (residual_replay.predict, theta 0, i.e. 7.0 mm^2 on all windows)
  lcs_gap_online  the causal online gap residual (residual_replay --params gap --nb 100 --lr 3e-4, file --rr)
  qs            quasi-static pusher-slider (ellipsoidal limit surface; qs_compare.step_qs logic) with physical
                parameters theta = (dr: tip radius change / uniform gap offset, dw: pin outline half-width change,
                dl: half-length change at both ends, mu: tip-pin friction, cs: limit-surface c scale)
  lcs(theta)    the planner's LCS with (dr, mu_e, mu_g, dw, dl)
  +b_clean      tip corrected by a causal session offset fitted on the CLEAN push windows of the run's earlier pushes
                (true gap 0 at the window's closest approach; ridge LS as contact_bias.solve)
  +res          a smooth ridge residual on the prediction (Bianchini, Halm, Posa CoRL 2023 style: contact through the
                physical parameters, the residual only smooth / regularised): target - pred = W phi, phi = pin-frame
                [tip displacement, predicted displacement, 1], ridge alpha, LORO
Fitted variants are chosen by LORO: parameters minimising the clean-set squared error of the other 7 runs, scored on the
held-out run. Bootstrap: resample pushes (clusters) with replacement, paired per-window error differences vs a reference.

    clean_model_eval.py clean.json OUT.json --rr rr_gap.json [--target s|fg] [--workers 12] [--lcs-grid]
"""
import argparse
import itertools
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
import residual_replay as RR  # noqa: E402
from ci_mpc_planner.c3plus.lcs import LCSFactory, ObjectGeometry, PlannerParams  # noqa: E402
from ci_mpc_planner.c3plus.objects import ObjectSpec, Part  # noqa: E402

R_TIP = 0.00306
HEAD_C, HEAD_H = 0.006, (0.010, 0.005)
SHANK_C, SHANK_H = -0.0135, (0.0095, 0.004)
ARC = 0.0195
NB_FAR = [9.0, 9.0, 0.0]


# ---------------------------------------------------------------- geometry with outline parameters
def outline_dist(pt, pose, dw=0.0, dl=0.0):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    best = 1e9
    for cx, (hx, hy) in ((HEAD_C, HEAD_H), (SHANK_C, SHANK_H)):
        v = np.asarray(pt, float)[:2] - (x + c * cx, y + s * cx)
        px = abs(v[0] * c + v[1] * s) - (hx + dl)
        py = abs(-v[0] * s + v[1] * c) - (hy + dw)
        best = min(best, math.hypot(max(px, 0), max(py, 0)) + min(max(px, py), 0))
    return best


def gap_normal(tip, pose, th):
    d = outline_dist(tip, pose, th["dw"], th["dl"])
    h = 1e-5
    gx = outline_dist(tip + [h, 0], pose, th["dw"], th["dl"]) - outline_dist(tip - [h, 0], pose, th["dw"], th["dl"])
    gy = outline_dist(tip + [0, h], pose, th["dw"], th["dl"]) - outline_dist(tip - [0, h], pose, th["dw"], th["dl"])
    n = np.array([gx, gy])
    nn = np.linalg.norm(n)
    return d - (R_TIP + th["dr"]), d, (n / nn if nn > 1e-9 else n)




def c_ls(dw, dl):
    xs, ys = np.meshgrid(np.linspace(-0.0195 - dl, 0.0195 + dl, 79), np.linspace(-0.005 - dw, 0.005 + dw, 21))
    return float(np.mean(np.hypot(xs, ys)))


def qs_step(pose, tip0, tip1, th):
    g, d, n_out = gap_normal(tip1, pose, th)
    if g > 0:
        return pose
    dv = tip1 - tip0
    n_in = -n_out
    if dv @ n_in <= 0:
        return pose
    cpt = tip1 - d * n_out
    c, s = math.cos(pose[2]), math.sin(pose[2])
    Rw = np.array([[c, -s], [s, c]])
    pb = Rw.T @ (cpt - pose[:2])
    nb = Rw.T @ n_in
    tb = np.array([-nb[1], nb[0]])
    vb = Rw.T @ dv
    A = np.diag([1.0, 1.0, 1.0 / (th["cs"] * th["c0"]) ** 2])
    Jc = np.array([[1.0, 0.0, -pb[1]], [0.0, 1.0, pb[0]]])
    K = Jc @ A @ Jc.T
    f = np.linalg.solve(K, vb)
    fn, ft = f @ nb, f @ tb
    mu = th["mu"]
    if fn > 0 and abs(ft) <= mu * fn:
        V = A @ Jc.T @ f
    else:
        fe = nb + math.copysign(mu, ft) * tb
        Ve = A @ Jc.T @ fe
        vn_e = (Jc @ Ve) @ nb
        if vn_e <= 1e-12:
            return pose
        V = Ve * ((vb @ nb) / vn_e)
    p = pose.copy()
    p[:2] += Rw @ V[:2]
    p[2] += V[2]
    return p


def qs_predict(o, tip, th, b=(0.0, 0.0)):
    p = np.array(o, float)
    T = tip[:, :2] + np.asarray(b)
    for j in range(len(T) - 1):
        p = qs_step(p, T[j], T[j + 1], th)
    return (p - np.array(o, float)).tolist()


# ---------------------------------------------------------------- LCS with physical parameters
_FAC = {}


def lcs_fac(dr, mu_e, mu_g, dw, dl):
    key = (dr, mu_e, mu_g, dw, dl)
    if key not in _FAC:
        pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=mu_e, mu_ground=mu_g, ee_radius=R_TIP + dr)
        pp.n_obstacle = 0
        pp.mu_oo = 0.3
        pp.dt = RR.DT
        pp.m_ee = 5.0
        spec = ObjectSpec("pin", [Part("box", (0.010 + dl, 0.005 + dw, 0.005), (0.006, 0.0, 0.0)),
                                  Part("box", (0.0095 + dl, 0.004 + dw, 0.004), (-0.0135, 0.0, 0.0), support=False)],
                          mass=0.0226, mu_ee=mu_e)
        geo = ObjectGeometry(spec, pp.n_ground, pp.ground_support)
        fac = LCSFactory(geo, pp)
        fac.extras = [geo]
        _FAC[key] = (fac, geo, pp)
    return _FAC[key]


def lcs_predict(w, th, b=(0.0, 0.0)):
    fac, geo, pp = lcs_fac(th["dr"], th["mu_e"], th["mu_g"], th["dw"], th["dl"])
    tip = w["tip"].copy()
    tip[:, :2] += np.asarray(b)
    try:
        return RR.predict(fac, geo, pp, list(w["o"]), tip, w["nb"], np.zeros(RR.NTH))
    except Exception:  # noqa: BLE001
        return [float("nan")] * 3


# ---------------------------------------------------------------- workers
def job_qs(args):
    W, th = args
    th = dict(th, c0=c_ls(th["dw"], th["dl"]))
    return [qs_predict(w["o"], w["tip"], th, w.get("b", (0, 0))) for w in W]


def job_lcs(args):
    W, th = args
    return [lcs_predict(w, th, w.get("b", (0, 0))) for w in W]


def run_grid(kind, W, grid, workers):
    fn = job_qs if kind == "qs" else job_lcs
    with ProcessPoolExecutor(workers) as ex:
        return [np.array(r) for r in ex.map(fn, [(W, th) for th in grid], chunksize=1)]


# ---------------------------------------------------------------- scoring
def to_mm(D):
    D = np.array(D, float).copy()
    D[:, 2] = (D[:, 2] + np.pi) % (2 * np.pi) - np.pi
    D[:, 2] *= ARC
    return D * 1e3


def err(P, T):
    return np.sum((to_mm(P) - to_mm(T)) ** 2, axis=1)


def boot(diff, clusters, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.unique(clusters)
    idx = [np.where(clusters == c)[0] for c in ids]
    sums = np.array([diff[ix].sum() for ix in idx])
    cnts = np.array([len(ix) for ix in idx])
    bs = []
    for _ in range(n):
        k = rng.integers(0, len(ids), len(ids))
        bs.append(sums[k].sum() / cnts[k].sum())
    bs = np.array(bs)
    return float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), float(np.mean(bs >= 0))


def loro(preds, E_by, runs, mask_fit):
    """preds: list over grid of (n, 3); E_by: list of per-window errors (n,) per grid point. Returns held-out per-window
    error and chosen grid index per run."""
    E = np.array(E_by)                       # (G, n)
    out = np.zeros(E.shape[1])
    pick = {}
    for r in np.unique(runs):
        tr = (runs != r) & mask_fit
        g = int(np.argmin(E[:, tr].sum(1)))
        out[runs == r] = E[g, runs == r]
        pick[r] = g
    return out, pick


def ridge_res(P, T, W, runs, alpha):
    """smooth residual target - pred = Wr phi, phi in the pin frame; LORO. Returns corrected predictions."""
    def phi(k):
        c, s = math.cos(W[k]["o"][2]), math.sin(W[k]["o"][2])
        R = np.array([[c, s], [-s, c]])
        dt = R @ (W[k]["tip"][-1, :2] - W[k]["tip"][0, :2])
        dp = R @ np.asarray(P[k][:2])
        return np.r_[dt * 1e3, dp * 1e3, P[k][2] * 1e3 * ARC, 1.0]
    X = np.array([phi(k) for k in range(len(W))])
    Ym = np.zeros((len(W), 3))
    for k in range(len(W)):
        c, s = math.cos(W[k]["o"][2]), math.sin(W[k]["o"][2])
        R = np.array([[c, s], [-s, c]])
        r_ = np.asarray(T[k]) - np.asarray(P[k])
        Ym[k] = np.r_[R @ r_[:2] * 1e3, r_[2] * 1e3 * ARC]
    out = np.array(P, float).copy()
    coefs = {}
    for r in np.unique(runs):
        tr = runs != r
        A = X[tr]
        Wr = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ Ym[tr])
        coefs[r] = Wr
        for k in np.where(runs == r)[0]:
            y = X[k] @ Wr
            c, s = math.cos(W[k]["o"][2]), math.sin(W[k]["o"][2])
            R = np.array([[c, -s], [s, c]])
            out[k, :2] += R @ y[:2] / 1e3
            out[k, 2] += y[2] / 1e3 / ARC
    return out, coefs


def clean_b(W, runs, pushes):
    """causal session offset per window from CLEAN push windows of the run's earlier pushes."""
    import contact_bias as CB
    ev = {}
    for k, w in enumerate(W):
        if w["lab"] != "push":
            continue
        tip, o = w["tip"], w["o"]
        P = w["track"]
        best = None
        for q in range(len(tip)):
            g, n = CB.gap_and_normal(tip[q, :2], (float(P[q, 0]), float(P[q, 1]), float(P[q, 2])))
            if best is None or g < best[0]:
                best = (g, n)
        ev.setdefault(runs[k], []).append((pushes[k], dict(g=best[0], n=best[1].tolist(), psi=0.0)))
    out = []
    for k, w in enumerate(W):
        pn = int(w["pd"].rsplit("_", 1)[-1])
        e = [x for (p, x) in ev.get(runs[k], []) if int(p.rsplit("_", 1)[-1]) < pn]
        out.append(CB.solve(e, "world") if len(e) >= 4 else np.zeros(2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clean")
    ap.add_argument("out")
    ap.add_argument("--rr", required=True)
    ap.add_argument("--target", default="s", choices=["s", "fg", "raw"])
    ap.add_argument("--labels", default="push,still")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--lcs-grid", action="store_true")
    ap.add_argument("--min-net", type=float, default=4.0, help="push windows: net >= this [mm] (sensitivity)")
    a = ap.parse_args()
    rows = json.load(open(a.clean))
    labs = a.labels.split(",")
    lab_key = "lab_fg" if a.target == "fg" else "lab"
    W = [r for r in rows if r.get(lab_key) in labs and (r.get(lab_key) != "push" or r["net"] >= a.min_net)]
    rr = {}
    for run, d in json.load(open(a.rr)).items():
        for x in d["windows"]:
            rr[(x["pd"], x["i"])] = x
    cache = {}
    for w in W:
        if w["pd"] not in cache:
            z = np.load(os.path.join(w["pd"], "traj.npz"), allow_pickle=True)
            s = json.load(open(os.path.join(w["pd"], "summary.json")))
            cache[w["pd"]] = (np.c_[z["obj"][:, :2], np.unwrap(z["yaw"])], z["ee"].astype(float),
                              np.array(s.get("others") or [NB_FAR], float))
        P, E, oth = cache[w["pd"]]
        i = w["i"]
        w["o"] = P[i].tolist()
        w["track"] = P[i:i + 7]
        w["tip"] = E[i:i + 7]
        nb = oth[np.argmin(np.linalg.norm(oth[:, :2] - P[i, :2], axis=1))]
        w["nb"] = NB_FAR if np.linalg.norm(nb[:2] - P[i, :2]) < 0.004 else nb.tolist()
    T = np.array([w["d_fg"] if a.target == "fg" else (w["d_raw"] if a.target == "raw" else w["d_s"]) for w in W])
    runs = np.array([os.path.basename(os.path.dirname(w["pd"])) for w in W])
    pushes = np.array([w["pd"] for w in W])
    ispush = np.array([w[lab_key] == "push" for w in W])
    print(f"{len(W)} windows: push {ispush.sum()} ({len(set(pushes[ispush]))} pushes), still {(~ispush).sum()}; target {a.target}", flush=True)

    res = {}            # name -> per-window error
    predP = {}
    Z = np.zeros((len(W), 3))
    predP["none"] = Z
    predP["lcs"] = np.array([rr[(w["pd"], w["i"])]["pred0"] for w in W])
    predP["lcs_gap_online"] = np.array([rr[(w["pd"], w["i"])]["pred"] for w in W])
    base_qs = dict(dr=0.0, dw=0.0, dl=0.0, mu=0.2, cs=1.0)
    predP["qs"] = run_grid("qs", W, [base_qs], a.workers)[0]
    for k in list(predP):
        res[k] = err(predP[k], T)

    # --- LORO fits of physical parameters (quasi-static model)
    DR = [-0.003, -0.002, -0.001, 0.0, 0.001, 0.002, 0.003]
    MU = [0.1, 0.2, 0.4, 0.8]
    DW = [-0.001, 0.0, 0.001, 0.002]
    DL = [-0.002, 0.0, 0.002, 0.004]
    CS = [0.6, 1.0, 1.6]
    fits = {
        "qs_fit_dr": [dict(base_qs, dr=x) for x in DR],
        "qs_fit_mu": [dict(base_qs, mu=x) for x in MU],
        "qs_fit_outline": [dict(base_qs, dw=x, dl=y) for x in DW for y in DL],
        "qs_fit_cs": [dict(base_qs, cs=x) for x in CS],
        "qs_fit_all": [dict(dr=r, mu=m, dw=x, dl=y, cs=c) for r, m, x, y, c in itertools.product(DR, MU, DW, DL, CS)],
    }
    picks = {}
    allg = fits["qs_fit_all"]
    print(f"qs grid {len(allg)} points ...", flush=True)
    G = run_grid("qs", W, allg, a.workers)
    Eall = [err(p, T) for p in G]
    keyidx = {json.dumps(th, sort_keys=True): n for n, th in enumerate(allg)}
    for name, grid in fits.items():
        ids = [keyidx[json.dumps(th, sort_keys=True)] for th in grid]
        e, pick = loro([G[n] for n in ids], [Eall[n] for n in ids], runs, np.ones(len(W), bool))
        res[name] = e
        picks[name] = {r: grid[g] for r, g in pick.items()}
        P_ = np.zeros((len(W), 3))
        for r, g in pick.items():
            P_[runs == r] = G[ids[g]][runs == r]
        predP[name] = P_
    # in-sample best (upper bound on what a constant parameter set can do)
    gbest = int(np.argmin([e.sum() for e in Eall]))
    res["qs_best_insample"] = Eall[gbest]
    picks["qs_best_insample"] = allg[gbest]

    # --- constant world offset (LORO) and causal clean session offset
    OFF = [-0.004, -0.002, 0.0, 0.002, 0.004]
    gb = []
    for dx in OFF:
        for dy in OFF:
            for w in W:
                w["b"] = (dx, dy)
            gb.append(((dx, dy), run_grid("qs", W, [base_qs], a.workers)[0]))
    e, pick = loro([g for _, g in gb], [err(g, T) for _, g in gb], runs, np.ones(len(W), bool))
    res["qs_fit_b_const"] = e
    picks["qs_fit_b_const"] = {r: gb[g][0] for r, g in pick.items()}
    bc = clean_b(W, runs, pushes)
    for w, b in zip(W, bc):
        w["b"] = tuple(b)
    predP["qs+b_clean"] = run_grid("qs", W, [base_qs], a.workers)[0]
    res["qs+b_clean"] = err(predP["qs+b_clean"], T)
    predP["lcs+b_clean"] = run_grid("lcs", W, [dict(dr=0.0, mu_e=0.2, mu_g=0.46, dw=0.0, dl=0.0)], a.workers)[0]
    res["lcs+b_clean"] = err(predP["lcs+b_clean"], T)
    for w in W:
        w["b"] = (0.0, 0.0)

    # --- no-penetration interface: the measured tip cannot start inside the pin (a pin does not move without contact;
    # a penetrating measurement is a perception error). Per window: tip path shifted out along the outline normal by
    # max(0, -gap at the window start). No parameters.
    import contact_bias as CB
    bnp = []
    for w in W:
        g0, n0 = CB.gap_and_normal(w["tip"][0, :2], tuple(map(float, w["o"])))
        bnp.append(tuple(max(0.0, -g0) * n0))
    for w, b in zip(W, bnp):
        w["b"] = b
    predP["lcs_nopen"] = run_grid("lcs", W, [dict(dr=0.0, mu_e=0.2, mu_g=0.46, dw=0.0, dl=0.0)], a.workers)[0]
    predP["qs_nopen"] = run_grid("qs", W, [base_qs], a.workers)[0]
    for k in ("lcs_nopen", "qs_nopen"):
        res[k] = err(predP[k], T)
    for w in W:
        w["b"] = (0.0, 0.0)

    # --- LCS physical-parameter grid (LORO), raw and no-penetration tips
    for tag in (("", "_nopen") if a.lcs_grid else ()):
        for w, b in zip(W, bnp):
            w["b"] = b if tag else (0.0, 0.0)
        lg = [dict(dr=r, mu_e=m, mu_g=g, dw=x, dl=y) for r, m, g, x, y in itertools.product(
            [-0.002, -0.001, 0.0, 0.001, 0.002], [0.1, 0.2, 0.4], [0.25, 0.46, 0.8], [0.0, 0.001], [0.0, 0.002])]
        print(f"lcs grid {len(lg)} points ...", flush=True)
        GL = run_grid("lcs", W, lg, a.workers)
        EL = [np.nan_to_num(err(p, T), nan=1e4) for p in GL]
        e, pick = loro(GL, EL, runs, np.ones(len(W), bool))
        res["lcs_fit_all" + tag] = e
        picks["lcs_fit_all" + tag] = {r: lg[g] for r, g in pick.items()}
        for nm, cond in (("dr", lambda th: th["dw"] == 0 and th["dl"] == 0 and th["mu_g"] == 0.46 and th["mu_e"] == 0.2),
                         ("mu_e", lambda th: th["dw"] == 0 and th["dl"] == 0 and th["mu_g"] == 0.46 and th["dr"] == 0),
                         ("mu_g", lambda th: th["dw"] == 0 and th["dl"] == 0 and th["mu_e"] == 0.2 and th["dr"] == 0),
                         ("outline", lambda th: th["dr"] == 0 and th["mu_g"] == 0.46 and th["mu_e"] == 0.2)):
            sub = [n for n, th in enumerate(lg) if cond(th)]
            e, pick = loro([GL[n] for n in sub], [EL[n] for n in sub], runs, np.ones(len(W), bool))
            res[f"lcs_fit_{nm}{tag}"] = e
            picks[f"lcs_fit_{nm}{tag}"] = {r: lg[sub[g]] for r, g in pick.items()}
        gbl = int(np.argmin([x.sum() for x in EL]))
        res["lcs_best_insample" + tag] = EL[gbl]
        picks["lcs_best_insample" + tag] = lg[gbl]
        P_ = np.zeros((len(W), 3))
        for r, g in picks["lcs_fit_all" + tag].items():
            P_[runs == r] = GL[lg.index(g)][runs == r]
        predP["lcs_fit_all" + tag] = P_
    for w in W:
        w["b"] = (0.0, 0.0)

    # --- smooth ridge residual (LORO) on top of lcs and qs
    coef_out = {}
    for base in ("lcs", "qs", "lcs_nopen", "qs_nopen"):
        for alpha in (10.0, 100.0, 1000.0):
            P_, cf = ridge_res(predP[base], T, W, runs, alpha)
            res[f"{base}+res_a{alpha:g}"] = err(P_, T)
            coef_out[f"{base}_a{alpha:g}"] = np.mean([c for c in cf.values()], axis=0)
    for k, c in coef_out.items():
        if k.endswith("a100"):
            print(f"  ridge residual {k}: rows = [tip dx, tip dy, pred dx, pred dy, pred yaw arc, 1] (pin frame, mm) -> "
                  f"cols (dx, dy, yaw arc):\n" + np.array2string(c, precision=2, suppress_small=True))

    # --- report
    def line(name, ref="lcs"):
        e = res[name]
        d_all = boot(e - res[ref], pushes)
        d_p = boot((e - res[ref])[ispush], pushes[ispush])
        return (f"  {name:22s} push {e[ispush].mean():6.1f}  still {e[~ispush].mean():5.2f}  all {e.mean():5.2f} | vs {ref}: "
                f"push {d_p[0]:+6.1f} [{d_p[1]:+.1f}, {d_p[2]:+.1f}] P>=0 {d_p[3]:.2f}; all {d_all[0]:+.2f} "
                f"[{d_all[1]:+.2f}, {d_all[2]:+.2f}] P>=0 {d_all[3]:.2f}")
    print("MSE mm^2 (x, y, yaw arc); bootstrap over pushes, 95 % CI")
    for name in res:
        print(line(name), flush=True)
    # diagnostics on push windows
    for name in [k for k in ("lcs", "qs", "lcs_gap_online", "lcs_nopen", "qs_nopen", "lcs_fit_all_nopen") if k in predP]:
        Pm = to_mm(predP[name])[ispush]
        Tm = to_mm(T)[ispush]
        pt, tt = np.linalg.norm(Pm[:, :2], axis=1), np.linalg.norm(Tm[:, :2], axis=1)
        ok = pt > 0.5
        ang = np.degrees(np.arccos(np.clip(np.sum(Pm[ok, :2] * Tm[ok, :2], 1) / (pt[ok] * tt[ok]), -1, 1)))
        print(f"  [{name}] push windows: predicted travel / real p50 {np.median(pt / tt):.2f}, predicted < 0.5 mm in "
              f"{100 * np.mean(~ok):.0f} %, direction error p50 {np.median(ang) if ok.any() else float('nan'):.0f} deg; "
              f"still windows predicted >= 1 mm in {100 * np.mean(np.linalg.norm(to_mm(predP[name])[~ispush, :2], axis=1) >= 1):.0f} %")
    print("picks:", json.dumps({k: v for k, v in picks.items()}, default=str)[:3000])
    json.dump(dict(res={k: v.tolist() for k, v in res.items()}, picks=picks, runs=runs.tolist(), pushes=pushes.tolist(),
                   ispush=ispush.tolist(), pred={k: np.asarray(v).tolist() for k, v in predP.items()}, target=T.tolist()),
              open(a.out, "w"), default=str)


if __name__ == "__main__":
    main()
