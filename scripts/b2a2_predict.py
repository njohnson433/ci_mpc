"""CI-MPC stage B2a v2 (pre-registered in PROGRESS before scoring): forward prediction with the dynamic arm model.
Arm (b2a0_arm_dynamics.py --lam 1): Lambda(q) x'' = clip(K (u - x) - D (v - v_d) - I + ff, 18 N) + F_fc + b - F_s tanh(v/v_eps)
  + F_contact(x), with Lambda(q), the controller damping D, its integrator I and friction compensation F_fc from the
  trace (b2_trace.py), F_s and b fitted on the fit episodes' free space only. Contact: the rounded-primitive SDF
  (sdf_mpc.py, rho 20 um), softplus normal force; orientation held at the measured one, the peg from the known in-hand
  pose (peg_truth.npz). Sub-stepped at the trace rate (240 Hz) over 0.1 s (one step) and 0.6 s (6 steps).
Baselines: contacts off; hole 0.5 / 2 mm off in x. Sets: transitional / flat-face as B2a.
    python3 scripts/b2a2_predict.py --fit EP... --score EP...
"""
import argparse
import os
import re
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "ci_mpc_planner"))
import wrist_csv  # noqa: E402
from ci_mpc_planner.sdf_mpc import HoleSpec, PlantParams, hole_sdf  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--fit", nargs="+", required=True)
p.add_argument("--score", nargs="+", required=True)
p.add_argument("--implicit", type=int, default=1, help="linearly implicit contact / spring / damper step (1; B2a v2 as "
               "registered used explicit = 0, unstable for stiff multi-point contact)")
p.add_argument("--truth-dt", type=float, default=0.0, help="v4: drop samples whose nearest peg_truth row is further than this "
               "[s] (0 = off, v3; v3's factory flat face used 0.6-2.1 s-old pre-grasp truth)")
p.add_argument("--held-tol", type=float, default=0.0, help="v4: drop samples where |peg - TCP| (truth) is further than this "
               "[m] from its episode median, i.e. the peg is not held yet (0 = off)")
p.add_argument("--guard-subset", type=int, default=0, help="v4: wrong-geometry guards (0.5 / 2 mm) only on samples whose wrong "
               "contact set differs from the true one (as B1 v3 M4); 2 = where the wrong geometry's contact force at the\n"
               "sample differs by > --guard-df; 0 = all samples (v3)")
p.add_argument("--mu", type=float, default=0.0, help="v5: Coulomb friction in the contact (SdfPlant: 0.75); 0 = normal only (v2-v4)")
p.add_argument("--mu-veps", type=float, default=2e-4, help="v5: friction regularization [m/s] (SdfPlant's 2e-5 m per 0.1 s step)")
p.add_argument("--arm-veps", type=float, default=2e-3, help="arm friction tanh width [m/s] (2e-3 = v2-v5 dev; narrower = closer to\n"
               "stiction: the stuck in-bore samples are held by the arm, not the contact)")
p.add_argument("--buckets", type=int, default=1, help="print the transitional set split by tip depth (in bore > 1 mm, 0.1-1 mm, face,\n"
               "above) and the in-bore stuck subset (> 1 mm deep, logged 6-step sink < 0.1 mm); report only")
p.add_argument("--guard-df", type=float, default=1.0, help="v4 --guard-subset 2: contact force difference [N]")
args = p.parse_args()
V_EPS, STEP, H = args.arm_veps, 0.1, 6
HOLES = {"factory": HoleSpec(R=0.0045, depth=0.025, chamfer=0.001),
         "dev": HoleSpec(R=0.00405, depth=0.015, chamfer=0.0, block_half=0.015)}
PEG = {"factory": (0.003993, 0.0005), "dev": (0.004, 0.0005)}
PRM = PlantParams()


def qrot(q):  # xyzw
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def peg_local(a, pc, n=24):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda r, z: np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full(n, z)])  # noqa: E731
    return np.vstack([ring(a - pc, 0), ring(a, pc), ring(0.5 * (a - pc), 0)] + [ring(a, z) for z in (0.002, 0.004, 0.007, 0.01)]
                     + [[[0.0, 0.0, 0.0]]])


def load(ep):
    kind = "dev" if "dev" in os.path.basename(ep) else "factory"
    tr = np.load(os.path.join(ep, "trace6.npz"))
    t = tr["t"] + tr["t0"]
    dt = np.median(np.diff(t))
    v = np.gradient(tr["x"], t, axis=0)
    I = np.zeros_like(tr["x"])  # the controller integrator, reconstructed (b2a0_arm_dynamics.py)
    for k in range(1, len(t)):
        e = tr["x"][k - 1] - tr["cmd"][k - 1]
        en = tr["integral"][k - 1] > 0.5
        acc = en & (np.linalg.norm(v[k - 1]) < 0.01) & (np.abs(e) < 0.003)
        I[k] = np.clip(np.where(acc, I[k - 1] + 3000.0 * e * dt, I[k - 1] * np.exp(-(2.0 if en else 5.0) * dt)), -8, 8)
    Dc = 2.0 * np.sqrt(np.maximum(tr["K"][:, :3], 0)) * np.sqrt(np.maximum(tr["lambda_ctrl_diag"][:, :3], 0))
    D = np.where(tr["D"][:, :3] > 0, tr["D"][:, :3], Dc)
    tw, fw, _ = wrist_csv.load(os.path.join(ep, "wrist_ft.csv"))
    pt = np.load(os.path.join(ep, "peg_truth.npz"))["log"]
    run = os.path.join(ep, "run.out")
    hole = np.array([float(v_) for v_ in re.search(r"HOLE opening at \[([^\]]*)\]", open(run).read()).group(1).split()])
    E = {"kind": kind, "t": t, "dt": dt, "x": tr["x"], "v": v, "u": tr["cmd"], "vd": tr["twist_d"][:, :3], "ff": tr["ff"],
         "K": tr["K"][:, :3], "D": D, "I": I, "Ffc": tr["F_fc"][:, :3], "Lam": tr["Lambda_t"], "q": tr["q_xyzw"],
         "tw": tw, "fw": fw, "pt": pt, "hole": hole, "n": int(round(STEP / dt))}
    return E


def peg_geom(E, i):
    """-> (R_tcp, R_rel, off) of the peg at trace index i (known in-hand pose)."""
    j = np.argmin(abs(E["pt"][:, 0] - E["t"][i]))
    R = qrot(E["q"][i])
    Rp = qrot([E["pt"][j, 12], E["pt"][j, 13], E["pt"][j, 14], E["pt"][j, 11]])
    return R, R.T @ Rp, R.T @ (E["pt"][j, 8:11] - E["pt"][j, 1:4])


def contact(E, x, g, dxh, v=None):
    R, Rrel, off = g
    W = x + R @ off + peg_local(*PEG[E["kind"]]) @ (R @ Rrel).T
    phi, n = hole_sdf(W - (E["hole"] + [dxh, 0, 0]), HOLES[E["kind"]])
    fn = PRM.k_c * PRM.eps * np.logaddexp(0.0, -phi / PRM.eps)
    f = fn[:, None] * n
    if args.mu > 0 and v is not None:  # regularized Coulomb at each point (orientation held: point velocity = v), as SdfPlant
        vt = v[None, :] - np.sum(v[None, :] * n, 1, keepdims=True) * n
        f = f - args.mu * fn[:, None] * vt / np.sqrt(np.sum(vt * vt, 1, keepdims=True) + args.mu_veps ** 2)
    return f.sum(0), phi, n


def simulate(E, i, steps, Fs, b, contacts=True, dxh=0.0):
    x, v, dt = E["x"][i].copy(), E["v"][i].copy(), E["dt"]
    g = peg_geom(E, i)
    for k in range(i, i + steps * E["n"]):
        F = np.clip(E["K"][k] * (E["u"][k] - x) - E["D"][k] * (v - E["vd"][k]) - E["I"][k] + E["ff"][k], -18.0, 18.0)
        F = F + E["Ffc"][k] + b - Fs * np.tanh(v / V_EPS)
        if not args.implicit:  # explicit (B2a v2 as registered: unstable for stiff multi-point contact)
            if contacts:
                F = F + contact(E, x, g, dxh, v)[0]
            v = v + np.linalg.solve(E["Lam"][k], F) * dt
            x = x + v * dt
            continue
        # linearly implicit Euler on the stiff terms: (Lam - dt Jv - dt^2 Jx) dv = dt (F + dt Jx v)
        Jx = -np.diag(E["K"][k])
        Jv = -np.diag(E["D"][k])
        if V_EPS < 2e-3:  # a narrow arm friction is stiff in v: implicit too (off at the v2-v5 default, so those scores reproduce)
            Jv = Jv - np.diag(Fs / V_EPS / np.cosh(np.clip(v / V_EPS, -30, 30)) ** 2)
        if contacts:
            Fc = contact(E, x, g, dxh, v)[0]
            F = F + Fc
            h = 1e-6
            Jx = Jx + np.stack([(contact(E, x + e, g, dxh, v)[0] - Fc) / h for e in np.eye(3) * h], 1)
            if args.mu > 0:  # friction is stiff in v (mu f_n / v_eps ~ 1e4 N s/m): into the implicit velocity Jacobian
                Jv = Jv + np.stack([(contact(E, x, g, dxh, v + e)[0] - Fc) / h for e in np.eye(3) * h], 1)
        A = E["Lam"][k] - dt * Jv - dt * dt * Jx
        v = v + np.linalg.solve(A, dt * (F + dt * Jx @ v))
        x = x + v * dt
    return x, i + steps * E["n"], v


def wrist_F(E, i):
    tk = E["t"][i]
    m = (E["tw"] >= tk - 0.05) & (E["tw"] <= tk + 0.05)
    return -(E["fw"][m].mean(0) - E["tare"]) if m.sum() else np.full(3, np.nan)


# --- arm friction / bias on the fit episodes' free space (contacts off; |wrist F| < 0.3 N over the window)
fit = [load(ep) for ep in args.fit]
for E in fit + []:
    E["tare"] = np.median(E["fw"][: len(E["fw"]) // 10], 0)
starts = []
for E in fit:
    Fw = np.stack([np.interp(E["t"], E["tw"], E["fw"][:, k]) for k in range(3)], 1) - E["tare"]
    free = np.linalg.norm(Fw, axis=1) < 0.3
    starts += [(E, i) for i in range(5, len(E["t"]) - E["n"] - 1, E["n"]) if free[i:i + E["n"] + 1].all()]
sol = least_squares(lambda th: np.concatenate([(simulate(E, i, 1, np.abs(th[:3]), th[3:], contacts=False)[0]
                                                - E["x"][i + E["n"]]) * 1000 for E, i in starts]),
                    np.r_[1.0, 1.0, 1.0, 0, 0, 0], bounds=([0, 0, 0, -10, -10, -10], [20, 20, 20, 10, 10, 10]))
Fs, b = np.abs(sol.x[:3]), sol.x[3:]
print(f"arm fit on {len(starts)} free windows: F_s {np.round(Fs, 2)} N, b {np.round(b, 2)} N, one-step RMS "
      f"{np.round(np.sqrt((sol.fun.reshape(-1, 3) ** 2).mean(0)), 3)} mm")

# --- score
proceed = {}
for kind in ("factory", "dev"):
    eps_ = [load(ep) for ep in args.score if ("dev" in os.path.basename(ep)) == (kind == "dev")]
    rows = {"trans": [], "flat": []}
    meds = {}
    for E in eps_:
        dpt = np.linalg.norm(E["pt"][:, 8:11] - E["pt"][:, 1:4], axis=1)
        E["held_d"] = np.median(dpt)
        air = []  # tare: the wrist force while the geometry puts the peg > 3 mm from every surface
        for i in range(0, len(E["t"]), 24):
            _, phi, _ = contact(E, E["x"][i], peg_geom(E, i), 0.0)
            if phi.min() > 3e-3:
                m = (E["tw"] >= E["t"][i] - 0.05) & (E["tw"] <= E["t"][i] + 0.05)
                if m.any():
                    air.append(E["fw"][m].mean(0))
        E["tare"] = np.median(air, 0) if air else np.zeros(3)
        for i in range(24, len(E["t"]) - H * E["n"] - 2, 48):  # samples every 0.2 s
            _, phi, n = contact(E, E["x"][i], peg_geom(E, i), 0.0)
            c = phi < 2e-4
            if not c.any():
                continue
            cls = "trans" if (np.abs(n[c, 2]) < 0.9).any() else "flat"
            j = np.argmin(abs(E["pt"][:, 0] - E["t"][i]))
            if args.truth_dt > 0 and abs(E["pt"][j, 0] - E["t"][i]) > args.truth_dt:
                continue
            if args.held_tol > 0 and abs(np.linalg.norm(E["pt"][j, 8:11] - E["pt"][j, 1:4]) - E["held_d"]) > args.held_tol:
                continue
            r = {}
            Fc0 = contact(E, E["x"][i], peg_geom(E, i), 0.0)[0]
            for dxh_, key in ((0.0005, "diff05"), (0.002, "diff2")):  # does the wrong hole change the contacts here?
                Fw_, phw, _ = contact(E, E["x"][i], peg_geom(E, i), dxh_)
                r[key] = (bool(((phw < 2e-4) != c).any()) if args.guard_subset != 2
                          else bool(np.linalg.norm(Fw_ - Fc0) > args.guard_df))
            for name, kw in (("sdf", {}), ("nocontact", {"contacts": False}), ("wrong05", {"dxh": 0.0005}), ("wrong2", {"dxh": 0.002})):
                x1, i1, _ = simulate(E, i, 1, Fs, b, **kw)
                x6, i6, v6 = simulate(E, i, H, Fs, b, **kw)
                F6 = contact(E, x6, peg_geom(E, i), kw.get("dxh", 0.0), v6)[0] if kw.get("contacts", True) else np.zeros(3)
                r[name] = (np.linalg.norm(x1 - E["x"][i1]) * 1000, np.linalg.norm(x6 - E["x"][i6]) * 1000, np.linalg.norm(F6 - wrist_F(E, i6)))
                r[name + "_dx6"] = x6 - E["x"][i]   # predicted 6-step displacement (decision metrics)
            r["log_dx6"] = E["x"][i6] - E["x"][i]
            g_ = peg_geom(E, i)
            r["tipz"] = (E["x"][i] + g_[0] @ g_[2])[2] - E["hole"][2]
            rows[cls].append(r)
    for cls, rs in rows.items():
        if not rs:
            continue
        names = [k for k in rs[0] if not k.endswith("_dx6") and k not in ("diff05", "diff2", "tipz")]
        if args.buckets and cls == "trans":
            tz = np.array([r["tipz"] for r in rs]) * 1e3
            dz6 = np.array([r["log_dx6"][2] for r in rs]) * 1e3
            for lab, m_ in (("in bore > 1 mm", tz < -1.0), ("  of which stuck (logged sink < 0.1 mm)", (tz < -1.0) & (dz6 > -0.1)),
                            ("in bore 0.1-1 mm", (tz >= -1.0) & (tz < -0.1)), ("at the face +-0.1 mm", np.abs(tz) <= 0.1),
                            ("above the face", tz > 0.1)):
                if m_.any():
                    q = [r for r, k_ in zip(rs, m_) if k_]
                    md = {k: np.median([r[k] for r in q], 0) for k in ("sdf", "nocontact", "wrong2")}
                    print(f"   bucket {lab}: n {m_.sum()}: sdf {md['sdf'][0]:.3f} / {md['sdf'][1]:.3f} mm | nocontact "
                          f"{md['nocontact'][0]:.3f} / {md['nocontact'][1]:.3f} | wrong2 {md['wrong2'][0]:.3f} / {md['wrong2'][1]:.3f}")
        med = {k: np.nanmedian([r[k] for r in rs], 0) for k in names}
        print(f"{kind} {cls} (n {len(rs)}): " + " | ".join(f"{k}: 1-step {v_[0]:.3f} mm, 6-step {v_[1]:.3f} mm, F6 {v_[2]:.2f} N" for k, v_ in med.items()))
        # decision metrics: DM1 deeper (tip sinks > 0.1 mm over 6 steps) vs stall, balanced accuracy; DM2 lateral sign
        # agreement where the logged lateral displacement > 0.05 mm
        log = np.array([r["log_dx6"] for r in rs])
        deep = log[:, 2] < -1e-4
        lat = np.linalg.norm(log[:, :2], axis=1) > 5e-5
        dm = {}
        for k in names:
            pr = np.array([r[k + "_dx6"] for r in rs])
            pd = pr[:, 2] < -1e-4
            tpr = np.mean(pd[deep]) if deep.any() else np.nan
            tnr = np.mean(~pd[~deep]) if (~deep).any() else np.nan
            agree = np.mean(np.sum(pr[lat, :2] * log[lat, :2], 1) > 0) if lat.any() else np.nan
            dm[k] = (np.nanmean([tpr, tnr]), agree)
        print(f"   decision (deeper {deep.sum()} / stall {(~deep).sum()}, lateral n {lat.sum()}): " +
              " | ".join(f"{k}: DM1 {v_[0]:.2f}, DM2 {v_[1]:.2f}" for k, v_ in dm.items()))
        meds[cls] = med
        if cls == "trans":
            s_, a_, w_ = med["sdf"], med["nocontact"], med["wrong05"]
            w2 = med["wrong2"]
            if args.guard_subset:  # the wrong-geometry ratios on the samples where that geometry's contacts differ
                for key, wk in (("diff05", "wrong05"), ("diff2", "wrong2")):
                    sub = [r for r in rs if r[key]]
                    ms = np.nanmedian([r["sdf"] for r in sub], 0) if sub else np.full(3, np.nan)
                    mw = np.nanmedian([r[wk] for r in sub], 0) if sub else np.full(3, np.nan)
                    print(f"   guard subset {wk} (contacts differ, n {len(sub)} of {len(rs)}): sdf {ms[0]:.3f} / {ms[1]:.3f} mm, "
                          f"F6 {ms[2]:.2f} N vs {wk} {mw[0]:.3f} / {mw[1]:.3f} mm, F6 {mw[2]:.2f} N")
                    if wk == "wrong05":
                        s05, w_ = ms, mw
                    else:
                        s2, w2 = ms, mw
            else:
                s05 = s2 = s_
            dms, dma = dm["sdf"], dm["nocontact"]
            print(f"   DM targets: DM1 {'PASS' if dms[0] >= 0.75 and dms[0] >= dma[0] + 0.10 else 'FAIL'}, DM2 "
                  f"{'PASS' if dms[1] >= 0.75 and dms[1] >= dma[1] + 0.10 else 'FAIL'} | proceed parts: vs no-contact "
                  f"{s_[0] <= 0.7 * a_[0] and s_[1] <= 0.7 * a_[1]}, vs wrong 2 mm {s2[0] <= 0.7 * w2[0] and s2[1] <= 0.7 * w2[1]} "
                  "(+ the flat face: see 'proceed rule' below)")
            ok = (len(rs) >= 50 and s_[0] <= 0.7 * a_[0] and s05[0] <= 0.7 * w_[0] and s_[1] <= 0.7 * a_[1]
                  and s05[1] <= 0.7 * w_[1] and s05[2] <= 0.7 * w_[2])
            proceed[kind] = (s_[0] <= 0.7 * a_[0] and s_[1] <= 0.7 * a_[1] and s2[0] <= 0.7 * w2[0] and s2[1] <= 0.7 * w2[1])
            print(f"   -> B2a v2 {kind}: {'PASS' if ok else ('UNTESTABLE' if len(rs) < 50 else 'FAIL')} (vs no-contact "
                  f"{s_[0] / a_[0]:.2f} / {s_[1] / a_[1]:.2f}; vs wrong 0.5 mm {s05[0] / w_[0]:.2f} / {s05[1] / w_[1]:.2f}, F6 {s05[2] / w_[2]:.2f})")
    if "trans" in meds and "flat" in meds:  # the proceed rule's flat-face part (v3's line omitted it)
        fl = meds["flat"]["sdf"][0] <= meds["flat"]["nocontact"][0]
        print(f"   proceed rule {kind}: trans vs no-contact and 2 mm guard {proceed.get(kind)}, flat face SDF <= no-contact "
              f"{fl} ({meds['flat']['sdf'][0]:.3f} vs {meds['flat']['nocontact'][0]:.3f} mm) -> "
              f"{'PASS' if proceed.get(kind) and fl else 'FAIL'}")
