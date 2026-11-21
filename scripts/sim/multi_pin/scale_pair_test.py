"""Per-contact LCS scaling vs C3+'s single global scale on the light-pin problems (src-f1, 2026-11-21).

Hypothesis: C3+'s failure on 22 g pins (single pin: tiny planned forces; + a neighbour: ADMM unconverged, the pin planned
backwards, phantom neighbour motion; identical in DAIRLab's pyc3 -> algorithmic) is a CONDITIONING problem: one scalar
s = ||A|| / ||D|| for all contact pairs (pusher-pin, pin-ground x3, neighbour-ground x3, pin-pin) of very different
dynamic influence. Test: C3Options.scale_vec = per-pair scaling, same problem / weights / ADMM schedule.

Metrics are PHYSICAL (the ADMM violation is in scaled units and not comparable across scalings):
  plan:     pin progress along the push direction [mm], neighbour displacement [mm] (phantom if > 0),
  rollout:  the plan's U fed through the exact LCP of the same (unscaled) LCS -> pin / neighbour [mm] (true physics),
  comp:     max |lam_j eta_j| of the plan in physical units, min lam / min eta (sign violations).
Run from this directory:  python3 scale_pair_test.py
"""
import sys, os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dair_test.py')).read().split('SC = dict')[0])
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402

PER = 4                                     # friction-cone edges per pair


def problem(multi):
    c, g = make(multi, "all", 12, 8, 1.73)
    x = np.zeros(NX); x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
    back = max(((q - pin[:2]) @ (-d)) for P_ in DC.pin_polys(pin)[:1] for q in P_)
    x[IPE] = [pin[0] - d[0] * (back + 0.0029 + 0.0005), pin[1] - d[1] * (back + 0.0029 + 0.0005), 0.008]
    if multi:
        xs = np.zeros(NX + 13); xs[:NX] = x; xs[NX:NX + 4] = quat_yaw(near[2]); xs[NX + 4:NX + 7] = [near[0], near[1], g.h]
        c.set_extras([g]); x = xs
    xg = c._goal_state(x); Q, Rm = c._costs(x, xg)
    L = c.fac.build(x)
    return c, x, xg, Q, Rm, L


def scalings(L):
    nl = L.D.shape[1]; P = nl // PER
    s_glob = np.linalg.norm(L.A) / np.linalg.norm(L.D)
    kinds = list(getattr(L, "kinds", None) or [])
    out = {"global (C3 default)": None}
    dn = np.array([np.linalg.norm(L.D[:, j * PER:(j + 1) * PER]) for j in range(P)])
    s_pair = np.linalg.norm(L.A) / (np.sqrt(P) * np.maximum(dn, 1e-12))       # per-pair version of C3's norm rule
    out["per-pair norm rule"] = np.repeat(s_pair, PER)
    en = np.array([np.linalg.norm(L.E[j * PER:(j + 1) * PER]) for j in range(P)])
    s_e = s_glob * np.median(en) / np.maximum(en, 1e-12)                      # balance the complementarity rows instead
    out["per-pair E-row balance"] = np.repeat(s_e, PER)
    for kname, f in (("ground", 0.1), ("ground", 10.0), ("ee", 0.1), ("ee", 10.0)):
        if kinds:
            v = np.array([f if k_ == kname else 1.0 for k_ in kinds])
            out[f"global x {f:g} on {kname} pairs"] = np.repeat(v * s_glob, PER)
    return out, kinds


def measure(c, x, L, plan, multi):
    X, U, Lam = np.asarray(plan["X"]), np.asarray(plan["U"]), np.asarray(plan["Lam"])
    prog = 1e3 * float((X[-1][IPO][:2] - x[IPO][:2]) @ d)
    nb = 1e3 * float(np.linalg.norm(X[-1][NX + 4:NX + 6] - x[NX + 4:NX + 6])) if multi else 0.0
    # true physics for the plan's inputs: exact LCP per step on the same (unscaled, frozen) LCS
    xr = x.copy()
    for k in range(len(U)):
        q = L.E @ xr + L.H @ U[k] + L.c
        lam = solve_lcp(L.F, q)
        xr = L.A @ xr + L.B @ U[k] + L.D @ lam + L.d
    prog_r = 1e3 * float((xr[IPO][:2] - x[IPO][:2]) @ d)
    nb_r = 1e3 * float(np.linalg.norm(xr[NX + 4:NX + 6] - x[NX + 4:NX + 6])) if multi else 0.0
    eta = np.stack([L.E @ X[k] + L.F @ Lam[k] + L.H @ U[k] + L.c for k in range(len(U))])
    comp = float(np.abs(Lam * eta).max())
    return dict(prog=prog, nb=nb, prog_r=prog_r, nb_r=nb_r, comp=comp, lam_min=float(Lam.min()), eta_min=float(eta.min()),
                u_xy=float(np.abs(U[:, :2]).max()), ok=plan["ok"], viol=plan["viol"][-1])


if __name__ == "__main__":
    for multi in (0, 1):
        c, x, xg, Q, Rm, L = problem(multi)
        sc, kinds = scalings(L)
        print(f"\n=== {'pin + neighbour' if multi else 'single pin'}: nx {L.A.shape[0]}, n_lam {L.D.shape[1]}, pairs {kinds}")
        for admm in (8, 16):
            for name, vec in sc.items():
                o = c.c3.o
                o.admm_iter, o.scale_vec = admm, vec
                plan = c.c3.solve(L, x, Q, Rm, Q, xg)
                r = measure(c, x, L, plan, multi)
                print(f"  admm {admm:2d} | {name:28s} | plan: pin {r['prog']:+6.1f} mm, nb {r['nb']:5.1f} mm | true-LCP rollout: pin "
                      f"{r['prog_r']:+6.1f}, nb {r['nb_r']:5.1f} | comp {r['comp']:.2e}, lam_min {r['lam_min']:+.1e}, eta_min "
                      f"{r['eta_min']:+.1e} | |u_xy| {r['u_xy']:.3f} N | qp {'ok' if r['ok'] else 'FAIL'}", flush=True)
        c.c3.o.scale_vec = None
