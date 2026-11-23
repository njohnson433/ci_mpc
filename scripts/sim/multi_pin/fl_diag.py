"""Criterion-2 failure mechanism (2026-11-23): in the fixed-load C3+ plan of the 11-19 two-pin case, which contact
variables move the untouched neighbour? Neighbour displacement over the plan split by contact kind / body via the
D columns (plan Lam), the sign of those forces, the projection's view (delta lam) and the ADMM violation per kind.
Run: python3 scripts/sim/multi_pin/fl_diag.py"""
import os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
exec(open('fl_plan.py').read().split('if __name__')[0])

for model in (sys.argv[1].split(",") if len(sys.argv) > 1 else ("fl", "fl+line")):
    for admm in (3, 8, 16):
        c, x, xg, Q, Rm, L = model_problem(1, model)
        o = c.c3.o; o.u_xy_max, o.u_z_max = 0.14 * L.dt, 0.003; o.admm_iter, o.rho_scale = admm, 1.73
        plan = c.c3.solve(L, x, Q, Rm, Q, xg)
        Lam, Lf = np.asarray(plan["Lam"]), np.asarray(plan["Lam_full"])
        rows = slice(NX + 4, NX + 6)                         # neighbour xy
        groups = {}
        cts = c.fac.contacts(x)
        for i, kd in enumerate(L.kinds):
            # body of the block: from the factory's (fixed-load-rewritten) contact list order is not exposed -> use D
            cols = slice(4 * i, 4 * i + 4)
            nbmove = 1e3 * sum(L.D[rows, cols] @ Lam[k, cols] for k in range(len(Lam)))
            pinmove = 1e3 * sum(L.D[IPO, cols][:2] @ Lam[k, cols] for k in range(len(Lam)))
            touches_nb = np.abs(L.D[rows, cols]).max() > 1e-12
            touches_pin = np.abs(L.D[IPO, cols][:2]).max() > 1e-12
            who = ("nb" if touches_nb and not touches_pin else "pin" if touches_pin and not touches_nb else
                   "both" if touches_nb else "-")
            key = f"{kd}:{who}"
            g = groups.setdefault(key, dict(nb=np.zeros(2), pin=np.zeros(2), lam_min=0.0, lam_max=0.0, dl_max=0.0, viol=0.0))
            g["nb"] += nbmove; g["pin"] += pinmove
            g["lam_min"] = min(g["lam_min"], float(Lam[:, cols].min())); g["lam_max"] = max(g["lam_max"], float(Lam[:, cols].max()))
            g["dl_max"] = max(g["dl_max"], float(Lf[:, cols].max()))
            g["viol"] = max(g["viol"], float(c.c3.viol_by[cols].max()))
        X = np.asarray(plan["X"])
        print(f"\n== {model} ADMM {admm}: viol {plan['viol'][-1]:.2f}; plan nb disp {1e3*(X[-1][rows]-x[rows])} mm, pin along d "
              f"{1e3*(X[-1][IPO][:2]-x[IPO][:2])@d:+.1f} mm")
        for k_, g in groups.items():
            if np.abs(g["nb"]).max() > 0.05 or np.abs(g["pin"]).max() > 0.05 or g["viol"] > 0.5:
                print(f"  {k_:10s} nb disp {np.round(g['nb'],2)} mm | pin disp {np.round(g['pin'],2)} mm | plan lam [{g['lam_min']:+.3f}, "
                      f"{g['lam_max']:+.3f}] | projected lam max {g['dl_max']:.3f} | viol {g['viol']:.2f}")
