"""(2026-12-02) Does the pin's ground-support model cause the phantom plans (forecast pin moves, planned tip does not)?
Logged C3 states with the tip close behind the pin (surface gap <= 8 mm), R1844 planner settings (PA weights, ADMM 3,
rho 3, s 0.043, seed_oo, nearest neighbour modelled), ground support 'best' (3-point triangle, default) vs 'corners'
vs 'all'. PA's exact sim (S3e): a near-collinear 3-point tripod makes these plans on PA's own T.
    support_test.py <push dir> [<push dir> ...]"""
import sys, os, json, math, numpy as np
dirs = sys.argv[1:]
sys.argv = [sys.argv[0], dirs[0], "0.5", "0"]
exec(open(os.path.join(os.path.dirname(__file__), 'multi_forces.py')).read().split("tot={}")[0])
from ci_mpc_planner.c3plus.lcs import ObjectGeometry as OG

def gapp(pt, pose): return 1e3 * (min(near_pt(np.asarray(pt[:2]), Q)[0] for Q in DC.pin_polys(tuple(pose))) - 0.00306)

VARS = os.environ.get("VARS", "best,corners,all").split(",")
res = {k: [] for k in VARS}
for p in dirs:
    D = [json.loads(l) for l in open(f"{p}/dash.jsonl")]; s = json.load(open(f"{p}/summary.json"))
    g = np.array([float(v) for v in s['args']['goal'][0].split(',')]); g[2] = math.radians(g[2])
    others = np.array(s['others'])
    P = [d['data'] for d in D if d['type'] == 'plan' and d['data']['mode'] == 'c3']
    S = [d for d in P if 0 <= gapp(np.array(d['ee'])[0], np.array(d['obj'])[0]) <= 8]
    S = S[::max(1, len(S) // 10)][:10]
    for d in S:
        o = np.array(d['obj'][0]); e = np.array(d['ee'][0])
        nb = others[np.argmin(np.linalg.norm(others[:, :2] - o[:2], axis=1))]
        u = g[:2] - o[:2]; u /= np.linalg.norm(u)
        line = []
        for sup in res:
            c, geo = make()
            c.cp.w_Q, c.cp.w_Q_pos, c.cp.g_scale = 80.0, 50.0, 1.0
            c.cp.buffer_distance, c.cp.sample_clearance = 0.008, 0.0075
            c.c3.o.admm_iter, c.c3.o.rho_scale, c.c3.o.seed_oo = 3, 3.0, True
            if sup.startswith("admm"):   # ground support default, ADMM iterations varied
                c.c3.o.admm_iter = int(sup[4:]); geo = OG(make_object("pin", c.pp.m_obj), c.pp.n_ground, "best")
            else:
                geo = OG(make_object("pin", c.pp.m_obj), c.pp.n_ground, sup)
            c.geom = geo; c.fac.geom = geo; c.fac_fine.geom = geo
            c.reset_goal(g[:2], g[2])
            x = np.zeros(NX + 13); x[IQ] = quat_yaw(o[2]); x[IPO] = [o[0], o[1], geo.h]; x[IPE] = [e[0], e[1], 0.008]
            x[NX:NX + 4] = quat_yaw(nb[2]); x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]; c.set_extras([geo])
            xg = c._goal_state(x); Q, Rm = c._costs(x, xg); cost, plan = c._evaluate(x, Q, Rm, xg)
            if not np.isfinite(cost): line.append(f"{sup}: fail"); continue
            X = np.asarray(plan["X"])
            pin = 1e3 * (X[-1, 7:9] - X[0, 7:9]) @ u; tip = 1e3 * (X[-1, 0:2] - X[0, 0:2]) @ u
            Lb = c.fac.build(x); Ub = np.asarray(plan["U"]); Xr, _ = lcs_rollout(Lb, x, Ub, None)
            ex = 1e3 * (Xr[-1, 7:9] - Xr[0, 7:9]) @ u
            res[sup].append((pin, tip, ex))
            if sup == "best" and os.environ.get("ATTR"):
                L = c.fac.build(x); cts = c.fac.contacts(x); Lam = np.asarray(plan["Lam"]); U = np.asarray(plan["U"])
                row = {}
                for i, ct in enumerate(cts):
                    a, b = ct[5:7] if len(ct) > 5 else ("ee", 0)
                    key = f"{ct[4]}:{a}-{b}"
                    dv = sum((len(U) - k) * (L.D[16:18][:, 4 * i:4 * i + 4] @ Lam[k][4 * i:4 * i + 4]) for k in range(len(U)))
                    row[key] = row.get(key, 0) + float(dv @ u) * 1e3 * L.dt
                    if ct[4] in ("ee", "oo"):
                        print(f"        {key}: gap {1e3 * ct[0]:+.1f} mm, force impulse sum {float(np.sum(np.abs(Lam[:, 4 * i:4 * i + 4]))):.2e}", flush=True)
                dA = sum(((L.A @ X[k])[16:18] - X[k][16:18]) @ u for k in range(len(U))) * 1e3 * L.dt
                Xe, _ = lcs_rollout(L, x, U, None)
                rmax = max(np.abs(X[k + 1] - (L.A @ X[k] + L.B @ U[k] + L.D @ Lam[k] + L.d)).max() for k in range(len(U)))
                print(f"      exact LCS rollout of the planned inputs: pin {1e3 * (Xe[-1, 7:9] - Xe[0, 7:9]) @ u:+5.1f} mm, tip {1e3 * (Xe[-1, 0:2] - Xe[0, 0:2]) @ u:+5.1f} mm; plan dynamics residual max {rmax:.2e}", flush=True)
                print("      attribution (mm): " + ", ".join(f"{k_} {v_:+.2f}" for k_, v_ in sorted(row.items())) + f", A-drift {dA:+.2f}", flush=True)
            line.append(f"{sup}: pin {pin:+5.1f} (exact {ex:+5.1f}) tip {tip:+5.1f}")
        print(f"{os.path.basename(p)} gap {gapp(e, o):4.1f} mm | " + " | ".join(line), flush=True)
print("--- medians over states (mm along the goal; phantom = pin forecast >= 2 mm with tip < 2 mm)")
for sup, r in res.items():
    r = np.array(r)
    if len(r):
        ph = np.mean((r[:, 0] >= 2) & (r[:, 1] < 2))
        print(f"  {sup:8s} n {len(r)}: planned pin {np.median(r[:, 0]):+5.1f}, planned tip {np.median(r[:, 1]):+5.1f}, exact-rollout pin {np.median(r[:, 2]):+5.1f}, "
              f"|plan - exact| pin {np.median(np.abs(r[:, 0] - r[:, 2])):.1f} mm, phantom {100 * ph:.0f} %")
