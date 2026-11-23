import sys, json, math, numpy as np
exec(open("/home/njohnson/.claude/jobs/4881d0c6/tmp/sens.py").read().split("def main")[0])
from ci_mpc_planner.c3plus.lcs import quat_to_mat
def main():
    R = "/home/njohnson/ci_mpc_runs/real/mpc_free/pinpush_1749"
    rows = []
    for k in (1, 4, 5, 8):
        s = json.load(open(f"{R}/push_{k}/summary.json")); L = [json.loads(l) for l in open(f"{R}/push_{k}/log.jsonl") if l.strip()]
        others = [np.array(o, float) for o in s["others"]]; tg = s["declutter"]["target"]
        c, g = make(others, tg); c.cp.exec_pin_motion = True
        sw_ix = [i for i, l in enumerate(L) if l.get("reason") == "infeasible side"]
        for i in sw_ix[:5]:
            for j in (i - 2, i - 1):                      # the solves that counted as infeasible
                l = L[j]; sw = l.get("sw") or {}
                if not sw.get("obj") or l.get("mode") != "c3": continue
                ob = np.array(sw["obj"]); ee = np.array(sw["ee"])
                x = np.zeros(NX); x[IPE] = [ee[0], ee[1], 0.008]; x[IQ] = quat_yaw(ob[2]); x[IPO] = [ob[0], ob[1], g.h]
                xg = c._goal_state(x); Q, Rm = c._costs(x, xg); L_ = c.fac.build(x); p = c.c3.solve(L_, x, Q, Rm, Q, xg)
                X = np.asarray(p["X"]); disp = X[-1][IPO][:2] - ob[:2]
                R0 = quat_to_mat(x[IQ]); _, pt, n = g.nearest_to_sphere(x[IPE], R0, x[IPO]); n = np.array(n)[:2]; n /= np.linalg.norm(n)
                u = np.array(tg[:2]) - ob[:2]; u /= np.linalg.norm(u)
                side = float((ob[:2] - ee[:2]) @ u / (np.linalg.norm(ob[:2] - ee[:2]) + 1e-9))
                gap = float(np.linalg.norm(np.array(pt)[:2] - ee[:2]) - 0.0031)
                rows.append((k, l["t"], 1e3 * np.linalg.norm(disp), 1e3 * (disp @ n), 1e3 * (disp @ u), side, 1e3 * gap, float(n @ u)))
                print(f"push {k} t {l['t']:5.1f}: planned pin |disp| {1e3*np.linalg.norm(disp):5.1f} mm, along contact normal {1e3*(disp@n):+5.1f}, toward goal {1e3*(disp@u):+5.1f} | "
                      f"tip side cos {side:+.2f}, gap {1e3*gap:4.1f} mm, normal vs goal dir cos {n@u:+.2f}", flush=True)
    r = np.array(rows)
    if len(r):
        print(f"\n{len(r)} infeasible solves: |disp| median {np.median(r[:,2]):.1f} mm; disp<1 mm (plan does not move the pin) {np.mean(r[:,2]<1):.0%}; "
              f"along normal < 0 (true pull) {np.mean(r[:,3]<0):.0%}; normal points toward the goal (cos>0.5) {np.mean(r[:,7]>0.5):.0%}; tip behind (cos>0.5) {np.mean(r[:,5]>0.5):.0%}")
if __name__ == "__main__":
    main()
