import sys, json, math, numpy as np
exec(open("/home/njohnson/.claude/jobs/4881d0c6/tmp/sens.py").read().split("def main")[0])
def main():
    rows = []
    for run, k in (("pinpush_1640_2", 1), ("pinpush_1640_2", 3), ("pinpush_1619", 1), ("pinpush_1619", 2), ("pinpush_1619", 3)):
        D = f"/home/njohnson/ci_mpc_runs/real/mpc_free/{run}/push_{k}"
        s = json.load(open(D + "/summary.json")); z = np.load(D + "/traj.npz", allow_pickle=True)
        others = [np.array(o, float) for o in s["others"]]; tg = s["declutter"]["target"]
        c, g = make(others, tg); c.cp.exec_pin_motion = True
        t, m, ee, o, yw = z["t"], z["mode"], z["ee"], z["obj"], z["yaw"]
        ix = np.where((m == 0) & (ee[:, 2] < 0.012))[0]
        for i in ix[len(ix) // 5::max(1, len(ix) // 4)][:4]:
            pin = np.array([o[i, 0], o[i, 1], yw[i]]); tip = ee[i].copy(); tip[2] = 0.008
            x = np.zeros(NX); x[IPE] = tip; x[IQ] = quat_yaw(pin[2]); x[IPO] = [pin[0], pin[1], g.h]
            xg = c._goal_state(x); Q, Rm = c._costs(x, xg); L = c.fac.build(x)
            p = c.c3.solve(L, x, Q, Rm, Q, xg)
            P = c._pin_motion_path(x, p)
            u = np.array(tg[:2]) - pin[:2]; u /= np.linalg.norm(u)
            side = (pin[:2] - tip[:2]) @ u / (np.linalg.norm(pin[:2] - tip[:2]) + 1e-9)
            X = np.asarray(p["X"]); pin_mv = (X[-1][IPO][:2] - pin[:2]) @ u * 1e3
            old = (X[-1][IPE][:2] - tip[:2]) @ u * 1e3
            if P is None:
                print(f"{run} p{k} side {side:+.2f}: planned pin {pin_mv:+5.1f} mm | old tip {old:+5.1f} mm | NEW: infeasible side -> reposition after {c.cp.exec_infeasible_n} solves")
                rows.append((side, None))
            else:
                new = (P[-1][:2] - tip[:2]) @ u * 1e3
                into = np.linalg.norm(P[0][:2] - tip[:2]) * 1e3
                print(f"{run} p{k} side {side:+.2f}: planned pin {pin_mv:+5.1f} mm | old tip {old:+5.1f} mm | NEW tip {new:+5.1f} mm toward goal (first knot {into:.1f} mm from the current tip)")
                rows.append((side, new))
    f = [r for r in rows if r[1] is not None]; inf = [r for r in rows if r[1] is None]
    print(f"\nexecuted: {len(f)}, mean side cos {np.mean([r[0] for r in f]):+.2f} | infeasible -> reposition: {len(inf)}, mean side cos {np.mean([r[0] for r in inf]) if inf else float('nan'):+.2f}")
if __name__ == "__main__":
    main()
