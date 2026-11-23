import sys, json, math, numpy as np
exec(open("/home/njohnson/.claude/jobs/4881d0c6/tmp/sens.py").read().split("def main")[0])
def main():
    R = "/home/njohnson/ci_mpc_runs/real/mpc_free/pinpush_1749"
    rows = []
    for k in (1, 4, 5, 8):
        s = json.load(open(f"{R}/push_{k}/summary.json")); L = [json.loads(l) for l in open(f"{R}/push_{k}/log.jsonl") if l.strip()]
        others = [np.array(o, float) for o in s["others"]]; tg = s["declutter"]["target"]
        c, g = make(others, tg); c.cp.exec_pin_motion = True
        tgt = None
        for l in L:
            sw = l.get("sw") or {}
            if l.get("mode") == "repos" and sw.get("cands") and "target" in sw.get("tags", []):
                tgt = np.array(sw["cands"]).reshape(-1, 3)[sw["tags"].index("target")]
            if l.get("reason") != "at target" or not sw.get("obj"): continue
            ob = np.array(sw["obj"]); ee = np.array(sw["ee"])
            x = np.zeros(NX); x[IPE] = [ee[0], ee[1], 0.008]; x[IQ] = quat_yaw(ob[2]); x[IPO] = [ob[0], ob[1], g.h]
            xg = c._goal_state(x); Q, Rm = c._costs(x, xg); L_ = c.fac.build(x); p = c.c3.solve(L_, x, Q, Rm, Q, xg)
            push_ok = c._pin_motion_path(x, p) is not None
            u = np.array(tg[:2]) - ob[:2]; u /= np.linalg.norm(u)
            side = float((ob[:2] - ee[:2]) @ u / (np.linalg.norm(ob[:2] - ee[:2]) + 1e-9))
            dt = 1e3 * np.linalg.norm(ee[:2] - tgt[:2]) if tgt is not None else float("nan")
            rows.append((side, push_ok, dt, ee[2]))
            print(f"push {k} t {l['t']:5.1f} 'at target': tip {dt:5.1f} mm from the repos target, z {1e3*ee[2]:4.1f} mm | tip side cos {side:+.2f} | pushable (cone) {push_ok}")
    r = np.array(rows, float)
    print(f"\n{len(r)} repos->C3 switches: tip far from the target (> 5 mm) {np.mean(r[:,2] > 5):.0%}; tip beside / in front (cos < 0.5) {np.mean(r[:,0] < 0.5):.0%}; not pushable {np.mean(r[:,1] == 0):.0%}")
if __name__ == "__main__":
    main()
