import sys, json, math, numpy as np
sys.path.insert(0, "/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/rl")
import push_env as E
R = "/home/njohnson/ci_mpc_runs/real/mpc_free/pinpush_1749"
def pushes():
    out = []
    for k in range(1, 10):
        import os
        if not os.path.exists(f"{R}/push_{k}/traj.npz"): continue
        s = json.load(open(f"{R}/push_{k}/summary.json")); z = np.load(f"{R}/push_{k}/traj.npz", allow_pickle=True)
        h = [float(v) for v in s["args"]["pin_hint"].split(",")]
        pin0 = [h[0], h[1], math.radians(h[2])]
        act = np.where(z["mode"] != -1)[0]
        if len(act) == 0: continue                     # push never left the hold (no start state)
        i0 = act[0]
        out.append(dict(k=k, scene=dict(pins=[list(map(float, o)) for o in s["others"]] + [pin0], pin=len(s["others"]), target=[float(v) for v in s["declutter"]["target"]]),
                        tip=z["ee"][i0].tolist()))
    return out
def main():
    P = pushes()
    cp = dict(c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48, c3_min_clearance=0.003)
    ffa_old = dict(up=2.5, v_hi=0.025)
    ffa_new = dict(up=2.5, v_hi=0.025, gap=0.0015, normal_dir=1.0)
    V = {"H as robot 1749 (old push test)": (True, ffa_new), "I push cone 40 deg + pushable switch": (True, ffa_new)}
    jobs, meta = [], []
    for vn, (sr, ffa) in V.items():
        for p in P:
            for sd in range(4):
                r_ = np.random.default_rng(100 * p["k"] + sd)
                rand = E.sample_rand(r_)
                tip = list(p["tip"][:2]) + [0.04 if sr else p["tip"][2]]
                ex = vn.startswith("E") or vn.startswith("F")
                new_ = vn.startswith("I")
                jobs.append(dict(scene=p["scene"], theta=dict(cp, start_repos=sr, exec_pin_motion=True, exec_push_cone_deg=40.0 if new_ else 0.0, exec_switch_pushable=new_, ffa=ffa), rand=rand, seed=sd, t_lim=40.0, start_tip=tip, record=True))
                meta.append((vn, p["k"]))
    res = E.run_batch(jobs, 32)
    for vn in V:
        rows = [(k, r) for (v, k), r in zip(meta, res) if v == vn]
        ok = [r for _, r in rows if r.get("stop") != "error"]
        err = len(rows) - len(ok)
        succ = np.mean([r["success"] for r in ok]); ts = [r["t"] for r in ok if r["success"]]
        print(f"{vn:40s}: success {succ:.0%} | t succ median {np.median(ts) if ts else float('nan'):4.1f} s | repos/push {np.mean([r['n_repos'] for r in ok]):.1f} | "
              f"stall {sum(r['near_static_share']*r['near_t'] for r in ok)/max(sum(r['near_t'] for r in ok),1e-9):.0%} | nb stops {np.mean([r['stop']=='neighbour' for r in ok]):.0%} | "
              f"ff max median {np.median([r['ff_max'] for r in ok]):.1f} N | peak contact {np.median([r['peak_fc'] for r in ok]):.2f} N{' | ERR ' + str(err) if err else ''}")
        print("      per push success:", {k: f"{np.mean([r['success'] for kk, r in rows if kk == k and r.get('stop') != 'error']):.0%}" for k in sorted(set(kk for kk, _ in rows))})
    errs = [r for r in res if r.get("stop") == "error"]
    if errs: print("first error:", str(errs[0])[:600])
if __name__ == "__main__":
    main()
