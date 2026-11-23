import sys, numpy as np
sys.path.insert(0, "/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/rl")
import isaac_calib as IC, push_env as E
def main():
    P = [p for p in IC.isaac_pushes() if p["ffa"]][:16]
    on = dict(c3_z_measured=True, c3_vertical_first=0.002, repos_target_check=True, repos_vertical_descent=True)
    V = {f"only {k} ON": {k: v} for k, v in on.items()}
    jobs, meta = [], []
    for vn, ov in V.items():
        for p in P:
            rand = dict(E.DEFAULT_RAND, **IC.ISAAC_RAND, f_s=1.4)
            jobs.append(dict(scene=p["env_scene"], theta=dict(IC.ISAAC_CP, ffa=dict(kmax=5.0), **ov), rand=rand, seed=p["scene"],
                             t_lim=90.0, plan_period=0.1, start_tip=p["start_tip"], stop_rules=False, clutter_aware=False))
            meta.append(vn)
    res = E.run_batch(jobs, 8)
    for vn in V:
        R = [r for m, r in zip(meta, res) if m == vn and r.get("stop") != "error"]
        print(f"{vn:34s}: reached {np.mean([r['stop'] == 'at_goal' for r in R]):.0%} | t median {np.median([r['t'] for r in R]):.0f} s | repos {np.mean([r['n_repos'] for r in R]):.1f} | n {len(R)}", flush=True)
if __name__ == "__main__":
    main()
