import sys, math, numpy as np
sys.path.insert(0, "/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/rl")
import push_env as E
from cma_exec import logged_pushes, FIXED, FFA_FIXED
def main():
    P = logged_pushes(["pinpush_1658"])[:4]
    base = dict(FIXED, c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48, ffa=dict(FFA_FIXED, up=2.5, v_hi=0.025))
    pol = dict(base, policy_c=(-1, 2, 2, 2, 0, 0, 0, 0, 0, 0), policy_r=(-1, 2, 0, 0, 0, 0))
    jobs = []
    for th in (base, pol):
        for i, p in enumerate(P):
            jobs.append(dict(scene=p["scene"], theta=th, rand=E.sample_rand(np.random.default_rng(i)), seed=i, t_lim=20.0, start_tip=p["start_tip"]))
    res = E.run_batch(jobs, 8)
    for i in range(len(P)):
        a, b = res[i], res[i + len(P)]
        same = all(a.get(k) == b.get(k) for k in ("stop", "n_repos", "n_plans")) and abs(a["t"] - b["t"]) < 1e-9
        print(f"push {i}: rules {a['stop']} t {a['t']:.2f} repos {a['n_repos']} | policy-init {b['stop']} t {b['t']:.2f} repos {b['n_repos']} | identical {same}")
if __name__ == "__main__":
    main()
