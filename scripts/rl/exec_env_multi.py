"""Criterion 4 step 1 of docs/research/planar_multi_pin_c3plus.md (ci-mpc-e2, 2026-11-23): closed loop in push_env on the
pinpush_1658 push starts (src-f1's exec_env_1658 set: the robot's executor stack, start_repos, ffa gap + normal,
measured-z + candidate filter), one lever per variant = the PLANNER:
  S   single-object, dynamic model, contact cones (the robot stack, default)
  SL  single-object, quasi_dynamic + ground_model limit_surface + ls_v_nom 0.1 + x_from_rollout (model gain alone)
  ML  SL + multi 1 (nearest scan neighbour in the LCS)                                        (multi gain on top)
Plant / metrics unchanged (push_env LCS pin + shove_pins). Needs push_env planner keys ground_model / ls_v_nom /
x_rollout / multi. Run: python3 scripts/rl/exec_env_multi.py [workers=8] [seeds=4]
"""
import sys

import numpy as np

sys.path.insert(0, "/home/njohnson/franka_ros2_ws/src/ci_mpc/scripts/rl")
import push_env as E  # noqa: E402
from exec_env_1658 import pushes  # noqa: E402

LS = dict(qd=True, ground_model="limit_surface", ls_v_nom=0.1, x_rollout=True)
V = {"S  single, robot model": dict(),
     "SL single, limit surface + rollout": dict(LS),
     "ML multi 1, limit surface + rollout": dict(LS, multi=1)}


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    P = pushes()
    cp = dict(c3_to_repos_frac=0.9, repos_to_repos_frac_pos=0.9, progress_loops=48, c3_min_clearance=0.003,
              start_repos=True, exec_pin_motion=True, exec_filter_candidates=True, c3_z_measured=True,
              ffa=dict(up=2.5, v_hi=0.025, gap=0.0015, normal_dir=1.0))
    jobs, meta = [], []
    for vn, pl in V.items():
        for p in P:
            for sd in range(seeds):
                rand = E.sample_rand(np.random.default_rng(100 * p["k"] + sd))      # same plant draw for every variant
                tip = list(p["tip"][:2]) + [0.04]
                jobs.append(dict(scene=p["scene"], theta=dict(cp), rand=rand, seed=sd, t_lim=40.0, start_tip=tip,
                                 planner=dict(pl) if pl else None))
                meta.append((vn, p["k"]))
    res = E.run_batch(jobs, workers)
    print(f"{len(P)} pushes x {seeds} seeds per variant (pinpush_1658 starts), t_lim 40 s")
    for vn in V:
        rows = [(k, r) for (v, k), r in zip(meta, res) if v == vn]
        ok = [r for _, r in rows if r.get("stop") != "error"]
        err = len(rows) - len(ok)
        ts = [r["t"] for r in ok if r["success"]]
        print(f"{vn:38s}: success {np.mean([r['success'] for r in ok]):.0%} | t succ median "
              f"{np.median(ts) if ts else float('nan'):4.1f} s | repos/push {np.mean([r['n_repos'] for r in ok]):.1f} | stall "
              f"{sum(r['near_static_share'] * r['near_t'] for r in ok) / max(sum(r['near_t'] for r in ok), 1e-9):.0%} | nb stops "
              f"{np.mean([r['stop'] == 'neighbour' for r in ok]):.0%} | timeouts {np.mean([r['stop'] == 'timeout' for r in ok]):.0%} | "
              f"solve median {np.median([r['solve_ms'] for r in ok if r.get('solve_ms')]):.0f} ms{' | ERR ' + str(err) if err else ''}")
        print("      per push success:", {k: f"{np.mean([r['success'] for kk, r in rows if kk == k and r.get('stop') != 'error']):.0%}"
                                          for k in sorted(set(kk for kk, _ in rows))})
    errs = [r for r in res if r.get("stop") == "error"]
    if errs:
        print("first error:", str(errs[0])[:800])


if __name__ == "__main__":
    main()
