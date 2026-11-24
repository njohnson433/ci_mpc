#!/usr/bin/env python3
"""Problem 2 (src-f1, 2026-11-24): designed approach (cp.approach_designed) vs the lean baseline in push_env, on logged
robot push starts, with the robot approach taxonomy computed on the env recordings:
  wrong_side (first contact with cos(tip->pin, pin->target) < 0.3), no_contact, landing (env landing stop),
  launch (pin > 8 mm within 0.6 s after first contact), clean; plus success, neighbour stops, time, repositions.
Robot-recalibrated plant (fitted tracker, impact e 1, landing stop). Acceptance: wrong side < 5 %, landing 0,
no contact < 5 %, launch < 3 %, no loss of success.
"""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import push_env as E
from cma_exec import logged_pushes

RUNS = ["pinpush_0853", "pinpush_1549", "pinpush_0901", "pinpush_0937"]
# 2026-11-24 evening options (env vars, inherited by the spawn workers):
#   ROBOT_TIP=1     robot tip tracking: tip_bias (2.3, -0.5) mm + f_s 2.5 N (fit on 1757/1809 free-space samples)
#   HONEST=1        honest planner stack (quasi_dynamic + limit_surface + ls_v_nom 0.1 + x_from_rollout, ADMM 8)
#   APPROACH_OLD=1  the designed approach as before the pinpush_1840 fix (contact tested on the PREDICTED tip)
ROBOT_TIP, HONEST, APPROACH_OLD = (os.environ.get(k) == "1" for k in ("ROBOT_TIP", "HONEST", "APPROACH_OLD"))
LS = dict(qd=True, ground_model="limit_surface", ls_v_nom=0.1, x_rollout=True, admm=8)
if APPROACH_OLD:
    sys.path.insert(0, os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
    from ci_mpc_planner.c3plus.controller import SamplingC3 as _SC
    _orig = _SC._approach_step
    _SC._approach_step = lambda self, x, x_meas, t, z_meas: _orig(self, x, x, t, z_meas)


def classify(r, sc):
    rec = r.get("rec") or []
    if r.get("stop") == "landing":
        return "landing"
    tg = np.array(sc["target"][:2])
    ic = [i for i, q in enumerate(rec) if q[5] > 1e-6]
    if not ic:
        return "no_contact"
    i1 = ic[0]; pin, tip = rec[i1][1][:2], rec[i1][2]
    a_ = pin - tip; b_ = tg - pin
    if float(a_ @ b_ / (np.linalg.norm(a_) * np.linalg.norm(b_) + 1e-9)) < 0.3:
        return "wrong_side"
    t1 = rec[i1][0]
    j = next((k for k in range(i1, len(rec)) if rec[k][0] >= t1 + 0.6), len(rec) - 1)
    # launch = the pin runs AHEAD of the tip (separates by > 8 mm within 0.6 s), not merely moves fast while pushed
    if np.linalg.norm(rec[j][1][:2] - rec[j][2]) - np.linalg.norm(pin - tip) > 0.008:
        return "launch"
    return "clean"


def main():
    P = logged_pushes(RUNS)
    for p_ in P:
        z_ = np.load(f"{os.path.expanduser('~/ci_mpc_runs/real/mpc_free')}/{p_['src']}/traj.npz", allow_pickle=True)
        i_ = np.where(z_["mode"] != -1)[0][0]
        p_["start_logged"] = [float(v) for v in z_["ee"][i_]]
    tm = json.load(open(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json")))
    trk = dict(trk_near=1e-3 * tm["near"]["xy_std_mm"], trk_near_yaw=math.radians(tm["near"]["yaw_std_deg"]),
               trk_jump_rate=tm["near"]["jumps_per_s"], trk_pos=1e-3 * tm["far"]["xy_std_mm"],
               trk_yaw=math.radians(tm["far"]["yaw_std_deg"]), latency=tm["latency_s"], trk_rate=tm["update_hz"], restitution=1.0)
    base = dict(progress_loops=64, buffer_distance=0.010, sample_clearance=0.008, progress_drop=0.1, ffa=dict(kmax=5.0))
    sys.path.insert(0, os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
    from ci_mpc_planner.c3plus.approach import from_files
    TOOL_SPREAD = 0.00073                         # tool_0845 tipcal spread (measured)
    derived = from_files(os.path.expanduser("~/ci_mpc_runs/rl/tracker_model.json"), TOOL_SPREAD, 0.2)   # env plan period
    print("derived approach parameters:", {k: round(v, 4) for k, v in derived.items()}, flush=True)
    V = {"lean baseline (runner start)": (base, "logged"),
         "designed approach (derived)": (dict(base, start_repos=True, approach_designed=True, repos_vertical_descent=True,
                                              **derived), "hover")}
    jobs, meta = [], []
    for vn, (th, st) in V.items():
        for pi, p in enumerate(P):
            for sd in range(3):
                rng_ = np.random.default_rng(100 * pi + sd)
                rr = E.sample_rand(rng_); rr.update(trk)
                a_ = rng_.uniform(0, 2 * math.pi)        # tool offset = the measured calibration spread, not 3-7 mm
                rr["tool_off"] = (TOOL_SPREAD * math.cos(a_), TOOL_SPREAD * math.sin(a_))
                if ROBOT_TIP:
                    rr.update(f_s=2.5, tip_bias=(0.0023, -0.0005))
                start = p["start_logged"] if st == "logged" else p["start_logged"][:2] + [0.04]
                jobs.append(dict(scene=p["scene"], theta=th, rand=rr, seed=sd, t_lim=40.0, start_tip=start, record=True, landing=True,
                                 **(dict(planner=dict(LS)) if HONEST else {})))
                meta.append((vn, pi))
    print(f"ROBOT_TIP {ROBOT_TIP} HONEST {HONEST} APPROACH_OLD {APPROACH_OLD}", flush=True)
    res = E.run_batch(jobs, int(os.environ.get("WORKERS", "10")))
    for vn in V:
        rows = [(P[pi], r) for (v, pi), r in zip(meta, res) if v == vn and r.get("stop") != "error"]
        cls = [classify(r, p["scene"]) for p, r in rows]
        n = len(cls)
        f = lambda c: sum(1 for x in cls if x == c) / max(n, 1)
        succ = np.mean([r["success"] for _, r in rows]); nb = np.mean([r["stop"] == "neighbour" for _, r in rows])
        ts = [r["t"] for _, r in rows if r["success"]]
        print(f"{vn:30s} n {n}: clean {f('clean'):.0%} | wrong side {f('wrong_side'):.0%} | no contact {f('no_contact'):.0%} | "
              f"launch {f('launch'):.0%} | landing {f('landing'):.0%} || success {succ:.0%} | nb stops {nb:.0%} | "
              f"t succ median {np.median(ts) if ts else float('nan'):.1f} s | repos/push {np.mean([r['n_repos'] for _, r in rows]):.1f}", flush=True)


if __name__ == "__main__":
    main()
