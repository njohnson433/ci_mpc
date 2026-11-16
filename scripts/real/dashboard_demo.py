#!/usr/bin/env python3
"""Demo feed for the viewer / dashboard without robot or Isaac (2026-11-16): the real C3+ planner (push_c3plus.w_cycle)
on a 5 cm cube, with "perfect execution" (each solve the box moves to the plan's next object knot, the pusher to its next
pusher knot) and a synthetic ZED (top-face fit + noise, a fake rejected finger fit now and then, points on the top face).
Publishes through the real C3Viz / TrackerViz code, so it exercises the same topics as push_c3plus_real.py.

  ROS_DOMAIN_ID=77 python3 scripts/real/dashboard_demo.py &   ROS_DOMAIN_ID=77 python3 scripts/real/dashboard.py
Single-threaded BLAS, ~1 core. Not a physics sim: only for checking the viewers.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import math
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
import push_c3plus as pc  # noqa: E402
import rclpy  # noqa: E402
from c3_viz import C3Viz  # noqa: E402


class _Track:            # duck-typed tracking.Track for TrackerViz
    def __init__(self):
        self.n_meas, self.frozen, self.size_cam, self.last_ext, self.last_meas = 10, False, {}, np.array([0.05, 0.05]), 0.0
        self.x, self.P = np.zeros(6), np.diag([4e-6, 4e-6, 1e-3, 0, 0, 0])

    def estimate(self, t_out=None):
        return self.last_meas, self.x, self.P


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--goals", default="0.58,0.08,40;0.45,-0.08,0;0.55,0.0,-30", help="x,y,yaw_deg;...")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this [s] (0 = run until Ctrl-C)")
    ap.add_argument("--out", default="", help="also write a replayable run folder here (dash.jsonl, perception_dash.jsonl, "
                    "summary.json), like push_c3plus_real.py --out")
    a = ap.parse_args()
    from ci_mpc_perception.viz import TrackerViz
    tz, half = 0.004, (0.025, 0.025, 0.025)
    cfg = dict(object="box:0.05x0.05x0.05", mass=0.05, mu_ee=0.42, mu_ground=0.46, ee_radius=pc.PAD_HALF, N=7, admm=3,
               samples=4, seed=0, g_scale=0.1, over={"cp": {"pos_tol": 0.005, "ang_tol": 0.05}, "c3": {"rho_scale": 1.73},
                                                    "pp": {}}, aware=False, route=False, route_mode="pose", multi=0, table_z=tz)
    goals = [(np.array([float(v) for v in g.split(",")[:2]]), math.radians(float(g.split(",")[2]))) for g in a.goals.split(";")]
    pc.w_init(cfg)
    rclpy.init()
    node = rclpy.create_node("dashboard_demo")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    viz = C3Viz(node, tz, half, (0.30, 0.70, -0.30, 0.30), pc.PAD_HALF, 1.0,
                log_path=os.path.join(a.out, "dash.jsonl") if a.out else None)
    tv = TrackerViz(node, ["zed"], tz, points_every=3,
                    log_path=os.path.join(a.out, "perception_dash.jsonl") if a.out else None)
    results = []
    rng = np.random.default_rng(0)
    T_zed = np.eye(4)
    T_zed[:3, 3] = [1.15, 0.05, 0.75]
    T_zed[:3, 2] = np.array([-0.75, -0.05, -0.66]) / np.linalg.norm([-0.75, -0.05, -0.66])
    x = np.zeros(19)
    x[0:3], x[3], x[7:10] = [0.36, 0.0, 0.03], 1.0, [0.48, 0.0, 0.025]
    trk = _Track()
    gi = 0
    pc.w_reset_goal(*goals[0])
    t0 = time.monotonic()
    t_goal0, cmd, last_solve, held_until = t0, None, None, -1.0
    viz.event("demo started (perfect-execution fake, not a simulation)")
    while rclpy.ok() and gi < len(goals):
        t = time.monotonic()
        if a.duration and t - t0 > a.duration:
            break
        w0 = time.perf_counter()
        r = pc.w_cycle(x, t - t0, last_solve)
        last_solve = time.perf_counter() - w0
        if r["at_goal"] or t - t_goal0 > 60:
            results.append(dict(goal=len(results), success=bool(r["at_goal"]), time=t - t_goal0, pos_err=r["pos_err"],
                                ang_err=r["ang_err"], target=[float(goals[gi][0][0]), float(goals[gi][0][1]), goals[gi][1]]))
            viz.event(f"goal {gi + 1} {'reached' if r['at_goal'] else 'TIMEOUT'} in {t - t_goal0:.1f} s, err "
                      f"{r['pos_err'] * 1e3:.1f} mm / {math.degrees(r['ang_err']):.1f} deg", "good" if r["at_goal"] else "bad")
            gi += 1
            if gi == len(goals) and a.duration:                  # loop the goals until --duration
                gi = 0
            if gi < len(goals):
                pc.w_reset_goal(*goals[gi])
                t_goal0 = time.monotonic()
            continue
        viz.plan(r, last_solve)
        v = r["viz"]
        # advance: 3 state updates at 20 Hz between solves, moving towards the next knots
        e_next = np.asarray(r["p"][1]) if r.get("p") is not None and len(r["p"]) > 1 else x[0:3]
        o_next = v["obj"][1] if v.get("obj") is not None and r["mode"] == "c3" else x[7:10]
        q_next = v["quat"][1] if v.get("quat") is not None and r["mode"] == "c3" else x[3:7]
        held = t < held_until
        if not held and rng.random() < 0.01:          # now and then a stale-track hold, to see it on the dashboard
            held_until = t + 1.5
            viz.event("box track 1.0 s old: holding (demo)", "warn")
        for k in range(3):
            w = (k + 1) / 3
            if not held:
                x[0:3] = (1 - 0.5 * w) * x[0:3] + 0.5 * w * e_next
                x[7:10] = (1 - 0.6 * w) * x[7:10] + 0.6 * w * np.asarray(o_next)
                q = (1 - 0.6 * w) * x[3:7] + 0.6 * w * np.asarray(q_next)
                x[3:7] = q / np.linalg.norm(q)
            tn = time.monotonic()
            yaw = 2 * math.atan2(x[6], x[3])
            age = (tn - (held_until - 1.5)) + 1.0 if tn < held_until else 0.03 + 0.02 * rng.random()
            g, gyaw = goals[gi]
            dist = np.linalg.norm(x[0:2] - x[7:9])
            f = np.r_[(x[7:9] - x[0:2]) / max(dist, 1e-6) * max(0.0, 6.0 * (0.04 - dist) / 0.01), 0.0] if dist < 0.04 else np.zeros(3)
            viz.state(x[7:10], x[3:7], x[0:3], x[0:3] + [0.003 * rng.standard_normal(), 0.003 * rng.standard_normal(), tz],
                      g, gyaw, gi, len(goals), float(np.linalg.norm(x[7:9] - g)), abs(pc.wrap(yaw - gyaw)), age, f, tn < held_until,
                      tn - t0, r["mode"])
            # fake ZED frame
            trk.x[:3] = [x[7] + 0.0015 * rng.standard_normal(), x[8] + 0.0015 * rng.standard_normal(), yaw]
            trk.last_meas = tn - (age if tn < held_until else 0.0)
            trk.frozen = tn < held_until
            fits = [] if tn < held_until else [dict(xy=trk.x[:2].copy(), yaw=((yaw + math.pi / 4) % (math.pi / 2)) - math.pi / 4,
                                                   ext=np.array([0.048, 0.049]) + 0.001 * rng.standard_normal(2),
                                                   top=tz + 0.05, n=int(380 + 40 * rng.random()))]
            rej = [dict(xy=x[0:2] + [0.01, 0.0], yaw=0.0, ext=np.array([0.03, 0.11]), top=tz + 0.07, n=150, gate="top+size")] \
                if dist < 0.06 and rng.random() < 0.3 else []
            u = rng.uniform(-1, 1, (400, 2)) * 0.024
            c_, s_ = math.cos(yaw), math.sin(yaw)
            P = np.c_[x[7] + c_ * u[:, 0] - s_ * u[:, 1], x[8] + s_ * u[:, 0] + c_ * u[:, 1], np.full(400, tz + 0.05)]
            tv.frame("zed", node.get_clock().now().to_msg(), T_zed, None if tn < held_until else P, fits, rej, [(1, trk)], tn)
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(max(0.0, 0.05 - (time.monotonic() - tn)))
    viz.event("demo finished")
    time.sleep(0.3)
    viz.close()
    if tv.log is not None:
        tv.log.close()
    if a.out:
        import json
        with open(os.path.join(a.out, "summary.json"), "w") as fh:
            json.dump(dict(args=dict(mode="demo", object="box:0.05x0.05x0.05", goal=a.goals.split(";"), goal_rel=[],
                                     region="0.30,0.70,-0.30,0.30", perc_hold=1.0), table_z=tz, results=results,
                           aborted=None), fh, indent=1, default=float)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
