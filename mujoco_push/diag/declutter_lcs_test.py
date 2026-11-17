"""Closed-loop declutter on the LCS plant (pin sorting, 2026-11-17): all pins are free bodies; loop = declutter.plan_push
on the CURRENT pin poses -> C3+ pushes the chosen pin to the target (others: blind = not in the planner's model,
multi = extras in the state) -> replan, until every pin is graspable (Franka hand footprint) or limits hit.

Reports per push: chosen pin, target, reached / err, time, how far the OTHER pins were moved; at the end graspable
count and total time. Plant = the planner's own multi-object LCS (dt 0.01), so this checks the loop logic and the
controller tuning, not real-world contact.

    ~/venvs/mjc3/bin/python3 mujoco_push/diag/declutter_lcs_test.py --mode blind
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (IPE, IPO, IQ, IVE, NX, LCSFactory, ObjectGeometry, PlannerParams,  # noqa: E402
                                       body_slices, obstacle_discs, quat_yaw, yaw_of)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

sys.path.insert(0, HERE)
from multi_lcs_test import interp  # noqa: E402


def body_pose(x, b):
    sq, sp, _, _ = body_slices(b)
    return np.array([x[sp][0], x[sp][1], yaw_of(x[sq])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pins", default=os.path.expanduser("~/ci_mpc_runs/real/pins/zed_snap_1055/pins.json"))
    ap.add_argument("--mode", choices=["blind", "multi"], default="blind")
    ap.add_argument("--max-pushes", type=int, default=8)
    ap.add_argument("--push-T", type=float, default=40.0, help="per push [s]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-near", type=int, default=2, help="multi: neighbours (nearest to the pushed pin) in the model")
    ap.add_argument("--wq", type=float, default=100.0, help="object cost scale (pin sweep: x100)")
    ap.add_argument("--set", action="append", default=[], metavar="cp.KEY=VAL", help="override a ControllerParams field")
    ap.add_argument("--tag", default="", help="suffix for the result json")
    ap.add_argument("--keepout", action="store_true", help="the other pins as sampler keep-out discs ONLY (no rigid "
                    "obstacle contacts in the LCS: a fixed wall in the model let plans shove pins into neighbours)")
    ap.add_argument("--obstacles", action="store_true", help="blind + the other pins as static obstacle discs (sampler "
                    "keep-out + LCS obstacle contacts), refreshed from their current poses every replan")
    ap.add_argument("--margin", type=float, default=0.008, help="grasp margin around the finger footprints [m]")
    ap.add_argument("--select", choices=["score", "centroid", "hybrid"], default="score")
    ap.add_argument("--keep-free", action="store_true")
    ap.add_argument("--w-sep", type=float, default=0.0, help="capped separation reward (declutter.plan_push w_sep)")
    a = ap.parse_args()
    G = DC.Gripper(margin=a.margin)
    P0 = [np.array(p, float) for p in json.load(open(a.pins))["poses"]]
    n = len(P0)
    mass = 0.0226
    pp = PlannerParams(m_obj=mass, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.003)
    geoms = [ObjectGeometry(make_object("pin", mass), 3) for _ in range(n)]
    # plant: body 0 = the slot of the pushed pin is fixed to pin index order: body b <-> pin b
    plant = LCSFactory(geoms[0], PlannerParams(**{**pp.__dict__, "dt": 0.01}))
    plant.extras = geoms[1:]
    x = np.zeros(NX + 13 * (n - 1))
    x[IPE] = [P0[0][0] - 0.10, P0[0][1], 0.04]
    for b, p in enumerate(P0):
        sq, sp, _, _ = body_slices(b)
        x[sq], x[sp] = quat_yaw(p[2]), [p[0], p[1], geoms[b].h]
    cpar = dict(n_samples_c3=4, seed=a.seed, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2,
                z_push=0.005, repos_height=0.04, w_Q=80.0 * a.wq, w_Q_pos=50.0 * a.wq)
    import ast
    cpar.update({kv.split("=", 1)[0].split(".", 1)[1]: ast.literal_eval(kv.split("=", 1)[1]) for kv in a.set})
    K, Dd = 300.0, 2 * np.sqrt(300.0 * pp.m_ee)
    t, dt, w0, log, failed = 0.0, 0.01, time.time(), [], []
    for k in range(a.max_pushes):
        poses = [body_pose(x, b) for b in range(n)]
        ok = DC.graspable(poses, G)
        print(f"[push {k}] t {t:5.1f} s graspable {sum(ok)}/{n} {['%d' % i for i in range(n) if not ok[i]]} blocked", flush=True)
        if all(ok):
            break
        why = {}
        pu = DC.plan_push(poses, G, why=why, avoid=failed, tool_r=0.003, select=a.select, keep_free=a.keep_free, w_sep=a.w_sep)
        if pu is None:
            print(f"  no valid push found; candidate rejections {why}", flush=True)
            break
        i = pu.pin
        # controller for pin i: its state is remapped so pin i is body 0 (plant body b = pin b throughout)
        rest = [j for j in range(n) if j != i]
        near = [rest[m] for m in np.argsort([np.linalg.norm(poses[j][:2] - poses[i][:2]) for j in rest])[:a.k_near]]
        ctrl = SamplingC3(geoms[i], pp, C3Options(N=7, admm_iter=3, rho_scale=1.73), ControllerParams(**cpar))
        if a.mode == "multi":
            ctrl.set_extras([geoms[j] for j in near])
        ctrl.reset_goal(pu.target[:2], pu.target[2])

        def ctrl_state(x):
            """controller state: pusher + pin i as body 0 (+ the near pins as extras 1..k, in that order)."""
            k_ex = len(near) if a.mode == "multi" else 0
            out = np.zeros(NX + 13 * k_ex)
            out[IPE], out[IVE] = x[IPE], x[IVE]
            for dst, src in [(0, i)] + [(m + 1, j) for m, j in enumerate(near if a.mode == "multi" else [])]:
                for s_d, s_s in zip(body_slices(dst), body_slices(src)):
                    out[s_d] = x[s_s]
            return out

        others0 = {j: poses[j].copy() for j in range(n) if j != i}
        t_start, next_plan, cmd, reached = t, t, None, False
        while t - t_start < a.push_T:
            if t >= next_plan:
                xs = ctrl_state(x)
                if a.keepout:
                    ctrl.obstacles = [(np.asarray(c, float), float(r)) for j in range(n) if j != i
                                      for c, r in obstacle_discs(geoms[j].obj, *body_pose(x, j), r_min=0.005)]
                if a.obstacles:
                    ctrl.set_obstacles([d for j in range(n) if j != i
                                        for d in obstacle_discs(geoms[j].obj, *body_pose(x, j), r_min=0.005)])
                if ctrl.at_goal(xs):
                    reached = True
                    break
                cmd = ctrl.step(xs, t)
                next_plan = t + 0.07
            pd, ff = interp(cmd, t)
            u = K * (pd - x[IPE]) - Dd * x[IVE] + ff
            L = plant.build(x)
            lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
            x = L.A @ x + L.B @ u + L.D @ lam + L.d
            for b in range(n):
                sq = body_slices(b)[0]
                x[sq] /= np.linalg.norm(x[sq])
            t += dt
        pe = body_pose(x, i)
        moved = {j: float(np.linalg.norm(body_pose(x, j)[:2] - others0[j][:2])) for j in others0}
        err = float(np.linalg.norm(pe[:2] - pu.target[:2]))
        if not reached and err > 0.8 * float(np.linalg.norm(pu.target[:2] - poses[i][:2])):
            failed.append((i, pu.target[:2].copy()))          # < 20 % progress: do not repeat this push
        log.append(dict(pin=i, target=pu.target.tolist(), reached=reached, err=err, dt=t - t_start,
                        others_moved_mm={j: round(m * 1e3, 1) for j, m in moved.items()}))
        print(f"  pin {i} -> ({pu.target[0]:.3f},{pu.target[1]:.3f}): {'REACHED' if reached else 'timeout'} err "
              f"{err * 1e3:.1f} mm in {t - t_start:.1f} s; others moved {log[-1]['others_moved_mm']} mm", flush=True)
    poses = [body_pose(x, b) for b in range(n)]
    ok = DC.graspable(poses, G)
    out = os.path.expanduser(f"~/ci_mpc_runs/pin_lcs/declutter_{a.mode}{a.tag}_s{a.seed}.json")
    json.dump(dict(start=[p.tolist() for p in P0], final=[p.tolist() for p in poses], graspable=ok, pushes=log),
              open(out, "w"), indent=1)
    print(f"RESULT mode {a.mode} seed {a.seed}: graspable {sum(ok)}/{n}, pushes {len(log)}, sim {t:.1f} s, "
          f"max other-pin disturbance {max([max(l['others_moved_mm'].values()) for l in log], default=0):.1f} mm, "
          f"wall {time.time() - w0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
