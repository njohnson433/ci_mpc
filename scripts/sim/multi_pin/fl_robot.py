"""Acceptance criterion 3 of docs/research/planar_multi_pin_c3plus.md (2026-11-23): multi-object C3+ at logged robot
states of pinpush_1724 (--multi 1 run), the runner's planner settings (N 12, rho 1.73, declutter position cost,
q_extra default = no neighbour stay cost, ee_radius 2.98 mm), one C3+ solve per state (no sampling):
  base      the robot stack: dynamic model, table contact cones, ADMM 8 (what ran on the robot)
  ls        quasi_dynamic + ground_model limit_surface (+ x_from_rollout), ADMM 3 and 8
Metrics per state: ADMM violation, QP failures, planned pin progress toward the goal over the horizon, TRUE = exact
re-linearized rollout of the plan's inputs in its own model, COULOMB = the same inputs through the fixed_load model
(criterion-1 physics; qd models only, since their input is a pusher displacement), neighbour planned / true motion,
solve time. 5 C3-mode states (tip < 12 mm) per push, 4 pushes.
Run: python3 scripts/sim/multi_pin/fl_robot.py   (single process; no robot interaction)
"""
import ast
import json
import math
import sys

import numpy as np

R = "/home/njohnson/franka_ros2_ws/src/ci_mpc"
sys.path[:0] = [R + "/ci_mpc_planner", R + "/scripts/isaac", R + "/scripts/real"]
import push_c3plus as pc  # noqa: E402
from ci_mpc_planner.c3plus.c3plus import C3Options, solve_lcp  # noqa: E402
from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3  # noqa: E402
from ci_mpc_planner.c3plus.lcs import (IPE, IPO, IQ, NX, ObjectGeometry, PlannerParams, body_slices,  # noqa: E402
                                       quat_yaw)
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

RUN = "/home/njohnson/ci_mpc_runs/real/mpc_free/pinpush_1724"
CONFIGS = {"base a8": dict(model="base", admm=8), "ls a3": dict(model="ls", admm=3), "ls a8": dict(model="ls", admm=8),
           "ls-relin a3": dict(model="ls", admm=3, relin=True), "ls-relin a8": dict(model="ls", admm=8, relin=True),
           "ls-relin-v10 a3": dict(model="ls", admm=3, relin=True, v_nom=0.1),
           "ls-relin-v10 a8": dict(model="ls", admm=8, relin=True, v_nom=0.1)}
if len(sys.argv) > 1:
    CONFIGS = {k: v for k, v in CONFIGS.items() if k in sys.argv[1].split(",")}


def make(target, model, admm):
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=64,
              progress_drop=0.1, buffer_distance=0.010, sample_clearance=0.008, sample_parts=(0,), z_push=0.008, seed=1)
    cp.update(pc.DECLUTTER_CP)
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.002984)
    pp.n_obstacle = 0
    o = C3Options(N=pc.DECLUTTER_N, admm_iter=admm, rho_scale=1.73)
    if model == "ls":
        pp.quasi_dynamic, pp.ground_model = True, "limit_surface"
        o.x_from_rollout = True
    g = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    c = SamplingC3(g, pp, o, ControllerParams(**cp))
    c.set_extras([ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)])
    c.reset_goal(np.array(target[:2]), float(target[2]))
    c.mode = "c3"
    if model == "ls":
        o.u_xy_max, o.u_z_max = 0.14 * pp.dt, 0.003
    return c, g


def rollout(fac, x, U):
    x = x.copy()
    for u in U:
        L = fac.build(x)
        lam = solve_lcp(L.F, L.E @ x + L.H @ u + L.c)
        x = L.A @ x + L.B @ u + L.D @ lam + L.d
        for b in range(len(fac.geoms())):
            sq = body_slices(b)[0]
            x[sq] /= np.linalg.norm(x[sq])
    return x


def states():
    out = []
    for k in (1, 2, 3, 4):
        D = f"{RUN}/push_{k}"
        s = json.load(open(D + "/summary.json"))
        z = np.load(D + "/traj.npz", allow_pickle=True)
        others = [np.array(o, float) for o in (ast.literal_eval(s["others"]) if isinstance(s["others"], str) else s["others"])]
        tg = s["declutter"]["target"]
        m, ee, ob, yw = z["mode"], z["ee"], z["obj"], z["yaw"]
        ix = np.where((m == 0) & (ee[:, 2] < 0.012))[0]
        if len(ix) == 0:
            continue
        for i in ix[np.linspace(0, len(ix) - 1, 5).astype(int)]:
            pin = np.array([ob[i, 0], ob[i, 1], yw[i]])
            nb = min(others, key=lambda o: np.hypot(*(o[:2] - pin[:2])))
            out.append((k, i, z["t"][i] - z["t"][ix[0]], pin, nb, ee[i].copy(), tg))
    return out


def main():
    rows = {n: [] for n in CONFIGS}
    for (k, i, tt, pin, nb, tip, tg) in states():
        u = np.array(tg[:2]) - pin[:2]
        u /= np.linalg.norm(u)
        line = f"push {k} t {tt:5.1f}s nb gap {1e3 * (np.hypot(*(nb[:2] - pin[:2])) - 0.010):4.1f} mm |"
        for name, cfg in CONFIGS.items():
            c, g = make(tg, cfg["model"], cfg["admm"])
            if cfg.get("v_nom"):
                c.fac.pp.ls_v_nom = cfg["v_nom"]
            if cfg.get("relin"):
                c.c3.relin = c.fac.build
            x = np.zeros(NX + 13)
            x[IPE] = [tip[0], tip[1], 0.008]
            x[IQ] = quat_yaw(pin[2])
            x[IPO] = [pin[0], pin[1], g.h]
            x[NX:NX + 4] = quat_yaw(nb[2])
            x[NX + 4:NX + 7] = [nb[0], nb[1], g.h]
            xg = c._goal_state(x)
            Q, Rm = c._costs(x, xg)
            L = c.fac.build(x)
            p = c.c3.solve(L, x, Q, Rm, Q, xg)
            X, U = np.asarray(p["X"]), np.asarray(p["U"])
            Xa = np.asarray(p.get("X_admm", X))
            plan = 1e3 * (X[-1][IPO][:2] - pin[:2]) @ u
            plan_admm = 1e3 * (Xa[-1][IPO][:2] - pin[:2]) @ u
            nbp = 1e3 * np.linalg.norm(X[-1][NX + 4:NX + 6] - x[NX + 4:NX + 6])
            nbp_admm = 1e3 * np.linalg.norm(Xa[-1][NX + 4:NX + 6] - x[NX + 4:NX + 6])
            xt = rollout(c.fac, x, U)
            tru = 1e3 * (xt[IPO][:2] - pin[:2]) @ u
            nbt = 1e3 * np.linalg.norm(xt[NX + 4:NX + 6] - x[NX + 4:NX + 6])
            coul = np.nan
            if cfg["model"] == "ls":
                c.fac.pp.ground_model = "fixed_load"
                xc = rollout(c.fac, x, U)
                c.fac.pp.ground_model = "limit_surface"
                coul = 1e3 * (xc[IPO][:2] - pin[:2]) @ u
            qpbad = sum(1 for s_, _ in c.c3.qp_status if s_ not in (1, 2))
            r = dict(viol=p["viol"][-1], qpbad=qpbad, plan=plan, plan_admm=plan_admm, nb=nbp, nb_admm=nbp_admm,
                     true=tru, nbt=nbt, coul=coul, ms=1e3 * p["time"])
            rows[name].append(r)
            line += (f" {name}: viol {r['viol']:5.1f} qp {qpbad} plan {plan:+5.1f} (admm X {plan_admm:+5.1f}) true {tru:+5.1f} "
                     f"coul {coul:+5.1f} nb {nbp:4.1f}/{nbp_admm:4.1f}/{nbt:4.1f} {r['ms']:4.0f}ms |")
        print(line, flush=True)
    print("\nsummary (median over states; nb = planned (returned X) / planned (ADMM X) / true):")
    for name, rs in rows.items():
        a = {k_: np.array([r[k_] for r in rs], float) for k_ in rs[0]}
        print(f"  {name:8s}: viol {np.median(a['viol']):5.2f} | QP failures {int(a['qpbad'].sum())} | plan {np.median(a['plan']):+5.1f}"
              f" true {np.median(a['true']):+5.1f} coulomb {np.nanmedian(a['coul']) if np.isfinite(a['coul']).any() else float('nan'):+5.1f} mm"
              f" | |plan-true| median {np.median(np.abs(a['plan'] - a['true'])):4.1f} max {np.abs(a['plan'] - a['true']).max():4.1f}"
              f" | |ADMM X - true| median {np.median(np.abs(a['plan_admm'] - a['true'])):4.1f}"
              f" | nb planned max {a['nb'].max():4.1f} (ADMM X median {np.median(a['nb_admm']):4.1f} max {a['nb_admm'].max():4.1f}),"
              f" true max {a['nbt'].max():4.1f} | solve median {np.median(a['ms']):4.0f} ms max {a['ms'].max():4.0f}")
        if np.isfinite(a["coul"]).any():
            dc = np.abs(a["plan"] - a["coul"])
            unt = a["nbt"] < 0.5
            print(f"            |plan - COULOMB| median {np.median(dc):4.1f} max {dc.max():4.1f} mm, within 3 mm: {int((dc <= 3).sum())}/{len(dc)}"
                  f" | untouched-in-truth states {int(unt.sum())}: planned nb max {a['nb'][unt].max() if unt.any() else 0:4.2f} mm")


if __name__ == "__main__":
    main()
