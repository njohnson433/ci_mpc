#!/usr/bin/env python3
# Offline closed loop for the real cube push (2026-10-29: 5 cm cube, closed gripper, 10 cm along +y, 2 cm/s), no Isaac.
# "Truth" = push_ci_mpc.PushPlant with sharp contact and other box / friction parameters than the planner; the camera
# looks once before the push (noise) and the pusher (TCP) is measured exactly. Controllers:
#   line     what ran on the robot (push_1815): set-point straight along +y from 2 cm behind the looked face, at the
#            push speed, the lateral fixed at the looked centre
#   ci_obs   push_ci_mpc.PushCiMpc from first contact (creep in until the model gap < 1 mm), box state from the plant
#            observer driven by the measured pusher (what the robot can do: the wrist camera cannot see the cube)
#   ci_true  the same MPC on the true box state (upper bound: in-push tracking)
#   ci_cam   ci_obs plus an external camera (ZED) during the push: frames at --cam-rate, --cam-delay old, per-frame noise
#            and a per-run calibration bias (--cam-noise / --cam-bias); each frame corrects the observer's estimate at
#            the capture time by --cam-gain x the innovation, carried to now
# Metrics after the push: true box error to the target (look + 100 mm along +y): along, lateral, yaw.
#   push_ci_offline.py --out runs.jsonl [--ctrl line,ci_obs,ci_true] [--grid small|full] [--shard i/n]
import argparse
import itertools
import json
import time

import numpy as np

from ci_mpc_planner.push_ci_mpc import PushCiMpc, PushMpcConfig, PushPlant, PushPlantParams, line_ref

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--ctrl", default="line,ci_obs,ci_true")
p.add_argument("--grid", default="small", choices=["small", "mid", "full"])
p.add_argument("--shard", default="0/1")
p.add_argument("--speed", type=float, default=0.02)
p.add_argument("--length", type=float, default=0.10)
p.add_argument("--dt", type=float, default=0.02, help="truth / control step [s]")
p.add_argument("--solve-period", type=float, default=0.2)
p.add_argument("--solve-latency", type=float, default=0.0,
               help="a plan is used this long after its state (robot: ~0.2 s solves, arm_id_real push --push-ctrl ci); "
                    "until then the previous plan runs")
p.add_argument("--delay-comp", type=int, default=0,
               help="1: plan from the state predicted --solve-latency ahead (planner model, the running plan's set-point)")
p.add_argument("--v-max", type=float, default=0.0, help="set-point speed limit [m/s] (robot --ci-v-max 0.05; 0 = none)")
p.add_argument("--set", nargs="*", default=[], help="PushMpcConfig overrides name=value")
p.add_argument("--model", nargs="*", default=[], help="planner PushPlantParams overrides name=value")
p.add_argument("--hold", type=float, default=3.0, help="time after the reference ends [s]")
p.add_argument("--trace", default="", help="ctrl,c,mu,f_max,yaw,seed: run one case, print the states")
p.add_argument("--look-noise", default="0.001,1.0", help="first look noise std: xy [m], yaw [deg]")
p.add_argument("--cam-rate", type=float, default=30.0, help="ci_cam: external camera frame rate [Hz]")
p.add_argument("--cam-delay", type=float, default=0.1, help="ci_cam: frame age when it arrives [s]")
p.add_argument("--cam-noise", default="0.001,1.0", help="ci_cam: per-frame noise std: xy [m], yaw [deg]")
p.add_argument("--cam-bias", type=float, default=0.001, help="ci_cam: per-run calibration bias std, xy [m]")
p.add_argument("--cam-gate", type=float, default=0.005, help="ci_cam: drop a frame whose xy innovation is larger [m]")
p.add_argument("--cam-gain", type=float, default=0.3, help="ci_cam: fraction of the innovation applied per frame")
args = p.parse_args()

A = 0.05
HALF = 0.010
D = np.array([0.0, 1.0])


def truth_plant(c, mu, f_max):
    return PushPlant(PushPlantParams(eps=5e-5, k_c=2e4, mu=mu, f_max=f_max, c=c, v_eps=1e-5, v_g=1e-5, max_du=5e-4))


def run(ctrl, c, mu, f_max, yaw_deg, seed):
    rng = np.random.default_rng(seed)
    truth = truth_plant(c, mu, f_max)
    s_true = np.array([0.0, 0.0, np.radians(yaw_deg)])
    nxy, nth = (float(v) for v in args.look_noise.split(","))
    look = s_true + np.r_[rng.normal(0, nxy, 2), np.radians(rng.normal(0, nth))]
    look[2] = look[2] - np.round(look[2] / (np.pi / 2)) * np.pi / 2
    target = look[:2] + D * args.length
    off = A / 2 + HALF
    p = look[:2] - D * (off + 0.02)
    z = np.r_[p, s_true]
    T_total = 0.02 / args.speed + args.length / args.speed + args.hold
    n_steps = int(T_total / args.dt)
    mp = PushPlantParams()
    for kv in args.model:
        k, v = kv.split("=")
        setattr(mp, k, float(v))
    model = PushPlant(mp)
    cfg = PushMpcConfig()
    for kv in args.set:
        k, v = kv.split("=")
        setattr(cfg, k, type(getattr(cfg, k))(float(v)))
    mpc = PushCiMpc(model, cfg)
    s_est = np.r_[look[:2], 0.0]  # the planner's box: looked centre, yaw 0 (the flat pusher turns it flush)
    cxy, cth = (float(v) for v in args.cam_noise.split(","))
    cam_bias = rng.normal(0, args.cam_bias, 2)
    hist_true, hist_est = [], []  # per step, for the delayed camera frames
    cam_every = max(1, int(round(1.0 / (args.cam_rate * args.dt))))
    cam_lag = int(round(args.cam_delay / args.dt))
    t_mpc0, U, t_plan = None, None, -1.0

    def plan_u(tq):  # set-point of the running plan at time tq (since contact)
        k = min(max(int((tq - t_plan) / mpc.cfg.dt), 0), mpc.cfg.H - 1)
        a = min(max((tq - t_plan - k * mpc.cfg.dt) / mpc.cfg.dt, 0.0), 1.0)
        u_prev = p_plan if k == 0 else U[k - 1]
        return u_prev + a * (U[k] - u_prev)
    pending, t_solve, p_plan = None, -1.0, None
    solve_ms = []
    u = p.copy()
    for i in range(n_steps):
        t = i * args.dt
        if ctrl == "line":
            u = look[:2] - D * (off + 0.02) + D * min(args.speed * t, 0.02 + args.length)
            u[0] = look[0]
        else:
            if t_mpc0 is None:  # creep in at the push speed until the model sees contact (gap < 1 mm)
                s_plan = z[2:].copy() if ctrl == "ci_true" else s_est
                gap = model.box_sdf(z[:2] + model.P, s_plan)[0].min()
                if gap < 0.001:
                    t_mpc0 = t
                    s_start = s_plan.copy()
                else:
                    u = u + D * args.speed * args.dt
            if t_mpc0 is not None:
                tp = t - t_mpc0
                if pending is not None and tp >= pending[0] - 1e-9:
                    _, t_plan, U, p_plan = pending
                    pending = None
                if tp - t_solve >= args.solve_period - 1e-9 and pending is None:  # one solver (robot: serial process)
                    t_solve = tp
                    s_plan = z[2:].copy() if ctrl == "ci_true" else s_est
                    z0, t_ref = np.r_[z[:2], s_plan], tp
                    if args.delay_comp and args.solve_latency > 0:  # where the running plan will have taken it
                        t_ref = tp + args.solve_latency
                        z0 = model.step(z0, plan_u(t_ref) if U is not None else u + D * args.speed * args.solve_latency)
                    # reference from the looked start, moving toward the target at the push speed
                    S_ref = line_ref(np.r_[s_start[:2], 0.0], D, args.speed,
                                     max(0.0, (target - s_start[:2]) @ D), t_ref, mpc.cfg.H, mpc.cfg.dt)
                    t0 = time.perf_counter()
                    U_new, info = mpc.solve(z0, S_ref)
                    solve_ms.append((time.perf_counter() - t0) * 1e3)
                    pending = (tp + args.solve_latency, t_ref, U_new.copy(), z0[:2].copy())
                    if args.solve_latency <= 0:
                        _, t_plan, U, p_plan = pending
                        pending = None
                    if args.trace:
                        print(f"  solve t {t:.2f} cost {info['cost0']:.3g} -> {info['cost']:.3g} "
                              f"U0-p {np.round((U_new[0] - z[:2]) * 1e3, 2)} U-p {np.round((U_new[-1] - z[:2]) * 1e3, 1)} "
                              f"box-ref {np.round((s_plan[:2] - S_ref[0, :2]) * 1e3, 2)} "
                              f"Zbox1 {np.round((info['Z'][0][2:4] - s_plan[:2]) * 1e3, 2)}")
                if U is None:  # first plan not there yet: keep creeping (robot)
                    u = u + D * args.speed * args.dt
                else:
                    du = plan_u(tp) - u
                    lim = args.v_max * args.dt
                    u = u + (du if args.v_max <= 0 or np.linalg.norm(du) <= lim else du * lim / np.linalg.norm(du))
        if args.trace and i % 10 == 0:
            print(f"t {t:.1f} u {np.round(u * 1e3, 1)} p {np.round(z[:2] * 1e3, 1)} box {np.round(z[2:4] * 1e3, 1)} "
                  f"th {np.degrees(z[4]):.1f} est {np.round(s_est * 1e3, 1)} mpc {t_mpc0 is not None}")
        p_prev = z[:2].copy()
        z = truth.step(z, u)
        if ctrl in ("ci_obs", "ci_cam") and t_mpc0 is not None:  # nothing touches the box before the first contact
            s_est = model.track(s_est, p_prev, z[:2])
        hist_true.append(z[2:].copy())
        hist_est.append(s_est.copy())
        if ctrl == "ci_cam" and t_mpc0 is not None and i % cam_every == 0 and i >= cam_lag:
            j = len(hist_true) - 1 - cam_lag  # capture step of the frame that arrives now
            meas = hist_true[j] + np.r_[cam_bias + rng.normal(0, cxy, 2), np.radians(rng.normal(0, cth))]
            inn = meas - hist_est[j]
            inn[2] -= np.round(inn[2] / (np.pi / 2)) * np.pi / 2
            # gate (an outlier frame) + no correction into the pusher: a corrected box overlapping the finger made the
            # observer's contact solve diverge (0.1 s latency grid: 7 / 405 estimates metres off, truth blew up once)
            if np.linalg.norm(inn[:2]) < args.cam_gate and abs(inn[2]) < np.radians(10):
                s_est = s_est + args.cam_gain * inn
                phi, nrm = model.box_sdf(z[:2] + model.P, s_est)
                i_min = int(np.argmin(phi))
                if phi[i_min] < -model.prm.skin:  # deeper than the model's contact skin: move the box out along -n
                    s_est[:2] = s_est[:2] + nrm[i_min] * (phi[i_min] + model.prm.skin)
                s_est[2] -= np.round(s_est[2] / (np.pi / 2)) * np.pi / 2
    e = z[2:4] - target
    return {"ctrl": ctrl, "c": c, "mu": mu, "f_max": f_max, "yaw0_deg": yaw_deg, "seed": seed,
            "along_mm": float(e @ D) * 1e3, "lat_mm": float(e @ np.array([-D[1], D[0]])) * 1e3,
            "yaw_deg": float(np.degrees(z[4])), "look_err_mm": float(np.linalg.norm(look[:2] - s_true[:2]) * 1e3),
            "est_err_mm": float(np.linalg.norm(s_est[:2] - z[2:4]) * 1e3) if ctrl in ("ci_obs", "ci_cam") else None,
            "solve_ms_med": float(np.median(solve_ms)) if solve_ms else None}


if args.trace:
    c_, *g_ = args.trace.split(",")
    print(run(c_, *(float(v) for v in g_[:4]), int(g_[4])))
    raise SystemExit
if args.grid == "small":
    grid = list(itertools.product([0.028], [0.3], [0.5], [0, 5], [0]))
elif args.grid == "mid":  # 16 scenarios for the ablation queue
    grid = list(itertools.product([0.02, 0.035], [0.2, 0.5], [0.5], [-5, 0, 5, 10], [0]))
else:
    grid = list(itertools.product([0.02, 0.028, 0.035], [0.2, 0.3, 0.5], [0.3, 0.5, 1.0], [-10, -5, 0, 5, 10], [0, 1, 2]))
i_sh, n_sh = (int(v) for v in args.shard.split("/"))
jobs = [(c, g) for c in args.ctrl.split(",") for g in grid][i_sh::n_sh]
done = set()
try:
    for line in open(args.out):
        r = json.loads(line)
        done.add((r["ctrl"], r["c"], r["mu"], r["f_max"], r["yaw0_deg"], r["seed"]))
except FileNotFoundError:
    pass
with open(args.out, "a") as fo:
    for ctrl, g in jobs:
        if (ctrl, *g) in done:
            continue
        t0 = time.time()
        r = run(ctrl, *g)
        r["wall_s"] = time.time() - t0
        fo.write(json.dumps(r) + "\n")
        fo.flush()
        print(json.dumps(r), flush=True)
