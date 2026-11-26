#!/usr/bin/env python3
"""Open-loop replay of a robot push's per-cycle C3+ inputs through push_env's controller (src-f1, 2026-11-26).

Question (src-58): on the robot C3+'s plan TARGET moves 1.5-3.4x slower than in push_env with the same code / config.
Is that the controller (internal state, timing) or the closed loop (the states it is fed)? Here push_env's controller
(push_env.build_controller with the run's planner_sets / planner / N / declutter_cost) is fed the robot's states
cycle by cycle in time order, exactly as the runner calls it (push_c3plus.w_cycle: record_solve_time(previous cycle's
latency), then step(x, t)): x = logged pusher position (log.jsonl sw.ee), pusher velocity (finite difference of
rec.npy's measured p), tracked pin pose (sw.obj), zero object twist. Per robot C3 cycle it compares the plan's xy speed
over the window in which that cycle's plan was active on the robot ([t_i + solve_i, t_i+1 + solve_i+1]) with the
robot's own plan-target speed (rec.npy) over the same window.
    c3_replay.py pinpush_1757/push_3 [pinpush_1546/push_7 ...]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import push_env as E  # noqa: E402
import cma_exec as C  # noqa: E402
import honest_replay_calib as HC  # noqa: E402
import robot_replay_calib as RC  # noqa: E402

R_TIP = 0.0031


def setup(src):
    run, push = src.split("/")
    d = os.path.join(RC.RUNS, src)
    S = json.load(open(os.path.join(d, "summary.json")))
    a = S.get("args") or {}
    P = next(p for p in C.logged_pushes([run]) if p["src"] == src)
    sets = list(S.get("planner_sets") or a.get("set") or [])
    th = RC.run_theta(dict(a, set=sets))
    theta = dict(th[0] if isinstance(th, tuple) else th)
    theta.pop("ffa", None)
    theta.pop("ff_plan", None)
    planner = dict(HC.planner_of(dict(a, set=sets), int(a.get("admm") or 8)), declutter_cost=a.get("declutter_cost") or "",
                   N=int(a.get("N") or 7))
    for kv in sets:
        if kv.startswith("c3.rho_scale="):
            planner["rho"] = float(kv.split("=", 1)[1])
    pins = [np.asarray(q, float) for q in P["scene"]["pins"]]
    k = int(P["scene"]["pin"])
    others = [pins[j] for j in range(len(pins)) if j != k]
    target = np.asarray(P["scene"]["target"], float)
    L = [json.loads(l) for l in open(os.path.join(d, "log.jsonl")) if l.strip()]
    rec = np.load(os.path.join(d, "rec.npy"))
    return dict(theta=theta, planner=planner, others=others, target=target, L=L, rec=rec, args=a)


def _blended(acts, t, blend=0.12, z_push=0.008):
    """the runner's target at t from the replayed plans: the plan active at t (last activation <= t), cross-faded from
    the previous one over `blend` s with smoothstep (push_c3plus_real.py ~1637-1650); C3 plans flat at z_push."""
    k = max((i for i, (ta, _) in enumerate(acts) if ta <= t), default=None)
    if k is None:
        return None
    ta, c = acts[k]
    p, _ = E._plan_pv(c, t)
    if k > 0 and t - ta < blend:
        w = (t - ta) / blend
        w = w * w * (3 - 2 * w)
        po, _ = E._plan_pv(acts[k - 1][1], t)
        p = (1 - w) * po + w * p
    return p


def replay(src, seed=0):
    from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, quat_yaw
    s = setup(src)
    bc = E.build_controller(s["theta"], s["planner"], seed, s["others"], s["target"], True)
    ctrl, h = bc["ctrl"], bc["geom"].h
    L, rec = s["L"], s["rec"]
    tr, p_meas, tgt = rec[:, 0], rec[:, 1:4], rec[:, 7:10]
    out, last_solve, acts, acts_d = [], None, [], []           # acts: (activation time, cmd) as the runner applies plans
    for i, e in enumerate(L):
        sw = e.get("sw") or {}
        if "obj" not in sw or "ee" not in sw:
            last_solve = e.get("solve")
            continue
        t = float(e["t"])
        j = int(np.clip(np.searchsorted(tr, t), 2, len(tr) - 3))
        v = (p_meas[j + 2] - p_meas[j - 2]) / max(tr[j + 2] - tr[j - 2], 1e-6)
        x = np.zeros(NX)
        x[IPE] = np.asarray(sw["ee"], float)
        x[IVE] = v
        ox, oy, oyaw = (float(c) for c in sw["obj"])
        x[IQ] = quat_yaw(oyaw)
        x[IPO] = [ox, oy, h]
        if last_solve is not None:
            ctrl.record_solve_time(float(last_solve))
        cmd = ctrl.step(x, t)
        if e.get("solve") is not None:
            acts.append((t + float(e["solve"]), cmd))
            acts_d.append(dict(ta=t + float(e["solve"]), t=np.asarray(cmd.t, float), p=np.asarray(cmd.p, float),
                               mode=cmd.mode, tip=np.asarray(sw["ee"], float)[:2], obj=np.array([ox, oy, oyaw])))
        last_solve = e.get("solve")
        if i + 1 >= len(L) or e.get("solve") is None or L[i + 1].get("solve") is None:
            continue
        w0, w1 = t + float(e["solve"]), float(L[i + 1]["t"]) + float(L[i + 1]["solve"])
        if w1 - w0 < 0.02:
            continue
        a0, a1 = np.searchsorted(tr, w0), np.searchsorted(tr, w1)
        if a1 >= len(tr) or a0 >= a1:
            continue
        v_robot = float(np.linalg.norm(tgt[a1, :2] - tgt[a0, :2]) / (tr[a1] - tr[a0]))
        p0, _ = E._plan_pv(cmd, w0)
        p1, _ = E._plan_pv(cmd, w1)
        v_rep = float(np.linalg.norm(p1[:2] - p0[:2]) / (w1 - w0))
        sd = E._rect_sd(x[IPE][:2], np.array([ox, oy, oyaw]))[0] - R_TIP
        q0, q1 = _blended(acts, w0 + 1e-6), _blended(acts, w1 - 1e-6)
        v_blend = float(np.linalg.norm(q1[:2] - q0[:2]) / (w1 - w0)) if q0 is not None and q1 is not None else float("nan")
        out.append(dict(t=t, mode_robot=e["mode"], mode_rep=cmd.mode, v_robot=v_robot, v_rep=v_rep, v_blend=v_blend, gap=sd,
                        reason_robot=e.get("reason", ""), reason_rep=(cmd.info or {}).get("reason", "")))
    s["acts"] = acts_d
    return s, out


def _pv(a, t):
    from types import SimpleNamespace
    return E._plan_pv(SimpleNamespace(t=a["t"], p=a["p"]), t)


def switch_stats(acts, approach_mm=6.0):
    """re-anchor decomposition at every plan switch k (both plans C3, tip > approach_mm from the tracked outline at the
    switch): jump = p_k(ta_k) - p_k-1(ta_k) (xy); 'along' = jump . d_old (d_old = unit displacement of plan k-1 over its
    active window [ta_k-1, ta_k]; negative = the new plan starts BEHIND); 'turn' = angle between plan k-1's and plan
    k's displacements over their own active windows; 'dt' = activation interval. Returns arrays."""
    J, A, TU, DT, SP = [], [], [], [], []
    for k in range(1, len(acts) - 1):
        a0, a1, a2 = acts[k - 1], acts[k], acts[k + 1]
        if a0["mode"] != "c3" or a1["mode"] != "c3" or a1.get("obj") is None:
            continue
        gap = E._rect_sd(a1["tip"], np.asarray(a1["obj"], float))[0] - R_TIP
        if gap * 1e3 <= approach_mm:
            continue
        ta0, ta1, ta2 = a0["ta"], a1["ta"], a2["ta"]
        if ta1 - ta0 < 1e-3 or ta2 - ta1 < 1e-3:
            continue
        d_old = _pv(a0, ta1)[0][:2] - _pv(a0, ta0)[0][:2]
        d_new = _pv(a1, ta2)[0][:2] - _pv(a1, ta1)[0][:2]
        jump = _pv(a1, ta1)[0][:2] - _pv(a0, ta1)[0][:2]
        n_old, n_new = np.linalg.norm(d_old), np.linalg.norm(d_new)
        if n_old < 1e-5 or n_new < 1e-5:
            continue
        J.append(np.linalg.norm(jump))
        A.append(float(jump @ d_old / n_old))
        TU.append(math.degrees(math.acos(np.clip(d_old @ d_new / (n_old * n_new), -1, 1))))
        DT.append(ta1 - ta0)
        SP.append(n_old / (ta1 - ta0))
    return dict(jump=np.array(J), along=np.array(A), turn=np.array(TU), dt=np.array(DT), plan_speed=np.array(SP))


def fmt_stats(name, st):
    if len(st["jump"]) == 0:
        return f"   {name}: no approach switches"
    q = lambda v, p: float(np.percentile(v, p))  # noqa: E731
    return (f"   {name:34s} n {len(st['jump']):4d}: |jump| med {1e3 * np.median(st['jump']):.2f} mm, along med "
            f"{1e3 * np.median(st['along']):+.2f} mm (p10 {1e3 * q(st['along'], 10):+.2f}), turn med {np.median(st['turn']):.0f} deg "
            f"(p75 {q(st['turn'], 75):.0f}, share > 45 deg {np.mean(st['turn'] > 45):.0%}), switch interval med "
            f"{1e3 * np.median(st['dt']):.0f} ms (p10-p90 {1e3 * q(st['dt'], 10):.0f}-{1e3 * q(st['dt'], 90):.0f}), "
            f"plan speed med {1e3 * np.median(st['plan_speed']):.1f} mm/s")


def sensitivity(src, slow=0.003, seed=0, tol_variants=None):
    """one-input sensitivity at the robot's SLOW approach cycles (C3, tip > 6 mm from the tracked outline, replayed plan
    < `slow` m/s over its active window): deep-copy the controller (internal state as in the replay) and replan with ONE
    input changed: z = z_push exactly, EE velocity 0, pin yaw + pi (head / shank flip), pin yaw + 3 deg. Per variant: plan
    xy speed over the same window, max ADMM complementarity violation, contact share of the knots (dec_contact)."""
    import copy
    from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, quat_yaw
    s = setup(src)
    bc = E.build_controller(s["theta"], s["planner"], seed, s["others"], s["target"], True)
    ctrl, h, z_push = bc["ctrl"], bc["geom"].h, bc["z_push"]
    L, rec = s["L"], s["rec"]
    tr, p_meas = rec[:, 0], rec[:, 1:4]
    rows, last_solve = [], None
    variants = {"base": lambda x: x, "z = z_push": lambda x: _set(x, IPE, 2, z_push), "EE v = 0": lambda x: _zero(x, IVE),
                "yaw + 180": lambda x: _yaw(x, IQ, math.pi), "yaw + 3 deg": lambda x: _yaw(x, IQ, math.radians(3.0)),
                "ADMM 32": lambda x: x, "ADMM 16": lambda x: x}
    if tol_variants:
        variants = {"base": lambda x: x, "ADMM 16": lambda x: x, "ADMM 32": lambda x: x}
        for tv in tol_variants:
            variants[f"tol {tv:g}"] = lambda x: x
    for i, e in enumerate(L):
        sw = e.get("sw") or {}
        if "obj" not in sw or "ee" not in sw:
            last_solve = e.get("solve")
            continue
        t = float(e["t"])
        j = int(np.clip(np.searchsorted(tr, t), 2, len(tr) - 3))
        x = np.zeros(NX)
        x[IPE] = np.asarray(sw["ee"], float)
        x[IVE] = (p_meas[j + 2] - p_meas[j - 2]) / max(tr[j + 2] - tr[j - 2], 1e-6)
        ox, oy, oyaw = (float(c) for c in sw["obj"])
        x[IQ] = quat_yaw(oyaw)
        x[IPO] = [ox, oy, h]
        if last_solve is not None:
            ctrl.record_solve_time(float(last_solve))
        nxt = L[i + 1] if i + 1 < len(L) else None
        test = (e["mode"] == "c3" and e.get("solve") is not None and nxt is not None and nxt.get("solve") is not None
                and E._rect_sd(x[IPE][:2], np.array([ox, oy, oyaw]))[0] - R_TIP > 0.006)
        snap = copy.deepcopy(ctrl) if test else None
        cmd = ctrl.step(x, t)
        last_solve = e.get("solve")
        if not test or cmd.mode != "c3":
            continue
        w0, w1 = t + float(e["solve"]), float(nxt["t"]) + float(nxt["solve"])
        if w1 - w0 < 0.02:
            continue
        sp_ = lambda c: float(np.linalg.norm(E._plan_pv(c, w1)[0][:2] - E._plan_pv(c, w0)[0][:2]) / (w1 - w0))  # noqa: E731
        if sp_(cmd) >= slow:
            continue
        row = {}
        for name, f in variants.items():
            c2 = copy.deepcopy(snap)
            if c2 is None:
                continue
            x2 = f(x.copy())
            if name.startswith("ADMM "):
                c2.c3.o.admm_iter = int(name.split()[1])
            if name.startswith("tol "):
                c2.c3.o.admm_iter, c2.c3.o.admm_tol, c2.c3.o.admm_min_iter = 32, float(name.split()[1]), 2
            if name != "base" and last_solve is not None:
                pass
            cm = c2.step(x2, t)
            pl = (cm.info or {}).get("plan") or {}
            viol = pl.get("viol")
            row[name] = dict(speed=sp_(cm) if cm.mode == "c3" else float("nan"), mode=cm.mode,
                             viol=float(viol[-1]) if viol is not None and len(viol) else float("nan"),
                             rounds=int(getattr(c2.c3, "admm_rounds", c2.c3.o.admm_iter)),
                             contact=float(np.mean(pl["dec_contact"])) if pl.get("dec_contact") else float("nan"))
        rows.append(row)
    return rows


def _set(x, sl, k, v):
    x[sl.start + k] = v
    return x


def _zero(x, sl):
    x[sl] = 0.0
    return x


def _yaw(x, IQ, d):
    from ci_mpc_planner.c3plus.lcs import quat_yaw, yaw_of
    x[IQ] = quat_yaw(float(yaw_of(x[IQ])) + d)
    return x


def report(src, out, s):
    c3 = [o for o in out if o["mode_robot"] == "c3"]
    agree = np.mean([o["mode_rep"] == o["mode_robot"] for o in out]) if out else float("nan")
    print(f"== {src}: N {s['planner'].get('N')} declutter_cost {s['planner'].get('declutter_cost')!r} planner "
          f"{ {k: v for k, v in s['planner'].items() if k not in ('N', 'declutter_cost')} }; {len(out)} cycles, mode "
          f"agreement replay vs robot {agree:.0%}", flush=True)
    for name, sel in (("C3, all", c3), ("C3, approach (tip > 6 mm)", [o for o in c3 if o["gap"] > 0.006]),
                      ("C3, near (tip <= 6 mm)", [o for o in c3 if o["gap"] <= 0.006]),
                      ("C3, both modes c3", [o for o in c3 if o["mode_rep"] == "c3"])):
        if not sel:
            continue
        vr, vp = np.array([o["v_robot"] for o in sel]), np.array([o["v_rep"] for o in sel])
        vb = np.array([o["v_blend"] for o in sel])
        print(f"   {name:28s} n {len(sel):4d}: robot target {1e3 * np.median(vr):5.1f} mm/s | replayed plan alone "
              f"{1e3 * np.median(vp):5.1f} | replayed plans through the runner's switch + 0.12 s blend "
              f"{1e3 * np.nanmedian(vb):5.1f} mm/s", flush=True)


def main():
    for src in sys.argv[1:] or ["pinpush_1757/push_3", "pinpush_1546/push_7"]:
        s, out = replay(src)
        report(src, out, s)
        print(fmt_stats("ROBOT switches (replayed plans)", switch_stats(s["acts"])), flush=True)


if __name__ == "__main__":
    main()
