#!/usr/bin/env python3
"""Offline end-to-end test of the pin declutter loop (user, 2026-11-19): the REAL loop (scripts/real/declutter_loop.sh,
pin_plan.py, pin_update.py, declutter.push_status) against a simulated pin world; only the robot / camera steps are
stand-ins with the same command-line interface and output files:

  scan stand-in   (SCAN_CMD):  declutter_e2e.py pinsee --out DIR ...   -> DIR/pinsee/pins.json = true poses + scan noise
  push stand-in   (PUSH_CMD):  declutter_e2e.py push --out DIR <the runner's args>
                  the runner's declutter part: plan step from --push-plan (or plan_push), stop rules (graspable / freed
                  pins / neighbour guard / loosen tol / timeout); C3 = SamplingC3 with the real runner's planner settings
                  (declutter cost, admm 8, N 12, head-only sampling, neighbours as sampler obstacles); plant = QSPin for
                  EVERY pin (pin_qs_plant, fitted to real pushes), pusher = impedance point mass with the real speed
                  limit, tracker = latency + noise; writes summary.json / traj.npz / dash.jsonl like push_c3plus_real.
  world           $DECLUTTER_WORLD (json: true pin poses, rng state, collisions); `init` creates it.

Not modelled: pin-pin contact forces (overlaps are COUNTED as collisions, pins are not pushed apart), the set-point
guards of push_c3plus_real (descend-first / keep-out / table), ROS timing. Run the whole thing with declutter_e2e.sh.
"""
import argparse
import json
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "real"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
from ci_mpc_planner import declutter as DC  # noqa: E402

TABLE_Z = 0.0033


def wload():
    return json.load(open(os.environ["DECLUTTER_WORLD"]))


def wsave(w):
    json.dump(w, open(os.environ["DECLUTTER_WORLD"], "w"), indent=1)


def cmd_init(a):
    if a.from_pins:
        P = [p["pose"] for p in json.load(open(a.from_pins))["pins"]]
    else:
        sys.path.insert(0, HERE)
        import declutter_bench as B
        P = [p.tolist() for p in B.cluster(a.seed, centre=(0.47, -0.03))]
    w = dict(pins=[[float(v) for v in p] for p in P], seed=a.seed, n_scan=0, n_push=0, collisions=[])
    os.environ["DECLUTTER_WORLD"] = a.world
    wsave(w)
    print(f"declutter_e2e: world {a.world}: {len(P)} pins, {sum(DC.graspable([np.array(p) for p in P]))} graspable")


def cmd_pinsee(a):
    w = wload()
    r = np.random.default_rng(1000 + w["seed"] * 100 + w["n_scan"])
    w["n_scan"] += 1
    wsave(w)
    pins = [dict(pose=[p[0] + r.normal(0, a.noise_pos), p[1] + r.normal(0, a.noise_pos),
                       p[2] + r.normal(0, math.radians(a.noise_yaw_deg))], n_views=8, spread_mm=1.5, iou=0.85)
            for p in w["pins"]]
    os.makedirs(os.path.join(a.out, "pinsee"), exist_ok=True)
    json.dump(dict(cluster={}, views=[], pins=pins, dropped=[], ok=True, detector="sim"),
              open(os.path.join(a.out, "pinsee", "pins.json"), "w"), indent=1)
    print(f"pinsee [sim]: {len(pins)} pins (0 uncertain), 0 single-view detections dropped, 8 wrist views -> OK -> "
          f"{a.out}/pinsee/pins.json", flush=True)
    if os.environ.get("PINSEE_THEN"):                          # as tool_session_real pinsee: plan right after the solve
        import subprocess
        subprocess.run(["bash", "-c", os.environ["PINSEE_THEN"]])


def _mtv(A, B):
    """minimum translation vector moving convex quad B out of A (None if separated)."""
    best = None
    for P in (A, B):
        for k in range(4):
            e = P[(k + 1) % 4] - P[k]
            n = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
            pa, pb = A @ n, B @ n
            ov = min(pa.max() - pb.min(), pb.max() - pa.min())
            if ov <= 0:
                return None
            if best is None or ov < best[0]:
                sgn = 1.0 if (B.mean(0) - A.mean(0)) @ n >= 0 else -1.0
                best = (ov, sgn * n)
    return best[0] * best[1]


def shove_pins(W, pusher=None, iters=4):
    """crude pin-pin contact: an overlapping pin is translated out along the minimum translation vector (no rotation).
    The pin the pusher drives (`pusher` index) is not moved back; otherwise both share the correction."""
    for _ in range(iters):
        moved = False
        for a_ in range(len(W)):
            for b_ in range(a_ + 1, len(W)):
                if np.linalg.norm(W[a_][:2] - W[b_][:2]) > 0.045:
                    continue
                v = None
                for A in DC.pin_polys(W[a_]):
                    for B in DC.pin_polys(W[b_]):
                        m = _mtv(A, B)
                        if m is not None and (v is None or np.linalg.norm(m) > np.linalg.norm(v)):
                            v = m
                if v is None:
                    continue
                v = v * (1.0 + 0.0001 / max(np.linalg.norm(v), 1e-9))
                if pusher == a_:
                    W[b_][:2] += v
                elif pusher == b_:
                    W[a_][:2] -= v
                else:
                    W[b_][:2] += v / 2
                    W[a_][:2] -= v / 2
                moved = True
        if not moved:
            break


def cmd_push(a, extra):
    from ci_mpc_planner.c3plus.c3plus import C3Options
    from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
    from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, NX, ObjectGeometry, PlannerParams, quat_yaw, yaw_of
    from ci_mpc_planner.c3plus.lcs import obstacle_discs
    from ci_mpc_planner.c3plus.objects import make_object
    from pin_qs_plant import QSPin
    from push_c3plus import DECLUTTER_CP, DECLUTTER_N
    sys.path.insert(0, os.path.join(ROOT, "mujoco_push", "diag"))
    from multi_lcs_test import interp

    os.makedirs(a.out, exist_ok=True)
    w = wload()
    w["n_push"] += 1
    rng = np.random.default_rng(5000 + w["seed"] * 100 + w["n_push"])
    g = DC.Gripper(margin=a.grasp_margin)
    zp = [np.asarray(p["pose"], float) for p in json.load(open(a.pins_json))["pins"]]
    summ = dict(args=dict(vars(a), extra=extra), zed_pins=[p.tolist() for p in zp], pin_source=a.pins_json, results=[],
                aborted=None)
    plan, loosen, blocker = None, False, False
    later = {}                                   # scan index -> the plan's LAST target for that pin (later steps)
    plan_rest, plan_final_left = [], 0           # plan-aware graspable stop (as push_c3plus_real 89f13ba)
    if a.push_plan:
        pp_ = json.load(open(a.push_plan))
        plan_rest, plan_final_left = pp_["steps"][1:], int(pp_.get("final_left", 0))
        for st_l in pp_["steps"][1:]:
            later[int(st_l["pin"])] = np.asarray(st_l["target"], float)
        if pp_["steps"]:
            st = pp_["steps"][0]
            plan = DC.Push(st["pin"], np.asarray(st["target"], float), 0.0, st["n_left"])
            loosen = st.get("kind") == "loosen"
            if not loosen and DC.is_graspable(int(st["pin"]), zp, DC.Gripper(margin=a.grasp_margin)):
                loosen = blocker = True              # blocker step: runs to its target (as push_c3plus_real)
                print("push_c3plus_real[sim]: blocker step (pin already graspable): runs to its target", flush=True)
            print(f"push_c3plus_real[sim]: plan step 1 of {len(pp_['steps'])}: pin #{st['id']} (list index {st['pin']}) "
                  f"({pp_['replanned']})", flush=True)
    else:
        plan = DC.plan_push(zp, g, reach=((0.30, 0.70), (-0.30, 0.30)), tool_r=a.ee_radius)
    if plan is None:
        n_ok = sum(DC.graspable(zp, g))
        print(f"push_c3plus_real[sim]: auto: nothing to push ({n_ok}/{len(zp)} pins graspable)", flush=True)
        json.dump(dict(summ, nothing_to_do=True, n_graspable=int(n_ok), n_pins=len(zp)),
                  open(os.path.join(a.out, "summary.json"), "w"), indent=1)
        wsave(w)
        return
    pick = zp[plan.pin]
    others = [p for j, p in enumerate(zp) if j != plan.pin]
    summ.update(declutter=dict(pin=plan.pin, target=plan.target.tolist(), n_left=plan.n_left),
                others=[p.tolist() for p in others])
    summ["args"]["pin_hint"] = f"{pick[0]:.4f},{pick[1]:.4f},{math.degrees(pick[2]):.1f}"
    # the TRUE pin this scan entry is (nearest; the scan noise is ~1 mm)
    W = [np.asarray(p, float) for p in w["pins"]]
    summ["true_before"] = [p.tolist() for p in W]
    k_true = int(np.argmin([np.linalg.norm(p[:2] - pick[:2]) for p in W]))
    need = DC.freed_by(pick, plan.target, others, g)
    if blocker and a.blocker_stop == "freed" and need:
        # blocker variant "freed" (2026-11-20, pinpush_1142 / 1257: blockers drifted and ran into the 120 s timeout): the
        # graspable stop (pin + the pins it frees) instead of the 8 mm target tolerance, once the pin moved >= 5 mm
        loosen = False
        print(f"push_c3plus_real[sim]: blocker step: stops when the {len(need)} pin(s) it frees are graspable", flush=True)
    t_lim = a.blocker_timeout if (blocker and a.blocker_timeout > 0) else a.timeout
    gap0 = DC.min_pin_dist(0, [pick] + others)
    rt = {"t": -9.0, "n": 0, "from": np.asarray(pick, float), "target": np.asarray(plan.target, float), "gap": gap0}
    print(f"push_c3plus_real[sim]: declutter push pin {plan.pin} -> ({plan.target[0]:.3f}, {plan.target[1]:.3f}), "
          f"{np.linalg.norm(plan.target[:2] - pick[:2]) * 100:.1f} cm{' (loosen)' if loosen else ''}; frees {len(need)}",
          flush=True)

    # ---- planner as on the real runner (declutter cost, admm 8, N 12, head-only samples, neighbours = sampler discs)
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=a.loosen_tol if loosen else 0.005,
              ang_tol=0.2, repos_speed=0.1, yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04,
              progress_loops=32, buffer_distance=0.010, sample_clearance=0.008, obstacle_clearance=0.004,
              sample_parts=(0,), z_push=0.008, seed=w["n_push"])
    cp.update(DECLUTTER_CP)
    cp["w_neighbour"] = a.w_neighbour
    if a.multi > 0:
        cp.update(sample_objects="uniform" if a.multi_mode == "end" else "primary", w_extra=1.0,
                  q_extra=(0.0,) * 4 + (a.extra_pos_w, a.extra_pos_w, 0.0) + (0.05,) * 6)
    r_tool = a.ee_radius
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=r_tool)
    pp.n_obstacle = 0
    pp.ee_contacts = a.ee_contacts
    geom = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    ctrl = SamplingC3(geom, pp, C3Options(N=a.N or DECLUTTER_N, admm_iter=a.admm, rho_scale=1.73), ControllerParams(**cp))
    ctrl.set_obstacles([d for o in others for d in obstacle_discs(make_object("pin"), o[0], o[1], o[2], r_min=0.004)])
    ctrl.reset_goal(plan.target[:2], float(plan.target[2]))
    plants = [QSPin(r=r_tool) for _ in W]
    pin_geom = ObjectGeometry(make_object("pin", 0.0226), pp.n_ground)
    # neighbour bookkeeping for --multi: true-world indices of the scan's others (nearest true pin to each scan pose)
    oth_true = [int(np.argmin([np.linalg.norm(np.asarray(q)[:2] - o[:2]) for q in W])) for o in others]
    solve_ms = []
    h = geom.h
    d_ = plan.target[:2] - pick[:2]
    d_ /= max(np.linalg.norm(d_), 1e-9)
    pe = np.r_[pick[:2] - 0.04 * d_, 0.033]                 # the runner's start pose: 4 cm back, 30 mm up
    ve, sp = np.zeros(3), pe.copy()
    K = 300.0
    D_ = 2 * math.sqrt(K * pp.m_ee)
    dt, t, next_plan, cmd = 0.01, 0.0, 0.0, None
    hist, trk, next_track = [], None, 0.0
    rec, stop, okg = [], None, False
    vmax = 0.10
    ln = dict(mode="push", v=np.zeros(3))                   # --executor line state
    if a.executor == "line":
        pe = np.r_[pick[:2] - 0.04 * d_, 0.033]             # start 4 cm behind, 33 mm up, then come down
        sp = pe.copy()
        ln.update(mode="down", bk=pe[:2].copy())
    if a.executor == "ideal":                               # upper bound: the pin lands exactly on its target
        rec.append((0.0, W[k_true].copy(), pe.copy(), 0.0))
        W[k_true] = np.asarray(plan.target, float).copy()
        trk, okg, t = W[k_true].copy(), True, 1.0
        rec.append((t, W[k_true].copy(), pe.copy(), 0.0))
        shove_pins(W, pusher=k_true)
    while t < t_lim and a.executor != "ideal":
        if t >= next_track:
            hist.append((t, W[k_true] + np.r_[rng.normal(0, 0.0007, 2), rng.normal(0, math.radians(1.0))]))
            next_track = t + 1.0 / 10.0
        av = [s for s in hist if s[0] <= t - 0.08]
        if av:
            trk = av[-1][1]
        if t >= next_plan and trk is not None:
            x = np.zeros(NX)
            x[IPE] = pe
            x[IVE] = ve
            x[IQ] = quat_yaw(trk[2])
            x[IPO] = [trk[0], trk[1], h]
            if a.retarget and not loosen and t - rt["t"] >= 1.0 and rt["n"] < 5:
                # option 2 (2026-11-19): re-target from where the pin actually is when it drifted off its planned path
                # or closes on a neighbour - the high-level rule (plan_push, separation reward) for this pin only
                p0_, t0_ = rt["from"], rt["target"]
                ax_ = t0_[:2] - p0_[:2]
                L_ = np.linalg.norm(ax_)
                lat = abs(np.cross(ax_ / max(L_, 1e-9), trk[:2] - p0_[:2])) if L_ > 1e-6 else 0.0
                gnow = DC.min_pin_dist(0, [trk] + others)
                if lat > a.retarget_lat or (gnow < 0.012 and rt["gap"] - gnow > 0.002):
                    rt["t"] = t
                    Q_ = [np.asarray(trk, float)] + [np.asarray(o, float) for o in others]
                    np_ = DC.plan_push(Q_, g, reach=((0.30, 0.70), (-0.30, 0.30)), movable=[0], tool_r=a.ee_radius,
                                       w_sep=1.0, r_cap=0.03)
                    d_old = ax_ / max(L_, 1e-9)
                    d_new = (np_.target[:2] - trk[:2]) if np_ is not None else None
                    turn = (math.degrees(math.acos(np.clip(d_old @ (d_new / max(np.linalg.norm(d_new), 1e-9)), -1, 1)))
                            if d_new is not None else 0.0)
                    if np_ is None or turn <= 20.0:
                        print(f"push_c3plus_real[sim]: retarget check at {t:.1f} s (drift {lat * 1e3:.1f} mm, gap "
                              f"{gnow * 1e3:.1f} mm): {'no valid target' if np_ is None else f'turn {turn:.0f} deg, kept'}",
                              flush=True)
                    if np_ is not None and turn > 20.0:
                        rt.update(n=rt["n"] + 1, target=np.asarray(np_.target, float), gap=gnow,
                                  **{"from": np.asarray(trk, float)})
                        ctrl.reset_goal(np_.target[:2], float(np_.target[2]))
                        need = DC.freed_by(trk, np_.target, others, g)
                        print(f"push_c3plus_real[sim]: RETARGET {rt['n']} at {t:.1f} s (drift {lat * 1e3:.1f} mm, gap "
                              f"{gnow * 1e3:.1f} mm) -> ({np_.target[0]:.3f}, {np_.target[1]:.3f})", flush=True)
            st_, gap_ = DC.push_status(trk, others, g, start_gap=gap0, stop_buffer=a.stop_buffer,
                                       guard=a.neighbour_guard if a.neighbour_guard > 0 else -1.0, need=need)
            if st_ == "graspable" and loosen:
                st_ = None
            if st_ == "graspable" and blocker and np.linalg.norm(np.asarray(trk[:2]) - pick[:2]) < 0.005:
                st_ = None                           # a blocker must have moved >= 5 mm (no instant stop, 2026-11-19 bug)
            if st_ == "graspable" and plan_rest and a.plan_aware_stop == "on":
                # same rule as push_c3plus_real: stop early only if the plan's later steps stay valid with the pin at
                # its tracked pose (the plan's pin list = zp)
                import pin_plan as PP_
                P_now = [np.asarray(q_, float) for q_ in zp]
                P_now[int(plan.pin)] = np.asarray(trk, float)
                ok_rest, why_rest = PP_.rest_valid(P_now, plan_rest, g, a.ee_radius, plan_final_left)
                if not ok_rest:
                    if not rt.get("rest_note"):
                        print(f"push_c3plus_real[sim]: pin graspable, but the plan's later steps need its target "
                              f"({why_rest}): continuing", flush=True)
                        rt["rest_note"] = True
                    st_ = None
            if st_ is not None:
                stop = dict(reason=st_, gap_mm=float(1e3 * gap_), t=float(t))
                okg = st_ == "graspable"
                print(f"push_c3plus_real[sim]: STOP push: {st_} (gap {gap_ * 1e3:.1f} mm) after {t:.1f} s", flush=True)
                break
            if a.executor == "line":
                # classical push-through-the-centre: drive along the line pin -> target, steer the pusher back onto
                # that line through the tracked pin; if the pusher ends up beside / ahead of the pin, lift and
                # come back down behind it
                tg_ = rt["target"][:2]
                c_ = trk[:2]
                if np.linalg.norm(tg_ - c_) < cp["pos_tol"]:
                    okg = True
                    break
                g_ = (tg_ - c_) / max(np.linalg.norm(tg_ - c_), 1e-9)
                n_ = np.r_[-g_[1], g_[0]]
                rel = pe[:2] - c_
                e_, a_ = float(n_ @ rel), float(g_ @ rel)
                if ln.get("n_repos", 0) >= 6:
                    print(f"push_c3plus_real[sim]: line: gave up after 6 repositions at {t:.1f} s", flush=True)
                    break
                if ln["mode"] == "push" and (abs(e_) > a.line_lat or a_ > 0.0):
                    ln["mode"] = "repos"
                    print(f"push_c3plus_real[sim]: line: reposition at {t:.1f} s (lateral {e_ * 1e3:.1f} mm)", flush=True)
                if ln["mode"] == "repos":                 # up -> over (behind the pin, fixed point) -> down
                    ln["bk"] = c_ - 0.03 * g_
                    ln["mode"] = "up"
                if ln["mode"] == "up":
                    v_ = np.r_[0.0, 0.0, 0.05]
                    if sp[2] >= 0.033:
                        ln["mode"] = "over"
                if ln["mode"] == "over":
                    dv = ln["bk"] - sp[:2]
                    v_ = np.r_[min(0.08, np.linalg.norm(dv) / 0.07) * dv / max(np.linalg.norm(dv), 1e-9), 0.0]
                    if np.linalg.norm(dv) < 0.001 and np.linalg.norm(pe[:2] - ln["bk"]) < 0.002:
                        ln["mode"] = "down"
                if ln["mode"] == "down":
                    v_ = np.r_[0.0, 0.0, -0.05]
                    if sp[2] <= a.line_z + 0.0005 and pe[2] <= a.line_z + 0.002:
                        ln["mode"], v_ = "push", np.zeros(3)
                        ln["n_repos"] = ln.get("n_repos", 0) + 1
                if ln["mode"] == "push":
                    v_ = np.r_[a.line_v * g_ - a.line_k * e_ * n_, 0.0]
                ln["v"] = v_
                next_plan = t + 0.07
                cmd = None
            elif ctrl.at_goal(x):
                okg = True
                break
            if a.multi > 0:
                # Push Anything: the K neighbours nearest the pushed pin appended to the state (13 each: q, p, w, v)
                src = [W[j] for j in oth_true] if a.multi_source == "true" else others
                near_ = sorted(range(len(src)), key=lambda j: np.linalg.norm(src[j][:2] - trk[:2]))[:a.multi]
                xs = np.zeros(NX + 13 * len(near_))
                xs[:NX] = x
                for m_, j in enumerate(near_):
                    o_ = NX + 13 * m_
                    xs[o_:o_ + 4] = quat_yaw(src[j][2])
                    xs[o_ + 4:o_ + 7] = [src[j][0], src[j][1], h]
                ctrl.set_extras([pin_geom] * len(near_))
                # goals for the extra pins: the plan's pose for them (scan index of others[j] = j or j + 1)
                zi = lambda j_: j_ if j_ < plan.pin else j_ + 1          # noqa: E731
                ctrl.extra_goals = [later.get(zi(j)) if a.multi_mode in ("step", "end") else None for j in near_]
                x = xs
            if a.executor == "c3":
                t_s = time.perf_counter()
                cmd = ctrl.step(x, t)
                solve_ms.append(1e3 * (time.perf_counter() - t_s))
                next_plan = t + 0.07
        if a.executor == "line":
            sp = sp + ln["v"] * dt
            sp[2] = min(max(sp[2], r_tool + 0.0005), 0.033)
            ac = K * (sp - pe) - D_ * ve
            ve = ve + ac * dt
            pe = pe + ve * dt
            pe[2] = max(pe[2], r_tool + 0.0005)
        elif cmd is not None:
            pd, _ = interp(cmd, t)
            step = pd - sp
            n_ = float(np.linalg.norm(step[:2]))
            if n_ > vmax * dt:
                step[:2] *= vmax * dt / n_
            step[2] = float(np.clip(step[2], -0.05 * dt, 0.05 * dt))
            sp = sp + step
            ac = K * (sp - pe) - D_ * ve
            ve = ve + ac * dt
            pe = pe + ve * dt
            pe[2] = max(pe[2], r_tool + 0.0005)
        for kk, pl in enumerate(plants):                      # the pusher can move ANY pin
            pl.step(W[kk], pe, 0.0)
        shove_pins(W, pusher=k_true)
        if int(round(t / dt)) % 5 == 0:
            rec.append((t, W[k_true].copy(), pe.copy(), 0.0 if trk is None else t - (av[-1][0] if av else t)))
        t += dt
    # collisions: pin outlines overlapping after the push (pin-pin contact is not simulated)
    coll = []
    for i in range(len(W)):
        for j in range(i + 1, len(W)):
            if DC.poly_dist_matrix(DC._pin_quads([W[i]]), DC._pin_quads([W[j]])).min() <= 0.0:
                coll.append([i, j])
    if coll:
        w["collisions"].append(dict(push=w["n_push"], pairs=coll))
    w["pins"] = [p.tolist() for p in W]
    wsave(w)
    err = float(np.linalg.norm(trk[:2] - plan.target[:2])) if trk is not None else float("nan")
    summ["results"] = [dict(goal=0, success=bool(okg), time=float(t), pos_err=err, ang_err=0.0,
                            target=plan.target.tolist())]
    summ["stop"] = stop
    summ["true_after"] = [p.tolist() for p in W]
    summ["k_true"] = k_true
    summ["executor"] = a.executor
    summ["retargets"] = rt["n"]
    summ["solve_ms_median"] = float(np.median(solve_ms)) if solve_ms else None
    T = np.array([r_[0] for r_ in rec])
    np.savez(os.path.join(a.out, "traj.npz"), t=T, obj=np.array([[r_[1][0], r_[1][1]] for r_ in rec]),
             yaw=np.array([r_[1][2] for r_ in rec]), ee=np.array([r_[2] for r_ in rec]),
             track_age=np.array([r_[3] for r_ in rec]))
    with open(os.path.join(a.out, "dash.jsonl"), "w") as fh:
        t_wall = time.time() - (rec[-1][0] if rec else 0)
        for r_ in rec:
            fh.write(json.dumps(dict(ts=t_wall + r_[0], type="state", data=dict(
                box=r_[1].tolist(), ee=(r_[2] + [0, 0, TABLE_Z]).tolist(), goal=plan.target.tolist(), half=[0.0195, 0.005, 0.005],
                fn=0.0, pos_err=0.0, track_age=r_[3], held=False, cmd_mode="c3", table_z=TABLE_Z))) + "\n")
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    print(f"push_c3plus_real[sim]: goal 0 {'reached' if okg else 'TIMEOUT'} in {t:.1f} s, err {err * 1e3:.1f} mm, "
          f"solve {np.median(solve_ms) if solve_ms else float('nan'):.0f} ms median"
          f"{'; COLLISION pins ' + str(coll) if coll else ''}", flush=True)


def cmd_report(a):
    w = json.load(open(a.world))
    P = [np.array(p) for p in w["pins"]]
    ok = DC.graspable(P, DC.Gripper(margin=a.grasp_margin))
    print(f"declutter_e2e TRUTH: {sum(ok)}/{len(P)} graspable, {w['n_push']} pushes, {w['n_scan']} scans, "
          f"collisions {w['collisions'] or 'none'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init")
    p.add_argument("--world", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-pins", default="")
    p = sub.add_parser("pinsee")
    p.add_argument("--known-pins", default="", help="(real scan option, accepted and ignored: the sim sees every pin)")
    p.add_argument("--out", required=True)
    p.add_argument("--noise-pos", type=float, default=0.001)
    p.add_argument("--noise-yaw-deg", type=float, default=1.5)
    p = sub.add_parser("push")
    p.add_argument("--out", required=True)
    p.add_argument("--pins-json", required=True)
    p.add_argument("--push-plan", default="")
    p.add_argument("--grasp-margin", type=float, default=0.012)
    p.add_argument("--stop-buffer", type=float, default=0.002)
    p.add_argument("--plan-aware-stop", choices=["on", "off"], default="off")   # as push_c3plus_real (A/B: off wins)
    p.add_argument("--neighbour-guard", type=float, default=0.0015)
    p.add_argument("--loosen-tol", type=float, default=0.008)
    p.add_argument("--blocker-stop", choices=["target", "freed"], default="target", help="blocker steps: target = run to the "
                   "target within --loosen-tol; freed = stop when the pins it frees are graspable (after >= 5 mm)")
    p.add_argument("--blocker-timeout", type=float, default=0.0, help="blocker steps' timeout [s] (0 = --timeout)")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--admm", type=int, default=8)
    p.add_argument("--ee-radius", type=float, default=0.0029)
    p.add_argument("--N", type=int, default=0, help="C3 horizon (0 = the declutter preset, 12)")
    p.add_argument("--executor", choices=["c3", "line", "ideal"], default="c3", help="who executes the planned push: "
                   "c3 = SamplingC3; line = classical push-through-the-centre line pusher; ideal = the pin is placed on "
                   "its target (planner upper bound)")
    p.add_argument("--line-z", type=float, default=0.006, help="line pusher height [m]")
    p.add_argument("--line-v", type=float, default=0.04, help="line pusher speed [m/s]")
    p.add_argument("--line-k", type=float, default=3.0, help="line pusher lateral gain [1/s]")
    p.add_argument("--line-lat", type=float, default=0.006, help="lateral offset that triggers a reposition [m]")
    p.add_argument("--retarget", type=int, default=0, help="option 2: re-target the push from the pin's tracked pose "
                   "(plan_push for this pin) when it drifts off its path or closes on a neighbour")
    p.add_argument("--retarget-lat", type=float, default=0.008, help="sideways drift that triggers a re-target [m]")
    p.add_argument("--w-neighbour", type=float, default=0.0, help="neighbour term in C3's contact-spot ranking "
                   "(ControllerParams.w_neighbour; 0 = off)")
    p.add_argument("--multi", type=int, default=0, help="Push Anything: the K nearest neighbour pins as free objects in "
                   "the LCS (object-object contacts) with a 'stay' cost towards their pose")
    p.add_argument("--multi-source", choices=["true", "scan"], default="true", help="neighbour poses fed to the model: "
                   "true (= perfect neighbour tracking) or the scan poses (what the robot has today: not tracked)")
    p.add_argument("--ee-contacts", choices=["nearest", "all"], default="all", help="--multi: pusher contact with the "
                   "nearest object only (Push Anything) or with every object")
    p.add_argument("--multi-mode", choices=["stay", "step", "end"], default="stay", help="neighbour goals: stay = current "
                   "pose; step = the high-level plan's pose for that pin (its later target if the plan moves it, else "
                   "stay), sampler on the pushed pin only; end = plan-end goals AND the sampler may push any pin in the "
                   "model (Push Anything as is, our plan as the goal configuration)")
    p.add_argument("--extra-pos-w", type=float, default=200.0, help="'stay' weight on a neighbour's position (the "
                   "pushed pin's own position weight is 200 / 200 / 120)")
    p = sub.add_parser("report")
    p.add_argument("--world", required=True)
    p.add_argument("--grasp-margin", type=float, default=0.012)
    a, extra = ap.parse_known_args()
    if a.cmd == "pinsee":
        a = ap.parse_known_args()[0]
    {"init": cmd_init, "pinsee": cmd_pinsee, "report": cmd_report}.get(a.cmd, lambda a_: cmd_push(a_, extra))(a)


if __name__ == "__main__":
    main()
