#!/usr/bin/env python3
"""Propulsion-artefact analysis of a DAIRLab Push Anything sim log (run_pa_sim.py --lcmlog).

Same questions as our robot analyses (scripts/real/propulsion_budget.py, phantom_log_sweep.py), on THEIR plans:
  1. phantom plans: planned object travel over the horizon vs. what the object actually did over the same sim-time
     window (phantom = plan > 2 mm and actual < 1 mm);
  2. force budget at the first knot (C3_FORCES_CURR = their ContactForceGenerator: unit Anitescu edge x lambda0,
     world frame): pusher->object force vs. ground (table) force along the planned object motion, and the table
     friction that OPPOSES the planned slip relative to mu_g * N_ground (physical sliding = 1.0);
  3. what makes the object move instead: planned pusher velocity along the push and the OSC set-point lead
     (y_des - y of end_effector_target, along the push) = 'press depth' that the Kp 200 task turns into force.

Pairing: forces and plan come from the same solve iff |force_i| == |lambda0_i| for all edges (unit bases).
Contacts: edges are grouped in fours (anitescu, 2 friction dirs) by witness point; a group is 'ground' if its
point is at the lowest z of the message, 'pusher' if it is the group closest to the planned EE position, else
'other' (object-object / wall). Physical edge force = published x sqrt(1 + mu^2) (bases are normalised (n + mu t)).

  ~/ext/pa_venv/bin/python pa_propulsion.py <run dir> [--model-mass 1.0] [--mu-ee 0.42] [--mu-g 0.46]
"""
import argparse
import bisect
import json
import math
import os
import sys

import lcm
import numpy as np

sys.path.insert(0, os.path.expanduser("~/ext/pa_lcmtypes"))
from c3 import lcmt_contact_forces, lcmt_output  # noqa: E402
from dairlib import lcmt_object_state, lcmt_osc_output, lcmt_sampling_c3_debug  # noqa: E402


def load(run, obj_channels):
    log = lcm.EventLog(os.path.join(run, "run.lcmlog"), "r")
    plans, forces, modes, objs, osc = [], [], [], {c: [] for c in obj_channels}, []
    n_osc = 0
    lam_e_max = 0.0
    for ev in log:
        ch = ev.channel
        if ch == "C3_DEBUG_CURR":
            m = lcmt_output.decode(ev.data)
            s = m.solution
            plans.append({"seq": len(plans) + len(forces), "t": s.time_vec[0], "dt": s.time_vec[1] - s.time_vec[0],
                          "X": np.array(s.x_sol), "L": np.array(s.lambda_sol), "U": np.array(s.u_sol)})
        elif ch == "C3_FORCES_CURR":
            m = lcmt_contact_forces.decode(ev.data)
            forces.append({"seq": len(plans) + len(forces), "t": m.utime * 1e-6,
                           "P": np.array([f.contact_point for f in m.forces]),
                           "F": np.array([f.contact_force for f in m.forces])})
        elif ch == "SAMPLING_C3_DEBUG":
            m = lcmt_sampling_c3_debug.decode(ev.data)
            modes.append((m.utime * 1e-6, m.is_c3_mode, m.mode_switch_reason))
        elif ch in objs:
            m = lcmt_object_state.decode(ev.data)
            objs[ch].append((m.utime * 1e-6, m.position[4], m.position[5]))
        elif ch == "OSC_DEBUG_FRANKA":
            n_osc += 1
            if n_osc % 10:
                continue  # 100 Hz is plenty
            m = lcmt_osc_output.decode(ev.data)
            lam_e_max = max(lam_e_max, max((abs(v) for v in m.qp_output.lambda_e_sol), default=0.0))
            for td in m.tracking_data:
                if td.name == "end_effector_target":
                    osc.append((m.utime * 1e-6, np.array(td.y_des), np.array(td.y), np.array(td.ydot),
                                np.array(m.qp_output.lambda_e_sol)))
                    break
    return plans, forces, modes, {c: np.array(v) for c, v in objs.items()}, osc, lam_e_max


def interp_xy(arr, t):
    if len(arr) == 0 or t < arr[0, 0] or t > arr[-1, 0]:
        return None
    return np.array([np.interp(t, arr[:, 0], arr[:, 1]), np.interp(t, arr[:, 0], arr[:, 2])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--model-mass", type=float, default=1.0, help="controller model mass per object (push_t 1.0)")
    ap.add_argument("--mu-ee", type=float, default=0.42)
    ap.add_argument("--mu-g", type=float, default=0.46)
    ap.add_argument("--min-plan-mm", type=float, default=2.0)
    args = ap.parse_args()
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    chans = meta["channels"]
    nobj = len(chans)
    plans, forces, modes, objs, osc, lam_e_max = load(args.run, chans)
    mode_t = [m[0] for m in modes]
    osc_t = [o[0] for o in osc]

    # pair each force message with the plan whose |lambda0| matches |F| (search neighbours in log order)
    rows = []
    fi = 0
    for p in plans:
        lam0 = np.abs(p["L"][:, 0])
        match = None
        for f in forces[max(0, fi - 3): fi + 4]:
            if len(f["F"]) == len(lam0) and np.allclose(np.linalg.norm(f["F"], axis=1), lam0, atol=2e-3, rtol=2e-3):
                match = f
                break
        if match is not None:
            fi = forces.index(match)
        X, dt = p["X"], p["dt"]
        t0 = p["t"]
        k = bisect.bisect_right(mode_t, t0) - 1
        is_c3 = bool(modes[k][1]) if k >= 0 else None
        ee0 = X[0:3, 0]
        nq = 3 + 7 * nobj
        if match is not None:  # contact groups (4 edges each)
            P, F = match["P"], match["F"]
            groups = [list(range(i, min(i + 4, len(P)))) for i in range(0, len(P), 4)]
            zmin = P[:, 2].min()
            gpts = [P[g[0]] for g in groups]
            d_ee = [np.linalg.norm(gp - ee0) for gp in gpts]
            pusher_g = int(np.argmin([d if abs(gpts[i][2] - zmin) > 1e-3 else 1e9 for i, d in enumerate(d_ee)]))
        else:
            groups = []
        for oi in range(nobj):
            pos0 = X[3 + 7 * oi + 4: 3 + 7 * oi + 6, 0]
            posN = X[3 + 7 * oi + 4: 3 + 7 * oi + 6, -1]
            v1 = X[nq + 3 + 6 * oi + 3: nq + 3 + 6 * oi + 5, 1]
            v0 = X[nq + 3 + 6 * oi + 3: nq + 3 + 6 * oi + 5, 0]
            disp = posN - pos0
            plan_mm = 1e3 * np.linalg.norm(disp)
            # actual over the same window, from sim truth
            a0 = interp_xy(objs[chans[oi]], t0)
            a1 = interp_xy(objs[chans[oi]], t0 + dt * (X.shape[1] - 1))
            act_mm = None if a0 is None or a1 is None else 1e3 * np.linalg.norm(a1 - a0)
            row = {"t": round(t0, 3), "obj": oi, "c3_mode": is_c3, "plan_mm": round(plan_mm, 2),
                   "act_mm": None if act_mm is None else round(act_mm, 2)}
            if plan_mm >= args.min_plan_mm:
                d = disp / np.linalg.norm(disp)
                # nearest groups to this object's contacts: ground groups within 0.15 m of the object, pusher group
                f_push = np.zeros(3)
                f_ground = np.zeros(3)
                n_ground = 0.0
                for gi, g in enumerate(groups):
                    fsum = F[g].sum(axis=0)
                    if abs(gpts[gi][2] - zmin) < 1e-3:
                        if np.linalg.norm(gpts[gi][:2] - pos0) < 0.15:
                            fsum = fsum * math.sqrt(1 + args.mu_g ** 2)
                            f_ground += fsum
                            n_ground += fsum[2]
                    elif gi == pusher_g:
                        f_push += fsum * math.sqrt(1 + args.mu_ee ** 2)
                vhat = v1 / np.linalg.norm(v1) if np.linalg.norm(v1) > 1e-4 else d
                if match is None:
                    f_push[:] = np.nan
                    f_ground[:] = np.nan
                    n_ground = np.nan
                fp_d = float(f_push[:2] @ d)
                fg_d = float(f_ground[:2] @ d)
                fric_opp = float(-(f_ground[:2] @ vhat))
                # dv check: m dv/dt along d vs the summed horizontal force (lambda scale)
                m_dv = args.model_mass * float((v1 - v0) @ d) / dt
                # planned pusher velocity along d (knot 1) and OSC lead along d at t0..t0+0.1 s
                vee1 = float(X[nq: nq + 2, 1] @ d)
                j0, j1 = bisect.bisect_left(osc_t, t0), bisect.bisect_left(osc_t, t0 + 0.1)
                lead = [float((o[1][:2] - o[2][:2]) @ d) for o in osc[j0:j1]]
                lam_e = [float(o[4][:2] @ d) if len(o[4]) >= 2 else 0.0 for o in osc[j0:j1]]
                f_sum = fp_d + fg_d
                nanok = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v  # noqa: E731
                row.update({"F_push_d": nanok(round(fp_d, 4)), "F_ground_d": nanok(round(fg_d, 4)),
                            "N_ground": nanok(round(n_ground, 4)),
                            "fric_ratio": round(fric_opp / (args.mu_g * n_ground), 4) if n_ground > 1e-6 else None,
                            "m_dv_dt": round(m_dv, 4), "v_ee_plan_d": round(vee1, 4),
                            "lam_e_d": round(float(np.median(lam_e)), 3) if lam_e else None,
                            "scale": round(m_dv / f_sum, 3) if not math.isnan(f_sum) and abs(f_sum) > 1e-3 else None,
                            "osc_lead_mm": round(1e3 * float(np.median(lead)), 2) if lead else None})
            rows.append(row)

    out = os.path.join(args.run, "propulsion_rows.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def med(key, sel):
        v = [r[key] for r in sel if r.get(key) is not None]
        return (float(np.median(v)), float(np.percentile(v, 10)), float(np.percentile(v, 90)), len(v)) if v else None

    c3rows = [r for r in rows if r["c3_mode"]]
    moving = [r for r in c3rows if r["plan_mm"] >= args.min_plan_mm and r["act_mm"] is not None]
    phantom = [r for r in moving if r["act_mm"] < 1.0]
    print(f"plans {len(plans)}, force msgs {len(forces)}, paired rows {len(rows)} (c3 mode {len(c3rows)}); "
          f"OSC lambda_e max {lam_e_max:.3g}")
    print(f"C3-mode plans with planned travel >= {args.min_plan_mm} mm: {len(moving)}; "
          f"phantom (actual < 1 mm): {len(phantom)} = {100 * len(phantom) / max(1, len(moving)):.0f} %")
    for key, lab in [("plan_mm", "planned travel / horizon [mm]"), ("act_mm", "actual travel same window [mm]"),
                     ("F_push_d", "pusher force along push (lambda units)"),
                     ("F_ground_d", "table force along push (lambda units)"),
                     ("fric_ratio", "table friction opposing slip / mu_g N (physical 1.0)"),
                     ("m_dv_dt", "m dv/dt along push (model mass)"),
                     ("v_ee_plan_d", "planned pusher v along push, knot 1 [m/s]"),
                     ("osc_lead_mm", "OSC set-point lead along push [mm]"),
                     ("lam_e_d", "OSC lambda_e along push [N?]"),
                     ("scale", "m dv/dt / (F_push+F_ground) along push")]:
        m = med(key, moving)
        if m:
            print(f"  {lab:55s} median {m[0]:9.4f}  p10 {m[1]:9.4f}  p90 {m[2]:9.4f}  n {m[3]}")
    share = [r["F_ground_d"] / (r["F_ground_d"] + r["F_push_d"]) for r in moving
             if r.get("F_push_d") is not None and r.get("F_ground_d") is not None and abs(r["F_ground_d"] + r["F_push_d"]) > 1e-6]
    if share:
        print(f"  table share of forward force: median {100 * np.median(share):.0f} %  (n {len(share)})")
    print(f"rows -> {out}")


if __name__ == "__main__":
    main()
