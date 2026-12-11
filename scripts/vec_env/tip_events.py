#!/usr/bin/env python3
"""Tipping events of an H1 stop-and-go batch, from the logged trajectories only (analysis, changes nothing).

    python tip_events.py RUNS_DIR [--glob 'OS_decH1*cube_wood*'] [--out events.csv]

RUNS_DIR/<config>/s<seed>/{traj.npz, series.csv, run_config.json, goals.csv, approach.csv} (sg_vec h1 layout).
traj.npz: t (60 Hz control ticks), pins (T, P, 7: world xyz + quat xyzw, table top at z = table_z), pusher (T, 3:
rod tip, z above the table top).

Event: body j's tilt (angle of its z axis from vertical, as s1_episode) crosses TIP = 0.3 rad (s1_episode's
"tipped") having started below it; onset i0 = the last tick before that with tilt < ONSET = 0.05 rad. One event per
body and run (a cube on its side stays > 0.3). At the onset (poses still upright, so the planar footprints hold):
  phase     series.csv phase at i0 (exec = C3 push, settle, retract); ticks without a series row are the runner's
            approach: descent (tip moving down, vz < -2 mm/s), reposition (other approach motion: lift / traverse /
            hand yaw), idle; before the first goal: start
  pusher    rod-footprint gap (episode_rules.pusher_gap, ee_radius) < CT and rod bottom < body top + CT -> rod side
            contact; gap < 0 and |rod bottom - top| < CT -> rod on the top face. The logged pusher point is the centre
            of the capsule's tip hemisphere (pusher_offset 0.1704 = 0.2769 - 0.1034 - r): rod bottom = z - ee_radius. Min gap over [i0 - 0.1 s, i0].
  neighbour body_distance (footprints) < CT to any other body over the same window; the neighbour is also tagged
            when the pusher is in contact with IT (push chain).
  table only neither (the hand bodies above the rod are not modelled: an event here can still be a hand contact).
  contact height  rod bottom - body COM height (COM = initial origin height above the table; rod side contact spans from
            the tip up to the body top).
  speeds    pusher |v| (horizontal, vertical) at i0 (3-tick mean) and max over the 1 s before; body speed / vertical
            speed / angular speed max over the 1 s before i0 while still upright.
  spikes    any body's speed > V_SPIKE, or an upright body's |vz| > VZ_SPIKE (no physical reason for an upright body
            resting on the table to move vertically: depenetration), in the 1 s before i0.
  direction horizontal direction the body falls (its z axis at the crossing) vs the pusher -> body direction.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import episode_rules as ER  # noqa: E402

TIP, ONSET, CT = 0.3, 0.05, 0.0015
V_SPIKE, VZ_SPIKE = 0.5, 0.05          # m/s


def tilt(q):
    return np.arccos(np.clip(1.0 - 2.0 * (q[..., 0] ** 2 + q[..., 1] ** 2), -1.0, 1.0))


def yaw(q):
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def zaxis(q):
    x, y, z, w = q[0], q[1], q[2], q[3]
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def ang_speed(q, dt):
    d = np.abs(np.sum(q[1:] * q[:-1], axis=-1)).clip(0, 1)
    return np.concatenate([[0.0], 2 * np.arccos(d) / dt])


def run_events(d):
    rc = json.load(open(os.path.join(d, "run_config.json")))
    z = np.load(os.path.join(d, "traj.npz"))
    t, P, pu = z["t"], z["pins"].astype(float), z["pusher"].astype(float)
    kinds = [k[3:] if k.startswith("os_") else k for k in rc["kinds"]]
    masses = rc["masses"]
    ep = rc["episode"]
    tz, rr = float(ep.get("table_z", 0.2)), float(ep.get("ee_radius", 0.0031))
    dt = float(np.median(np.diff(t)))
    ser = {}
    for r in csv.DictReader(open(os.path.join(d, "series.csv"))):
        ser[round(float(r["sim_t"]), 4)] = (r["phase"], r["attempt_id"])
    G = [(float(r["t"]), int(r["target"]) if r["target"] not in ("", "None") else None)
         for r in csv.DictReader(open(os.path.join(d, "goals.csv")))]
    goals = [g[0] for g in G]
    tl = tilt(P[..., 3:])                                   # (T, N)
    com = P[0, :, 2] - tz                                   # COM height above the table (initial, upright)
    top = 2 * com
    V = np.zeros_like(P[..., :3])
    V[1:] = np.diff(P[..., :3], axis=0) / dt
    W = np.stack([ang_speed(P[:, j, 3:], dt) for j in range(P.shape[1])], 1)
    VP = np.zeros_like(pu)
    VP[1:] = np.diff(pu, axis=0) / dt
    up = tl < ONSET
    out = []
    for j in range(P.shape[1]):
        if tl[0, j] >= TIP:
            continue
        hit = np.nonzero(tl[:, j] >= TIP)[0]
        if not len(hit):
            continue
        i1 = int(hit[0])
        below = np.nonzero(tl[:i1, j] < ONSET)[0]
        i0 = int(below[-1]) if len(below) else 0
        w0 = max(0, i0 - int(round(0.1 / dt)))
        w1 = max(0, i0 - int(round(1.0 / dt)))
        # phase
        ph, att = ser.get(round(float(t[i0]), 4), (None, None))
        if ph is None:
            if not goals or t[i0] < goals[0]:
                ph = "start"
            elif VP[max(i0 - 1, 0):i0 + 2, 2].mean() < -0.002:
                ph = "descent"
            elif np.linalg.norm(VP[max(i0 - 1, 0):i0 + 2], axis=1).mean() > 1e-4:
                ph = "reposition"
            else:
                ph = "idle"
        ph = {"exec": "C3 push"}.get(ph, ph)

        def pose2(i, k):
            return np.array([P[i, k, 0], P[i, k, 1], yaw(P[i, k, 3:])])
        # pusher contact over the window
        gmin, gi = math.inf, i0
        for i in range(w0, i0 + 1):
            g = ER.pusher_gap(kinds[j], pose2(i, j), pu[i, :2], rr)
            if g < gmin:
                gmin, gi = g, i
        tipz = pu[gi, 2]
        bot = tipz - rr                                     # logged pusher = centre of the capsule's tip hemisphere
        if gmin < 0 and abs(bot - top[j]) < CT:
            pc = "rod on top face"
        elif gmin < CT and bot < top[j] + CT and gmin >= -rr + 1e-9:
            pc = "rod side"
        elif gmin < 0 and bot < top[j]:
            pc = "rod inside footprint"
        else:
            pc = None
        # neighbours over the window
        nb = []
        for k in range(P.shape[1]):
            if k == j:
                continue
            dmin = min(ER.body_distance(kinds[j], pose2(i, j), kinds[k], pose2(i, k)) for i in range(w0, i0 + 1, 2))
            if dmin < CT:
                gk = min(ER.pusher_gap(kinds[k], pose2(i, k), pu[i, :2], rr) for i in range(w0, i0 + 1, 2))
                nb.append(dict(id=k, dist_mm=1e3 * dmin, pusher_on_it=bool(gk < CT and pu[i0, 2] < top[k] + CT),
                               tilt=float(tl[i0, k]), speed=float(np.linalg.norm(V[i0, k]))))
        contact = ("pusher" if pc else "") + ("+" if pc and nb else "") + ("neighbour" if nb else "")
        contact = contact or "table only"
        # speeds and spikes in the 1 s before the onset
        sl = slice(w1, i0 + 1)
        vh = np.linalg.norm(VP[max(i0 - 1, 0):i0 + 2, :2], axis=1).mean()
        vz = VP[max(i0 - 1, 0):i0 + 2, 2].mean()
        allv = np.linalg.norm(V[sl], axis=2)                  # (w, N)
        vz_up = np.where(up[sl], np.abs(V[sl, :, 2]), 0.0)
        spikes = []
        if (allv > V_SPIKE).any():
            ii, kk = np.unravel_index(np.argmax(allv), allv.shape)
            spikes.append(f"v {allv[ii, kk]:.2f} m/s body {kk} at {t[w1 + ii] - t[i0]:+.2f} s")
        if (vz_up > VZ_SPIKE).any():
            ii, kk = np.unravel_index(np.argmax(vz_up), vz_up.shape)
            spikes.append(f"vz {vz_up[ii, kk]:.2f} m/s upright body {kk} at {t[w1 + ii] - t[i0]:+.2f} s")
        # fall direction vs pusher -> body
        za = zaxis(P[i1, j, 3:])[:2]
        pb = P[i0, j, :2] - pu[i0, :2]
        cosd = float(za @ pb / (np.linalg.norm(za) * np.linalg.norm(pb) + 1e-12))
        out.append(dict(
            config=rc["config"], seed=rc["spec"]["seed"], body=j, kind=kinds[j], mass_g=round(1e3 * masses[j], 3),
            target=None, attempt=att,
            current_target=next((k for tg, k in reversed(G) if tg <= t[i0] + 1e-9), None), t_onset=round(float(t[i0]), 3), t_tip=round(float(t[i1]), 3),
            dur_s=round(float(t[i1] - t[i0]), 3), tilt_final=round(float(tl[-1, j]), 3), phase=ph, contact=contact,
            pusher_contact=pc, pusher_gap_mm=round(1e3 * gmin, 2), tip_z_mm=round(1e3 * tipz, 2),
            rod_bottom_minus_com_mm=round(1e3 * (bot - com[j]), 2), body_top_mm=round(1e3 * top[j], 2),
            neighbours=json.dumps(nb), n_neighbours=len(nb),
            pusher_vh_mm_s=round(1e3 * vh, 1), pusher_vz_mm_s=round(1e3 * vz, 1),
            pusher_v_max_1s_mm_s=round(1e3 * float(np.linalg.norm(VP[sl], axis=1).max()), 1),
            body_v_max_1s_mm_s=round(1e3 * float(np.linalg.norm(V[sl, j], axis=1).max()), 1),
            body_vz_max_1s_mm_s=round(1e3 * float(np.abs(V[sl, j, 2]).max()), 1),
            body_w_max_1s=round(float(W[sl, j].max()), 2),
            spike=bool(spikes), spikes="; ".join(spikes), fall_cos_push=round(cosd, 2)))
    # which body was the attempt's target
    tgt = {}
    ap = os.path.join(d, "attempts.csv")
    if os.path.exists(ap):
        for r in csv.DictReader(open(ap)):
            tgt[r["attempt_id"]] = int(r["target_id"])
    for e in out:
        if e["attempt"] in tgt:
            e["target"] = tgt[e["attempt"]] == e["body"]
    n_body_runs = sum(1 for j in range(P.shape[1]) if tl[0, j] < TIP)
    return out, dict(config=rc["config"], seed=rc["spec"]["seed"], n_bodies=P.shape[1], n_upright0=n_body_runs,
                     masses=masses, kinds=kinds, sim_s=float(t[-1] - t[0]))


def _one(d):
    try:
        return run_events(d)
    except Exception as ex:                                           # noqa: BLE001
        print("ERR", d, repr(ex)[:200], flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--glob", default="*")
    ap.add_argument("--out", default="tip_events.csv")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    ds = [d for d in sorted(glob.glob(os.path.join(a.runs, a.glob, "s*")))
          if os.path.exists(os.path.join(d, "summary.json"))]
    if a.procs > 1:
        from multiprocessing import Pool
        with Pool(a.procs) as pool:
            res = pool.map(_one, ds, chunksize=8)
    else:
        res = [_one(d) for d in ds]
    ev, runs = [], []
    for r in res:
        if r is not None:
            ev += r[0]
            runs.append(r[1])
    if ev:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ev[0]))
            w.writeheader()
            w.writerows(ev)
    json.dump(runs, open(os.path.splitext(a.out)[0] + "_runs.json", "w"))
    print(f"{len(runs)} runs ({len(ds) - len(runs)} errors), {len(ev)} events -> {a.out}")


if __name__ == "__main__":
    main()
