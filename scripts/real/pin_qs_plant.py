#!/usr/bin/env python3
"""Quasi-static planar pin plant (src-e2, 2026-11-17): the fake_push_robot.py push model as a plain function, so it can
be (1) fitted to real pin pushes and (2) used as the cheap sim in the C3+ tuning loop.

Model (fake_push_robot.push_box): the pusher is a disc of radius r; penetration into the pin's footprint rectangle is
resolved by moving the pin along an ellipsoidal limit surface (v ~ F, w ~ m / c^2), c = c_scale * sqrt((a^2 + b^2) / 3);
pusher-pin Coulomb friction mu_push tilts the force towards the tangential pusher motion. No pin inertia (it stops when
the pusher leaves).

Fit: pin_qs_plant.py --fit RUN_DIR [RUN_DIR ...]  replays the logged pusher centre into the plant over short windows
(pin reset to the tracked pose at each window start) and grid-searches c_scale, mu_push, r_extra and a pusher xy offset
(tool calibration error) against the tracked pin pose at the window end.
"""
import argparse
import itertools
import json
import math
import os

import numpy as np


class QSPin:
    def __init__(self, half=(0.0195, 0.005), height=0.010, r=0.0031, c_scale=1.0, mu_push=0.2):
        self.hb = np.asarray(half, float)
        self.H = height
        self.r = r
        self.c2 = (c_scale * math.sqrt((self.hb[0] ** 2 + self.hb[1] ** 2) / 3)) ** 2
        self.mu = mu_push
        self.prev = None

    def step(self, pose, pc, table_z=0.0):
        """pose (x, y, yaw) updated in place for pusher centre pc (3D); returns True if in contact."""
        if pc[2] - self.r > table_z + self.H:
            self.prev = pc.copy()
            return False
        touched = False
        for _ in range(3):
            c, s_ = math.cos(pose[2]), math.sin(pose[2])
            R2 = np.array([[c, -s_], [s_, c]])
            d = R2.T @ (pc[:2] - pose[:2])
            hb = self.hb
            cp = np.clip(d, -hb, hb)
            if np.all(np.abs(d) < hb):
                i = int(np.argmin(hb - np.abs(d)))
                cp = d.copy()
                cp[i] = np.sign(d[i]) * hb[i]
                n = np.zeros(2)
                n[i] = np.sign(d[i])
                pen = self.r + (hb[i] - abs(d[i]))
            else:
                dist = float(np.linalg.norm(d - cp))
                if dist >= self.r:
                    break
                n = (d - cp) / dist
                pen = self.r - dist
            touched = True
            F = -n
            if self.mu > 0 and self.prev is not None:
                dl = R2.T @ (pc[:2] - self.prev[:2])
                into = -float(dl @ n)
                tv = dl + into * n
                tn = float(np.linalg.norm(tv))
                if into > 1e-9 and tn > 1e-9:
                    F = -n + min(self.mu, tn / into) * tv / tn
            m = cp[0] * F[1] - cp[1] * F[0]
            w = m / self.c2
            vc = F + w * np.array([-cp[1], cp[0]])
            k = pen / max(float(vc @ -n), 1e-6)
            pose[:2] += R2 @ (k * F)
            pose[2] += k * w
        self.prev = pc.copy()
        return touched


def load_run(d):
    S = json.load(open(os.path.join(d, "summary.json")))
    st = [json.loads(l)["data"] for l in open(os.path.join(d, "dash.jsonl")) if '"type": "state"' in l]
    st = [x for x in st if "box" in x and "ee" in x]
    t = np.array([x["t"] for x in st])
    B = np.array([x["box"] for x in st], float)
    E = np.array([x["ee"] for x in st], float)
    half = st[0].get("half", [0.0195, 0.005, 0.005])
    return dict(name=os.path.basename(d.rstrip("/")), t=t, B=B, E=E, half=half, table_z=float(S.get("table_z", 0.0)),
                r=float(S["args"].get("ee_radius", 0.0031)))


def windows(R, win=1.0, stride=0.5, near=0.015):
    """windows whose pusher passes within `near` of the pin footprint (otherwise nothing to predict)."""
    t, out, s = R["t"], [], 0
    while True:
        i0 = int(np.searchsorted(t, t[0] + s))
        i1 = int(np.searchsorted(t, t[0] + s + win))
        if i1 >= len(t):
            break
        d = np.linalg.norm(R["E"][i0:i1, :2] - R["B"][i0, :2], axis=1).min()
        if d < near + float(R["half"][0]):
            out.append((i0, i1))
        s += stride
    return out


def replay(R, i0, i1, c_scale, mu, r_extra, off, sub=5):
    pl = QSPin(R["half"][:2], 2 * R["half"][2], R["r"] + r_extra, c_scale, mu)
    pose = R["B"][i0].copy()
    E = R["E"][i0:i1 + 1] + np.r_[off, 0.0]
    for k in range(len(E) - 1):
        for a_ in np.linspace(0, 1, sub, endpoint=False)[1:].tolist() + [1.0]:
            pl.step(pose, (1 - a_) * E[k] + a_ * E[k + 1], R["table_z"])
    return pose


def ang(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def score(runs, W, c_scale, mu, r_extra, off, yaw_w=0.02, sym=math.pi):
    """mean of position error [m] + yaw_w * |yaw error| [rad] at window ends (yaw modulo `sym`: the tracker's pin yaw
    convention may flip by pi on a symmetric fit - logged yaw is taken as is)."""
    ep, ey = [], []
    for R, ws in zip(runs, W):
        for i0, i1 in ws:
            p = replay(R, i0, i1, c_scale, mu, r_extra, off)
            ep.append(np.linalg.norm(p[:2] - R["B"][i1, :2]))
            ey.append(abs(ang(p[2] - R["B"][i1, 2])))
    ep, ey = np.array(ep), np.array(ey)
    return float(np.mean(ep) + yaw_w * np.mean(ey)), ep, ey


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", nargs="+", required=True)
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    runs = [load_run(d) for d in a.fit]
    W = [windows(R, a.win) for R in runs]
    for R, ws in zip(runs, W):
        print(f"{R['name']}: {len(R['t'])} states, {len(ws)} contact windows of {a.win} s, pusher r {R['r'] * 1e3:.1f} mm")
    # baselines: pin does not move / default fake settings
    ep0 = np.array([np.linalg.norm(R["B"][i1, :2] - R["B"][i0, :2]) for R, ws in zip(runs, W) for i0, i1 in ws])
    ey0 = np.array([abs(ang(R["B"][i1, 2] - R["B"][i0, 2])) for R, ws in zip(runs, W) for i0, i1 in ws])
    _, epd, eyd = score(runs, W, 1.0, 0.2, 0.0, np.zeros(2))
    print(f"pin-does-not-move baseline: pos {ep0.mean() * 1e3:.2f} mm (p80 {np.percentile(ep0, 80) * 1e3:.1f}), "
          f"yaw {np.degrees(ey0.mean()):.1f} deg")
    print(f"fake default (c 1.0, mu 0.2, r +0, offset 0): pos {epd.mean() * 1e3:.2f} mm (p80 "
          f"{np.percentile(epd, 80) * 1e3:.1f}), yaw {np.degrees(eyd.mean()):.1f} deg")
    best = None
    grid = list(itertools.product((0.5, 0.75, 1.0, 1.5, 2.0, 3.0), (0.0, 0.1, 0.2, 0.4, 0.6), (-0.002, 0.0, 0.002, 0.004),
                                  [(dx, dy) for dx in (-0.003, 0.0, 0.003) for dy in (-0.003, 0.0, 0.003)]))
    rows = []
    for c_s, mu, dr, off in grid:
        s, ep, ey = score(runs, W, c_s, mu, dr, np.array(off))
        rows.append(dict(c_scale=c_s, mu=mu, r_extra=dr, off=off, score=s, pos_mm=ep.mean() * 1e3,
                         pos_p80_mm=float(np.percentile(ep, 80) * 1e3), yaw_deg=float(np.degrees(ey.mean())), _ep=ep, _ey=ey))
        if best is None or s < best["score"]:
            best = rows[-1]
    rows.sort(key=lambda r: r["score"])
    print("best 8 (c_scale, mu_push, r_extra mm, pusher offset mm): pos mean / p80 [mm], yaw [deg]")
    for r in rows[:8]:
        print(f"  c {r['c_scale']:.2f} mu {r['mu']:.1f} dr {r['r_extra'] * 1e3:+.0f} off ({r['off'][0] * 1e3:+.0f},"
              f"{r['off'][1] * 1e3:+.0f}): {r['pos_mm']:.2f} / {r['pos_p80_mm']:.1f}, {r['yaw_deg']:.1f}")
    # leave-one-run-out: the best grid point on the other runs, evaluated on the held-out run
    if len(runs) > 1:
        rid = np.concatenate([[k] * len(ws) for k, ws in enumerate(W)])
        for k in range(len(runs)):
            tr = rid != k
            def sc(r, m):
                return r["_ep"][m].mean() + 0.02 * r["_ey"][m].mean()
            bb = min(rows, key=lambda r: sc(r, tr))
            print(f"  held out {runs[k]['name']}: fit on the others -> c {bb['c_scale']} mu {bb['mu']} dr "
                  f"{bb['r_extra'] * 1e3:+.0f} off {tuple(round(v * 1e3) for v in bb['off'])}: held-out pos "
                  f"{bb['_ep'][~tr].mean() * 1e3:.2f} mm, yaw {np.degrees(bb['_ey'][~tr].mean()):.1f} deg vs default "
                  f"{epd[~tr].mean() * 1e3:.2f} mm / {np.degrees(eyd[~tr].mean()):.1f} deg vs no-move "
                  f"{ep0[~tr].mean() * 1e3:.2f} mm")
    for r in rows:
        r.pop("_ep"), r.pop("_ey")
    if a.out:
        json.dump(dict(best=best, top=rows[:20], runs=[R["name"] for R in runs]), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
