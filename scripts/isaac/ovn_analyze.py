#!/usr/bin/env python3
"""Overnight 2026-11-16 batch analysis (src-eb): per config over seeds -> goals reached (90 s limit and scored at 60 s),
median success time, final pos / ang error, retreats, and the perception estimate vs Isaac truth (position p50 / p95, yaw
error mod the config's symmetry AND over 360 deg - the arrow configs must get the full yaw right).
    python3 scripts/isaac/ovn_analyze.py ~/ci_mpc_runs/isaac_c3plus/ovn_b1 [more batch dirs]"""
import glob, json, math, os, re, sys
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


rows = {}
for bd in sys.argv[1:]:
    for sd in sorted(glob.glob(os.path.join(os.path.expanduser(bd), "*", "s*"))):
        cfg, seed = sd.rstrip("/").split("/")[-2:]
        sj = os.path.join(sd, "summary.json")
        if not os.path.exists(sj):
            continue
        s = json.load(open(sj))
        res = s.get("results", [])
        r = rows.setdefault(cfg, dict(n=0, ok90=0, ok60=0, t=[], pe=[], ae=[], ret=0, est=[], yaw_sym=[], yaw360=[], seeds=[]))
        r["seeds"].append(seed)
        for g in res:
            r["n"] += 1
            r["ok90"] += bool(g["success"])
            r["ok60"] += bool(g["success"]) and g["time"] <= 60.0
            if g["success"]:
                r["t"].append(g["time"])
            r["pe"].append(g["pos_err"]); r["ae"].append(g["ang_err"])
        rl = os.path.join(sd, "run.log")
        if os.path.exists(rl):
            r["ret"] += sum(1 for ln in open(rl, errors="ignore") if "retreat" in ln and "box track" in ln)
        tp = os.path.join(sd, "traj.npz")
        if os.path.exists(tp):
            tj = np.load(tp, allow_pickle=True)
            if "obs_obj" in tj and len(tj["obs_obj"]):
                oo, ob = np.asarray(tj["obs_obj"], float), np.asarray(tj["obj"], float)
                ok = np.all(np.isfinite(oo[:, :2]), axis=1)
                r["est"] += list(np.linalg.norm(oo[ok, :2] - ob[ok, :2], axis=1))
                dy = wrap(np.asarray(tj["obs_yaw"], float)[ok] - np.asarray(tj["yaw"], float)[ok])
                r["yaw360"] += list(np.abs(dy))
                r["yaw_sym"] += list(np.abs((dy + np.pi / 4) % (np.pi / 2) - np.pi / 4))
fmt = lambda v, p, k=1e3: "%.1f" % (np.percentile(v, p) * k) if len(v) else "-"
print(f"{'config':12s} {'seeds':7s} {'goals90':>8s} {'goals60':>8s} {'t_med':>6s} {'pos mm':>7s} {'retr':>5s} "
      f"{'est p50/p95 mm':>15s} {'yaw90 p95':>9s} {'yaw360 p50/p95':>15s} {'yaw360>45deg':>12s}")
for cfg in sorted(rows):
    r = rows[cfg]
    y360 = np.array(r["yaw360"])
    print(f"{cfg:12s} {','.join(x[1:] for x in r['seeds']):7s} {r['ok90']:>3d}/{r['n']:<4d} {r['ok60']:>3d}/{r['n']:<4d} "
          f"{(np.median(r['t']) if r['t'] else float('nan')):6.1f} {fmt(r['pe'],50):>7s} {r['ret']:5d} "
          f"{fmt(r['est'],50)+'/'+fmt(r['est'],95):>15s} {fmt(r['yaw_sym'],95,180/np.pi):>9s} "
          f"{fmt(y360,50,180/np.pi)+'/'+fmt(y360,95,180/np.pi):>15s} {(100*np.mean(y360>np.radians(45)) if len(y360) else float('nan')):11.1f}%")
