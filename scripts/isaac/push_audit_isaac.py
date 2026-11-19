#!/usr/bin/env python3
"""Per-push audit of Isaac declutter runs (c3plus_batch dirs, 2026-11-19): repositions, progress toward the target,
pin path / pusher path at push height, time. push_audit_isaac.py BATCH_DIR [CONFIG ...]"""
import glob
import json
import os
import sys

import numpy as np


def aud(d):
    T = np.load(d + "/traj.npz", allow_pickle=True)
    s = json.load(open(d + "/summary.json"))
    P = (s.get("declutter") or {}).get("pushes") or []
    goal, ee, mode, pe_ = T["goal"], T["ee"], T["mode"], T["pos_err"]
    R = []
    for gi, L in enumerate(P):
        m = goal == gi
        if m.sum() < 3:
            continue
        k = L["pin"]
        o = T["obj"][m][:, :2]                   # obj = the pushed body (obj_state follows TARGET)
        e, md, pe = ee[m], mode[m], pe_[m]
        low = e[:, 2] < 0.013
        eep = np.sum(np.linalg.norm(np.diff(e[low][:, :2], axis=0), axis=1)) if low.sum() > 1 else 0.0
        objp = np.sum(np.linalg.norm(np.diff(o, axis=0), axis=1))
        R.append(dict(prog=(pe[0] - pe[-1]) / max(pe[0], 1e-9), err=1e3 * pe[-1], d0=1e3 * pe[0],
                      repos=int(np.sum((md[1:] == 1) & (md[:-1] != 1))), eff=objp / eep if eep > 1e-4 else np.nan,
                      t=L.get("time", np.nan), ok=bool(L.get("success")), stop=(L.get("stop") or {}).get("reason")))
    return R


B = sys.argv[1]
cfgs = sys.argv[2:] or sorted(os.path.basename(p) for p in glob.glob(B + "/*") if os.path.isdir(p))
print("| config | runs | pushes | reached | repos/push | progress | end err [mm] | planned [mm] | pin/pusher path | t [s] |")
print("|---|---|---|---|---|---|---|---|---|---|")
for c in cfgs:
    runs = [d for d in sorted(glob.glob(f"{B}/{c}/s*")) if os.path.exists(d + "/traj.npz")]
    R = [r for d in runs for r in aud(d)]
    if not R:
        continue
    f = lambda k: np.nanmedian([r[k] for r in R])  # noqa: E731
    print(f"| {c} | {len(runs)} | {len(R)} | {sum(r['ok'] for r in R)} | {np.mean([r['repos'] for r in R]):.2f} | "
          f"{f('prog'):.2f} | {f('err'):.0f} | {f('d0'):.0f} | {f('eff'):.2f} | {f('t'):.1f} |")
