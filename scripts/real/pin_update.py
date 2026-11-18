#!/usr/bin/env python3
"""After a declutter push: update the pin list from the push log instead of re-scanning, when that is safe.

User (2026-11-18): "is a rescan really needed after every push? ... track where we pushed the pin to and in what contact
it potentially got with the other pins". pinpush_1134 scan 2 after push 1: the 5 untouched pins were within ~1 mm of
scan 1, only the pushed pin had moved.

  pin_update.py --pins <scan or previous pins.json> --push <push dir> --out <new pins.json>

The pushed pin's new pose = its last tracked pose (traj.npz obj / yaw). The other pins are unchanged IF nothing came
near them: neither the pushed pin's swept footprint nor the pusher (while low, below pin top + margin) came within
--contact-gap of any other pin's outline. Exit code / json `rescan`: 1 = re-scan (possible contact, push not reached,
aborted, stale track, missing log), 0 = the updated list is trusted (source "tracked").
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402


def poly_gap_pt(q, P):
    e = np.roll(P, -1, 0) - P
    cr = e[:, 0] * (q[1] - P[:, 1]) - e[:, 1] * (q[0] - P[:, 0])
    if np.all(cr >= 0) or np.all(cr <= 0):
        return 0.0
    tt = np.clip(((q - P) * e).sum(1) / (e * e).sum(1), 0, 1)
    return float(np.min(np.linalg.norm(P + tt[:, None] * e - q, axis=1)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pins", required=True)
    ap.add_argument("--push", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--contact-gap", type=float, default=0.003, help="closer than this to another pin = possible contact")
    ap.add_argument("--ee-radius", type=float, default=0.0031)
    ap.add_argument("--low-z", type=float, default=0.016, help="pusher centre below table + this = can touch a pin [m]")
    a = ap.parse_args()
    why = []
    pj = json.load(open(a.pins))
    try:
        sm = json.load(open(os.path.join(a.push, "summary.json")))
        z = np.load(os.path.join(a.push, "traj.npz"), allow_pickle=True)
    except Exception as e:                                    # noqa: BLE001
        sm, z = None, None
        why.append(f"no push log ({e})")
    if sm is not None:
        if sm.get("nothing_to_do"):
            why.append("planner said nothing to push: confirm with a scan")
        if sm.get("aborted"):
            why.append(f"push aborted: {sm['aborted']}")
        r = sm.get("results") or []
        if not (r and r[0].get("success")):
            why.append("push did not reach its goal")
        if "declutter" not in sm:
            why.append("no declutter pin index in the summary")
    new = [dict(p) for p in pj["pins"]]
    if not why:
        i = int(sm["declutter"]["pin"])
        obj, yaw, ee = z["obj"], z["yaw"], z["ee"]
        age = z["track_age"] if "track_age" in z.files else np.zeros(len(obj))
        if float(age[-1]) > 0.5:
            why.append(f"track stale at the end ({age[-1]:.2f} s)")
        others = [(j, np.asarray(p["pose"], float)) for j, p in enumerate(pj["pins"]) if j != i]
        polys = {j: DC.pin_polys(p) for j, p in others}
        gmin, gwho = 9.0, None
        for k in range(0, len(obj), 2):                        # the pushed pin's swept footprint
            P_t = DC.pin_polys((obj[k][0], obj[k][1], yaw[k]))
            for j, PP in polys.items():
                g = min(DC.poly_dist(A, B) for A in P_t for B in PP)
                if g < gmin:
                    gmin, gwho = g, ("pin", j)
            if ee[k][2] < a.low_z:                             # the pusher while low (traj z is table-relative)
                for j, PP in polys.items():
                    g = min(poly_gap_pt(ee[k][:2], B) for B in PP) - a.ee_radius
                    if g < gmin:
                        gmin, gwho = g, ("pusher", j)
        if gmin < a.contact_gap:
            why.append(f"possible contact: {gwho[0]} came {gmin * 1e3:.1f} mm from pin {gwho[1]}")
        new[i] = dict(pose=[float(obj[-1][0]), float(obj[-1][1]), float(yaw[-1])], n_views=0, source="tracked",
                      spread_mm=0.0)
        print(f"pin_update: pin {i} tracked to ({obj[-1][0]:.4f}, {obj[-1][1]:.4f}, {math.degrees(yaw[-1]):.0f} deg); "
              f"closest approach to another pin {gmin * 1e3:.1f} mm ({gwho[0]} vs pin {gwho[1]})", flush=True)
    rescan = bool(why)
    out = dict(pj, pins=new, ok=not rescan, rescan=rescan, why=why, source="tracked", from_pins=a.pins,
               from_push=a.push)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"pin_update: {'RESCAN: ' + '; '.join(why) if rescan else 'no contact with the other pins: no rescan needed'}"
          f" -> {a.out}", flush=True)
    sys.exit(1 if rescan else 0)


if __name__ == "__main__":
    main()
