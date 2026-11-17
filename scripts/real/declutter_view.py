#!/usr/bin/env python3
"""Top view of a declutter plan (ci_mpc_planner.declutter) on detected pin poses (pin_detect_zed.py pins.json).
One panel per step: pins (head dark, shank grey), the chosen grasp's finger footprints (green = graspable, red =
blocked), the next push as an arrow. Usage: declutter_view.py PINS_JSON [--out PNG]"""
import argparse, json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as D  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("pins")
ap.add_argument("--out", default="")
ap.add_argument("--scale", type=float, default=3500.0, help="px per m")
a = ap.parse_args()
P = [np.array(p, float) for p in json.load(open(a.pins))["poses"]]
seq, fin, done = D.plan_sequence(P)
W, S = 520, a.scale
c0 = np.mean([p[:2] for p in P], 0)


def px(xy):
    xy = np.asarray(xy, float)
    return np.round(np.stack([W / 2 + (xy[..., 1] - c0[1]) * S, W / 2 - (xy[..., 0] - c0[0]) * S], -1)).astype(np.int32)


def panel(poses, title, push=None):
    im = np.full((W, W, 3), 245, np.uint8)
    ok = D.graspable(poses)
    for i, p in enumerate(poses):
        for poly, col in zip(D.pin_polys(p), [(40, 40, 40), (150, 150, 150)]):
            cv2.fillPoly(im, [px(poly)], col)
        _, gr = D.grasp_clearance(i, poses)
        for f in D.finger_polys(p, gr[0], gr[1]):
            cv2.polylines(im, [px(f)], True, (0, 170, 0) if ok[i] else (0, 0, 220), 1)
        cv2.putText(im, str(i), tuple(int(v) for v in px(p[:2]) + [10, -10]), 0, 0.5, (200, 0, 0), 1)
    if push is not None:
        cv2.arrowedLine(im, tuple(int(v) for v in px(poses[push.pin][:2])), tuple(int(v) for v in px(push.target[:2])),
                        (255, 120, 0), 2, tipLength=0.2)
    cv2.putText(im, f"{title}: {sum(ok)}/{len(ok)} graspable", (8, 20), 0, 0.5, (0, 0, 0), 1)
    cv2.line(im, (10, W - 15), (10 + int(0.02 * S), W - 15), (0, 0, 0), 2)
    cv2.putText(im, "2 cm (up = +x, right = +y)", (10, W - 22), 0, 0.4, (0, 0, 0), 1)
    return im


cur, ims = list(P), []
for k, pu in enumerate(seq):
    ims.append(panel(cur, "now" if k == 0 else f"after push {k}", pu))
    cur[pu.pin] = pu.target
ims.append(panel(cur, f"after push {len(seq)}" if seq else "now"))
out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.pins)), "declutter_plan.png")
cv2.imwrite(out, np.hstack(ims))
print(f"{len(seq)} pushes, done={done} -> {out}")
