#!/usr/bin/env python3
"""Pin poses from SAM candidate masks (pin_sam_segment.py) in one or more calibrated views, fused across views.

Per view: every candidate (a single SAM mask, or the union of two touching masks: SAM often returns head and shank
separately) gets the CAD pin silhouette (pin_detect_zed HEAD / SHANK boxes, lying flat on the table) fitted to it
(Nelder-Mead on x, y, yaw; both head directions, the darker end = the head). Candidates are kept greedily by fit IoU
if they do not overlap pins already kept. Quality per view: `explained` = fraction of the pin pixels (union of all
candidates) covered by the kept pins; low -> a pin is missing (the declutter planner must not trust the view).

Fusion: detections from all views are clustered (centre <= 12 mm), the pose per cluster = score-weighted mean
(yaw: head direction from the majority, axis averaged); n_views per pin is reported.

Usage (offline):  pin_fit.py --view seg.npz,K=fx:fy:cx:cy,T=T.npy,z=0.003 [--view ...] --out DIR
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_detect_zed as PD  # noqa: E402

FIT_IOU_MIN = 0.55          # a candidate below this is not one pin
OUTLIER_POS = 0.005        # fuse: a view's detection > 5 mm or > 12 deg (axis) from the cluster median is dropped
OUTLIER_DEG = 12.0
OVERLAP_MAX = 0.15          # a kept pin may share at most this fraction of its silhouette with earlier ones


def _render_one(cam, p, table_z, shape, off):
    h, s = PD.render(cam, [p], table_z, shape, off)
    return h, s


def fit_mask(cam, mask, off, table_z, gray=None):
    """Best single-pin pose for a mask (crop coords, crop offset `off`): (pose, iou, head_contrast)."""
    vs, us = np.nonzero(mask)
    if len(us) < 10:
        return None, 0.0, 0.0
    uv = np.stack([us + off[0], vs + off[1]], 1).astype(float)
    P = cam.ray_table(uv, table_z + PD.H_AX)[:, :2]
    c = P.mean(0)
    w, V = np.linalg.eigh(np.cov((P - c).T))
    ax = V[:, -1]
    yaw0 = math.atan2(ax[1], ax[0])
    # bounding sub-window around the mask (+ margin) to keep the renders cheap
    pad = 25
    v0, v1 = max(vs.min() - pad, 0), min(vs.max() + pad, mask.shape[0])
    u0, u1 = max(us.min() - pad, 0), min(us.max() + pad, mask.shape[1])
    M = mask[v0:v1, u0:u1]
    o2 = np.array([off[0] + u0, off[1] + v0], float)
    best = (None, -1.0, 0.0)
    for y0 in (yaw0, yaw0 + math.pi):
        # body origin is ~COM, offset from the silhouette centre: head centre +6 mm, shank centre -13.5 mm -> centre
        # of the silhouette at x ~ -3.75 mm in the body frame
        cx = c[0] + 0.00375 * math.cos(y0)
        cy = c[1] + 0.00375 * math.sin(y0)

        def f(z, y0=y0):
            p = (z[0] * 1e-3, z[1] * 1e-3, math.radians(z[2]))
            h, s = _render_one(cam, p, table_z, M.shape, o2)
            r = h | s
            return float((r & ~M).sum() + (M & ~r).sum())
        z0 = np.array([cx * 1e3, cy * 1e3, math.degrees(y0)])
        res = minimize(f, z0, method="Nelder-Mead",
                       options=dict(maxiter=200, xatol=0.1, fatol=0.5,
                                    initial_simplex=np.vstack([z0, z0 + [3, 0, 0], z0 + [0, 3, 0], z0 + [0, 0, 12]])))
        p = np.array([res.x[0] * 1e-3, res.x[1] * 1e-3, math.radians(res.x[2])])
        h, s = _render_one(cam, p, table_z, M.shape, o2)
        r = h | s
        iou = float((r & M).sum() / max((r | M).sum(), 1))
        hc = 0.0
        if gray is not None:
            G = gray[v0:v1, u0:u1]
            if h.any() and s.any():
                hc = float(G[s & M].mean() - G[h & M].mean()) if (s & M).any() and (h & M).any() else 0.0
        if best[0] is None or iou > best[1] + 0.02 or (abs(iou - best[1]) <= 0.02 and hc > best[2]):
            best = (p, iou, hc)
    return best


def detect_view(cam, seg, table_z, verbose=False):
    """seg: dict from pin_sam_segment npz. Returns list of dict(pose, iou, mask_idx), stats."""
    masks = seg["masks"]
    u0, v0, u1, v1 = [int(v) for v in seg["roi"]]
    off = np.array([u0, v0], float)
    img = seg["img_ud"]
    gray = cv2.cvtColor(img[v0:v1, u0:u1], cv2.COLOR_BGR2GRAY).astype(float)
    n = len(masks)
    # candidates: singles + unions of touching pairs (dilated contact) of similar or smaller size
    cands = [((i,), masks[i]) for i in range(n)]
    ker = np.ones((5, 5), np.uint8)
    dil = [cv2.dilate(m.astype(np.uint8), ker).astype(bool) for m in masks]
    for i in range(n):
        for j in range(i + 1, n):
            if (dil[i] & masks[j]).any():
                inter = (masks[i] & masks[j]).sum()
                if inter > 0.5 * min(masks[i].sum(), masks[j].sum()):
                    continue                                  # nested (a part inside a whole pin): single covers it
                cands.append(((i, j), masks[i] | masks[j]))
    fits = []
    for idx, m in cands:
        p, iou, hc = fit_mask(cam, m, off, table_z, gray)
        if p is not None and iou >= FIT_IOU_MIN:
            fits.append(dict(pose=p, iou=iou, head_contrast=hc, idx=idx, mask=m, score=iou * iou * m.sum()))
    # whole-pin explanations first: IoU^2 x mask area (a head-only mask fits with a decent IoU but explains half a pin)
    fits.sort(key=lambda d: -d["score"])
    kept, occ = [], np.zeros(masks.shape[1:], bool)
    for d in fits:
        h, s = PD.render(cam, [d["pose"]], table_z, occ.shape, off)
        r = h | s
        if r.sum() == 0 or (r & occ).sum() > OVERLAP_MAX * r.sum():
            continue
        kept.append(d)
        occ |= r
    allpin = np.zeros(masks.shape[1:], bool)
    for m in masks:
        allpin |= m
    stats = dict(n_masks=n, n_cands=len(cands), n_fits=len(fits), n_pins=len(kept),
                 explained=float((occ & allpin).sum() / max(allpin.sum(), 1)),
                 spurious=float((occ & ~allpin).sum() / max(occ.sum(), 1)),
                 mean_iou=float(np.mean([d["iou"] for d in kept])) if kept else 0.0)
    if verbose:
        for d in kept:
            p = d["pose"]
            print(f"  pin ({p[0]:.4f}, {p[1]:.4f}, {math.degrees(p[2]):6.1f} deg) IoU {d['iou']:.2f} "
                  f"head contrast {d['head_contrast']:+.0f} masks {d['idx']}")
        print(f"  {stats}")
    return kept, stats


def fuse(views, r=0.012):
    """views: list of lists of dict(pose, iou). Greedy clustering by centre distance; returns fused pins."""
    dets = [(vi, d) for vi, v in enumerate(views) for d in v]
    dets.sort(key=lambda t: -t[1]["iou"])
    clusters = []
    for vi, d in dets:
        p = d["pose"]
        for c in clusters:
            if np.linalg.norm(c["ref"][:2] - p[:2]) < r and vi not in c["views"]:
                c["members"].append(d)
                c["views"].add(vi)
                break
        else:
            clusters.append(dict(ref=np.array(p), members=[d], views={vi}))
    out = []
    for c in clusters:
        if len(c["members"]) >= 3:                            # robust: drop members far from the cluster median
            P0 = np.array([m["pose"] for m in c["members"]])
            med = np.median(P0[:, :2], 0)
            ax = 2 * P0[:, 2]                                 # axis (mod pi): doubled-angle median direction
            amed = 0.5 * math.atan2(np.median(np.sin(ax)), np.median(np.cos(ax)))
            dax = np.degrees(np.abs((P0[:, 2] - amed + math.pi / 2) % math.pi - math.pi / 2))
            good = (np.linalg.norm(P0[:, :2] - med, axis=1) < OUTLIER_POS) & (dax < OUTLIER_DEG)
            if good.sum() >= 2:
                c["outliers"] = int((~good).sum())
                c["members"] = [m for m, g in zip(c["members"], good) if g]
                c["ref"] = np.array(max(c["members"], key=lambda m: m["iou"])["pose"])
        ref = c["ref"]
        w = np.array([m["iou"] for m in c["members"]])
        P = np.array([m["pose"] for m in c["members"]])
        # head direction: vote; flip members that disagree with the reference by > 90 deg onto the same axis
        yaws = []
        for m in P:
            dy = (m[2] - ref[2] + math.pi) % (2 * math.pi) - math.pi
            yaws.append(m[2] - math.pi if dy > math.pi / 2 else (m[2] + math.pi if dy < -math.pi / 2 else m[2]))
        flips = sum(abs(((m[2] - ref[2] + math.pi) % (2 * math.pi)) - math.pi) > math.pi / 2 for m in P)
        yaw = math.atan2(np.sum(w * np.sin(yaws)), np.sum(w * np.cos(yaws)))
        xy = (w[:, None] * P[:, :2]).sum(0) / w.sum()
        spread = float(np.max(np.linalg.norm(P[:, :2] - xy, axis=1))) if len(P) > 1 else 0.0
        out.append(dict(pose=[float(xy[0]), float(xy[1]), float(yaw)], n_views=len(c["views"]),
                        spread_mm=spread * 1e3, head_flips=int(flips), iou=float(w.mean()),
                        outliers=c.get("outliers", 0)))
    return out


def overlay(img, cam, kept, table_z, roi, path, up=3):
    u0, v0, u1, v1 = roi
    out = cv2.resize(img[v0:v1, u0:u1].copy(), None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    off = np.array([u0, v0], float)
    rng = np.random.default_rng(1)
    for i, d in enumerate(kept):
        p = d["pose"] if isinstance(d, dict) else d
        col = tuple(int(v) for v in rng.integers(40, 255, 3))
        for part, w in ((PD.HEAD, 2), (PD.SHANK, 2)):
            uv = (cam.project(PD.box_corners(p, part, table_z)) - off) * up
            cv2.polylines(out, [cv2.convexHull(np.round(uv).astype(np.int32))], True, col, w)
        c = (cam.project(np.array([[p[0], p[1], table_z + PD.H_AX]]))[0] - off) * up
        cv2.putText(out, str(i), (int(c[0]) + 6, int(c[1]) - 6), 0, 0.7, (0, 0, 255), 2)
    cv2.imwrite(path, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--view", action="append", required=True,
                    help="seg.npz,K=fx:fy:cx:cy,T=T_base_cam.npy,z=table_z")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    views, res = [], []
    for k, v in enumerate(a.view):
        parts = v.split(",")
        kv = dict(s.split("=", 1) for s in parts[1:])
        seg = dict(np.load(parts[0]))
        cam = PD.Cam.from_KT([float(t) for t in kv["K"].split(":")], np.load(kv["T"]))
        tz = float(kv["z"])
        print(f"view {k}: {parts[0]}")
        kept, st = detect_view(cam, seg, tz, verbose=True)
        overlay(seg["img_ud"], cam, kept, tz, [int(t) for t in seg["roi"]], os.path.join(a.out, f"view{k}_fit.png"))
        views.append(kept)
        res.append(dict(view=parts[0], stats=st,
                        pins=[dict(pose=[float(t) for t in d["pose"]], iou=d["iou"]) for d in kept]))
    fused = fuse(views)
    for i, f in enumerate(fused):
        p = f["pose"]
        print(f"fused pin {i}: ({p[0]:.4f}, {p[1]:.4f}, {math.degrees(p[2]):6.1f} deg) views {f['n_views']} "
              f"spread {f['spread_mm']:.1f} mm head flips {f['head_flips']}")
    json.dump(dict(views=res, fused=fused), open(os.path.join(a.out, "pins_fused.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
