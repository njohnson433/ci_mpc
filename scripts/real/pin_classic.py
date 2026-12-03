#!/usr/bin/env python3
"""Classical pin detection per view (no SAM): flat-field division -> binary pin mask -> CAD silhouette fit.

User idea (2026-11-19): learn the table colour, divide it out, threshold, overlay the CAD pin. Steps per image:
  1. V = max colour channel (steel pins are grey -> dark in every channel; blue marker ink stays bright in B).
  2. Table background bg = normalised convolution of V over table-only pixels (a Gaussian of ~1.5 pin lengths that
     skips pin pixels, so a dense cluster is not absorbed into the background); 2 passes.
  3. r = V / bg; pin pixels = r < 1 - t; close + hole fill (shank highlights), components >= 0.35 pin areas.
  4. n per component = round(area / rendered pin area); n = 1 -> pin_fit.fit_mask; n >= 2 -> k-means split in table
     coordinates, per-part fit, then coordinate-descent refinement of all n poses against the component (XOR).
Fusion / trust gate as pinsee (pin_fit.fuse, >= 2 wrist views).

  pin_classic.py <pinsee dir> [...]  -> compares with the SAM result (pins.json) of the same scan, times both
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_detect_zed as PD  # noqa: E402
import pin_fit as PF  # noqa: E402


def pin_px(cam, xy, tz, shape, off):
    """rendered pin area and length [px] at table point xy (mean over yaw 0 / 90 deg)."""
    a, L = [], []
    for yaw in (0.0, math.pi / 2):
        h, s = PD.render(cam, [(xy[0], xy[1], yaw)], tz, shape, off)
        a.append((h | s).sum())
        e = cam.project(np.array([[xy[0] - 0.023 * math.cos(yaw), xy[1] - 0.023 * math.sin(yaw), tz],
                                  [xy[0] + 0.016 * math.cos(yaw), xy[1] + 0.016 * math.sin(yaw), tz]]))
        L.append(np.linalg.norm(e[1] - e[0]))
    return float(np.mean(a)), float(np.mean(L))


def pin_mask(V, Lpx, t=0.25):
    sig = max(3.0, 1.5 * Lpx)
    w = (V > 0.7 * np.median(V)).astype(np.float32)
    for _ in range(2):
        num = cv2.GaussianBlur(V * w, (0, 0), sig)
        den = cv2.GaussianBlur(w, (0, 0), sig)
        bg = num / np.maximum(den, 1e-3)
        r = V / np.maximum(bg, 1.0)
        w = (r > 1 - 0.5 * t).astype(np.float32)
    m = (r < 1 - t).astype(np.uint8)
    k = max(1, int(round(Lpx / 15)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)   # fill holes (highlights inside a pin)
    cv2.drawContours(m, cs, -1, 1, -1)
    return m.astype(bool), r


def _xor_union(cam, poses, tz, M, off):
    R = np.zeros(M.shape, bool)
    for p in poses:
        h, s = PD.render(cam, [p], tz, M.shape, off)
        R |= h | s
    return float((R & ~M).sum() + (M & ~R).sum()), R


def _split_init(cam, M, off, tz, n, gray, seed):
    vs, us = np.nonzero(M)
    P = cam.ray_table(np.stack([us + off[0], vs + off[1]], 1).astype(float), tz + PD.H_AX)[:, :2]
    cv2.setRNGSeed(seed)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5)
    _, lab, _ = cv2.kmeans(P.astype(np.float32), n, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    poses = []
    for k in range(n):
        sub = np.zeros(M.shape, bool)
        sub[vs[lab[:, 0] == k], us[lab[:, 0] == k]] = True
        p, _, _ = PF.fit_mask(cam, sub, off, tz, gray)
        if p is not None:
            poses.append(np.array(p))
    return poses


def _refine(cam, M, off, tz, poses, sweeps=2):
    for _ in range(sweeps):                                     # each pose with the others fixed
        for i in range(len(poses)):
            others = [q for j, q in enumerate(poses) if j != i]

            def f(z, others=others):
                return _xor_union(cam, others + [np.array([z[0] * 1e-3, z[1] * 1e-3, math.radians(z[2])])], tz, M, off)[0]
            z0 = np.array([poses[i][0] * 1e3, poses[i][1] * 1e3, math.degrees(poses[i][2])])
            res = minimize(f, z0, method="Nelder-Mead", options=dict(
                maxiter=120, xatol=0.1, fatol=0.5,
                initial_simplex=np.vstack([z0, z0 + [2, 0, 0], z0 + [0, 2, 0], z0 + [0, 0, 8]])))
            poses[i] = np.array([res.x[0] * 1e-3, res.x[1] * 1e-3, math.radians(res.x[2])])
    return poses


def _overlap_frac(cam, poses, tz, shape, off):
    """largest share of one pin's silhouette covered by the others (pins lie flat: little overlap is physical)."""
    R = [np.logical_or(*PD.render(cam, [p], tz, shape, off)) for p in poses]
    return max((float((R[i] & np.logical_or.reduce([R[j] for j in range(len(R)) if j != i])).sum() / max(R[i].sum(), 1))
                for i in range(len(R))), default=0.0) if len(R) > 1 else 0.0


def fit_multi(cam, M, off, tz, n, gray, seeds=(0, 1, 2)):
    """n touching pins in one blob: k-means splits (several seeds, n and n + 1 pins) -> per-part fits -> joint XOR
    refinement; the best by XOR + a pin-count penalty (half a pin area per pin). Returns (poses, union IoU, overlap)."""
    A1 = M.sum() / max(n, 1)
    best = None
    for nn in sorted({n, n + 1} if n >= 2 else {n}):
        for sd in seeds:
            poses = _split_init(cam, M, off, tz, nn, gray, sd)
            if len(poses) < nn:
                continue
            poses = _refine(cam, M, off, tz, poses)
            x, R = _xor_union(cam, poses, tz, M, off)
            cost = x + 0.5 * A1 * nn
            if best is None or cost < best[0]:
                best = (cost, poses, float((R & M).sum() / max((R | M).sum(), 1)))
    if best is None:
        return [], 0.0, 1.0
    return best[1], best[2], _overlap_frac(cam, best[1], tz, M.shape, off)


MULTI_IOU_MIN = 0.70        # a multi-pin blob split is kept only if the pins explain the blob this well
MULTI_OVERLAP_MAX = 0.20    # ... and no pin hides more than this share under the others


def detect_classic(cam, img, roi, tz, t=0.25):
    u0, v0, u1, v1 = roi
    off = np.array([u0, v0], float)
    crop = img[v0:v1, u0:u1]
    V = crop.max(2).astype(np.float32)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(float)
    c_xy = cam.ray_table(np.array([[(u0 + u1) / 2, (v0 + v1) / 2]]), tz)[0, :2]
    A1, Lpx = pin_px(cam, c_xy, tz, V.shape, off)
    M, _ = pin_mask(V, Lpx, t)
    n_lab, lab, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
    kept, multi, max_n, blobs, rejected = [], 0, 0, [], 0
    H, W = img.shape[:2]

    def clipped(p):                                             # pin partly outside the image: the fit is unreliable
        uv = np.vstack([cam.project(PD.box_corners(p, part, tz)) for part in (PD.HEAD, PD.SHANK)])
        return bool((uv[:, 0] < 2).any() or (uv[:, 1] < 2).any() or (uv[:, 0] > W - 3).any() or (uv[:, 1] > H - 3).any())
    cents = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)[3]
    for i in range(1, n_lab):
        # expected single-pin area AT THIS BLOB (perspective: the wrist cameras look down at ~65 deg from ~40 cm, a far
        # pin is much smaller than a near one; with the ROI-centre area, spread-out pins in pinpush_1142 scan 2 measured
        # 0.29-0.37 x and were dropped (0.6-0.8 x locally), near ones counted as 2 -> "unexplained pixels" -> SAM)
        c_b = cam.ray_table(np.array([cents[i] + off]), tz)[0, :2]
        A1b = pin_px(cam, c_b, tz, V.shape, off)[0]
        if st[i, cv2.CC_STAT_AREA] < 0.35 * A1b:
            continue
        C = lab == i
        n = max(1, int(round(st[i, cv2.CC_STAT_AREA] / A1b)))
        if n > 4:                                               # not a pin cluster (tool / shadow / image edge)
            continue
        max_n = max(max_n, n)
        if n == 1:
            p, iou, _ = PF.fit_mask(cam, C, off, tz, gray)
            if p is not None and iou >= PF.FIT_IOU_MIN and not clipped(p):
                kept.append(dict(pose=p, iou=iou))
        else:
            multi += 1
            poses, uiou, ovl = fit_multi(cam, C, off, tz, n, gray)
            ok_ = uiou >= MULTI_IOU_MIN and ovl <= MULTI_OVERLAP_MAX
            blobs.append(dict(n=n, n_fit=len(poses), iou=uiou, overlap=ovl, kept=ok_))
            if not ok_:                                         # unresolved here: other views must cover these pins
                rejected += 1
                continue
            for p in poses:
                if clipped(p):
                    continue
                h, s = PD.render(cam, [p], tz, C.shape, off)
                r = h | s
                kept.append(dict(pose=p, iou=float((r & C).sum() / max((r | C).sum(), 1))))
    return kept, dict(mask=M, multi_blobs=multi, max_n=max_n, A1=A1, Lpx=Lpx, blobs=blobs, rejected=rejected,
                      off=off)


def uncovered(cam, info, poses, tz, region=None):
    """pin pixels of this view NOT explained by the (fused) pins, as the largest leftover blob in pin areas: a pin the
    fusion missed shows up here (the auto fallback to SAM uses it instead of 'a blob holds >= 3 pins')."""
    M = info["mask"]
    R = np.zeros(M.shape, np.uint8)
    for p in poses:
        h, s = PD.render(cam, [p], tz, M.shape, info["off"])
        R |= (h | s).astype(np.uint8)
    R = cv2.dilate(R, np.ones((5, 5), np.uint8)).astype(bool)
    left = (M & ~R).astype(np.uint8)
    left = cv2.morphologyEx(left, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, cen = cv2.connectedComponentsWithStats(left, 8)
    if n <= 1:
        return 0.0
    # each leftover blob in units of the single-pin area AT that blob (perspective, see detect_classic)
    best = 0.0
    for i in range(1, n):
        c_b = cam.ray_table(np.array([cen[i] + info["off"]]), tz)[0, :2]
        A1b = pin_px(cam, c_b, tz, M.shape, info["off"])[0]
        r_ = float(st[i, cv2.CC_STAT_AREA] / max(A1b, 1.0))
        inside = region is not None and region[0] <= c_b[0] <= region[1] and region[2] <= c_b[1] <= region[3]
        if r_ > 4.0 and not inside:   # not pin-like (table edge / dark background / tool), as detect_classic's n > 4
            continue      # rule (pinpush_1142 scans 2-3: 13-pin leftovers beyond the table edge sent every scan to SAM).
        # INSIDE the ZED cluster region a large leftover is the unresolved pile itself (pinpush_1536_2: 5 crossing pins
        # in one blob were skipped as "not pin-like" -> 2 / 8 pins found, the scan passed as OK)
        best = max(best, r_)
    return best


def undistort(img, K, D):
    """same undistortion as pin_sam_segment.py (wrist Gemini colour: raw, rational-polynomial D)."""
    if not D or not any(abs(v) > 0 for v in D):
        return img
    fx, fy, cx, cy = K
    Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)
    return cv2.undistort(img, Km, np.asarray(D, float), None, Km)


def axis_err(a, b):
    d = abs((a - b + math.pi / 2) % math.pi - math.pi / 2)
    return math.degrees(d)


def compare(d, t=0.25, sam_fit=True):
    meta = json.load(open(os.path.join(d, "shots.json")))
    ref = json.load(open(os.path.join(d, "pins.json")))
    bx = meta["cluster"]["bbox"]
    tz = 0.0033
    views, sviews, tc, ts = [], [], 0.0, 0.0
    nmulti = 0
    for sh in meta["shots"]:
        tag = f"{sh['view']}_{sh['cam']}"
        seg = dict(np.load(os.path.join(d, f"seg_{tag}.npz")))
        cam = PD.Cam.from_KT(sh["K"], np.array(sh["T"]))
        img = seg["img_ud"]
        roi = PD.roi_from_region(cam, bx, tz, img.shape[:2], margin_px=30)
        t0 = time.perf_counter()
        kept, info = detect_classic(cam, img, roi, tz, t)
        tc += time.perf_counter() - t0
        nmulti += info["multi_blobs"]
        inbox = lambda k: bx[0] - 0.02 <= k["pose"][0] <= bx[1] + 0.02 and bx[2] - 0.02 <= k["pose"][1] <= bx[3] + 0.02  # noqa: E731
        views.append([k for k in kept if inbox(k)])
        PF.overlay(img, cam, views[-1], tz, roi, os.path.join(OUT, f"{os.path.basename(os.path.dirname(os.path.dirname(d)))}_"
                   f"{os.path.basename(os.path.dirname(d))}_{tag}.png"))
        cv2.imwrite(os.path.join(OUT, f"mask_{os.path.basename(os.path.dirname(os.path.dirname(d)))}_"
                    f"{os.path.basename(os.path.dirname(d))}_{tag}.png"), info["mask"].astype(np.uint8) * 255)
        if sam_fit:
            t0 = time.perf_counter()
            k2, _ = PF.detect_view(cam, seg, tz)
            ts += time.perf_counter() - t0
            sviews.append([k for k in k2 if inbox(k)])
    allf = PF.fuse(views)
    fused = [f for f in allf if f["n_views"] >= 2]
    singles = [f for f in allf if f["n_views"] < 2]
    ok = bool(fused) and len(singles) <= max(1, len(fused) // 4)
    R = [np.array(p["pose"]) for p in ref["pins"]]
    if sviews:                                                  # reference = SAM re-fused with the same (robust) fusion
        R = [np.array(f["pose"]) for f in PF.fuse(sviews) if f["n_views"] >= 2]
    used, pos, yaw, flips = set(), [], [], 0
    for f in fused:
        p = np.array(f["pose"])
        dd = [np.linalg.norm(p[:2] - r[:2]) if j not in used else 9 for j, r in enumerate(R)]
        j = int(np.argmin(dd)) if dd else -1
        if j >= 0 and dd[j] < 0.008:
            used.add(j)
            pos.append(1e3 * dd[j])
            yaw.append(axis_err(p[2], R[j][2]))
            dh = abs((p[2] - R[j][2] + math.pi) % (2 * math.pi) - math.pi)
            flips += dh > math.pi / 2
    return dict(scan=d, n_sam=len(R), n_cls=len(fused), matched=len(used), extra=len(fused) - len(used),
                singles=len(singles), ok=ok, pos_med=float(np.median(pos)) if pos else np.nan,
                pos_max=float(np.max(pos)) if pos else np.nan, yaw_max=float(np.max(yaw)) if yaw else np.nan,
                head_flips=int(flips), spread_med=float(np.median([f["spread_mm"] for f in fused])) if fused else np.nan,
                views_med=float(np.median([f["n_views"] for f in fused])) if fused else 0,
                multi_blobs=nmulti, t_cls=tc, t_samfit=ts, outliers=sum(f.get("outliers", 0) for f in fused))


OUT = ""


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--t", type=float, default=0.25)
    ap.add_argument("--out", default="/tmp/pin_classic")
    ap.add_argument("--no-sam-fit", action="store_true")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    cv2.setNumThreads(2)
    rows = []
    print(f"{'scan':32s} SAM cls match extra singles ok | pos med/max mm  axis max deg  flips spread views multi | "
          f"t classic  t SAM-fit [s]")
    for d in a.dirs:
        r = compare(d, a.t, not a.no_sam_fit)
        rows.append(r)
        name = d.split("mpc_free/")[-1].replace("/pinsee", "")
        print(f"{name:32s} {r['n_sam']:3d} {r['n_cls']:3d} {r['matched']:5d} {r['extra']:5d} {r['singles']:7d} "
              f"{'Y' if r['ok'] else 'n':>2s} | {r['pos_med']:5.1f} / {r['pos_max']:4.1f}   {r['yaw_max']:6.1f}     "
              f"{r['head_flips']:3d} {r['spread_med']:6.1f} {r['views_med']:5.1f} {r['multi_blobs']:5d} | "
              f"{r['t_cls']:6.1f}     {r['t_samfit']:6.1f}  outliers {r['outliers']}", flush=True)
    if a.json:
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
