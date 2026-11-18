#!/usr/bin/env python3
"""Coarse pin region from the static ZED + wrist-camera scan poses over it (ROS-free geometry; the tool session moves).

Pipeline (user, 2026-11-18): ZED -> where are the pins roughly (dark / not-table blobs, no per-pin fit: pinpush_1042
lost 2 of 6 touching pins there) -> move the wrist Geminis over that region, the held tool BESIDE the cluster, not
over it -> SAM instance masks per view (pin_sam_segment.py) -> CAD fit + multi-view fusion (pin_fit.py).

Wrist mount geometry: both Geminis sit ~11 cm either side of the flange (flange y), tilted ~35 deg inwards; their axes
cross ~18 cm below the flange, i.e. ~9 cm ABOVE the tool tip. So a camera looking at the cluster from a safe height
looking straight at the cluster has the TOOL between itself and the pins. scan_views() searches a grid of hand yaw,
tool-tip height and flange offset from the cluster, and keeps the camera views with the whole region (+ margin) inside
the image and no tool / finger pixels over it (cluster off to the side of the image); best resolution first.
"""
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pin_detect_zed as PD  # noqa: E402


def coarse_region(img, cam, table_z, region, table_dv=28, min_px=25, link=0.05, margin=0.02):
    """Pin clusters from one ZED frame without per-pin fitting.

    Not-table pixels (darker than the table median by table_dv) inside the reach `region` (x0, x1, y0, y1) ->
    connected components >= min_px -> ray-cast to the table -> components closer than `link` merged into clusters.
    Returns clusters sorted by size: dict(centre, bbox (x0, x1, y0, y1) + margin, n_px, n_blobs)."""
    roi = PD.roi_from_region(cam, region, table_z, img.shape[:2])
    u0, v0, u1, v1 = roi
    g = cv2.cvtColor(img[v0:v1, u0:u1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    N = (g < np.median(g) - table_dv).astype(np.uint8)
    N = cv2.morphologyEx(N, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(N, connectivity=8)
    blobs = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_px:
            continue
        vs, us = np.nonzero(lab == i)
        P = cam.ray_table(np.stack([us + u0, vs + v0], 1).astype(float), table_z)[:, :2]
        c = np.median(P, 0)
        if not (region[0] <= c[0] <= region[1] and region[2] <= c[1] <= region[3]):
            continue
        blobs.append(dict(P=P, c=c, n=len(us)))
    # single-linkage merge of blobs whose point sets come within `link`
    groups = []
    for b in blobs:
        hit = [gi for gi, gr in enumerate(groups)
               if np.min(np.linalg.norm(gr["P"][::7, None] - b["P"][None, ::7], axis=2)) < link]
        new = dict(P=b["P"], n=b["n"], k=1)
        for gi in sorted(hit, reverse=True):
            gr = groups.pop(gi)
            new = dict(P=np.vstack([new["P"], gr["P"]]), n=new["n"] + gr["n"], k=new["k"] + gr["k"])
        groups.append(new)
    out = []
    for gr in groups:
        lo, hi = np.percentile(gr["P"], 2, 0), np.percentile(gr["P"], 98, 0)
        out.append(dict(centre=[float(v) for v in (lo + hi) / 2],
                        bbox=[float(lo[0] - margin), float(hi[0] + margin), float(lo[1] - margin), float(hi[1] + margin)],
                        n_px=int(gr["n"]), n_blobs=int(gr["k"])))
    out.sort(key=lambda d: -d["n_px"])
    return out, roi


def _corners(bbox, z):
    x0, x1, y0, y1 = bbox
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1)] + [[(x0 + x1) / 2, (y0 + y1) / 2, z]])


def scan_views(bbox, table_z, R_home, tip_f, ax_f, rad, he, Ks, shape=(800, 1280), heights=(0.10, 0.13, 0.16),
               yaws=range(-120, 121, 15), radii=(0.06, 0.09, 0.12, 0.15, 0.18, 0.21), phis=range(0, 360, 20),
               edge=0.06, occ_scale=0.25):
    """Candidate scan poses on a grid: hand yaw x tool-tip height x flange offset (radius, direction) from the bbox
    centre. A camera looking straight at the cluster has the tool between itself and the pins (the two Gemini axes
    cross the tool line ~9 cm above the tip), so the cluster has to sit off to the side of the image: the grid finds
    the poses where it is fully inside the image AND clear of the projected tool / fingers (robot_ignore_mask, at
    occ_scale resolution). Hand yaw within +-120 deg of home: joint 7 (home pi/4, limit ~+-2.9 rad) cannot chain views
    further apart (dry run: +135 -> -120 deg failed by 1.3 rad). he[k] = T_ee_cam, Ks[k] = fx, fy, cx, cy at `shape`.
    Returns candidates (best first by pixels per mm): dict(cam, yaw, h, p, R, px_per_mm, dist, view_dir, elev_deg)."""
    c = np.array([(bbox[0] + bbox[1]) / 2, (bbox[2] + bbox[3]) / 2, table_z])
    Pc = _corners(bbox, table_z)
    H, W = shape
    sh = (int(H * occ_scale), int(W * occ_scale))
    ker = np.ones((5, 5), np.uint8)
    out = []
    for yaw in yaws:
        cy_, sy_ = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        R = np.array([[cy_, -sy_, 0], [sy_, cy_, 0], [0, 0, 1]]) @ R_home
        for h in heights:
            pz = table_z + h - (R @ tip_f)[2]
            for r in radii:
                for phi in phis:
                    p = np.array([c[0] + r * math.cos(math.radians(phi)), c[1] + r * math.sin(math.radians(phi)), pz])
                    T_bf = np.eye(4)
                    T_bf[:3, :3], T_bf[:3, 3] = R, p
                    for k, T_ec in he.items():
                        cam = PD.Cam.from_KT(Ks[k], T_bf @ T_ec)
                        pc = (Pc - cam.T[:3, 3]) @ cam.T[:3, :3]
                        if np.any(pc[:, 2] < 0.05):
                            continue
                        uv = cam.project(Pc)
                        if not np.all((uv[:, 0] > edge * W) & (uv[:, 0] < (1 - edge) * W) &
                                      (uv[:, 1] > edge * H) & (uv[:, 1] < (1 - edge) * H)):
                            continue
                        cs = PD.Cam.from_KT(np.asarray(Ks[k]) * occ_scale, cam.T)
                        ign = PD.robot_ignore_mask(cs, sh, T_bf, tip_f, ax_f, rad)
                        poly = np.zeros(sh, np.uint8)
                        cv2.fillConvexPoly(poly, cv2.convexHull(np.round(uv[:4] * occ_scale).astype(np.int32)), 1)
                        if (cv2.dilate(poly, ker).astype(bool) & ign).any():
                            continue
                        C = cam.T[:3, 3]
                        dist = float(np.linalg.norm(C - c))
                        vd = (c - C)[:2] / max(np.linalg.norm((c - C)[:2]), 1e-6)
                        out.append(dict(cam=k, yaw=float(yaw), h=float(h), p=p, R=R, dist=dist,
                                        px_per_mm=float(Ks[k][0] / dist / 1000.0), view_dir=vd.tolist(),
                                        elev_deg=float(math.degrees(math.asin(min(1.0, (C[2] - c[2]) / dist))))))
    out.sort(key=lambda o: -o["px_per_mm"])
    return out


def pick_views(cands, n=4, min_sep_deg=60.0, check=None):
    """Greedy: highest resolution first, each further view >= min_sep_deg away in viewing azimuth from the chosen ones.
    check(cand) -> bool (IK / clearance) is applied lazily."""
    chosen = []
    for sep in (min_sep_deg, min_sep_deg / 2, 0.0):
        for o in cands:
            if len(chosen) >= n:
                return chosen
            if any(o is q for q in chosen):
                continue
            az = math.degrees(math.atan2(o["view_dir"][1], o["view_dir"][0]))
            if any(abs((az - math.degrees(math.atan2(q["view_dir"][1], q["view_dir"][0])) + 180) % 360 - 180) < sep
                   for q in chosen):
                continue
            if check is not None and not check(o):
                continue
            chosen.append(o)
    return chosen
