#!/usr/bin/env python3
"""Coarse pin poses from ONE static-ZED colour image (prototype; fine pose comes later from the wrist Geminis).

Pins (docs/assembly_8fd9acc_bolts.step, objects.make_object("pin")) lie flat: square head 10 x 10 x 20 mm (black
oxide: DARK), shank dia 8 x 19 mm (machined: grey with highlights, darker than the light table). A plain mask + table
ray cast is not enough: the 10 mm height smears a pin to ~50 mm on the table plane, and touching pins merge.
So: masks dark (heads) and not-table (heads + shanks) -> per dark component the number of heads from its area vs a
rendered head at that spot -> k-means seeds -> per pin (x, y, yaw) fitted so the PROJECTED 3D CAD outline (head box,
shank box) matches the masks; the shank side (yaw vs yaw + 180) is picked by the not-table evidence.

Pose convention = objects.make_object("pin") body frame on the table: origin ~COM, +x towards the head
(head centre x +6 mm, shank centre x -13.5 mm), z = table + 5 mm.

Usage: pin_detect_zed.py --img zed_left.png --calib zed_calib.json [--roi x0,y0,x1,y1] [--out DIR]
"""
import argparse
import json
import math
import os

import cv2
import numpy as np
import yaml
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CAMS_YAML = os.path.join(ROOT, "ci_mpc_perception", "config", "push_cams_real.yaml")
HEAD = ((0.006, 0.0), (0.010, 0.005, 0.005))       # centre (x, y) in the body frame, half extents
SHANK = ((-0.0135, 0.0), (0.0095, 0.004, 0.004))
H_AX = 0.005                                         # axis height above the table


class Cam:
    @classmethod
    def from_KT(cls, K, T_base_cam):
        """Any calibrated camera (e.g. a wrist Gemini: T_base_cam = FK_flange(q) @ T_ee_cam)."""
        c = cls.__new__(cls)
        c.K = np.asarray(K, float)
        c.T = np.asarray(T_base_cam, float)
        c.Ti = np.linalg.inv(c.T)
        return c

    def __init__(self, calib, cams_yaml=CAMS_YAML):
        c = json.load(open(calib))
        self.K = np.array([c["fx"], c["fy"], c["cx"], c["cy"]])
        cfg = yaml.safe_load(open(cams_yaml))
        self.T = np.array(next(k for k in cfg["static_cameras"] if k["name"] == "zed")["T_base_optical"], float)
        self.Ti = np.linalg.inv(self.T)

    def project(self, P):
        pc = P @ self.Ti[:3, :3].T + self.Ti[:3, 3]
        fx, fy, cx, cy = self.K
        return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1)

    def ray_table(self, uv, z):
        fx, fy, cx, cy = self.K
        d = np.stack([(uv[:, 0] - cx) / fx, (uv[:, 1] - cy) / fy, np.ones(len(uv))], 1) @ self.T[:3, :3].T
        s = (z - self.T[2, 3]) / d[:, 2]
        return self.T[:3, 3] + s[:, None] * d


def roi_from_region(cam, region, table_z, shape, margin_px=40):
    """Pixel box (u0, v0, u1, v1) around the projection of the table region x0, x1, y0, y1 [m] (pins up to 15 mm tall)."""
    x0, x1, y0, y1 = region
    P = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (table_z, table_z + 0.015)])
    uv = cam.project(P)
    h, w = shape
    u0, v0 = np.floor(uv.min(0) - margin_px).astype(int)
    u1, v1 = np.ceil(uv.max(0) + margin_px).astype(int)
    return [int(max(0, u0)), int(max(0, v0)), int(min(w, u1)), int(min(h, v1))]


FINGER_END_FLANGE = 0.1129 + 0.003                           # closed fingertips, flange z [m]


def robot_ignore_mask(cam, shape, T_bf, tip_f, ax_f, rad):
    """Pixels of the held tool (shaft r + 3 mm; 15 mm around the handle near the fingers) and the two finger blocks."""
    m = np.zeros(shape, np.uint8)
    R, o = T_bf[:3, :3], T_bf[:3, 3]
    t_top = (FINGER_END_FLANGE - 0.05 - tip_f[2]) / ax_f[2]
    for t0, t1, r in ((t_top, (FINGER_END_FLANGE + 0.03 - tip_f[2]) / ax_f[2], 0.015), (t_top, 0.004, rad + 0.003)):
        ts = np.linspace(t0, t1, 30)
        P = (tip_f + np.outer(ts, ax_f)) @ R.T + o
        uv = cam.project(P)
        z = (P - cam.T[:3, 3]) @ cam.T[:3, 2]
        for (u, v), zz in zip(uv, z):
            if zz > 0.02:
                cv2.circle(m, (int(u), int(v)), max(2, int(r * cam.K[0] / zz)), 1, -1)
    c45, s45 = math.cos(math.radians(-45)), math.sin(math.radians(-45))
    Rh = np.array([[c45, -s45, 0], [s45, c45, 0], [0, 0, 1]])  # hand frame = flange turned -45 deg (+3 mm plate)
    for sy in (-1, 1):
        lo = np.array([-0.0088, -0.0152 if sy < 0 else 0.0, 0.058])
        hi = lo + np.array([0.0176, 0.0152, FINGER_END_FLANGE - 0.058 + 0.002])
        C = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        uv = cam.project((C @ Rh.T) @ R.T + o)
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    return m.astype(bool)


def box_corners(pose, part, table_z):
    (cx, cy), (hx, hy, hz) = part
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    loc = np.array([[cx + sx * hx, cy + sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = np.stack([x + c * loc[:, 0] - s * loc[:, 1], y + s * loc[:, 0] + c * loc[:, 1], table_z + H_AX + loc[:, 2]], 1)
    return w


def render(cam, poses, table_z, shape, off):
    """(head mask, shank mask) of the pins, in a crop at pixel offset `off` (u0, v0)."""
    hm = np.zeros(shape, np.uint8)
    sm = np.zeros(shape, np.uint8)
    for p in poses:
        for part, m in ((HEAD, hm), (SHANK, sm)):
            uv = cam.project(box_corners(p, part, table_z)) - off
            cv2.fillConvexPoly(m, cv2.convexHull(np.round(uv * 4).astype(np.int32)), 1, shift=2)
    sm &= ~hm & 1
    return hm.astype(bool), sm.astype(bool)


def cost(cam, poses, table_z, D, N, off, w=(1.0, 1.0, 0.6, 0.6, 2.0)):
    """Mismatch: head not dark, dark not head, shank not on non-table, non-table-non-dark not shank, pin overlap."""
    hm, sm = render(cam, poses, table_z, D.shape, off)
    c = w[0] * (hm & ~D).sum() + w[1] * (D & ~hm).sum() + w[2] * (sm & ~N).sum() + w[3] * (N & ~D & ~sm & ~hm).sum()
    if len(poses) > 1:                                  # pins cannot overlap: penalise shared head pixels
        tot = np.zeros(D.shape, int)
        for p in poses:
            h, s = render(cam, [p], table_z, D.shape, off)
            tot += h | s
        c += w[4] * (tot > 1).sum()
    return float(c)


def detect(img, cam, table_z, roi, dark_v=None, table_dv=28, verbose=True, ignore=None):
    """dark_v None: 0.5 x the table's median brightness (ZED zed_snap_1055: 147 -> 73.5, was fixed 75; wrist cameras
    expose differently). ignore: bool image (full size) of pixels to treat as table (the held tool, fingers)."""
    u0, v0, u1, v1 = roi
    crop = img[v0:v1, u0:u1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    V = hsv[..., 2].astype(float)
    ig = ignore[v0:v1, u0:u1] if ignore is not None else np.zeros(V.shape, bool)
    v_table = np.median(V[~ig]) if (~ig).any() else np.median(V)
    V[ig] = v_table
    if dark_v is None:
        # split HEADS (black oxide) from SHANKS (machined, lighter grey) among the non-table pixels: 2-means on their
        # brightness, threshold midway between the centres, clamped to [0.35, 0.8] x table. History: fixed 0.5 x table
        # missed camera_2's grey-lit heads (tool_1412: 84-121 vs table 200, 1 of 4 found); an Otsu split table-vs-dark
        # made shanks "dark" too and flipped 2 ZED pins' shank side (zed_snap_1055).
        nt = V[(~ig) & (V < v_table - table_dv)].ravel()
        if len(nt) > 100:
            c_lo, c_hi = np.percentile(nt, 15), np.percentile(nt, 85)
            for _ in range(20):
                thr = 0.5 * (c_lo + c_hi)
                lo_, hi_ = nt[nt < thr], nt[nt >= thr]
                if len(lo_) == 0 or len(hi_) == 0:
                    break
                c_lo, c_hi = lo_.mean(), hi_.mean()
            dark_v = 0.5 * (c_lo + c_hi)
        else:
            dark_v = 0.5 * v_table
        dark_v = float(np.clip(dark_v, 0.35 * v_table, 0.8 * v_table))
    D = V < dark_v
    N = V < v_table - table_dv
    D = cv2.morphologyEx(D.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    N = cv2.morphologyEx(N.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)
    off = np.array([u0, v0], float)
    n, lab, st, cen = cv2.connectedComponentsWithStats(D.astype(np.uint8))
    seeds = []
    for i in range(1, n):
        vv, uu = np.nonzero(lab == i)
        if len(uu) < 200:
            continue
        P = cam.ray_table(np.stack([uu, vv], 1) + off, table_z + 2 * H_AX)[:, :2]  # top-face level: a better centre
        mu = P.mean(0)
        hm, _ = render(cam, [(mu[0], mu[1], 0.0)], table_z, D.shape, off)
        hm2, _ = render(cam, [(mu[0], mu[1], math.pi / 2)], table_z, D.shape, off)
        a_head = 0.5 * (hm.sum() + hm2.sum())
        k = max(1, int(round(len(uu) / a_head)))
        if k > 8:                                       # far bigger than a pin cluster blob: tool / arm / cable, skip
            if verbose:
                print(f"dark comp {i}: {len(uu)} px = {k} heads: not pins, skipped")
            continue
        if k == 1:
            cents = [mu]
        else:
            _, lbl, cents = cv2.kmeans(P.astype(np.float32), k, None,
                                       (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-5), 5, cv2.KMEANS_PP_CENTERS)
        for j, cxy in enumerate(cents):
            Q = P if k == 1 else P[lbl.ravel() == j]
            ev, evec = np.linalg.eigh(np.cov((Q - Q.mean(0)).T))
            yaw = math.atan2(evec[1, 1], evec[0, 1])
            seeds.append(np.array([cxy[0], cxy[1], yaw]))
        if verbose:
            print(f"dark comp {i}: {len(uu)} px, head ~{a_head:.0f} px -> {k} pin(s)")
    # per seed: try both shank directions + yaw +- 90 (the head's long side may not dominate the dark blob), refine
    poses = []
    for s in seeds:
        best = None
        for dyaw in (0.0, math.pi, math.pi / 2, -math.pi / 2):
            x0 = s + [0, 0, dyaw]
            # head centre is +6 mm along x from the origin: seed is the head centre -> shift back
            x0[:2] -= 0.006 * np.array([math.cos(x0[2]), math.sin(x0[2])])
            c0 = cost(cam, poses + [x0], table_z, D, N, off)
            if best is None or c0 < best[0]:
                best = (c0, x0)
        poses.append(best[1])
    # joint refinement (Nelder-Mead, all pins; mm / deg scaled)
    def f(z):
        ps = [np.array([z[3 * i] * 1e-3, z[3 * i + 1] * 1e-3, math.radians(z[3 * i + 2])]) for i in range(len(poses))]
        return cost(cam, ps, table_z, D, N, off)
    z0 = np.concatenate([[p[0] * 1e3, p[1] * 1e3, math.degrees(p[2])] for p in poses])
    for _ in range(3):
        res = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=600 * len(poses), xatol=0.05, fatol=0.5,
                                                                  initial_simplex=None))
        z0 = res.x
    poses = [np.array([z0[3 * i] * 1e-3, z0[3 * i + 1] * 1e-3, math.radians(z0[3 * i + 2])]) for i in range(len(poses))]
    # drop phantom pins: a kept pin's projected head must be mostly dark (tool_1412 camera_2: the head count from blob
    # area over-counted and one "pin" was fitted onto empty table between two real ones)
    keep = []
    for p_ in poses:
        h1, _ = render(cam, [p_], table_z, D.shape, off)
        cov = (h1 & D).sum() / max(h1.sum(), 1)
        if cov >= 0.5:
            keep.append(p_)
        elif verbose:
            print(f"dropped a phantom pin at ({p_[0]:.3f}, {p_[1]:.3f}): head {cov:.2f} dark")
    poses = keep
    hm, sm = render(cam, poses, table_z, D.shape, off)
    stats = dict(dark_px=int(D.sum()), head_iou=float((hm & D).sum() / max((hm | D).sum(), 1)),
                 pin_iou=float(((hm | sm) & N).sum() / max(((hm | sm) | N).sum(), 1)), cost=float(res.fun))
    return poses, stats, (D, N, hm, sm, off)


def refine(img, cam, pose0, table_z, ignore=None, win=0.03, table_dv=28, max_iter=120):
    """Fast single-pin tracking step (pin_tracker.py): fit ONE pin's (x, y, yaw) on a crop around its predicted pose,
    warm-started at pose0 (no blob counting / k-means / multi-start: ~10x faster than detect()). Masks as detect():
    dark = heads (2-means head-vs-shank split), not-table = heads + shanks; ignore = tool / finger pixels.
    Returns (pose, info) with info["ok"] = projected head >= 50 % dark and the fit stayed within win of pose0."""
    x0, y0 = float(pose0[0]), float(pose0[1])
    roi = roi_from_region(cam, (x0 - win, x0 + win, y0 - win, y0 + win), table_z, img.shape[:2], margin_px=10)
    u0, v0, u1, v1 = roi
    if u1 - u0 < 20 or v1 - v0 < 20:
        return np.asarray(pose0, float), dict(ok=False, why="crop outside the image")
    crop = img[v0:v1, u0:u1]
    V = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[..., 2].astype(float)
    ig = ignore[v0:v1, u0:u1] if ignore is not None else np.zeros(V.shape, bool)
    v_table = np.median(V[~ig]) if (~ig).any() else np.median(V)
    V[ig] = v_table
    nt = V[(~ig) & (V < v_table - table_dv)].ravel()
    if len(nt) < 30:
        return np.asarray(pose0, float), dict(ok=False, why="no dark pixels near the prediction")
    c_lo, c_hi = np.percentile(nt, 15), np.percentile(nt, 85)
    for _ in range(15):
        thr = 0.5 * (c_lo + c_hi)
        lo_, hi_ = nt[nt < thr], nt[nt >= thr]
        if len(lo_) == 0 or len(hi_) == 0:
            break
        c_lo, c_hi = lo_.mean(), hi_.mean()
    dark_v = float(np.clip(0.5 * (c_lo + c_hi), 0.35 * v_table, 0.8 * v_table))
    D = V < dark_v
    N = V < v_table - table_dv
    off = np.array([u0, v0], float)

    def f(z):
        return cost(cam, [np.array([z[0] * 1e-3, z[1] * 1e-3, math.radians(z[2])])], table_z, D, N, off)
    z0 = np.array([x0 * 1e3, y0 * 1e3, math.degrees(float(pose0[2]))])
    simplex = np.array([z0, z0 + [3, 0, 0], z0 + [0, 3, 0], z0 + [0, 0, 12]])
    res = minimize(f, z0, method="Nelder-Mead", options=dict(maxiter=max_iter, xatol=0.1, fatol=0.5,
                                                              initial_simplex=simplex))
    pose = np.array([res.x[0] * 1e-3, res.x[1] * 1e-3, math.radians(res.x[2])])
    h1, _ = render(cam, [pose], table_z, D.shape, off)
    cov = float((h1 & D).sum() / max(h1.sum(), 1))
    jump = float(np.hypot(pose[0] - x0, pose[1] - y0))
    ok = cov >= 0.5 and jump < win
    return pose, dict(ok=ok, head_dark=cov, jump=jump, cost=float(res.fun), nfev=int(res.nfev),
                      why="" if ok else f"head {cov:.2f} dark, jump {jump * 1000:.1f} mm")


def overlay(img, cam, poses, table_z, roi, path):
    u0, v0, u1, v1 = roi
    out = img[v0:v1, u0:u1].copy()
    off = np.array([u0, v0], float)
    for i, p in enumerate(poses):
        for part, col in ((HEAD, (0, 0, 255)), (SHANK, (0, 200, 0))):
            uv = cam.project(box_corners(p, part, table_z)) - off
            cv2.polylines(out, [cv2.convexHull(np.round(uv).astype(np.int32))], True, col, 1)
        c = cam.project(np.array([[p[0], p[1], table_z + H_AX]]))[0] - off
        cv2.putText(out, str(i), (int(c[0]) + 8, int(c[1]) - 8), 0, 0.6, (255, 0, 0), 2)
    cv2.imwrite(path, cv2.resize(out, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--table-z", type=float, default=0.0032, help="table top, base z [m] (tracker table_z)")
    ap.add_argument("--roi", default="1550,1000,2100,1242", help="u0,v0,u1,v1 pixels (later: from the reach area)")
    ap.add_argument("--out", default="")
    ap.add_argument("--cams", default=CAMS_YAML, help="camera yaml with the ZED pose VALID AT CAPTURE TIME (the ZED gets "
                    "moved + recalibrated: an old frame with today's pose puts every pin cm off)")
    a = ap.parse_args()
    img = cv2.imread(a.img)
    cam = Cam(a.calib, a.cams)
    roi = [int(v) for v in a.roi.split(",")]
    poses, st, _ = detect(img, cam, a.table_z, roi)
    for i, p in enumerate(poses):
        print(f"pin {i}: x {p[0]:.4f} y {p[1]:.4f} m, yaw {math.degrees(p[2]):7.1f} deg (+x = towards the head)")
    print(f"head IoU {st['head_iou']:.2f}, pin vs non-table IoU {st['pin_iou']:.2f}")
    out = a.out or os.path.dirname(os.path.abspath(a.img))
    overlay(img, cam, poses, a.table_z, roi, os.path.join(out, "pins_overlay.png"))
    json.dump(dict(poses=[[float(v) for v in p] for p in poses], **st), open(os.path.join(out, "pins.json"), "w"), indent=1)
    print("saved", os.path.join(out, "pins_overlay.png"))


if __name__ == "__main__":
    main()
