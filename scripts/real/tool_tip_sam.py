#!/usr/bin/env python3
"""Tool axis, radius and lowest tip from the two wrist Geminis' COLOUR images with SAM 2 (user idea, 2026-11-17).
Runs in the SAM venv:  ~/venvs/sam/bin/python scripts/real/tool_tip_sam.py --npz tool_frames.npz [--tool tool_tip.yaml]

1. Prompt from where the tool must be: the flange z axis (through the TCP), projected into each image. Positive points on
   it at flange z --pos-z (shaft certainly there: the real tool reaches ~0.29 m), negative points well to the sides,
   box around the projected axis from the fingertips to --z-max.
2. Mask -> per row ACROSS the projected axis: mask centre + width; the narrow part (shaft, not the handle) -> robust
   2D centre line -> plane through the optical centre; the two cameras' planes intersect = the 3D axis.
3. Lowest tip per camera = the mask pixel furthest along the image axis direction -> a ray per camera; the closest point
   of the two rays = the triangulated tip, the ray gap = a quality check (both cameras must see the same tip point;
   a blunt end shows its near rim to each camera, so expect up to ~the radius of disagreement with the ZED side view).
Writes overlays <npz dir>/sam_<cam>.png and updates tool_tip.yaml (keeps a ZED axial length if present).

npz keys: <cam>_color (N, H, W, 3) uint8 RGB, <cam>_K (fx, fy, cx, cy), <cam>_T (camera in flange 4x4).
"""
import argparse
import math
import os
import sys

import numpy as np

SAM_CKPT = os.path.expanduser("~/ci_mpc_assets/sam2/sam2.1_hiera_small.pt")
SAM_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
FINGER_END_FLANGE = 0.1129 + 0.003


def project(K, T_fc, P):
    Ti = np.linalg.inv(T_fc)
    pc = P @ Ti[:3, :3].T + Ti[:3, 3]
    return np.stack([K[0] * pc[:, 0] / pc[:, 2] + K[2], K[1] * pc[:, 1] / pc[:, 2] + K[3]], 1), pc[:, 2]


def ray_f(K, T_fc, uv):
    """flange-frame ray (origin, unit dir) through pixel uv."""
    d = np.array([(uv[0] - K[2]) / K[0], (uv[1] - K[3]) / K[1], 1.0])
    d = T_fc[:3, :3] @ d
    return T_fc[:3, 3], d / np.linalg.norm(d)


def load_predictor(device):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    return SAM2ImagePredictor(build_sam2(SAM_CFG, SAM_CKPT, device=device))


def segment(pred, img, K, T_fc, pos_z, z_max, neg_px):
    """SAM mask of the tool below the fingertips; prompts from the flange z axis."""
    zs = np.array(pos_z)
    pos, _ = project(K, T_fc, np.stack([np.zeros_like(zs), np.zeros_like(zs), zs], 1))
    a_top, _ = project(K, T_fc, np.array([[0, 0, FINGER_END_FLANGE + 0.005]]))
    a_bot, _ = project(K, T_fc, np.array([[0, 0, z_max]]))
    dirv = (a_bot[0] - a_top[0]) / np.linalg.norm(a_bot[0] - a_top[0])
    nrm = np.array([-dirv[1], dirv[0]])
    neg = np.concatenate([pos + neg_px * nrm, pos - neg_px * nrm])
    pts = np.concatenate([pos, neg])
    lab = np.r_[np.ones(len(pos)), np.zeros(len(neg))].astype(int)
    corners = np.stack([a_top[0] + 45 * nrm, a_top[0] - 45 * nrm, a_bot[0] + 45 * nrm, a_bot[0] - 45 * nrm])
    box = np.r_[corners.min(0), corners.max(0)]
    pred.set_image(img)
    masks, scores, _ = pred.predict(point_coords=pts, point_labels=lab, box=box, multimask_output=True)
    # prefer the mask that covers the positive points and stays narrow around the axis (not the background / hand)
    best = None
    for m, sc in zip(masks, scores):
        m = m.astype(bool)
        cover = np.mean([m[int(round(p[1])), int(round(p[0]))] for p in pos if 0 <= p[1] < m.shape[0] and 0 <= p[0] < m.shape[1]])
        negs = np.mean([m[int(round(p[1])), int(round(p[0]))] for p in neg if 0 <= p[1] < m.shape[0] and 0 <= p[0] < m.shape[1]])
        val = sc + cover - 2 * negs - 0.5 * (m.mean() > 0.2)
        if best is None or val > best[0]:
            best = (val, m, float(sc), float(cover), float(negs))
    # keep only the connected parts that contain a positive prompt (tool_1408: SAM's mask also held a pin on the table
    # next to the tip, and its lowest pixel became camera_2's "tip" -> 33 mm ray gap)
    import cv2
    m = best[1].astype(np.uint8)
    n_cc, lab_cc = cv2.connectedComponents(m, connectivity=8)
    keep = {int(lab_cc[int(round(p[1])), int(round(p[0]))]) for p in pos
            if 0 <= p[1] < m.shape[0] and 0 <= p[0] < m.shape[1]} - {0}
    mask = np.isin(lab_cc, list(keep)) if keep else best[1]
    return mask, dict(score=best[2], cover=best[3], neg_hit=best[4], prompts=pts, labels=lab, box=box, img_dir=dirv,
                      n_components=int(n_cc - 1))


def mask_axis(mask, K, T_fc, img_dir, z_from, step_px=1.0):
    """Centre line of the narrow (shaft) part: per line ACROSS img_dir, the mask run containing the axis region."""
    h, w = mask.shape
    vv, uu = np.nonzero(mask)
    P = np.stack([uu, vv], 1).astype(float)
    top, _ = project(K, T_fc, np.array([[0, 0, z_from]]))
    nrm = np.array([-img_dir[1], img_dir[0]])
    s = (P - top[0]) @ img_dir                                  # along the axis (down the tool)
    q = (P - top[0]) @ nrm                                      # across
    keep = s > 0
    s, q, P = s[keep], q[keep], P[keep]
    rows = np.round(s / step_px).astype(int)
    cen, wid, srow = [], [], []
    for r in np.unique(rows):
        qq = np.sort(q[rows == r])
        if len(qq) < 2:
            continue
        cen.append(0.5 * (qq[0] + qq[-1]))
        wid.append(qq[-1] - qq[0] + 1)
        srow.append(r * step_px)
    cen, wid, srow = np.array(cen), np.array(wid), np.array(srow)
    if len(cen) < 15:
        return None
    # middle 20-80 % of the mask's length: the handle (wide, top) and the tapering tip (bottom) bias the centre line
    # (a width rule against the lower half kept handle rows and dropped shaft rows: tilted line, selftest)
    lo, hi = srow.min() + 0.2 * np.ptp(srow), srow.min() + 0.8 * np.ptp(srow)
    shaft = (srow >= lo) & (srow <= hi)
    X = top[0] + np.outer(srow[shaft], img_dir) + np.outer(cen[shaft], nrm)
    m = X.mean(0)
    _, _, Vt = np.linalg.svd(X - m)
    dv = Vt[0] if Vt[0] @ img_dir > 0 else -Vt[0]
    resid = float(np.sqrt(np.mean(((X - m) @ np.array([-dv[1], dv[0]])) ** 2)))
    i_end = int(np.argmax(s))
    # shaft WIDTH from the narrow rows below the handle (tool_1408: a long handle filled the middle of the mask and the
    # "radius" came out 15.6 mm = the handle): rows narrower than 0.6 x the top 30 % (handle) median width
    top = srow <= srow.min() + 0.3 * np.ptp(srow)
    narrow = wid < 0.6 * np.median(wid[top])
    w_shaft = float(np.median(wid[narrow])) if narrow.sum() >= 8 else float(np.median(wid[shaft]))
    return dict(m=m, dir=dv, resid_px=resid, width_px=w_shaft, lowest_px=P[i_end], n_rows=int(shaft.sum()),
                n_shaft_rows=int(narrow.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--tool", default="", help="tool_tip.yaml to update (default: next to the npz)")
    ap.add_argument("--pos-z", default="0.14,0.17,0.20", help="flange z of the positive prompt points [m]")
    ap.add_argument("--z-max", type=float, default=0.36, help="box: the tool ends above this flange z [m]")
    ap.add_argument("--neg-px", type=float, default=60.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shaft-d", type=float, default=0.0, help="measured shaft diameter [m] (calipers): used as the "
                    "pusher radius / 2 instead of the mask width (masks run 2-3 px wide: selftest r 5.4 vs 3.0 mm)")
    ap.add_argument("--truth", default="", help="selftest: x,y,z true tip (flange, m) to score against")
    a = ap.parse_args()
    import cv2
    import torch
    import yaml
    Z = np.load(a.npz)
    cams = [k for k in ("camera_1", "camera_2") if f"{k}_color" in Z]
    pred = load_predictor(a.device if torch.cuda.is_available() else "cpu")
    res, planes, rays = {}, [], []
    for k in cams:
        img = np.median(Z[f"{k}_color"], axis=0).astype(np.uint8)
        K, T = tuple(Z[f"{k}_K"]), Z[f"{k}_T"]
        with torch.inference_mode():
            mask, info = segment(pred, img, K, T, [float(v) for v in a.pos_z.split(",")], a.z_max, a.neg_px)
        ax = mask_axis(mask, K, T, info["img_dir"], FINGER_END_FLANGE + 0.005)
        vis = img[:, :, ::-1].copy()
        vis[mask] = (0.5 * vis[mask] + 0.5 * np.array([0, 200, 255])).astype(np.uint8)
        for p, l in zip(info["prompts"], info["labels"]):
            cv2.circle(vis, tuple(int(v) for v in p), 4, (0, 255, 0) if l else (0, 0, 255), -1)
        if ax is None:
            cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(a.npz)), f"sam_{k}.png"), vis)
            sys.exit(f"{k}: SAM mask too small along the axis (score {info['score']:.2f}, cover {info['cover']:.2f})")
        p1, p2 = ax["m"] - 200 * ax["dir"], ax["m"] + 200 * ax["dir"]
        cv2.line(vis, tuple(int(v) for v in p1), tuple(int(v) for v in p2), (255, 0, 255), 1)
        cv2.circle(vis, tuple(int(v) for v in ax["lowest_px"]), 5, (255, 255, 0), 2)
        cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(a.npz)), f"sam_{k}.png"), vis)
        # plane through the optical centre and the 2D centre line
        o, r1 = ray_f(K, T, p1)
        _, r2 = ray_f(K, T, p2)
        n = np.cross(r1, r2)
        planes.append((n / np.linalg.norm(n), o))
        rays.append(ray_f(K, T, ax["lowest_px"]))
        res[k] = dict(score=info["score"], cover=info["cover"], neg_hit=info["neg_hit"], resid_px=ax["resid_px"],
                      width_px=ax["width_px"], rows=ax["n_rows"], K=K)
        print(f"{k}: SAM score {info['score']:.3f}, prompt cover {info['cover']:.2f}, negatives hit {info['neg_hit']:.2f}, "
              f"centre-line resid {ax['resid_px']:.2f} px over {ax['n_rows']} rows, shaft width {ax['width_px']:.1f} px", flush=True)
    if len(planes) < 2:
        sys.exit("need both wrist cameras")
    # two-ray tip: closest points of the rays through each camera's lowest mask pixel (user idea)
    (oa, da), (ob, db) = rays
    w0 = oa - ob
    A = np.array([[da @ da, -da @ db], [da @ db, -db @ db]])
    s, t = np.linalg.solve(A, np.array([-w0 @ da, -w0 @ db]))
    pa, pb = oa + s * da, ob + t * db
    tip2 = 0.5 * (pa + pb)
    gap = float(np.linalg.norm(pa - pb))
    # AXIS: the two silhouette planes are nearly the SAME plane (both cameras sit on the flange y axis, ~opposite the
    # tool), so their intersection is degenerate (selftest: 87 deg off). They do fix the axis PERPENDICULAR to that
    # plane. Grip point G (handle between the fingers, z_g): the gripper centres it along its closing direction (hand y
    # = flange xy (0.707, 0.707)) + the two plane constraints -> least squares for G_xy; axis = G -> two-ray tip.
    z_g = FINGER_END_FLANGE - 0.015
    c_close = np.array([math.sin(math.radians(45)), math.cos(math.radians(45))])
    rows_, rhs = [c_close], [0.0]
    for n_, o_ in planes:
        rows_.append(n_[:2])
        rhs.append(n_ @ o_ - n_[2] * z_g)
    G_xy = np.linalg.lstsq(np.array(rows_), np.array(rhs), rcond=None)[0]
    p0 = np.r_[G_xy, z_g]
    d = tip2 - p0
    d /= np.linalg.norm(d)
    plane_dist = [float(abs(n_ @ (tip2 - o_)) * 1e3) for n_, o_ in planes]
    # radius from the shaft width at the shaft's range
    rng_ = np.linalg.norm(tip2 - np.array([o_ for _, o_ in planes]), axis=1)
    radius = float(np.mean([0.5 * res[k]["width_px"] * r / res[k]["K"][0] for k, r in zip(cams, rng_)]))
    radius_mask = radius
    if a.shaft_d > 0:
        radius = a.shaft_d / 2
    tip_on_axis = tip2
    print(f"axis: grip point {np.round(p0 * 1e3, 2)} mm -> tip, dir {np.round(d, 4)} ({math.degrees(math.acos(d[2])):.2f} deg "
          f"from flange z), radius {radius * 1e3:.2f} mm ({'--shaft-d' if a.shaft_d > 0 else 'mask width: biased ~+2 mm'}; "
          f"mask {radius_mask * 1e3:.2f})", flush=True)
    print(f"two-ray tip {np.round(tip2 * 1e3, 2)} mm, ray gap {gap * 1e3:.2f} mm, tip vs silhouette planes "
          f"{[round(v, 2) for v in plane_dist]} mm", flush=True)
    if a.truth:
        tr = np.array([float(v) for v in a.truth.split(",")])
        print(f"TRUTH: two-ray tip err {np.round((tip2 - tr) * 1e3, 2)} mm (lateral {np.linalg.norm((tip2 - tr)[:2]) * 1e3:.2f} mm)",
              flush=True)
    out = a.tool or os.path.join(os.path.dirname(os.path.abspath(a.npz)), "tool_tip.yaml")
    doc = yaml.safe_load(open(out)) if os.path.exists(out) else {}
    tl = lambda x: np.round(np.asarray(x, float), 6).tolist()  # noqa: E731
    doc.update(dict(frame="flange (fr3_link8)", method_lateral="wrist colour SAM 2 masks (tool_tip_sam.py)",
                    axis_point_flange=tl(p0), axis_flange=tl(d), radius=round(radius, 6), sam_two_ray_tip_flange=tl(tip2),
                    radius_mask=round(radius_mask, 6), sam_ray_gap=round(gap, 6), sam_tip_vs_planes_mm=[round(v, 2) for v in plane_dist], sam={k: {kk: (round(float(vv), 4) if np.isscalar(vv) else None)
                                                        for kk, vv in v.items() if kk != "K"} for k, v in res.items()}))
    if "zed_axial" in doc:                                    # keep the ZED length, put the tip on the new axis
        z_tip = doc["tip_flange"][2]
        doc["tip_flange"] = tl(p0 + d * ((z_tip - p0[2]) / d[2]))
        doc["sam_vs_zed_axial_mm"] = round(float((tip_on_axis - np.array(doc["tip_flange"])) @ d) * 1e3, 2)
        print(f"SAM two-ray tip vs ZED length along the axis: {doc['sam_vs_zed_axial_mm']:+.2f} mm", flush=True)
    else:
        doc["tip_flange"] = tl(tip_on_axis)
        doc["axial"] = "SAM two-ray lowest point (wrist); confirm with tool_tip_zed.py"
    doc["pusher_centre_flange"] = tl(np.array(doc["tip_flange"]) - radius * d)
    yaml.safe_dump(doc, open(out, "w"), sort_keys=False)
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
