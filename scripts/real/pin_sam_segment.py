#!/usr/bin/env python3
"""SAM 2 candidate masks of the pins in one colour image (step 1 of the fine pin perception; fit: pin_fit.py).

Runs in the SAM venv:  ~/venvs/sam/bin/python scripts/real/pin_sam_segment.py --img x.png --roi u0,v0,u1,v1 --out x.npz
  [--K fx,fy,cx,cy --D d0,d1,...]   (undistort first: the wrist Gemini colour stream is raw, rational-polynomial D)
  [--ignore mask.png]                (tool / finger pixels: masks mostly inside are dropped)

Why SAM: touching pins merge into one dark blob, and splitting blobs by area (pin_detect_zed) fails on clusters
(tool_1423: 4 of 8 wrist fits across two pins; pinpush_1042: the ZED found 4 of 6). SAM's automatic masks separate the
instances: per pin a whole-pin mask and / or separate head and shank masks. pin_fit.py fits the CAD silhouette to every
candidate (single masks and unions of touching pairs) and keeps the non-overlapping set that explains the image.

Output npz: masks (N, h, w) bool in the ROI crop, iou / stab / dark (N,), roi, K (after undistortion: same K), img_ud.
"""
import argparse
import json
import os
import time

import cv2
import numpy as np

CKPT = os.path.expanduser("~/ci_mpc_assets/sam2/sam2.1_hiera_small.pt")
CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"


def segment(gen, img_path, roi, out, K="", D="", ignore="", up=0.0):
    img = cv2.imread(img_path)
    if K and D:
        fx, fy, cx, cy = [float(v) for v in K.split(",")]
        Km = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        img = cv2.undistort(img, Km, np.array([float(v) for v in D.split(",")]), None, Km)
    u0, v0, u1, v1 = [int(v) for v in roi.split(",")]
    crop = img[v0:v1, u0:u1]
    up = up or float(np.clip(700.0 / max(crop.shape[:2]), 1.0, 4.0))
    big = cv2.resize(crop, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC) if up != 1 else crop
    t = time.time()
    ms = gen.generate(cv2.cvtColor(big, cv2.COLOR_BGR2RGB))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(float)
    tab = float(np.median(gray))
    ign = cv2.imread(ignore, cv2.IMREAD_GRAYSCALE)[v0:v1, u0:u1] > 0 if ignore else None
    keep, iou, stab, dark = [], [], [], []
    area_max = 0.08 * crop.shape[0] * crop.shape[1]
    for d in ms:
        s_ = cv2.resize(d["segmentation"].astype(np.uint8), (crop.shape[1], crop.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
        n = s_.sum()
        if n < 15 or n > area_max:
            continue
        dk = float((gray[s_] < 0.75 * tab).mean())          # pins (dark heads, grey shanks) vs table / shadows
        if dk < 0.3:
            continue
        if ign is not None and (s_ & ign).sum() > 0.5 * n:
            continue
        keep.append(s_)
        iou.append(d["predicted_iou"])
        stab.append(d["stability_score"])
        dark.append(dk)
    np.savez_compressed(out, masks=np.array(keep, bool).reshape(-1, crop.shape[0], crop.shape[1]),
                        iou=np.array(iou), stab=np.array(stab), dark=np.array(dark), roi=np.array([u0, v0, u1, v1]),
                        table_gray=tab, img_ud=img)
    print(f"pin_sam_segment: {len(ms)} SAM masks -> {len(keep)} pin candidates in {time.time() - t:.1f} s "
          f"(crop x{up:.1f}) -> {out}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--img", default="")
    ap.add_argument("--roi", default="", help="u0,v0,u1,v1 in the (undistorted) image")
    ap.add_argument("--out", default="")
    ap.add_argument("--jobs", default="", help="json list of {img, roi, out, K, D}: one model load for all (a scan)")
    ap.add_argument("--K", default="", help="fx,fy,cx,cy (with --D: undistort the image first, same K)")
    ap.add_argument("--D", default="")
    ap.add_argument("--ignore", default="", help="png, nonzero = robot / tool pixels (full image)")
    ap.add_argument("--up", type=float, default=0.0, help="crop upscale for SAM (0: auto, pin ~>= 60 px)")
    ap.add_argument("--points", type=int, default=48, help="SAM points per side")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    import torch
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2
    torch.set_num_threads(2)
    dev = a.device if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    gen = SAM2AutomaticMaskGenerator(build_sam2(CFG, CKPT, device=dev), points_per_side=a.points,
                                     pred_iou_thresh=0.7, stability_score_thresh=0.85, min_mask_region_area=30)
    print(f"pin_sam_segment: SAM 2 loaded on {dev} in {time.time() - t0:.1f} s", flush=True)
    jobs = json.load(open(a.jobs)) if a.jobs else [dict(img=a.img, roi=a.roi, out=a.out, K=a.K, D=a.D, ignore=a.ignore)]
    for j in jobs:
        try:
            segment(gen, j["img"], j["roi"], j["out"], j.get("K", ""), j.get("D", ""), j.get("ignore", ""), a.up)
        except Exception as e:                                # noqa: BLE001  one bad view must not kill the scan
            print(f"pin_sam_segment: {j['img']}: FAILED {e}", flush=True)


if __name__ == "__main__":
    main()
