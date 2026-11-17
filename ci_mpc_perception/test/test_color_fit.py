"""color_fit: render a red cube into a synthetic ZED view (real calibrated pose), occlude part of it, recover the pose."""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci_mpc_perception.color_fit import box_corners, color_mask, fit_box_2d, project  # noqa: E402

T_WC = np.array([[-0.559179, 0.317207, -0.765963, 1.191131], [0.827972, 0.166623, -0.535444, 0.432580],
                 [-0.042219, -0.933604, -0.355810, 0.483520], [0, 0, 0, 1.0]])
K = (479.9, 479.9, 320.0, 180.0)
TZ, H, SZ = 0.003, 0.05, (0.05, 0.05)


def render(x, y, yaw, occlude=None):
    img = np.full((360, 640, 3), 225, np.uint8)
    uv = project(box_corners(x, y, yaw, SZ[0], SZ[1], TZ, TZ + H), T_WC, K)
    cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), (30, 30, 210))   # BGR red
    if occlude is not None:                     # a grey finger over part of the cube
        c = np.round(uv.mean(0)).astype(int)
        cv2.rectangle(img, (c[0] + occlude, c[1] - 40), (c[0] + occlude + 12, c[1] + 40), (180, 180, 180), -1)
    return img


ok = True
for name, true, init, occ in (("clean", (0.45, -0.20, math.radians(12)), (0.46, -0.21, 0.0), None),
                               ("occluded", (0.47, -0.12, math.radians(-25)), (0.455, -0.13, math.radians(-10)), -4)):
    r = fit_box_2d(color_mask(render(*true, occlude=occ)), T_WC, K, init, SZ, TZ, TZ + H)
    e = np.linalg.norm(r["xy"] - true[:2]) * 1e3
    ey = abs(math.degrees((r["yaw"] - true[2] + math.pi / 4) % (math.pi / 2) - math.pi / 4))
    good = e < 2.5 and ey < 4
    ok &= good
    print(f"{'OK  ' if good else 'FAIL'} {name}: xy err {e:.2f} mm, yaw err {ey:.1f} deg, cost {r['cost']:.2f}")

# hand in front: a grey block covers the upper 60 % of the cube; with the occluder mask the fit must not slide onto the
# visible bottom part (c3push_1045 retreats); without it, it does
true = (0.46, -0.15, math.radians(15))
img = render(*true)
uv = project(box_corners(*true, SZ[0], SZ[1], TZ, TZ + H), T_WC, K)
v_cut = int(uv[:, 1].min() + 0.6 * (uv[:, 1].max() - uv[:, 1].min()))
occ = np.zeros(img.shape[:2], bool)
occ[: v_cut, int(uv[:, 0].min()) - 15: int(uv[:, 0].max()) + 15] = True
img[occ] = (200, 200, 200)
init = (0.465, -0.155, math.radians(10))
r_occ = fit_box_2d(color_mask(img), T_WC, K, init, SZ, TZ, TZ + H, occ=occ, w_prior=2.0)
r_no = fit_box_2d(color_mask(img), T_WC, K, init, SZ, TZ, TZ + H)
e_occ = np.linalg.norm(r_occ["xy"] - true[:2]) * 1e3
e_no = np.linalg.norm(r_no["xy"] - true[:2]) * 1e3
good = e_occ < 6 and r_occ["cost"] < 0.2
ok &= good
print(f"{'OK  ' if good else 'FAIL'} hand in front: with occluder {e_occ:.1f} mm (cost {r_occ['cost']:.2f}, hidden "
      f"{r_occ['occ_frac']:.2f}), without {e_no:.1f} mm (cost {r_no['cost']:.2f})")
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
