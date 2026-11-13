#!/usr/bin/env python3
# run: sg zed -c "LD_LIBRARY_PATH=/usr/local/zed/lib:$LD_LIBRARY_PATH python3 scripts/zed_depth_noise.py NEURAL out.npz"
"""Real ZED 2i depth noise at HD720 (static scene, 2026-11-14): temporal per-pixel std and spatial plane-fit residual
in 32x32 patches, both converted to an equivalent disparity std sigma_d = std_Z * f * b / Z^2 (the sim's model)."""
import sys
import numpy as np
import pyzed.sl as sl

mode = sys.argv[1] if len(sys.argv) > 1 else "NEURAL"
N = 60
cam = sl.Camera()
ip = sl.InitParameters()
ip.camera_resolution = sl.RESOLUTION.HD720
ip.depth_mode = getattr(sl.DEPTH_MODE, mode)
ip.coordinate_units = sl.UNIT.METER
ip.depth_minimum_distance = 0.3
err = cam.open(ip)
if err != sl.ERROR_CODE.SUCCESS:
    print("open failed", err); sys.exit(1)
ci = cam.get_camera_information().camera_configuration.calibration_parameters
f, b = ci.left_cam.fx, ci.get_camera_baseline()
rt = sl.RuntimeParameters()
mat = sl.Mat()
D = []
for _ in range(15):                      # warm-up (auto exposure)
    cam.grab(rt)
while len(D) < N:
    if cam.grab(rt) == sl.ERROR_CODE.SUCCESS:
        cam.retrieve_measure(mat, sl.MEASURE.DEPTH)
        D.append(mat.get_data().astype(np.float32).copy())
cam.close()
D = np.stack(D)                           # N x H x W
valid = np.all(np.isfinite(D) & (D > 0), axis=0)
Z = np.nanmedian(np.where(np.isfinite(D), D, np.nan), axis=0)
st = np.nanstd(np.where(np.isfinite(D), D, np.nan), axis=0)
print(f"mode {mode}, fx {f:.1f} px, baseline {b * 1e3:.1f} mm, valid {valid.mean():.2f}")
print("range bin [m] | n px | temporal std Z med [mm] | sigma_d temporal [px]")
for lo, hi in [(0.4, 0.6), (0.6, 0.8), (0.8, 1.0), (1.0, 1.3), (1.3, 1.8), (1.8, 3.0)]:
    m = valid & (Z >= lo) & (Z < hi)
    if m.sum() < 500:
        continue
    sd = st[m] * f * b / Z[m] ** 2
    print(f"{lo:.1f}-{hi:.1f} | {m.sum()} | {np.median(st[m]) * 1e3:.2f} | {np.median(sd):.3f}")
# spatial: residual of a plane fit in 32x32 patches of the time-averaged depth... and of single frames
H, W = Z.shape
res_single, res_mean = [], []
K = np.linalg.inv(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]))
for y0 in range(0, H - 32, 32):
    for x0 in range(0, W - 32, 32):
        vm = valid[y0:y0 + 32, x0:x0 + 32]
        if vm.mean() < 0.95:
            continue
        yy, xx = np.mgrid[y0:y0 + 32, x0:x0 + 32]
        for arr, out in ((D[0], res_single), (Z, res_mean)):
            z = arr[y0:y0 + 32, x0:x0 + 32]
            A = np.c_[xx.ravel(), yy.ravel(), np.ones(1024)]
            c, *_ = np.linalg.lstsq(A, z.ravel(), rcond=None)
            r = z.ravel() - A @ c
            if np.std(r) < 0.02:          # skip patches over depth edges
                zm = float(np.median(z))
                out.append((zm, np.std(r), np.std(r) * f * b / zm ** 2))
for name, out in (("single frame", res_single), ("time mean", res_mean)):
    o = np.array(out)
    if len(o):
        print(f"spatial plane residual ({name}): {len(o)} patches, Z med {np.median(o[:, 0]):.2f} m, std med "
              f"{np.median(o[:, 1]) * 1e3:.2f} mm, sigma_d med {np.median(o[:, 2]):.3f} px")
np.savez_compressed(sys.argv[2] if len(sys.argv) > 2 else "zed_noise.npz", Z=Z, st=st, frame0=D[0], f=f, b=b)
