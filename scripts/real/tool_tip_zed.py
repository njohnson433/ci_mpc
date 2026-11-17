#!/usr/bin/env python3
"""Axial tool-tip length from the static ZED (completes tool_tip_calib.py, whose wrist value is a LOWER BOUND).

Why: the wrist Geminis see the tool at ~26 deg from its axis, so a blunt tip hides its apex (selftest: 3-5 mm short for
PH2-like / blunt tips). The ZED looks ~21 deg below horizontal, i.e. ~70 deg to a vertical tool: the apex is visible.

Method (background subtraction, robust to a shiny steel shaft where stereo depth fails):
  per site: image A with the tool held vertically, tip ~6 cm above the table in front of the ZED; image B with the tool
  raised straight up by ~8 cm (the region around tip A then shows plain background). Project the tool axis (flange pose
  from FK + axis / lateral offset from tool_tip.yaml) into the ZED image and sample |A - B| in a strip along it, from
  the shaft (wrist end - 25 mm) to past the end (+20 mm). The tip = the 50 % crossing between the shaft level and the
  background level, interpolated, at the end of the run that starts on the shaft. Sampling is done in the axis
  parameter t, so the result is directly the tip position along axis_flange (no ray intersection).
  Several sites + hand yaws -> median; spread reported.

Modes:
  --selftest       synthetic HD2K crops through the real ZED pose (+ FK / extrinsic errors), sharp and blunt tips
  --pairs DIR      DIR/pairs.json: [{img_tool, img_bg, T_base_flange (4x4)}...] + DIR/zed_calib.json (zed_capture.py)
Output: updates tool_tip.yaml (--tool) with tip_flange / pusher_centre_flange from the ZED axial value; keeps the
wrist values as wrist_tip_flange.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tool_tip_calib as ttc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
CAMS_YAML = os.path.join(ROOT, "ci_mpc_perception", "config", "push_cams_real.yaml")


def zed_pose(path=CAMS_YAML):
    cfg = yaml.safe_load(open(path))
    k = next(c for c in cfg["static_cameras"] if c["name"] == "zed")
    return np.array(k["T_base_optical"], float)


def project(K, T_base_cam, P):
    Tc = np.linalg.inv(T_base_cam)
    pc = P @ Tc[:3, :3].T + Tc[:3, 3]
    fx, fy, cx, cy = K
    return np.stack([fx * pc[:, 0] / pc[:, 2] + cx, fy * pc[:, 1] / pc[:, 2] + cy], 1), pc[:, 2]


def bilinear(img, uv):
    h, w = img.shape
    u = np.clip(uv[:, 0], 0, w - 1.001)
    v = np.clip(uv[:, 1], 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv) + img[v0 + 1, u0] * (1 - du) * dv
            + img[v0 + 1, u0 + 1] * du * dv)


def axial_end(img_tool, img_bg, K, T_base_cam, T_base_flange, p0_f, axis_f, radius, t_wrist, back=0.025, fwd=0.020,
              step=0.0001):
    """Tip position along the axis (same parameter as p0_f + t axis_f, flange frame). Returns (t_tip, profile info)."""
    R, o = T_base_flange[:3, :3], T_base_flange[:3, 3]
    ts = np.arange(t_wrist - back, t_wrist + fwd, step)
    P = (p0_f + np.outer(ts, axis_f)) @ R.T + o                # axis points, base frame
    uv, z = project(K, T_base_cam, P)
    du = np.gradient(uv, axis=0)
    du /= np.linalg.norm(du, axis=1, keepdims=True)
    nrm = np.stack([-du[:, 1], du[:, 0]], 1)                   # image normal to the projected axis
    r_px = max(1.5, radius * K[0] / np.median(z))              # strip: the shaft width
    offs = np.linspace(-r_px, r_px, 7)
    D = np.abs(img_tool.astype(float) - img_bg.astype(float))
    # MAX across the strip: the cone narrows below the strip width near the apex (a median cut ~4 mm of tip off)
    prof = np.max(np.stack([bilinear(D, uv + o_ * nrm) for o_ in offs]), axis=0)
    # reference levels from the outer 1 cm at each end of the window. The window is centred on max(calibrated tip,
    # --ref-len) (tool_1357: a calibration 57 mm short left the tip outside it). A +-6 cm window was tried and is
    # WORSE (tool_1336 re-solve: yaw-60 pairs +28..+35 mm, other edges / the handle inside the window): kept -2.5 / +2.
    shaft = np.median(prof[ts < t_wrist - back + 0.010])
    pb = prof[ts > t_wrist + fwd - 0.010]
    bg = np.median(pb)
    if shaft - bg < 8:                                         # no contrast between tool and background
        return None, dict(shaft=shaft, bg=bg, why="no tool/background contrast along the axis")
    # |A - B| off the tool is image noise only, so the threshold sits just above it, NOT halfway to the shaft level:
    # a darker / duller tip (cone) than the shaft was cut off at 50 % (selftest: -4..-6 mm = the cone length)
    mad = 1.4826 * np.median(np.abs(pb - bg))
    thr = bg + max(5 * mad, 0.12 * (shaft - bg))
    on = prof > thr
    i = int(np.argmax(ts > t_wrist - back + 0.010))            # start on the shaft, walk to the first sustained drop
    k = i
    while k < len(on) - 1 and (on[k + 1] or on[k + 1: k + 6].mean() > 0.5):
        k += 1
    if k >= len(on) - 2:
        return None, dict(shaft=shaft, bg=bg, why="no end found within +fwd")
    t_tip = ts[k] + step * (prof[k] - thr) / max(prof[k] - prof[k + 1], 1e-9)
    return float(t_tip), dict(shaft=float(shaft), bg=float(bg), px_per_mm=float(np.median(np.linalg.norm(
        np.gradient(uv, axis=0), axis=1)) / (step * 1e3)))


# ----------------------------------------------------------------------------------------------------------- synthetic
def _site_flange(x, y, z_tip, yaw, tip_len):
    """Flange pose with the tool pointing straight down (flange z = -world z), tip at (x, y, z_tip)."""
    T = np.eye(4)
    c, s = math.cos(yaw), math.sin(yaw)
    T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1, -1, -1])
    T[:3, 3] = [x, y, z_tip + tip_len]
    return T


def _render_crop(T_bc, T_bf, K, wh, tip_f, ax_f, r, cone, tool_on, rng, tex):
    """Grey image crop: textured table background, tool (bright shaft, darker cone) when tool_on."""
    T_fc = np.linalg.inv(T_bf) @ T_bc
    img = tex.copy()
    if tool_on:
        d = ttc.render_tool(T_fc, K, wh, tip_f, ax_f, r, cone, 0.012, 0.02, 50.0, 0.0, 0.018, rng)
        P = ttc.backproject(np.where(d < 10, d, 0), K, T_fc)  # hit points (flange) of tool pixels
        hit = (d > 0) & (d < 10)
        vv, uu = np.nonzero(hit)
        t = (P - (tip_f - ax_f * 0.1)) @ ax_f
        shade = np.where(t > 0.1 - cone, 120.0, 205.0) + 25 * np.sin(uu * 0.7)   # cone darker, specular streaks
        img[vv, uu] = shade
    import cv2
    img = cv2.GaussianBlur(img, (0, 0), 0.8)
    return np.clip(img + rng.normal(0, 3.0, img.shape), 0, 255)


def selftest(a):
    import cv2
    rng = np.random.default_rng(1)
    T_bc_true = zed_pose()
    fx = 1650.0                                                # ~ ZED 2i HD2K (2208 px, ~67 deg hfov)
    cases = [(0.0025, 0.006, "sharp 23 deg"), (0.003, 0.006, "PH2-like 27 deg"), (0.003, 0.004, "blunt 37 deg"),
             (0.0035, 0.0015, "flat-ish 67 deg")]
    def rot(axis, ang):
        axis = axis / np.linalg.norm(axis)
        Kx = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + math.sin(ang) * Kx + (1 - math.cos(ang)) * Kx @ Kx

    push_xy = np.array([0.50, 0.0])                            # where the runner later reads the table height
    worst_h, rows = 0.0, []
    for r, cone, label in cases:
        tip_f = np.array([0.002, -0.001, 0.225])
        ax_f = np.array([0.0, 0.0, 1.0])
        e_ax, e_h = [], []
        for draw in range(a.draws):
            # ONE fixed ZED extrinsic error per draw (a real calibration bias), FK error fresh per pose
            T_bc_m = T_bc_true.copy()
            T_bc_m[:3, 3] += rng.normal(0, a.ext_err_mm * 1e-3, 3)
            T_bc_m[:3, :3] = rot(rng.normal(size=3), math.radians(a.ext_err_deg) * abs(rng.standard_normal())) @ T_bc_m[:3, :3]
            est = []
            for site, (x, y, yaw) in enumerate([(0.45, -0.05, 0.0), (0.50, 0.05, 1.2), (0.40, 0.10, -0.8)]):
                T_bf = _site_flange(x, y, 0.07, yaw, tip_f[2])
                uv_tip, _ = project((fx, fx, 0, 0), T_bc_true, (T_bf[:3, :3] @ tip_f + T_bf[:3, 3])[None])
                W = H = 260
                K = (fx, fx, W / 2 - uv_tip[0, 0], H / 2 - uv_tip[0, 1] - 60)
                tex = cv2.GaussianBlur(rng.normal(95, 25, (H, W)), (0, 0), 3.0)
                A = _render_crop(T_bc_true, T_bf, K, (W, H), tip_f, ax_f, r, cone, True, rng, tex)
                T_up = T_bf.copy()
                T_up[2, 3] += 0.08
                B = _render_crop(T_bc_true, T_up, K, (W, H), tip_f, ax_f, r, cone, True, rng, tex)
                T_bf_m = T_bf.copy()
                T_bf_m[:3, 3] += rng.normal(0, a.fk_err_mm * 1e-3, 3)
                t, info = axial_end(A, B, K, T_bc_m, T_bf_m, np.zeros(3), ax_f, r, tip_f[2] - 0.004)
                if t is None:
                    print(f"[{label}] draw {draw} site {site}: FAIL {info['why']}")
                    continue
                est.append(t)
            if not est:
                e_ax.append(np.inf); e_h.append(np.inf)
                continue
            dt = float(np.median(est)) - tip_f[2]
            # runtime: tip height above the ZED-measured table at push_xy. Tool points down (flange z = -world z), so a
            # longer t puts the predicted tip lower. Table point seen through the true camera, mapped with the wrong one.
            p_tab = np.array([push_xy[0], push_xy[1], 0.0])
            pc = np.linalg.inv(T_bc_true) @ np.r_[p_tab, 1]
            z_tab_meas = (T_bc_m @ pc)[2]
            e_ax.append(dt)
            e_h.append(-dt + rng.normal(0, a.fk_err_mm * 1e-3) - z_tab_meas)
        e_ax, e_h = np.array(e_ax), np.array(e_h)
        rms_h = float(np.sqrt(np.mean(e_h ** 2)))
        worst_h = max(worst_h, rms_h)
        print(f"[{label}] flange axial err rms {np.sqrt(np.mean(e_ax ** 2)) * 1e3:.2f} mm (draws "
              f"{np.round(e_ax * 1e3, 1)}), TIP HEIGHT above the ZED table rms {rms_h * 1e3:.2f} mm (draws "
              f"{np.round(e_h * 1e3, 1)})")
    ok = worst_h < 1.5e-3
    print(f"SELFTEST worst tip-height rms {worst_h * 1e3:.2f} mm -> {'PASS' if ok else 'FAIL'} (< 1.5 mm; errors: FK "
          f"{a.fk_err_mm} mm, ZED {a.ext_err_mm} mm / {a.ext_err_deg} deg)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true")
    g.add_argument("--pairs")
    ap.add_argument("--tool", help="tool_tip.yaml from tool_tip_calib.py (updated in place)")
    ap.add_argument("--cams", default=CAMS_YAML)
    ap.add_argument("--ref-len", type=float, default=0.0, help="centre the +-6 cm search on max(calibrated tip z, this) "
                    "[m] (tool_1357: a calibration 57 mm short put the real tip at the window's edge)")
    ap.add_argument("--fk-err-mm", type=float, default=0.5, help="selftest: flange position error (sigma)")
    ap.add_argument("--ext-err-mm", type=float, default=1.0, help="selftest: ZED position error (sigma)")
    ap.add_argument("--ext-err-deg", type=float, default=0.1, help="selftest: ZED tilt error (sigma)")
    ap.add_argument("--draws", type=int, default=4, help="selftest: calibration-error draws per tip")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest(a) else 1)
    import cv2
    assert a.tool, "--tool tool_tip.yaml needed"
    tool = yaml.safe_load(open(a.tool))
    cal = json.load(open(os.path.join(a.pairs, "zed_calib.json")))
    K = tuple(cal["K"]) if "K" in cal else (cal["fx"], cal["fy"], cal["cx"], cal["cy"])
    T_bc = zed_pose(a.cams)
    tip_w = np.array(tool.get("wrist_tip_flange", tool["tip_flange"]), float)
    ax = np.array(tool["axis_flange"], float)
    if a.ref_len > tip_w[2]:                                   # move the reference along the axis to the known length
        tip_w = tip_w + ax * ((a.ref_len - tip_w[2]) / ax[2])
    est = []
    for i, pr in enumerate(json.load(open(os.path.join(a.pairs, "pairs.json")))):
        A = cv2.imread(os.path.join(a.pairs, pr["img_tool"]), cv2.IMREAD_GRAYSCALE)
        B = cv2.imread(os.path.join(a.pairs, pr["img_bg"]), cv2.IMREAD_GRAYSCALE)
        t, info = axial_end(A, B, K, T_bc, np.array(pr["T_base_flange"], float), tip_w, ax, tool["radius"], 0.0)
        print(f"pair {i}: " + (f"tip {t * 1e3:+.2f} mm along the axis from the wrist end ({info['px_per_mm']:.1f} px/mm)"
                               if t is not None else f"FAIL {info['why']}"))
        if t is not None:
            est.append(t)
    if not est:
        sys.exit("no pair gave an end")
    dt = float(np.median(est))
    tip = tip_w + dt * ax
    tool["wrist_tip_flange"] = np.round(tip_w, 6).tolist()
    tool["tip_flange"] = np.round(tip, 6).tolist()
    tool["pusher_centre_flange"] = np.round(tip - tool["radius"] * ax, 6).tolist()
    tool["zed_axial"] = dict(delta_from_wrist=round(dt, 6), n=len(est), spread=round(float(np.ptp(est)), 6))
    tool["axial"] = "ZED side view (tool_tip_zed.py)"
    yaml.safe_dump(tool, open(a.tool, "w"), sort_keys=False)
    print(f"tip {dt * 1e3:+.2f} mm beyond the wrist end (spread {np.ptp(est) * 1e3:.2f} mm, n {len(est)}) -> {a.tool}")


if __name__ == "__main__":
    main()
