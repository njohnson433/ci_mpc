#!/usr/bin/env python3
"""Prototype (offline, on a recorded c3push bag): cube pose from the static camera's COLOUR image instead of its depth.
Red-cube mask (HSV threshold, holes closed) -> pose (x, y, yaw on the table) whose projected box outline matches the mask:
red pixels outside the outline cost 1, outline pixels that are not red cost W_IN (< 1: fingers may cover them).
Size = footprint measured from the first unoccluded depth top-face fits (no CAD); height from the table to that top.
Checked against the live run's accepted ZED depth fits in frames where the pusher is away (both see the cube),
and reports coverage in contact frames (where the depth fit failed).

Usage: seg2d_proto.py --bag BAG --run RUN_DIR [--out DIR] [--every 2]"""
import argparse, json, math, os, sys
import numpy as np
import cv2
from scipy.optimize import minimize

W_IN = 0.3


def red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = (((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 110) & (hsv[..., 2] > 60)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))   # the black arrow on the top face
    return m


def corners(x, y, yaw, L, W, z0, z1):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for a in (-L / 2, L / 2):
        for b in (-W / 2, W / 2):
            for z in (z0, z1):
                pts.append([x + c * a - s * b, y + s * a + c * b, z])
    return np.array(pts)


def project(P, T_wc, K):
    pc = (P - T_wc[:3, 3]) @ T_wc[:3, :3]
    return np.stack([K[0] * pc[:, 0] / pc[:, 2] + K[2], K[1] * pc[:, 1] / pc[:, 2] + K[3]], 1)


class Fitter:
    def __init__(self, T_wc, K, size, z0, z1):
        self.T, self.K, self.L, self.W, self.z0, self.z1 = T_wc, K, size[0], size[1], z0, z1

    def sil(self, p, shape, off):
        uv = project(corners(p[0], p[1], p[2], self.L, self.W, self.z0, self.z1), self.T, self.K) - off
        img = np.zeros(shape, np.uint8)
        cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
        return img

    def cost(self, p, m, off):
        s = self.sil(p, m.shape, off)
        out = np.count_nonzero(m & ~s.astype(bool))
        inn = np.count_nonzero(s.astype(bool) & ~m)
        return (out + W_IN * inn) / max(1, np.count_nonzero(m))

    def fit(self, mask, init):
        """mask: full-image bool; init (x, y, yaw). Returns (pose, cost, n_px) on the component nearest the init."""
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        if n <= 1:
            return None
        uv0 = project(np.array([[init[0], init[1], (self.z0 + self.z1) / 2]]), self.T, self.K)[0]
        k = 1 + int(np.argmin([np.linalg.norm(cen[i] - uv0) if st[i, 4] >= 40 else 1e9 for i in range(1, n)]))
        if st[k, 4] < 40 or np.linalg.norm(cen[k] - uv0) > 80:
            return None
        x0, y0, w, h = st[k, :4]
        pad = 25
        u0, v0 = max(0, x0 - pad), max(0, y0 - pad)
        m = (lab[v0:y0 + h + pad, u0:x0 + w + pad] == k)
        off = np.array([u0, v0])
        best = None
        for dyaw in np.radians([-20, -10, 0, 10, 20, 30, 40]):   # yaw has 90 deg symmetry: cover a quadrant
            p0 = np.array([init[0], init[1], init[2] + dyaw])
            r = minimize(self.cost, p0, args=(m, off), method="Nelder-Mead",
                         options=dict(xatol=2e-4, fatol=1e-4, initial_simplex=[p0, p0 + [0.01, 0, 0], p0 + [0, 0.01, 0],
                                                                                   p0 + [0, 0, math.radians(8)]]))
            if best is None or r.fun < best.fun:
                best = r
        return best.x, best.fun, int(st[k, 4])


def wrap90(a):
    return (a + math.pi / 4) % (math.pi / 2) - math.pi / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--size", type=float, default=0.0, help="override the footprint side [m] (check only)")
    ap.add_argument("--overlay", type=int, default=0, help="save N overlay images (contact frames first)")
    a = ap.parse_args()
    import rosbag2_py, yaml
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, CameraInfo
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.run, "summary.json")))
    tz = S["table_z"]
    cfg = yaml.safe_load(open(S["args"]["camera_config"]))
    T_wc = np.array([c for c in cfg["static_cameras"] if c["name"] == "zed"][0]["T_base_optical"], float)
    meas = [json.loads(l) for l in open(os.path.join(a.run, "perception_meas.jsonl"))]
    zfit = {round(m["t"], 3): f for m in meas if m["cam"] == "zed" for f in m["fits"] if not f["gate"]}
    # size + top from the first 30 accepted depth fits (cube alone at the start)
    first = [f for m in meas if m["cam"] == "zed" for f in m["fits"] if not f["gate"]][:30]
    size = np.median([sorted(f["ext"]) for f in first], 0)
    size = np.array([size.mean(), size.mean()]) if abs(size[0] - size[1]) < 0.008 else size
    top = float(np.median([f["top"] for f in first]))
    dash = [json.loads(l)["data"] for l in open(os.path.join(a.run, "dash.jsonl")) if '"state"' in l[:40]]
    sw = np.array([d["wall"] for d in dash]); ee = np.array([d["ee"] for d in dash]); box = np.array([d["box"] for d in dash])
    if a.size > 0:
        size = np.array([a.size, a.size])
    print(f"size from depth fits {np.round(size * 1e3, 1)} mm, top {top - tz:.3f} m above the table")
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    r.set_filter(rosbag2_py.StorageFilter(topics=["/zed/color/image_raw", "/zed/color/camera_info"]))
    K = None; fit = None; prev = None; rows = []; k = 0
    while r.has_next():
        tp, data, _ = r.read_next()
        if tp.endswith("camera_info"):
            if K is None:
                ci = deserialize_message(data, CameraInfo); K = (ci.k[0], ci.k[4], ci.k[2], ci.k[5])
                fit = Fitter(T_wc, K, size, tz, top)
            continue
        if fit is None:
            continue
        k += 1
        if k % a.every:
            continue
        msg = deserialize_message(data, Image)
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[..., :3]
        if msg.encoding == "rgb8":
            img = img[..., ::-1]
        i = int(np.clip(np.searchsorted(sw, t), 0, len(sw) - 1))
        init = prev if prev is not None else box[i]
        res = fit.fit(red_mask(img).astype(bool), init)
        dpush = float(np.linalg.norm(ee[i, :2] - box[i, :2])); low = ee[i, 2] < 0.045
        zf = zfit.get(round(t, 3))
        row = dict(t=t, contact=bool(low and dpush < 0.045), away=bool(dpush > 0.07 or not low), live=box[i].tolist())
        if res is not None:
            p, c, npx = res
            prev = p
            row.update(xy=p[:2].tolist(), yaw=float(p[2]), cost=float(c), npx=npx)
            if zf is not None:
                row["depth"] = dict(xy=zf["xy"], yaw=zf["yaw"])
        rows.append(row)
        if a.overlay and a.out and res is not None and (row["contact"] and len([x for x in rows if x["contact"]]) % 8 == 1):
            ov = img.copy()
            ov[red_mask(img).astype(bool)] = (0.5 * ov[red_mask(img).astype(bool)] + [0, 120, 0]).astype(np.uint8)
            uv = project(corners(p[0], p[1], p[2], fit.L, fit.W, fit.z0, fit.z1), T_wc, K)
            cv2.polylines(ov, [cv2.convexHull(np.round(uv).astype(np.int32))], True, (255, 0, 0), 1)
            if zf is not None:
                uv = project(corners(zf["xy"][0], zf["xy"][1], zf["yaw"], fit.L, fit.W, fit.z0, fit.z1), T_wc, K)
                cv2.polylines(ov, [cv2.convexHull(np.round(uv).astype(np.int32))], True, (0, 255, 255), 1)
            c0 = np.round(project(np.array([[p[0], p[1], fit.z1]]), T_wc, K)[0]).astype(int)
            crop = ov[max(0, c0[1] - 60):c0[1] + 60, max(0, c0[0] - 80):c0[0] + 80]
            cv2.imwrite(os.path.join(a.out, f"ov_{len(rows):04d}.png"), cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(rows, open(os.path.join(a.out, "seg2d.json"), "w"))
    R = [x for x in rows if "xy" in x]
    print(f"ZED colour frames {len(rows)}: 2D fit in {len(R)} ({100 * len(R) / max(1, len(rows)):.0f}%)")
    for lab, key in (("pusher away", "away"), ("pusher touching", "contact")):
        sub = [x for x in rows if x[key]]
        got = [x for x in sub if "xy" in x]
        both = [x for x in got if "depth" in x]
        msg_ = f"  {lab}: frames {len(sub)}, 2D fit {len(got)}, depth fit accepted {len([x for x in sub if 'depth' in x])}"
        if both:
            e = np.array([np.linalg.norm(np.subtract(x["xy"], x["depth"]["xy"])) for x in both]) * 1e3
            ey = np.array([abs(math.degrees(wrap90(x["yaw"] - x["depth"]["yaw"]))) for x in both])
            msg_ += f"; 2D vs depth (n {len(both)}): xy median {np.median(e):.1f} p90 {np.percentile(e, 90):.1f} mm, yaw median {np.median(ey):.1f} deg"
        print(msg_)


if __name__ == "__main__":
    main()
