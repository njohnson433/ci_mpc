#!/usr/bin/env python3
"""What cube_tracker sees: for chosen moments of a recorded c3push bag, per camera the colour image with
  green  = box-coloured pixels (the mask), magenta = pixels hidden behind something in front (same-frame depth),
  blue   = the fitted box outline, yellow = the tracker's estimate at that time (replay tracks.jsonl, optional)
plus a top view (both cameras' fits, estimate, pusher). Runs the same color_fit functions as the tracker.
Usage: render_cube_views.py --bag BAG --run RUN_DIR [--tracks REPLAY/tracks.jsonl] --out DIR [--times 5,20,...] [--n 8]"""
import argparse, json, math, os
import numpy as np
import cv2
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--tracks", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", default="", help="seconds after the first image; default: n moments, half in contact")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--camera-config", default="", help="camera poses valid when the bag was recorded (default: the run's)")
    a = ap.parse_args()
    import rosbag2_py
    import pinocchio as pin
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image, CameraInfo, JointState
    from ci_mpc_perception import color_fit as CF
    os.makedirs(a.out, exist_ok=True)
    S = json.load(open(os.path.join(a.run, "summary.json")))
    A, tz = S["args"], S["table_z"]
    size = [float(v) for v in A["object"].split(":")[1].split("x")]
    L, W, H = size
    cfg = yaml.safe_load(open(a.camera_config or A["camera_config"]))
    T_zed = np.array([c for c in cfg["static_cameras"] if c["name"] == "zed"][0]["T_base_optical"], float)
    he = yaml.safe_load(open(A["joint_offsets"]))
    q_off = np.array(he["joint_offsets_rad"], float)
    T_ee = {c["topic_name"]: np.array(c["T_ee_cam"], float) for c in he["cameras"]}
    full = pin.buildModelFromUrdf(A["urdf"])
    ARM = [f"fr3_joint{i}" for i in range(1, 8)]
    model = pin.buildReducedModel(full, [j for j in range(1, full.njoints) if full.names[j] not in ARM], pin.neutral(full))
    data = model.createData()
    f_fl, f_hand = model.getFrameId("fr3_link8"), model.getFrameId("fr3_hand")
    pz = 0.1034 + A["pusher_offset"]
    tracks = []
    if a.tracks:
        tracks = [json.loads(l) for l in open(a.tracks)]
        tracks = sorted([(x["t"], x["x"], x["y"], 2 * math.atan2(x["qz"], x["qw"])) for x in tracks])
    tt = np.array([x[0] for x in tracks]) if tracks else None

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=a.bag, storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
    topics = [t.name for t in r.get_all_topics_and_types()]
    cams = [c for c in ("zed", "camera_1", "camera_2") if f"/{c}/color/image_raw" in topics]
    r.set_filter(rosbag2_py.StorageFilter(topics=[f"/{c}/color/image_raw" for c in cams] + [f"/{c}/depth/image_raw" for c in cams]
                                          + [f"/{c}/color/camera_info" for c in cams] + ["/joint_states"]))
    K, depth, js, frames = {}, {c: {} for c in cams}, [], {c: [] for c in cams}
    t0 = None
    while r.has_next():
        tp, d, _ = r.read_next()
        c = tp.split("/")[1]
        if tp.endswith("camera_info"):
            if c not in K:
                ci = deserialize_message(d, CameraInfo)
                K[c] = np.array([ci.k[0], ci.k[4], ci.k[2], ci.k[5]], float)
            continue
        if tp == "/joint_states":
            m = deserialize_message(d, JointState)
            js.append((m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec,
                       np.array([m.position[m.name.index(j)] for j in ARM]) + q_off))
            continue
        m = deserialize_message(d, Image)
        t = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
        if t0 is None:
            t0 = t
        if tp.endswith("depth/image_raw"):
            depth[c][round(t, 3)] = m
        else:
            frames[c].append((t, m))
    jt = np.array([x[0] for x in js])

    def fk(t):
        i = int(np.argmin(np.abs(jt - t)))
        pin.framesForwardKinematics(model, data, js[i][1])
        Mf, Mh = data.oMf[f_fl], data.oMf[f_hand]
        Tf = np.eye(4)
        Tf[:3, :3], Tf[:3, 3] = Mf.rotation, Mf.translation
        return Tf, Mh.translation + Mh.rotation[:, 2] * pz

    zt = np.array([f[0] for f in frames["zed"]])
    if a.times:
        want = [t0 + float(v) for v in a.times.split(",")]
    else:
        # half the moments with the pusher at the box (from the replay estimate), half spread over the run
        cand = np.linspace(zt[0] + 2, zt[-1] - 1, 60)
        near = []
        for t in cand:
            _, p = fk(t)
            if tracks:
                k = int(np.clip(np.searchsorted(tt, t), 0, len(tt) - 1))
                if p[2] < tz + 0.045 and np.hypot(p[0] - tracks[k][1], p[1] - tracks[k][2]) < 0.045:
                    near.append(t)
        pick_near = [near[i] for i in np.linspace(0, len(near) - 1, min(len(near), a.n // 2)).astype(int)] if near else []
        pick_any = list(np.linspace(zt[0] + 2, zt[-1] - 1, a.n - len(pick_near)))
        want = sorted(pick_near + pick_any)
    panels = []
    for k_, tw in enumerate(want):
        est = None
        if tracks:
            k = int(np.clip(np.searchsorted(tt, tw), 0, len(tt) - 1))
            est = tracks[k][1:]
        Tf, p_push = fk(tw)
        row, fits = [], {}
        for c in cams:
            t, m = min(frames[c], key=lambda f: abs(f[0] - tw))
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[..., :3].copy()
            if m.encoding == "rgb8":
                img = img[..., ::-1].copy()
            KK = K[c].copy()
            T_wc = T_zed if c == "zed" else fk(t)[0] @ T_ee[c]
            dm = depth[c].get(round(t, 3))
            z = None
            if dm is not None and (dm.width, dm.height) == (m.width, m.height):
                z = np.frombuffer(dm.data, np.uint16).reshape(dm.height, dm.width).astype(float) / 1000.0
            if c != "zed":
                img = cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
                z = cv2.resize(z, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) if z is not None else None
                KK = KK * 0.5
            init = np.array(est) if est is not None else np.array([0.45, -0.2, 0.0])
            mask = CF.color_mask(img)
            occ = CF.occluder_mask(z, T_wc, KK, init, (L, W), tz, tz + H) if z is not None else None
            fit = CF.fit_box_2d(mask, T_wc, KK, init, (L, W), tz, tz + H, occ=occ, w_prior=2.0 if occ is not None else 0.0)
            ov = img.copy()
            if occ is not None:
                o = occ & ~(mask > 0)
                ov[o] = (0.55 * ov[o] + [130, 0, 130]).astype(np.uint8)
            mk = mask > 0
            ov[mk] = (0.45 * ov[mk] + [0, 140, 0]).astype(np.uint8)
            if est is not None:
                uv = CF.project(CF.box_corners(est[0], est[1], est[2], L, W, tz, tz + H), T_wc, KK)
                cv2.polylines(ov, [cv2.convexHull(np.round(uv).astype(np.int32))], True, (0, 230, 255), 1, cv2.LINE_AA)
            lab = "no fit"
            if fit is not None:
                uv = CF.project(CF.box_corners(fit["xy"][0], fit["xy"][1], fit["yaw"], L, W, tz, tz + H), T_wc, KK)
                cv2.polylines(ov, [cv2.convexHull(np.round(uv).astype(np.int32))], True, (255, 80, 0), 2, cv2.LINE_AA)
                fits[c] = fit
                lab = f"mismatch {fit['cost']:.2f}  hidden {fit['occ_frac'] * 100:.0f}%  visible {fit['vis_frac'] * 100:.0f}%"
            ctr = CF.project([[init[0], init[1], tz + H / 2]], T_wc, KK)[0]
            h_, w_ = ov.shape[:2]
            half = 90 if c == "zed" else 130
            u0 = int(np.clip(ctr[0] - half * 1.33, 0, max(0, w_ - 2 * half * 1.33)))
            v0 = int(np.clip(ctr[1] - half, 0, max(0, h_ - 2 * half)))
            crop = ov[v0:v0 + 2 * half, u0:u0 + int(2 * half * 1.33)]
            crop = cv2.resize(crop, (480, 360), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(crop, (0, 0), (480, 22), (255, 255, 255), -1)
            cv2.putText(crop, f"{c}: {lab}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
            row.append(crop)
        # top view
        tv = np.full((360, 360, 3), 250, np.uint8)
        ctr = np.array(est[:2]) if est is not None else np.array([0.45, -0.2])
        sc = 360 / 0.16                      # 16 cm across

        def px(p):
            return (int(180 + (p[1] - ctr[1]) * -sc), int(180 + (p[0] - ctr[0]) * -sc))   # robot x up, y left
        for i in range(-8, 9):
            g = int(180 + i * 0.01 * sc)
            cv2.line(tv, (g, 0), (g, 359), (232, 232, 232), 1)
            cv2.line(tv, (0, g), (359, g), (232, 232, 232), 1)

        def box(xy, yaw, col, th):
            cc, ss = math.cos(yaw), math.sin(yaw)
            pts = [px((xy[0] + cc * u - ss * v, xy[1] + ss * u + cc * v)) for u, v in
                   ((-L / 2, -W / 2), (L / 2, -W / 2), (L / 2, W / 2), (-L / 2, W / 2))]
            cv2.polylines(tv, [np.array(pts, np.int32)], True, col, th, cv2.LINE_AA)
        colors = {"zed": (255, 80, 0), "camera_1": (200, 0, 160), "camera_2": (0, 140, 255)}
        for c, f in fits.items():
            box(f["xy"], f["yaw"], colors[c], 2)
        if est is not None:
            box(est[:2], est[2], (0, 200, 255), 1)
        cv2.circle(tv, px(p_push[:2]), int(A["ee_radius"] * sc), (40, 40, 40), 2, cv2.LINE_AA)
        y_ = 16
        for c in fits:
            cv2.putText(tv, f"{c} fit", (6, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colors[c], 1, cv2.LINE_AA)
            y_ += 16
        cv2.putText(tv, "estimate", (6, y_), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 170, 220), 1, cv2.LINE_AA)
        cv2.putText(tv, "pusher", (6, y_ + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(tv, "top view, 1 cm grid", (6, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1, cv2.LINE_AA)
        if len(fits) >= 2:
            ks = list(fits)
            dd = np.linalg.norm(fits[ks[0]]["xy"] - fits[ks[1]]["xy"]) * 1e3
            cv2.putText(tv, f"{ks[0]} vs {ks[1]}: {dd:.1f} mm", (150, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
        row.append(tv)
        img = np.hstack(row)
        fn = os.path.join(a.out, f"view_{k_:02d}_t{tw - t0:05.1f}.png")
        cv2.imwrite(fn, img)
        _, p = fk(tw)
        touching = est is not None and p[2] < tz + 0.045 and np.hypot(p[0] - est[0], p[1] - est[1]) < 0.045
        panels.append(dict(file=os.path.basename(fn), t=round(tw - t0, 1), contact=bool(touching),
                           fits={c: dict(cost=round(f["cost"], 3), hidden=round(f["occ_frac"], 2), xy=[round(v, 4) for v in f["xy"]])
                                 for c, f in fits.items()}))
        print(f"t {tw - t0:5.1f}  {'contact' if touching else '       '}  " +
              "  ".join(f"{c}: cost {f['cost']:.2f} hidden {f['occ_frac']:.2f}" for c, f in fits.items()))
    json.dump(panels, open(os.path.join(a.out, "panels.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
