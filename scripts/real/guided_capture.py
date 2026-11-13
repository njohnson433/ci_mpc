#!/usr/bin/env python3
"""Hand-guided wrist-camera captures for the board calibration (mpc_free_space_session.sh boardguide).

The arm floats (gravity_compensation_example_controller); you move it by hand. A live status line (~2 Hz) says per
wrist camera whether the WHOLE board is in view (distance, view angle), whether the arm is still, whether the view is
new compared with the saved ones, and when all of that holds: GOOD -> press Enter.
  Enter   capture (both cameras + q; only when the arm is still and a camera sees the board)
  u       undo the last capture
  q       finish (then: step out of the ZED's view for the last ZED frames; the session solves)
Aim: >= 12 captures per camera, board at 0.3-0.6 m, tilted views from different sides (the status line shows the
spread of tilts / turns so far). Saves <out>/handeye/img_NN_<cam>.png, poses.json, camera_info_<cam>.json
(board_calib.py input, same as joint_calib_real.py).
"""
import argparse
import json
import os
import select
import sys
import termios
import threading
import time
import tty

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import board_calib as bc  # noqa: E402
import plan_ik_check as pik  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--out", required=True)
p.add_argument("--cam-topic", default="/camera_1/color,/camera_2/color")
p.add_argument("--ee-profile", default=pik.DEFAULT_PROFILE)
p.add_argument("--focus", default="", help="camera to aim first (e.g. camera_2 when camera_1 is done)")
p.add_argument("--target", type=int, default=10, help="captures per camera to aim for (one camera at a time; "
               "from 8 on, c moves on early)")
a = p.parse_args()
arm = pik.Arm(ee_profile=a.ee_profile)
D = os.path.join(a.out, "handeye")
os.makedirs(D, exist_ok=True)

rclpy.init()
node = Node("guided_capture")
TOPICS = [t for t in a.cam_topic.split(",") if t]
cams = {t.strip("/").split("/")[0]: {"msg": None, "t": None, "info": None} for t in TOPICS}
st = {"q": None, "hist": []}  # hist: (t, q) for stillness


def sub(topic, c):
    def on_img(m):
        c["msg"], c["t"] = m, time.monotonic()

    def on_info(m):
        if c["info"] is None:
            c["info"] = {"width": m.width, "height": m.height, "K": list(m.k), "D": list(m.d),
                         "distortion_model": m.distortion_model, "frame_id": m.header.frame_id}
    node.create_subscription(Image, topic + "/image_raw", on_img, qos_profile_sensor_data)
    node.create_subscription(CameraInfo, topic + "/camera_info", on_info, qos_profile_sensor_data)


for t_, c_ in zip(TOPICS, cams.values()):
    sub(t_, c_)
JN = [f"fr3_joint{i}" for i in range(1, 8)]


def on_js(m):
    if all(n in m.name for n in JN):
        q = np.array([m.position[m.name.index(n)] for n in JN])
        now = time.monotonic()
        st["q"] = q
        st["hist"].append((now, q))
        while st["hist"] and st["hist"][0][0] < now - 1.0:
            st["hist"].pop(0)


node.create_subscription(JointState, "/joint_states", on_js, 50)
ex = SingleThreadedExecutor()
ex.add_node(node)
threading.Thread(target=ex.spin, daemon=True).start()


def gray(m):
    img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if m.encoding == "rgb8" else cv2.COLOR_BGR2GRAY), img


def quick_detect(g):
    """Fast whole-board check on a half-size image (live status only; captures use the full detector)."""
    s = cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA)
    ok, c = cv2.findChessboardCornersSB(s, (bc.COLS, bc.ROWS))  # the classic detector missed full boards (ZED test)
    return (c.reshape(-1, 2) * 2.0) if ok else None


def view(n, u):
    """distance [m] and view angle [deg] of the board from camera n (PnP, approximate corners ok)."""
    K, Dd = np.array(cams[n]["info"]["K"]).reshape(3, 3), np.array(cams[n]["info"]["D"], float)
    ok, rv, tv = cv2.solvePnP(bc.OBJ, u.astype(np.float64), K, Dd)
    R = cv2.Rodrigues(rv)[0]
    ctr = R @ bc.BOARD_CENTRE + tv.ravel()
    ang = np.degrees(np.arccos(abs(R[:, 2] @ ctr / np.linalg.norm(ctr))))
    return float(np.linalg.norm(ctr)), float(ang)


def still():
    h = st["hist"]
    if len(h) < 5 or h[-1][0] - h[0][0] < 0.5:
        return False, float("nan")
    qs = np.array([q for t, q in h if t > h[-1][0] - 0.5])
    dev = float(np.abs(qs - qs.mean(0)).max())
    return dev < 0.0015, dev  # < ~0.1 deg of joint motion over 0.5 s


shots = []  # (msgs, q, T_be, dets)


def novelty(T_be, cam):
    """distance to the nearest saved view of this camera (5 cm or 0.2 rad = 1)"""
    own = [s for s in shots if s[3].get(cam) is not None]
    if not own:
        return 9.0
    return min(np.linalg.norm(T_be[:3, 3] - s[2][:3, 3]) / 0.05 + bc.rot_err(T_be[:3, :3] @ s[2][:3, :3].T) / 0.2
               for s in own)


def counts():
    return {n: sum(1 for s in shots if s[3].get(n) is not None) for n in cams}


def spread_txt():
    if len(shots) < 2:
        return ""
    rv = np.array([cv2.Rodrigues(s[2][:3, :3] @ shots[0][2][:3, :3].T)[0].ravel() for s in shots])
    rng = np.degrees(rv.max(0) - rv.min(0))
    return f"spread tilt x/y {rng[0]:.0f}/{rng[1]:.0f} deg, turn {rng[2]:.0f} deg"


def save():
    poses = []
    for i, (msgs, q, T, dets) in enumerate(shots):
        files, stamps = {}, {}
        for n, m in msgs.items():
            if dets.get(n) is None:  # no board, or a stale frame (dropout): never pair an old image with this q
                continue
            files[n] = f"img_{i:02d}_{n}.png"
            stamps[n] = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            cv2.imwrite(os.path.join(D, files[n]), cv2.cvtColor(gray(m)[1], cv2.COLOR_RGB2BGR))
        poses.append({"q": q.tolist(), "T_base_ee": T.tolist(), "setpoint": None, "imgs": files, "stamps": stamps})
    json.dump({"ee_profile": a.ee_profile, "tcp_z": pik.arm_tcp_z(arm), "T_flange_ee": pik.arm_T_flange_ee(arm).tolist(),
               "cams": list(cams), "cam_topics": TOPICS,
               "poses": poses, "driver": "guided_capture.py (hand-guided, gravity compensation)"},
              open(os.path.join(D, "poses.json"), "w"), indent=1)
    for n, c in cams.items():
        json.dump(c["info"], open(os.path.join(D, f"camera_info_{n}.json"), "w"), indent=1)


# ---------------------------------------------------------------- live window (both wrist images, corners, status)
WIN = bool(os.environ.get("DISPLAY")) and not os.environ.get("NO_WINDOW")


def show(imgs, corners, live, cnt, hint, good, ok_still, stale=(), focus_cam=None):
    tiles = []
    for n in cams:
        im = cv2.cvtColor(imgs[n], cv2.COLOR_RGB2BGR).copy()
        u = corners[n]
        if u is not None:
            cv2.drawChessboardCorners(im, (bc.COLS, bc.ROWS), u.reshape(-1, 1, 2).astype(np.float32), True)
        im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
        v = live[n]
        if n in stale:
            im = (im * 0.3).astype(np.uint8)
            cv2.putText(im, "NO SIGNAL (USB?)", (40, im.shape[0] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        txt = f"{n}: " + ("NO SIGNAL" if n in stale else f"board {v[0]:.2f} m, {v[1]:.0f} deg" if v else "no full board") \
            + f"   saved {cnt[n]}/{a.target}"
        cv2.rectangle(im, (0, 0), (im.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(im, txt, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0) if v else (0, 0, 255), 1, cv2.LINE_AA)
        if focus_cam is not None and n != focus_cam:
            im = (im * 0.45).astype(np.uint8)
        elif focus_cam is not None:
            cv2.rectangle(im, (0, 0), (im.shape[1] - 1, im.shape[0] - 1), (0, 255, 255), 6)
        tiles.append(im)
    view_ = np.hstack(tiles)
    bar = np.zeros((40, view_.shape[1], 3), np.uint8)
    bar[:] = (0, 140, 0) if good else (0, 0, 150)
    cv2.putText(bar, f"{hint}   [{'still' if ok_still else 'moving'}]   Enter/Space capture, u undo, c switch camera, q finish",
                (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow("boardguide: wrist cameras", np.vstack([view_, bar]))


# ---------------------------------------------------------------- wait for data
t_end = time.monotonic() + 25
while (st["q"] is None or any(c["msg"] is None or c["info"] is None for c in cams.values())) and time.monotonic() < t_end:
    time.sleep(0.1)
if st["q"] is None or any(c["msg"] is None or c["info"] is None for c in cams.values()):
    sys.exit(f"no /joint_states or camera data ({[n for n, c in cams.items() if c['msg'] is None]})")
print(__doc__.split("\n\n")[1] if "\n\n" in __doc__ else "", flush=True)
print("Move the arm by hand. Enter = capture, u = undo, c = switch camera, q = finish.\n", flush=True)

focus = {"cam": a.focus if a.focus in cams else list(cams)[0], "switched": bool(a.focus)}
print(f"aiming {focus['cam']} first ({a.target} captures); c switches camera", flush=True)
fd = sys.stdin.fileno()
old = termios.tcgetattr(fd)
tty.setcbreak(fd)
msg = ""
try:
    while True:
        q = st["q"].copy()
        pe, Re = arm.fk(q)
        T_be = bc.Tmat(Re, pe)
        frames = {n: c["msg"] for n, c in cams.items()}
        live, imgs, corners = {}, {}, {}
        now_ = time.monotonic()
        stale = {n for n, c in cams.items() if now_ - c["t"] > 1.0}  # no frame for 1 s: USB dropout / driver gone
        for n, m in frames.items():
            g, rgb = gray(m)
            u = None if n in stale else quick_detect(g)
            live[n] = view(n, u) if u is not None else None
            imgs[n], corners[n] = rgb, u
        ok_still, dev = still()
        cnt = counts()
        if cnt[focus["cam"]] >= a.target and not focus["switched"]:  # done with this camera: next one
            nxt = [n for n in cams if cnt[n] < a.target]
            if nxt:
                print(f"\n{focus['cam']} has {cnt[focus['cam']]} captures -> now {nxt[0]} (c switches back)", flush=True)
                focus["cam"] = nxt[0]
            focus["switched"] = True
        F = focus["cam"]
        nov = novelty(T_be, F)
        seen = [F] if live[F] is not None else []
        good_dist = [n for n in seen if 0.25 <= live[n][0] <= 0.8 and live[n][1] <= 60]
        good = bool(good_dist) and ok_still and nov >= 1.0
        parts = []
        for n in cams:
            v = live[n]
            parts.append(f"{n}: " + (f"board {v[0]:.2f} m {v[1]:.0f}deg" if v else "no full board"))
        hint = f"{F}: " + ("GOOD -> Enter" if good else
                "NO SIGNAL from this camera (USB?)" if F in stale else
                "whole board not in view" if not seen else
                "board too far / too oblique (want 0.25-0.8 m, <= 60 deg)" if not good_dist else
                "hold still" if not ok_still else "too close to a saved view: tilt / turn / move more")
        short = {n: ("NO SIGNAL" if n in stale else f"{v[0]:.2f}m {v[1]:.0f}d" if v else "-") for n, v in live.items()}
        line = (f"[{len(shots)}: " + " ".join(f"{n[-1]}:{cnt[n]}" for n in cams) + "] "
                + " ".join(f"c{n[-1]} {short[n]}" for n in cams) + f" | {hint}")
        sys.stdout.write("\r\033[K" + line[:110])
        sys.stdout.flush()
        if WIN:
            show(imgs, corners, live, cnt, hint, good, ok_still, stale, F)
            k = cv2.waitKey(30) & 0xFF
        else:
            k = 255
        r, _, _ = select.select([sys.stdin], [], [], 0.0 if WIN else 0.3)
        if r:
            ch = sys.stdin.read(1)
        elif k != 255:
            ch = {13: "\n", 10: "\n", 32: "\n"}.get(k, chr(k))
        else:
            continue
        if ch in ("q", "Q"):
            break
        if ch in ("c", "C"):
            names = list(cams)
            focus["cam"] = names[(names.index(focus["cam"]) + 1) % len(names)]
            focus["switched"] = True
            print(f"\nnow aiming {focus['cam']}", flush=True)
            continue
        if ch in ("u", "U"):
            if shots:
                shots.pop()
                print(f"\nundone: {len(shots)} captures left", flush=True)
            continue
        if ch in ("\n", "\r"):
            ok_still, dev = still()
            if not ok_still:
                print("\nnot captured: the arm is moving (hold still ~0.5 s)", flush=True)
                continue
            t_req = time.monotonic()
            live_cams = [n for n, c in cams.items() if t_req - c["t"] < 1.0]
            while time.monotonic() < t_req + 3 and not all(cams[n]["t"] > t_req + 0.05 for n in live_cams):
                time.sleep(0.02)
            msgs = {n: c["msg"] for n, c in cams.items()}
            fresh = {n for n, c in cams.items() if c["t"] > t_req + 0.05}
            qc = st["q"].copy()
            pe, Re = arm.fk(qc)
            Tc = bc.Tmat(Re, pe)
            dets = {n: (bc.detect(gray(m)[0]) if n in fresh else None) for n, m in msgs.items()}
            if dets.get(focus["cam"]) is None:
                print(f"\nnot captured: {focus['cam']} does not have the whole board (full detector)", flush=True)
                continue
            shots.append((msgs, qc, Tc, dets))
            save()
            cnt = counts()
            print(f"\ncaptured #{len(shots)}: board in {[n for n, u in dets.items() if u is not None]}; "
                  + ", ".join(f"{n} {cnt[n]}" for n in cams) + f"; {spread_txt()}"
                  + ("  -> enough per camera; more varied views still help, q to finish"
                     if all(v >= a.target for v in cnt.values()) else ""), flush=True)
finally:
    termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if WIN:
        cv2.destroyAllWindows()
save()
cnt = counts()
print(f"\nfinished: {len(shots)} captures ({', '.join(f'{n} {cnt[n]}' for n in cams)}) -> {D}", flush=True)
if all(v >= 5 for v in cnt.values()):
    print("RESULT DONE", flush=True)
else:
    print("fewer than 5 captures for a camera: the solve may fail for it", flush=True)
    print("RESULT DONE", flush=True)
rclpy.try_shutdown()
