#!/usr/bin/env python3
"""Board-on-table calibration captures with JOINT-SPACE moves (Franka's move_to_start; mpc_free_space_session.sh
boardcal / zedcal). No Cartesian commands: the controller's EE frame (Desk profile) cannot make the arm jump.

Per pose: cartesian_impedance_controller off -> move_to_start to the joint target (0.2 x max joint speed) ->
move_monitor.py switches back to cartesian_impedance_controller the moment the move is done (it holds the pose it is
activated in; move_to_start alone lets joint 2 sink) -> 1 s settle -> a fresh frame from every wrist camera + q.
Joint targets: IK chained from home (plan_ik_check.py), checked before the first move: joint-limit margin >= 0.25 rad
and hand / cameras >= 15 cm above the table along the joint-linear moves.
  --plan FILE      absolute TCP set-points (board_calib.py --plan)
  --plan auto[:N]  find the board (look poses from home; 3 cm moves measure each camera's orientation, or the saved
                   --handeye), then plan N poses per camera over it
Saves <out>/handeye/img_NN_<cam>.png, poses.json (q, base-T-EE of --ee-profile, set-point), camera_info_<cam>.json,
<out>/plan.json; solve with board_calib.py <out>/handeye.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time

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
p.add_argument("--plan", default="auto:12")
p.add_argument("--handeye", default="", help="auto: saved hand-eye (by serial): board from one view")
p.add_argument("--serials", default="", help="file '<topic cam> <serial>' per line")
p.add_argument("--masks", default="", help="static_masks.npz (board_calib.py --make-masks): views where the board "
               "touches a finger / the bracket are not planned")
p.add_argument("--ee-profile", default=pik.DEFAULT_PROFILE)
p.add_argument("--urdf", default=pik.URDF)
p.add_argument("--hold", default="cartesian_impedance_controller", help="controller that holds between moves")
p.add_argument("--settle", type=float, default=1.0)
p.add_argument("--ring", type=int, default=0, help="hold ring test instead of captures: N joint-space moves around "
               "home (small offsets), each followed by --ring-hold s of the hold controller; writes <out>/ring.json")
p.add_argument("--ring-hold", type=float, default=3.0)
p.add_argument("--ring-targets", default="", help="ring test over these joint targets instead of the small offsets "
               "(a joint_calib.json: its q_targets, e.g. the boardcal poses)")
p.add_argument("--still", type=float, default=0.0005, help="[rad] capture only when every joint moved less than this "
               "over 0.5 s")
p.add_argument("--still-timeout", type=float, default=6.0, help="[s] after --settle")
p.add_argument("--tol", type=float, default=0.1, help="[rad] max joint error after a move (the capture uses the "
               "MEASURED q; move_to_start leaves joint 7 up to ~0.04 rad short: low gain vs wrist friction)")
a = p.parse_args()

arm = pik.Arm(a.urdf, a.ee_profile)
TCP_Z = pik.arm_tcp_z(arm)
P_HOME, R_HOME = arm.fk(pik.Q_HOME)
os.makedirs(os.path.join(a.out, "handeye"), exist_ok=True)

# ---------------------------------------------------------------- ROS: images + joint states (background spin)
rclpy.init()
node = Node("joint_calib_real")
TOPICS = [t for t in a.cam_topic.split(",") if t]
cams = {t.strip("/").split("/")[0]: {"msg": None, "t": None, "info": None} for t in TOPICS}
st = {"q": None, "t": None, "hist": [], "rec": None}


def sub(topic, c):
    def on_img(m):
        c["msg"], c["t"] = m, time.monotonic()

    def on_info(m):
        if c["info"] is None:
            c["info"] = {"width": m.width, "height": m.height, "K": list(m.k), "D": list(m.d),
                         "distortion_model": m.distortion_model, "frame_id": m.header.frame_id}
    c["subs"] = [node.create_subscription(Image, topic + "/image_raw", on_img, qos_profile_sensor_data),
                 node.create_subscription(CameraInfo, topic + "/camera_info", on_info, qos_profile_sensor_data)]


for t_, c_ in zip(TOPICS, cams.values()):
    sub(t_, c_)


def on_js(m):
    if all(n in m.name for n in [f"fr3_joint{i}" for i in range(1, 8)]):
        st["q"] = np.array([m.position[m.name.index(f"fr3_joint{i}")] for i in range(1, 8)])
        st["t"] = time.monotonic()
        st["hist"].append((st["t"], st["q"]))
        if st["rec"] is not None:
            st["rec"].append((st["t"], *st["q"]))
        while st["hist"] and st["hist"][0][0] < st["t"] - 1.0:
            st["hist"].pop(0)


node.create_subscription(JointState, "/joint_states", on_js, 50)
ex = SingleThreadedExecutor()
ex.add_node(node)
threading.Thread(target=ex.spin, daemon=True).start()
flags = {"sigint": False}
signal.signal(signal.SIGINT, lambda *_: flags.__setitem__("sigint", True))
shots, log = [], {"moves": [], "args": vars(a)}


def save():
    import cv2
    d = os.path.join(a.out, "handeye")
    poses = []
    for i, (msgs, q, T, sp) in enumerate(shots):
        files, stamps = {}, {}
        for n, m in msgs.items():
            files[n] = f"img_{i:02d}_{n}.png"
            stamps[n] = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
            img = img.reshape(m.height, m.width, 3)
            cv2.imwrite(os.path.join(d, files[n]), cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else img)
        poses.append({"q": q.tolist(), "T_base_ee": T.tolist(), "setpoint": sp, "imgs": files, "stamps": stamps})
    json.dump({"ee_profile": a.ee_profile, "tcp_z": TCP_Z, "T_flange_ee": pik.arm_T_flange_ee(arm).tolist(),
               "cams": list(cams), "cam_topics": TOPICS, "poses": poses,
               "driver": "joint_calib_real.py (move_to_start)"}, open(os.path.join(d, "poses.json"), "w"), indent=1)
    for n, c in cams.items():
        json.dump(c["info"], open(os.path.join(d, f"camera_info_{n}.json"), "w"), indent=1)
    json.dump(log, open(os.path.join(a.out, "joint_calib.json"), "w"), indent=1)
    print(f"handeye: {len(poses)} poses -> {d}", flush=True)


def abort(msg):
    print("ABORT: " + msg, flush=True)
    if shots:
        save()
    rclpy.try_shutdown()
    sys.exit(2)


def sh(cmd, timeout=30):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


# ---------------------------------------------------------------- joint moves
MTS = "move_to_start_example_controller"


def stop_mts():
    """Stop a running move_to_start now: switch to the hold controller (holds the pose it is activated in)."""
    rc, out = sh(["ros2", "control", "switch_controllers", "--deactivate", MTS, "--activate", a.hold, "--strict"], 15)
    if rc != 0:
        sh(["ros2", "control", "set_controller_state", MTS, "inactive"], 15)
    sh(["ros2", "control", "unload_controller", MTS], 15)


def move_to(q, name):
    if flags["sigint"]:
        abort("stopped by Ctrl-C")
    if st["q"] is not None and np.abs(q - st["q"]).max() < 0.005:
        return  # already there (the hold controller keeps it)
    rc, out = sh(["ros2", "control", "set_controller_state", a.hold, "inactive"], 15)
    if rc != 0:
        abort(f"{name}: could not deactivate {a.hold}: {out[-200:]}")
    yml = os.path.join(a.out, "mts.yaml")
    open(yml, "w").write(f"{MTS}:\n  ros__parameters:\n    robot_type: fr3\n"
                         "    k_gains: [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]\n"
                         "    d_gains: [30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0]\n"
                         f"    start_joint_configuration: [{', '.join(f'{v:.5f}' for v in q)}]\n")
    npz = os.path.join(a.out, "moves", f"{name}.npz")
    os.makedirs(os.path.dirname(npz), exist_ok=True)
    # --target=...: a leading minus sign would otherwise be parsed as an option (exit 2, 2026-11-13 pose_01)
    mon = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "move_monitor.py"),
                            "--target=" + ",".join(f"{v:.5f}" for v in q), "--out", npz, "--switch-to", a.hold,
                            "--timeout", "60", "--tol", str(a.tol)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.0)
    rc, out = sh(["ros2", "run", "controller_manager", "spawner", MTS, "-c", "/controller_manager", "-t",
                  "franka_example_controllers/MoveToStartExampleController", "--param-file", yml], 30)
    if rc != 0:
        mon.send_signal(signal.SIGINT)
        mon.wait(10)
        stop_mts()
        abort(f"{name}: move_to_start spawner failed: {out[-300:]}")
    try:
        mout, _ = mon.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        mon.kill()
        stop_mts()
        abort(f"{name}: move monitor hung")
    line = [ln for ln in mout.splitlines() if ln.startswith("move")]
    log["moves"].append({"name": name, "target": q.tolist(), "rc": mon.returncode, "monitor": line})
    if mon.returncode != 0:
        stop_mts()  # never leave move_to_start running (it would finish the move, then let joint 2 sink)
        abort(f"{name}: move failed (monitor exit {mon.returncode}): {' | '.join(line) or mout[-300:]}")
    sh(["ros2", "control", "unload_controller", MTS], 15)
    if any("modes" in ln and ("4" in ln.split("modes")[1] or "5" in ln.split("modes")[1]) for ln in line):
        abort(f"{name}: robot left Move mode during the move: {line}")
    print(f"{name}: {line[-1] if line else 'moved'}", flush=True)


def still_ptp():
    """max joint peak-to-peak over the last 0.5 s [rad] (the hold controller rings at ~2.5 / 3.3 Hz, 2026-11-13)"""
    h = [q for t, q in list(st["hist"]) if t > time.monotonic() - 0.5]
    return float(np.ptp(np.array(h), axis=0).max()) if len(h) > 20 else 9.0


def snap(name, sp):
    time.sleep(a.settle)
    t_end = time.monotonic() + a.still_timeout
    while still_ptp() > a.still and time.monotonic() < t_end:
        time.sleep(0.05)
    ptp = still_ptp()
    if ptp > a.still:
        print(f"{name}: arm still moving after {a.settle + a.still_timeout:.0f} s (joint p2p {ptp * 1000:.2f} mrad over"
              f" 0.5 s): captured anyway", flush=True)
    log.setdefault("still_mrad", {})[name] = ptp * 1000
    t_req = time.monotonic()

    def stale():
        return [n for n, c in cams.items() if not c["t"] or c["t"] <= t_req + 0.1]

    def wait_fresh(t_end):
        while time.monotonic() < t_end:
            if not stale() and st["t"] and st["t"] > t_req:
                return True
            time.sleep(0.02)
        return False

    if not wait_fresh(t_req + 4.0):
        # 2026-11-17: the "silent stalls" were frames lost between driver and this subscriber (the Orbbec SDK kept
        # streaming at 15 fps): re-create the stale cameras' subscriptions once and wait again before aborting
        # 2026-11-18: still happens with 64 MB socket buffers; recoveries took 4-11 s -> up to 3 re-subscribes, 30 s
        for attempt in range(3):
            bad = stale()
            print(f"{name}: no frame from {bad} for {time.monotonic() - t_req:.0f} s: re-subscribing ({attempt + 1}/3)",
                  flush=True)
            for t_, (n, c) in zip(TOPICS, cams.items()):
                if n in bad:
                    for s_ in c.get("subs", []):
                        node.destroy_subscription(s_)
                    sub(t_, c)
            if wait_fresh(time.monotonic() + 9.0):
                break
        else:
            abort(f"{name}: no fresh frame from {stale()} (also after 3 re-subscribes, {time.monotonic() - t_req:.0f} s)")
        print(f"{name}: frames back after re-subscribing ({time.monotonic() - t_req:.1f} s)", flush=True)
    q = st["q"].copy()
    pe, Re = arm.fk(q)
    T_be = bc.Tmat(Re, pe)
    msgs = {n: c["msg"] for n, c in cams.items()}
    return msgs, q, T_be


def gray(m):
    import cv2
    img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY if m.encoding == "rgb8" else cv2.COLOR_BGR2GRAY)


def goto_cart(p1, R1, name, cams_for_check):
    """IK from the measured q to a Cartesian set-point, safety-checked, joint move."""
    q0 = st["q"].copy()
    ok, qs = pik.check({"poses": [{"p": list(p1), "R": R1.tolist(), "for": name}], "table_z": 0.0}, arm=arm,
                       cams=cams_for_check, q0=q0, verbose=False)
    if not ok:
        abort(f"{name}: target fails the joint-limit / table-clearance check")
    move_to(qs[0], name)


# ---------------------------------------------------------------- start
if a.ring:
    cams.clear()
t_end = time.monotonic() + 25
while (st["q"] is None or any(c["msg"] is None or c["info"] is None for c in cams.values())) and time.monotonic() < t_end:
    time.sleep(0.1)
if st["q"] is None:
    abort("no /joint_states")
missing = [n for n, c in cams.items() if c["msg"] is None or c["info"] is None]
if missing:
    abort(f"no image / camera_info from {missing} ({a.cam_topic})")
far = np.abs(st["q"] - pik.Q_HOME).max()
print(f"start q {np.round(st['q'], 3).tolist()} ({far:.3f} rad from home); EE profile {os.path.basename(a.ee_profile)} "
      f"(TCP {TCP_Z * 1000:.1f} mm)", flush=True)
if far > 0.05:
    abort("start is not at home: run it from the session script (move_to_start home first)")
nom = bc.nominal_mount(T_flange_ee=pik.arm_T_flange_ee(arm))


def rot(rv):
    import cv2
    return cv2.Rodrigues(np.asarray(rv, float))[0]


def auto_plan(per_cam):
    import cv2
    KD = {n: (np.array(c["info"]["K"]).reshape(3, 3), np.array(c["info"]["D"], float)) for n, c in cams.items()}
    serials = dict(ln.split()[:2] for ln in open(a.serials) if ln.strip()) if a.serials else {}
    fixed = bc.load_handeye(a.handeye, serials) if a.handeye else {}
    if a.handeye:
        print(f"auto: saved hand-eye for {sorted(fixed)}", flush=True)
    LOOK = [(0, 0, 0, 0, 0, 0), (0, 0, 0, .3, 0, 0), (0, 0, 0, -.3, 0, 0), (0, 0, 0, 0, .3, 0), (0, 0, 0, 0, -.3, 0),
            (0, 0, 0, 0, 0, .6), (0, 0, 0, 0, 0, -.6), (.1, 0, -.05, 0, 0, 0), (.1, 0, -.05, 0, .3, 0)]
    seen = {}
    for k, d6 in enumerate(LOOK):
        p1, R1 = P_HOME + np.array(d6[:3]), rot(d6[3:]) @ R_HOME
        goto_cart(p1, R1, f"look_{k}", nom)
        msgs, q, T_be0 = snap(f"look_{k}", None)
        seen = {n: u for n, u in ((n, bc.detect(gray(m))) for n, m in msgs.items()) if u is not None}
        print(f"auto look {k} {list(d6)}: board seen by {sorted(seen) or 'no camera'}", flush=True)
        if seen:
            break
    if not seen:
        abort("auto: no wrist camera sees the whole board from the look poses")
    p_ref, R_ref = arm.fk(st["q"])
    T_ec = {}
    if all(n in fixed for n in seen):
        T_ec = {n: fixed[n] for n in seen}
    else:  # camera rotations from three 3 cm EE translations (the CAD image orientation is a guess)
        tc = {n: [bc.pnp(u, *KD[n])[2].ravel()] for n, u in seen.items()}
        Tb = {n: [T_be0] for n in seen}
        for j, dpos in enumerate(([0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03])):
            goto_cart(p_ref + np.array(dpos), R_ref, f"rotfind_{j}", nom)
            msgs, q, T_be = snap(f"rotfind_{j}", None)
            for n in seen:
                u = bc.detect(gray(msgs[n]))
                if u is not None:
                    tc[n].append(bc.pnp(u, *KD[n])[2].ravel())
                    Tb[n].append(T_be)
        for n in seen:
            if len(tc[n]) < 3:
                continue
            R_ec, fit = bc.cam_rotation_from_moves(Tb[n], tc[n])
            match = min(nom, key=lambda m: bc.rot_err(nom[m][:3, :3] @ R_ec.T))
            T_ec[n] = bc.Tmat(R_ec, nom[match][:3, 3])
            print(f"auto: {n} orientation from moves (fit {fit * 1000:.1f} mm): mount position {match}, "
                  f"{np.degrees(bc.rot_err(nom[match][:3, :3] @ R_ec.T)):.1f} deg from the CAD orientation", flush=True)
        if not T_ec:
            abort("auto: lost the board during the orientation moves")
    Ts = [bc.board_from_view(T_be0, T_ec[n], seen[n], *KD[n]) for n in T_ec]
    ctr = np.array([bc.tf(T, bc.BOARD_CENTRE[None])[0] for T in Ts])
    xy, z = ctr.mean(0)[:2], ctr.mean(0)[2]
    Rb = Ts[0][:3, :3]
    yaw = float(np.arctan2(Rb[1, 0], Rb[0, 0]))
    spread_ = float(np.linalg.norm(ctr - ctr.mean(0), axis=1).max()) if len(ctr) > 1 else 0.0
    print(f"auto: board centre ({xy[0]:.3f}, {xy[1]:.3f}, {z:.3f}) m, yaw {np.degrees(yaw):.0f} deg, |normal z| "
          f"{abs(Rb[2, 2]):.2f}" + (f", cameras agree within {spread_ * 1000:.0f} mm" if len(ctr) > 1 else ""), flush=True)
    if abs(z) > 0.08 or abs(Rb[2, 2]) < 0.9 or spread_ > 0.05:
        abort("auto: board estimate implausible (not flat near table height, or the cameras disagree > 5 cm)")
    plan_cams = dict(T_ec)
    used = [min(nom, key=lambda m: np.linalg.norm(nom[m][:3, 3] - T[:3, 3])) for T in T_ec.values()]
    for n in cams:
        if n not in plan_cams:
            plan_cams[n] = fixed.get(n, nom[[m for m in sorted(nom) if m not in used][0]])
    pl = bc.plan(xy, per_cam, cams=plan_cams, board_yaw=yaw, p_home=P_HOME, r_home=R_HOME,
                 masks=dict(np.load(a.masks)) if a.masks else None)
    pl["found"] = {"board_centre": ctr.mean(0).tolist(), "yaw": yaw, "T_ee_cam_est": {n: T.tolist() for n, T in T_ec.items()}}
    move_to(pik.Q_HOME, "auto_home")
    return pl, plan_cams


def ring_test(n):
    """Same excitation for every controller variant: joint-space moves between home and small offsets (alternating
    joints 1/3/5/7 and 2/4/6), then --ring-hold s of the hold controller, recorded. Metrics per hold: joint p2p in
    [1, hold] s, time until every joint's 0.5 s p2p < --still, dominant frequency."""
    offs = [np.r_[.15, 0, .15, 0, .2, 0, .3], np.r_[0, .12, 0, -.15, 0, .15, 0], np.r_[-.15, 0, -.15, 0, -.2, 0, -.3],
            np.r_[0, -.1, 0, .12, 0, -.12, 0]]
    out = []
    targets = [np.array(q) for q in json.load(open(a.ring_targets))["q_targets"]] if a.ring_targets else None
    if targets:
        n = min(n, len(targets)) if n > 0 else len(targets)
    for i in range(n):
        if targets:
            tgt = targets[i]
        else:
            tgt = pik.Q_HOME + offs[(i // 2) % len(offs)] * (1 if i % 2 == 0 else 0)  # odd moves: back home
        move_to(tgt, f"ring_{i:02d}")
        st["rec"] = []
        time.sleep(a.ring_hold)
        r = np.array(st["rec"])
        st["rec"] = None
        t, q = r[:, 0] - r[0, 0], r[:, 1:]
        late = t > 1.0
        p2p = np.ptp(q[late], axis=0) * 1000
        p2p_first = np.ptp(q[t <= 1.0], axis=0) * 1000  # the post-switch transient (boardcal: 2-17 mrad)
        t_still = next((tt for tt in np.arange(0.5, t[-1], 0.05)
                        if np.ptp(q[(t > tt - 0.5) & (t <= tt)], axis=0).max() < a.still), float("nan"))
        fs = 1 / np.median(np.diff(t))
        j = int(np.argmax(np.ptp(q, axis=0)))
        x = q[:, j] - q[:, j].mean()
        F = np.abs(np.fft.rfft(x * np.hanning(len(x)), n=8 * len(x)))
        fr = np.fft.rfftfreq(8 * len(x), 1 / fs)
        fd = float(fr[np.argmax(F * (fr > 0.8))])
        out.append({"move": i, "target": tgt.tolist(), "p2p_after_1s_mrad": p2p.round(3).tolist(),
                    "p2p_first_1s_mrad": p2p_first.round(3).tolist(),
                    "t_still_s": t_still, "f_dom_hz": fd, "dom_joint": j + 1, "t": t.tolist(), "q": q.tolist()})
        print(f"ring {i}: p2p first 1 s max {p2p_first.max():.2f} mrad (j{int(np.argmax(p2p_first)) + 1}), "
              f"after 1 s [mrad] {np.round(p2p, 2).tolist()}, still after {t_still:.2f} s, "
              f"{fd:.1f} Hz (j{j + 1})", flush=True)
    s_ = np.array([o["t_still_s"] for o in out])
    P = np.array([o["p2p_after_1s_mrad"] for o in out])
    P1 = np.array([max(o["p2p_first_1s_mrad"]) for o in out])
    summ = {"p2p_first_1s_max_median_mrad": float(np.median(P1)), "p2p_first_1s_max_max_mrad": float(P1.max()),
            "t_still_median_s": float(np.nanmedian(s_)), "t_still_max_s": float(np.nanmax(s_)),
            "never_still": int(np.isnan(s_).sum()), "p2p_after_1s_median_mrad": np.median(P, 0).round(3).tolist(),
            "p2p_after_1s_max_mrad": float(P.max())}
    json.dump({"summary": summ, "holds": out, "params": os.environ.get("PARAMS", "")},
              open(os.path.join(a.out, "ring.json"), "w"))
    print(f"RING SUMMARY: first-1-s transient (max joint p2p) median {summ['p2p_first_1s_max_median_mrad']:.2f} / "
          f"max {summ['p2p_first_1s_max_max_mrad']:.2f} mrad; still after median {summ['t_still_median_s']:.2f} s / max {summ['t_still_max_s']:.2f} s, "
          f"{summ['never_still']} never still; p2p after 1 s median [mrad] {summ['p2p_after_1s_median_mrad']}, "
          f"max {summ['p2p_after_1s_max_mrad']:.2f}", flush=True)


if a.ring:
    ring_test(a.ring)
    move_to(pik.Q_HOME, "ring_home")
    print("RESULT DONE", flush=True)
    rclpy.try_shutdown()
    sys.exit(0)
if a.plan.startswith("auto"):
    pl, plan_cams = auto_plan(int(a.plan.split(":")[1]) if ":" in a.plan else 12)
elif a.plan.startswith("xy:"):  # known board: xy:x,y[,yaw_deg[,per_cam]] (e.g. from an earlier board_calib.json)
    v = [float(t) for t in a.plan[3:].split(",")]
    serials = dict(ln.split()[:2] for ln in open(a.serials) if ln.strip()) if a.serials else {}
    plan_cams = dict(nom)
    if a.handeye:  # an earlier (even rough) hand-eye: better visibility prediction than the CAD
        plan_cams.update(bc.load_handeye(a.handeye, serials))
    # views only for the cameras actually subscribed (GEMINI_CAMS=camera_1: none for camera_2); the clearance check
    # below still uses every mounted camera
    view_cams = {k: v for k, v in plan_cams.items() if k in cams} if cams else plan_cams
    masks = dict(np.load(a.masks)) if a.masks else None
    pl = bc.plan(v[:2], int(v[3]) if len(v) > 3 else 12, cams=view_cams,
                 board_yaw=np.radians(v[2]) if len(v) > 2 else None, p_home=P_HOME, r_home=R_HOME, masks=masks)
    print(f"plan: board at ({v[0]:.3f}, {v[1]:.3f}), {len(pl['poses'])} set-points "
          f"({'saved hand-eye' if a.handeye else 'CAD mount'})", flush=True)
else:
    pl, plan_cams = json.load(open(a.plan)), nom
json.dump(pl, open(os.path.join(a.out, "plan.json"), "w"), indent=1)
ok, QS = pik.check(pl, arm=arm, cams=plan_cams, q0=st["q"].copy())
if not ok:
    abort("plan fails the joint-limit / table-clearance check (plan.json kept); robot not moved further")
log["q_targets"] = [q.tolist() for q in QS]
for i, (q, ps) in enumerate(zip(QS, pl["poses"])):
    move_to(q, f"pose_{i:02d}")
    msgs, qm, T_be = snap(f"pose_{i:02d}", ps)
    shots.append((msgs, qm, T_be, ps))
    pe = T_be[:3, 3]
    print(f"pose {i}/{len(QS) - 1} ({ps.get('for', '')}): TCP {np.round(pe, 3).tolist()}, "
          f"{np.linalg.norm(pe - np.array(ps['p'])) * 1000:.1f} mm from the set-point", flush=True)
save()
print("RESULT DONE", flush=True)
rclpy.try_shutdown()
