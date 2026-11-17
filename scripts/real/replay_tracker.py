#!/usr/bin/env python3
"""Replay a recorded c3push bag through the real object_tracker node, offline, with the run's own tracker parameters plus
overrides - to compare perception changes on identical sensor data (no robot).

Usage (ROS sourced, robot idle - this runs the tracker like a live run):
  replay_tracker.py --bag ~/ci_mpc_runs/real/bags/push_rgb_101236 --run ~/ci_mpc_runs/real/mpc_free/c3push_1013 \
      --out /tmp/replay_base [-p wrist_stale:=0.5 -p wrist_gate_stale:=0.04] [--rate 0.5]
Writes <out>/perception_meas.jsonl, perception_dash.jsonl, perception.log, tracks.jsonl (/perception/tracks at receipt).
The bag must hold /zed/depth/image_raw + camera_info, the wrist depth topics, /joint_states. ROS_DOMAIN_ID 77 (isolated)."""
import argparse, json, os, signal, subprocess, sys, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--run", required=True, help="the c3push_<HHMM> dir of the recorded run (summary.json: its args)")
    ap.add_argument("--out", required=True)
    ap.add_argument("-p", dest="params", action="append", default=[], help="extra tracker param, e.g. wrist_stale:=0.5")
    ap.add_argument("--rate", type=float, default=0.5, help="bag play rate (< 1: the tracker keeps up)")
    ap.add_argument("--domain", default="77")
    ap.add_argument("--tracker", choices=("object", "cube"), default="object",
                    help="object = object_tracker with the run's parameters; cube = cube_tracker (colour)")
    ap.add_argument("--cams", default="zed,camera_1", help="cube_tracker cameras (those in the bag)")
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.run, "summary.json")))
    A, table_z = S["args"], S["table_z"]
    size = [float(v) for v in A["object"].split(":")[1].split("x")]
    H = size[2]
    reg = [float(v) for v in A["region"].split(",")]
    lo, hi = [reg[0] - 0.05, reg[2] - 0.05], [reg[1] + 0.05, reg[3] + 0.05]
    import yaml
    q_off = yaml.safe_load(open(A["joint_offsets"]))["joint_offsets_rad"] if A["joint_offsets"].lower() != "none" else [0.0] * 7
    os.makedirs(a.out, exist_ok=True)
    env = dict(os.environ, ROS_DOMAIN_ID=a.domain, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TRACK_HANDOVER="1")
    from ament_index_python.packages import get_package_prefix
    exe = os.path.join(get_package_prefix("ci_mpc_perception"), "lib", "ci_mpc_perception", "object_tracker")
    TCP_Z = 0.1034   # push_c3plus.TCP_Z
    P = ["config:=" + A["camera_config"], f"table_z:={table_z}", f"table_lo:={lo}", f"table_hi:={hi}", "joint_stamp:=header",
         f"cameras:=[{A['zed']}{(',' + A['wrist_cams']) if A['wrist_fusion'] else ''}]", f"anchor_cams:=[{A['zed']}]",
         "viz:=true", f"viz_log:={os.path.join(a.out, 'perception_dash.jsonl')}",
         f"object_top:=[{table_z + H - 0.015}, {table_z + H + 0.015}]", "roi_fit:=0.008",
         f"object_ext:=[{0.6 * min(size[:2])}, {1.5 * max(size[:2])}]", f"joint_offsets:={list(q_off)}",
         f"stride:={A['tracker_stride']}", f"urdf_path:={A['urdf']}",
         f"debug_log:={os.path.join(a.out, 'perception_meas.jsonl')}"]
    if A["wrist_fusion"]:
        P += [f"handeye:={A['joint_offsets']}", f"depth_only:={'true' if A['wrist_depth_only'] else 'false'}",
              f"wrist_gate:={A['wrist_gate']}", "stride_wrist:=4", "wrist_every:=3"]
    if A.get("arrow"):
        P += ["arrow:=true"]
    if A.get("contact_push"):
        P += ["contact_push:=true", f"contact_r:={A['ee_radius']}", f"pusher_z:={TCP_Z + A['pusher_offset']}"]
    P += a.params
    for f in ("perception_meas.jsonl", "perception_dash.jsonl"):
        if os.path.exists(os.path.join(a.out, f)):
            os.remove(os.path.join(a.out, f))
    if a.tracker == "cube":
        TCP_Z = 0.1034   # push_c3plus.TCP_Z
        P = ["config:=" + A["camera_config"], f"handeye:={A['joint_offsets']}", f"urdf_path:={A['urdf']}",
             f"cameras:=[{a.cams}]", f"table_z:={table_z}", f"region:=[{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}]",
             f"size:=[{size[0]}, {size[1]}, {size[2]}]", f"pusher_r:={A['ee_radius']}",
             f"pusher_z:={TCP_Z + A['pusher_offset']}", f"debug_log:={os.path.join(a.out, 'perception_meas.jsonl')}"]
        P += a.params
        args = [sys.executable, "-m", "ci_mpc_perception.cube_tracker", "--ros-args"] + sum([["-p", p] for p in P], [])
    else:
        args = [exe, "--ros-args"] + sum([["-p", p] for p in P], [])
    json.dump(dict(params=P, bag=a.bag, run=a.run, rate=a.rate), open(os.path.join(a.out, "replay.json"), "w"), indent=1)
    log = open(os.path.join(a.out, "perception.log"), "w")
    tr = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    time.sleep(3.0)
    # tracks recorder
    rec = subprocess.Popen([sys.executable, "-c", REC, os.path.join(a.out, "tracks.jsonl")], env=env, start_new_session=True)
    time.sleep(1.0)
    play = subprocess.run(["ros2", "bag", "play", a.bag, "--rate", str(a.rate), "--topics", "/zed/depth/image_raw",
                           "/zed/color/camera_info", "/zed/color/image_raw", "/camera_1/depth/image_raw",
                           "/camera_1/depth/camera_info", "/camera_1/color/camera_info", "/camera_1/color/image_raw", "/joint_states"],
                          env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    time.sleep(2.0)
    for p in (rec, tr):
        os.killpg(p.pid, signal.SIGINT)
    for p in (rec, tr):
        try:
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
    print(f"replay done (play rc {play.returncode}) -> {a.out}")


REC = r'''
import json, sys, rclpy
from nav_msgs.msg import Odometry
rclpy.init(); n = rclpy.create_node("replay_tracks_rec"); f = open(sys.argv[1], "w")
def cb(m):
    s = m.header.stamp.sec + 1e-9 * m.header.stamp.nanosec
    q = m.pose.pose.orientation
    f.write(json.dumps(dict(t=s, id=m.child_frame_id, x=m.pose.pose.position.x, y=m.pose.pose.position.y,
                            qz=q.z, qw=q.w, cam_age=m.twist.covariance[0])) + "\n")
n.create_subscription(Odometry, "/perception/tracks", cb, 100)
try:
    rclpy.spin(n)
except (KeyboardInterrupt, Exception):
    pass
f.close()
'''

if __name__ == "__main__":
    main()
