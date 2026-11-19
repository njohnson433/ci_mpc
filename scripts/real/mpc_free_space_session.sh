#!/bin/bash
# Real FR3: first stage-1 MPC session in free space (no contact; ci_mpc/docs/REAL_ROBOT.md 5). Run it in your own
# terminal with the enabling device in hand; no questions, runs straight through, Ctrl-C stops everything.
#   1. franka_bringup franka.launch.py (franka_hardware, no controller: the arm does not move)
#   2. Franka's move_to_start controller drives the arm to the libfranka home pose in joint space (~0.4 rad/s)
#   3. activate cartesian_impedance_controller (config/real_robot_controllers.yaml): the arm holds its pose
#   4. mpc_free_space_real.py: starts ci_mpc_planner/mpc_node (config/mpc_real.yaml: v 0.1 m/s, a 0.5 m/s^2, small
#      box around home, Desk-profile EE frame) and runs the tests; stops it at the end or on any safety stop
#   5. on exit (also Ctrl-C): deactivate the controllers, stop the launch; reflexes and MPC command gaps from the log
#
# Usage: mpc_free_space_session.sh test | all | steps | rotate | circle   [args for mpc_free_space_real.py]
#   test    home + 10 s MPC hold (first run: frame check, solve times, command gaps)          ~1 min
#   all     hold, home, steps (+-5 cm in x / y / z and back), rotate (+-0.3 rad z, +-0.2 rad x), circle (r 4 cm)  ~4 min
#   steps | rotate | circle   hold + that test only
#   armid   no MPC: arm_id_real.py arm: known set-points (steps + sines, x y z rx ry rz) for the stage-B arm model ~5 min
#   approach  no MPC: arm_id_real.py approach: stage A smooth-approach descents in free air, false contact triggers ~3 min
#   touch   no MPC: arm_id_real.py touch: descend onto a flat surface 3-5 cm under the fingertips, live contact detection,
#           presses 0/1/2/3/0 N, back up (--reps N)
#   boardcal no MPC: full calibration with the 9x12 / 30 mm checkerboard flat on the table, in full view of the ZED
#           (board_calib.py): (1) wrist Geminis -> EE (hand-eye), (2) board -> base, (3) ZED -> base, one run.
#           The board is found automatically: wrist cameras look from home (+ tilts), three 3 cm moves measure each
#           camera's orientation, then ~24 poses are planned over the board (TCP <= 0.35 m from home, IK-checked
#           before moving; BOARD_XY=x,y skips the search and plans from that centre). Starts both Gemini drivers
#           (serials auto-detected or GEMINI_SERIALS=s1,s2) and zed_capture.py (HD2K, every 0.5 s); back home, 6 ZED
#           frames at HD720, robot off, solve. The hand-eye is saved to ci_mpc_perception/config/
#           wrist_gemini_handeye.yaml (by serial) if every rms <= 2.5 mm. Output: <run>/zed_static_camera.yaml,
#           board_calib.json, wrist_gemini_handeye.yaml                                                       ~6 min
#   boardguide  like boardcal, but YOU move the arm: it floats (gravity_compensation_example_controller) and
#           guided_capture.py tells you live when a view is good (whole board in a wrist camera, arm still, new view):
#           Enter = capture, u = undo, q = finish; then step out of the ZED's view; robot off; solve + save hand-eye
#   ringtest  no MPC, no cameras: hold-controller ring test (joint_calib_real.py --ring 8): 8 joint-space moves around
#           home (move_to_start), each followed by 3 s of cartesian_impedance_controller hold; prints how long until
#           the arm is still and the residual ringing. Compare controller variants: PARAMS=scripts/real/ring_variants/
#           v10_best.yaml    mpc_free_space_session.sh ringtest                                            ~1.5 min
#   zedcal  no MPC: (2)+(3) only, with the saved hand-eye + joint offsets (ci_mpc_perception/config/
#           wrist_gemini_handeye.yaml): board found from one view, AUTO_PER_CAM (8) views per camera, ZED (HD720) ->
#           base with kin_calib.py. Run it when the ZED moved: 3-4 runs, board moved between them, ZED untouched; pass
#           the earlier runs' dirs as ZEDCAL_WITH="dir1 dir2" for one fit over all placements with hold-out bias  ~4 min
#           Defaults (2026-11-16): the board is located by the ZED (last zedcal pose; ZED_POSE=..., ZEDCAL_LOCATE=0: off)
#           and the views avoid the finger tips (config/wrist_finger_masks.npz; PLAN_MASKS=none: off). Keep the board
#           within ~0.15 m of the robot's centre line (y), else too few masked views. ZEDCAL_REFIT=1 also re-fits the
#           wrist hand-eye + joint offsets on all placements and saves them if held-out cam-vs-cam <= 1.5 mm.
#   push    no MPC node: arm_id_real.py push: camera + gripper (closed before the push); look at the red cube from home,
#           push it --push-length along --push-dir with the stage-2 pushing MPC, look again (correction push);
#           --push-ctrl ci --ci-cores N: the pushing CI-MPC (solver process pinned to core N)
#   c3push  C3+ box pushing (Push Anything sampling + local C3+), camera-fed: zed_publisher.py (ZED HD720 NEURAL depth,
#           decimated 640x360) -> object_tracker (ZED only) -> push_c3plus_real.py; gripper closed (pusher = fingertips);
#           controller config controller_configs/real_robot_controllers_push.yaml (+ posture spring 20, as Isaac P20).
#           The runner refuses to start if the ZED does not see a flat table at base z ~0.01 (stale ZED pose: zedcal).
#           First:  c3push --mode perceive            (no motion: table + box track readout)
#                   c3push --mode hold                (start-up guard, pusher to the start pose above the box, lift)
#           then:   c3push --object box:0.10x0.10x0.06 --mass 0.05 --goal-rel 0.08,0.05,30   (base-frame dx,dy,dyaw deg)
#           results ~/ci_mpc_runs/real/mpc_free/c3push_<HHMM>/ (summary.json, traj.npz, rec.npy, perception.log)
#   tool    pin sorting session 1, no pushing (tool_session_real.py; both wrist Geminis with depth, ZED capture HD720,
#           gripper): steps in order, e.g.  tool grip tipcal zedtip pinscan
#             grip     gripper opens, you insert the screwdriver (shaft straight down), Enter, grasp 50 N
#             tipcal   wrist-camera tool calibration at home (axis, lateral offset, radius; length = lower bound)
#             zedtip   3 spots x 2 hand yaws in front of the ZED, tip 6 cm up, then raised 8 cm; solved after the session
#             pinscan  ZED pin detection, hand over the cluster (tip 5 cm up), wrist depth fit, ZED vs wrist per pin
#             pinsee   ZED coarse cluster -> 4 wrist scan poses, tool beside the cluster (tip 10 cm up) -> colour images;
#                      back home (arm holding): SAM 2 (GPU, nice 10) + CAD fit + fusion -> <run>/pinsee/pins.json
#           Check the plan first, no robot:  python3 scripts/real/tool_session_real.py zedtip pinscan --out /tmp/x --dry-run
#   pinpush C3+ push of ONE pin with the held screwdriver (gripper NOT commanded): pin_tracker (wrist colour) +
#           push_c3plus_real.py --object pin with the fake-tested defaults (10 cm/s, z_push 8 mm = tip ~5 mm, Q x100).
#           e.g. pinpush --tool <run>/tipcal/tool_tip.yaml --pin-hint 0.443,-0.022,171 --goal-rel 0.0,0.03,0
#           Any pin position: --pin-hint auto = the ZED finds the pins, the declutter planner picks pin + goal (or, with
#           --goal-rel, the most isolated pin); the arm goes 6 cm over it for the wrist tracker, then C3+ pushes.
#           A rough --pin-hint x,y is snapped to the nearest ZED pin (<= 4 cm).
#           Declutter loop (--pin-hint auto, no goal): before every push a wrist scan (tool pinsee) gives the pins;
#           grasps on the square head only; stops when all are graspable, a scan is not trusted, or PIN_LOOP pushes.
#   e.g. mpc_free_space_session.sh all --step 0.08 --path-speed 0.08
#        mpc_free_space_session.sh armid --axes x,z --freqs 0.5,2
#        mpc_free_space_session.sh armid --chirp-axes z   (+ a 2-6 Hz z chirp, 10 s; arm_model_fit.py scores it)
# Env: ROBOT_IP (192.168.1.200), ROS_DOMAIN_ID (61), GRIPPER=1 (load the Franka Hand gripper node), CAM_FPS (30;
#      10 if the camera is on USB 2: 1280x800 colour only at 10 fps there).
#      GEMINI_DEPTH=1 (c3push): both wrist Geminis, depth registered to colour (848x530 @ 30), for the tracker's wrist fusion
#      (push_c3plus_real.py --wrist-fusion); names by serial from wrist_gemini_handeye.yaml. GEMINI_CAMS=camera_1 = only those.
#      ZED_RGB=1 (c3push): the ZED publisher also sends its colour image (for push_c3plus_real.py --arrow).
# Results: ~/ci_mpc_runs/real/mpc_free/<preset>_<HHMM>/ (mpc_free_space.json, raw.npz, mpc_node.log), session logs next
# to them.
PRESET=$1; shift
case "$PRESET" in
  test) TESTS=hold ;;
  all) TESTS=hold,home,steps,rotate,circle ;;
  steps|rotate|circle) TESTS=hold,home,$PRESET ;;
  armid) DRIVER=arm ;;
  approach) DRIVER=approach ;;
  touch) DRIVER=touch ;;
  boardcal|zedcal|boardguide) DRIVER=handeye; CAMERA=2; ZED=1 ;;
  ringtest) DRIVER=ring; [ "${RING_LOAD:-0}" = 1 ] && { CAMERA=2; ZED=1; } ;;
  push) DRIVER=push; CAMERA=1; GRIPPER=1 ;;
  pinpush) DRIVER=c3push; GRIPPER=1; ZEDPUB=1; CAMERA=3      # pin sorting: C3+ pin push with the held screwdriver;
          PARAMS=${PARAMS:-$(cd "$(dirname "$0")" && pwd)/controller_configs/real_robot_controllers_push.yaml} ;;  # gripper untouched
  c3push) DRIVER=c3push; GRIPPER=1; ZEDPUB=1; case "${GEMINI_DEPTH:-0}" in 1|only) CAMERA=3 ;; esac
          PARAMS=${PARAMS:-$(cd "$(dirname "$0")" && pwd)/controller_configs/real_robot_controllers_push.yaml} ;;
  tool) DRIVER=tool; CAMERA=3; GRIPPER=1 ;;
  *) sed -n 2,20p "$0"; exit 1 ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
ROBOT_IP=${ROBOT_IP:-192.168.1.200}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-61}
PARAMS=${PARAMS:-~/franka_ros2_ws/src/cartesian_impedance_control/config/real_robot_controllers.yaml}  # friction_session.sh sets it
OUT=~/ci_mpc_runs/real/mpc_free; mkdir -p "$OUT"
LOG=$OUT/session_$(date +%Y%m%d_%H%M%S); mkdir -p "$LOG"
D=$OUT/${PRESET}_$(date +%H%M)

source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
[ -d ~/.local/ros_numpy1 ] && export PYTHONPATH=~/.local/ros_numpy1:$PYTHONPATH
# a stale ros2 CLI daemon on this domain (started with another environment) breaks `ros2 control` / `ros2 param`
# ("xmlrpc Fault: !rclpy.ok()", 2026-10-28): restart it with this environment
ros2 daemon stop > /dev/null 2>&1

ping -c 1 -W 1 "$ROBOT_IP" > /dev/null || { echo "robot $ROBOT_IP not reachable"; exit 1; }
[ "$(ulimit -r)" = 0 ] && echo "WARNING: no realtime priority (ulimit -r 0): the control loop runs at normal priority and the robot
  may stop with communication_constraints_violation. Log out and in again (realtime group), check: ulimit -r -> 99"
uptime | grep -q "load average: [0-3][.,]" || echo "WARNING: machine load $(uptime | sed 's/.*load average: //') (Isaac / MPC runs from other sessions?)"

LAUNCH_PID=
REC=
CAM_PID=
CAM2_PID=
VREC_PID=
ZED_PIDFILE=
cleanup() {
  trap - EXIT INT TERM
  [ -n "$ZED_PIDFILE" ] && [ -f "$ZED_PIDFILE" ] && kill -INT "$(cat "$ZED_PIDFILE")" 2>/dev/null
  [ -n "$CAM_PID" ] && kill -INT -- "-$CAM_PID" 2>/dev/null
  [ -n "$CAM2_PID" ] && kill -INT -- "-$CAM2_PID" 2>/dev/null
  [ -n "$REC" ] && kill -INT "$REC" 2>/dev/null && wait "$REC" 2>/dev/null && tail -1 "$LOG/state_recorder.log"
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "--- deactivating the controllers, stopping the launch"
    for c in cartesian_impedance_controller move_to_start_example_controller gravity_compensation_example_controller; do
      timeout 10 ros2 control set_controller_state $c inactive > /dev/null 2>&1
    done
    kill -INT -- "-$LAUNCH_PID" 2>/dev/null   # the launch's own process group (setsid)
    for _ in $(seq 20); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$LAUNCH_PID" 2>/dev/null
  fi
  grep -h "aborted by reflex" "$LOG/launch.log" 2>/dev/null | head -2 | sed 's/^/REFLEX: /'
  n=$(grep -c "no MPC command" "$LOG/launch.log" 2>/dev/null)
  [ "${n:-0}" -gt 0 ] && echo "controller: $n x 'no MPC command' (> 50 ms gap: held the pose; 1 at the end is normal)"
  # run replay (user 2026-11-19): the ZED video (MJPG while the robot runs: cheap) -> H.264 mp4 now that the robot is
  # stopped, then <run>/replay.html (run_replay.py: plan, C3 plan, commanded / measured path, tracked pin, video)
  if [ "$PRESET" = pinpush ] && [ -n "$D" ] && [ -d "$D" ]; then
    [ -n "$VREC_PID" ] && kill -INT "$VREC_PID" 2>/dev/null && { for _ in $(seq 20); do kill -0 "$VREC_PID" 2>/dev/null || break; sleep 0.5; done; }
    for _ in $(seq 20); do [ -f "$ZED_PIDFILE" ] && kill -0 "$(cat "$ZED_PIDFILE")" 2>/dev/null || break; sleep 0.5; done
    for AV in "$D"/zed_video.avi "$D"/cam_*.avi; do
      [ -s "$AV" ] || continue
      echo "--- converting $(basename "$AV") for the replay (nice 19)"
      if nice -n 19 ffmpeg -hide_banner -loglevel error -y -i "$AV" -c:v libx264 -preset veryfast -crf 26 -g 15 \
           -pix_fmt yuv420p -movflags +faststart -threads 2 "${AV%.avi}.mp4"; then
        rm -f "$AV"
      else
        echo "video conversion failed: $AV kept"
      fi
    done
    python3 "$HERE/run_replay.py" "$D" && echo "=== replay: file://$D/replay.html"
  fi
  echo "logs: $LOG"
}
# Ctrl-C / TERM: clean up AND exit (2026-11-18: 'trap cleanup INT' alone returned into the script, which went on
# starting camera_2 / error recovery / the home move after the cleanup; later Ctrl-Cs then hit 'timeout' children)
trap cleanup EXIT
trap 'cleanup; exit 130' INT TERM

echo "--- 1. franka_hardware on $ROBOT_IP (ROS_DOMAIN_ID $ROS_DOMAIN_ID), log $LOG/launch.log"
# CPU pinning (2026-11-16): with both wrist Geminis running, the robot's 1 kHz link degraded (success_rate min 0.99 in the
# hold runs c3push_1241 / 1244, 0.28 in c3push_1259 -> communication_constraints_violation reflex) at load ~2; without them
# success_rate stayed 1.000 in every run. The franka stack gets ROBOT_CPUS (28-31, next to the NIC IRQ on CPU 30), everything
# else this script starts (cameras, ZED, tracker, runner, recorder) OTHER_CPUS (0-23; USB IRQ is on 27). PIN=0 = off.
if [ "${PIN:-1}" = 1 ]; then
  taskset -cp "${OTHER_CPUS:-0-23}" $$ > /dev/null      # children inherit
  ROBOT_PIN="taskset -c ${ROBOT_CPUS:-28-31}"
else
  ROBOT_PIN=""
fi
setsid $ROBOT_PIN ros2 launch franka_bringup franka.launch.py robot_type:=fr3 robot_ip:="$ROBOT_IP" load_gripper:=$([ "${GRIPPER:-0}" = 1 ] && echo true || echo false) \
  joint_state_rate:=200 use_rviz:=false > "$LOG/launch.log" 2>&1 &
LAUNCH_PID=$!
for i in $(seq 60); do
  timeout 5 ros2 control list_controllers > "$LOG/controllers.txt" 2>&1 && grep -q joint_state_broadcaster "$LOG/controllers.txt" && break
  kill -0 "$LAUNCH_PID" 2>/dev/null || { echo "launch exited:"; grep -E "ERROR|rror" "$LOG/launch.log" | head; exit 1; }
  sleep 1
done
grep -q joint_state_broadcaster "$LOG/controllers.txt" || { echo "controller manager not up after 60 s"; exit 1; }

if [ "$CAMERA" = 2 ]; then  # both wrist Geminis: one driver each, by serial (device_num 2), 2 s apart
  source ~/orbbec_ws/install/local_setup.bash
  if [ -z "$GEMINI_SERIALS" ]; then
    timeout 15 ros2 run orbbec_camera list_devices_node > "$LOG/orbbec_devices.txt" 2>&1
    GEMINI_SERIALS=$(grep -o "serial: [A-Za-z0-9]*" "$LOG/orbbec_devices.txt" | awk '{print $2}' | sort -u | paste -sd,)
  fi
  IFS=, read -r SER1 SER2 <<< "$GEMINI_SERIALS"
  [ -n "$SER1" ] && [ -n "$SER2" ] || { echo "need 2 Gemini cameras, found '$GEMINI_SERIALS' (USB? $LOG/orbbec_devices.txt)"; exit 1; }
  echo "--- cameras: camera_1 = Gemini $SER1, camera_2 = Gemini $SER2 (logs $LOG/camera_{1,2}.log)"
  echo "camera_1 $SER1
camera_2 $SER2" > "$LOG/gemini_serials.txt"
  # GEMINI_CAMS=camera_1 here too (src-59, 2026-11-17: camera_2 stalled in zedcal_1358 / 1402 / 0918, each mid-run)
  if [ -n "$GEMINI_CAMS" ]; then
    grep -E "^($(echo "$GEMINI_CAMS" | tr ',' '|')) " "$LOG/gemini_serials.txt" > "$LOG/gemini_serials.sel"
    mv "$LOG/gemini_serials.sel" "$LOG/gemini_serials.txt"
    echo "--- GEMINI_CAMS: only $(cut -d' ' -f1 "$LOG/gemini_serials.txt" | paste -sd,)"
  fi
  if grep -q "^camera_1 " "$LOG/gemini_serials.txt"; then
    setsid ros2 launch orbbec_camera gemini_301_series.launch.py camera_name:=camera_1 serial_number:="$SER1" device_num:=2 \
      color_width:=1280 color_height:=800 color_fps:=${CAM_FPS:-15} enable_depth:=false enable_point_cloud:=false \
      > "$LOG/camera_1.log" 2>&1 &
    CAM_PID=$!
    sleep 2
  fi
  if grep -q "^camera_2 " "$LOG/gemini_serials.txt"; then
    setsid ros2 launch orbbec_camera gemini_301_series.launch.py camera_name:=camera_2 serial_number:="$SER2" device_num:=2 \
      color_width:=1280 color_height:=800 color_fps:=${CAM_FPS:-15} enable_depth:=false enable_point_cloud:=false \
      > "$LOG/camera_2.log" 2>&1 &
    CAM2_PID=$!
  fi
elif [ "$CAMERA" = 3 ]; then  # both wrist Geminis WITH depth registered to colour (tracker wrist fallback), names by serial
  source ~/orbbec_ws/install/local_setup.bash
  HE=$HERE/../../ci_mpc_perception/config/wrist_gemini_handeye.yaml
  python3 - "$HE" > "$LOG/gemini_serials.txt" <<'PYEOF'
import sys, yaml
for c in yaml.safe_load(open(sys.argv[1]))["cameras"]:
    print(c["topic_name"], c["serial"])
PYEOF
  # GEMINI_CAMS=camera_1 (comma list): start only these wrist Geminis (2026-11-16: camera_2 stalled mid-run in zedcal_1358
  # with no USB error, and its depth reads the cube 8-9 mm off although its hand-eye agrees with camera_1 / ZED to < 1 mm
  # -> test the link drops with camera_1 alone)
  if [ -n "$GEMINI_CAMS" ]; then
    grep -E "^($(echo "$GEMINI_CAMS" | tr ',' '|')) " "$LOG/gemini_serials.txt" > "$LOG/gemini_serials.sel"
    mv "$LOG/gemini_serials.sel" "$LOG/gemini_serials.txt"
  fi
  # depth REGISTERED to colour by the driver (factory calibration) at 848x530 @ 30 (smallest colour profile), host-clock
  # stamps. c3push_1241 (hold, depth-only + T_color_depth from depth_to_color, which reported ZERO translation): wrist fits
  # 27-34 mm off the ZED cube (the IR stereo origin is ~18 mm from the colour camera) and 60 % of frames dropped as
  # "no joint state at stamp" with time_domain global. A RELIABLE subscriber (the tracker) gets the full rate; ros2 topic
  # hz (best effort) under-reads it.
  echo "--- wrist Geminis, depth registered to colour (848x530 @ 30, system time): $(paste -sd' ' "$LOG/gemini_serials.txt")"
  # GEMINI_DEPTH=only: depth stream only (no colour, no registration; tracker depth_only + T_color_depth). With colour +
  # SW registration the robot link degraded to success_rate 0.19-0.28 and reflexed (c3push_1259 / 1301), CPU pinning did
  # not help (1301) -> test whether the colour streams (~27 MB/s USB each) / alignment are the cause
  if [ "${GEMINI_DEPTH}" = only ]; then
    GEM_STREAMS="enable_color:=false enable_depth:=true depth_fps:=30 depth_registration:=false"
  else
    GEM_STREAMS="color_width:=848 color_height:=530 color_fps:=30 enable_depth:=true depth_fps:=30 depth_registration:=true align_mode:=SW align_target_stream:=COLOR"
  fi
  # optional depth tuning (tool_1451 A/B, gemini_depth_ab.py): GEMINI_PRESET="High Accuracy" | "Close Range High
  # Accuracy" (default: the driver's Default), GEMINI_FILTERS=1 (temporal + spatial filters). Unset = as before.
  GEM_EXTRA=()
  [ -n "$GEMINI_PRESET" ] && GEM_EXTRA+=("device_preset:=$GEMINI_PRESET")
  [ "${GEMINI_FILTERS:-0}" = 1 ] && GEM_EXTRA+=("enable_temporal_filter:=true" "enable_spatial_filter:=true")
  [ ${#GEM_EXTRA[@]} -gt 0 ] && echo "--- wrist Gemini depth tuning: ${GEM_EXTRA[*]}"
  CAM_PIDS=""
  while read -r NAME SER; do
    setsid ros2 launch orbbec_camera gemini_301_series.launch.py camera_name:="$NAME" serial_number:="$SER" device_num:=2 \
      $GEM_STREAMS time_domain:=system enable_point_cloud:=false enable_colored_point_cloud:=false "${GEM_EXTRA[@]}" > "$LOG/$NAME.log" 2>&1 &
    CAM_PIDS="$CAM_PIDS $!"
    sleep 2
  done < "$LOG/gemini_serials.txt"
  CAM_PID=$(echo $CAM_PIDS | awk '{print $1}'); CAM2_PID=$(echo $CAM_PIDS | awk '{print $2}')
  # 2026-11-17 (tool_1458): a leftover camera driver held the devices, the new drivers hung at start-up (no frames) and
  # the look step hovered blind -> require frames from every started camera before any robot step
  # the message TYPE is required: without it `ros2 topic echo` exits at once (error) while the topic does not exist yet
  # (tool_1526: camera_2 was still starting, the check failed in 0.2 s and the cleanup killed both drivers mid-start)
  CAM_T0=$(date +%s)
  for NAME in $(cut -d' ' -f1 "$LOG/gemini_serials.txt"); do
    timeout 30 ros2 topic echo --once "/$NAME/depth/camera_info" sensor_msgs/msg/CameraInfo > /dev/null 2>&1 \
      || { echo "wrist camera $NAME: no camera_info after $(( $(date +%s) - CAM_T0 )) s (driver hung? another camera"
           echo "  driver still running? check: ps -eo pid,cmd | grep component_container) - stopping before any robot step"
           exit 1; }
  done
  echo "--- wrist Geminis streaming"
elif [ -n "$CAMERA" ]; then
  source ~/orbbec_ws/install/local_setup.bash
  echo "--- camera: orbbec_camera gemini_301_series (Gemini 305), log $LOG/camera.log"
  setsid ros2 launch orbbec_camera gemini_301_series.launch.py color_width:=1280 color_height:=800 color_fps:=${CAM_FPS:-30} \
    enable_depth:=false enable_point_cloud:=false > "$LOG/camera.log" 2>&1 &
  CAM_PID=$!
fi

# background recorder: robot_state (q, tau_J, tau_J_d, tau_ext, motor position, O_F_ext_hat_K) at 200 Hz -> robot_state.npz
python3 -u "$HERE/state_recorder.py" --out "$LOG/robot_state.npz" > "$LOG/state_recorder.log" 2>&1 &
REC=$!
echo "--- error recovery (clears a reflex from an earlier run; harmless otherwise)"
timeout 20 ros2 action send_goal /action_server/error_recovery franka_msgs/action/ErrorRecovery "{}" > "$LOG/recovery.txt" 2>&1 \
  || echo "error recovery did not answer (see $LOG/recovery.txt)"

echo "--- 2. move to home (joint space)"
cat > "$LOG/mts_home.yaml" <<EOF
move_to_start_example_controller:
  ros__parameters:
    robot_type: fr3
    k_gains: [600.0, 600.0, 600.0, 600.0, 250.0, 150.0, 50.0]
    d_gains: [30.0, 30.0, 30.0, 30.0, 10.0, 10.0, 5.0]
    start_joint_configuration: [0.0, -0.7854, 0.0, -2.3562, 0.0, 1.5708, 0.7854]
EOF
# the impedance controller is loaded inactive first; move_monitor.py switches to it the moment the move is done
# (move_to_start then commands zero torque and joint 2 sinks under the robot's own gravity compensation, 2026-10-28)
ros2 run controller_manager spawner cartesian_impedance_controller -c /controller_manager --param-file "$PARAMS" \
  --inactive >> "$LOG/spawner.log" 2>&1 || { echo "spawner (inactive) failed:"; tail -5 "$LOG/spawner.log"; exit 1; }
python3 -u "$HERE/move_monitor.py" --target 0.0,-0.7854,0.0,-2.3562,0.0,1.5708,0.7854 --tol 0.04 --out "$LOG/move_home.npz" \
  --switch-to cartesian_impedance_controller &
MON=$!
sleep 1
ros2 run controller_manager spawner move_to_start_example_controller -c /controller_manager \
  -t franka_example_controllers/MoveToStartExampleController --param-file "$LOG/mts_home.yaml" \
  >> "$LOG/spawner.log" 2>&1 || { echo "move_to_start spawner failed:"; tail -5 "$LOG/spawner.log"; kill -INT $MON; exit 1; }
wait $MON || { echo "move to home failed (move log $LOG/move_home.npz)"; exit 1; }
ros2 control unload_controller move_to_start_example_controller > /dev/null

echo "--- 3. cartesian_impedance_controller active: the arm holds its pose"
ros2 control list_controllers | grep -E "cartesian_impedance_controller.*active" > /dev/null \
  || { echo "cartesian_impedance_controller is not active"; exit 1; }

if [ "$PRESET" = push ] || [ "$PRESET" = c3push ]; then
  echo "--- closing the gripper (no object)"
  timeout 30 ros2 action send_goal /franka_gripper/move franka_msgs/action/Move "{width: 0.0, speed: 0.03}" \
    > "$LOG/gripper.txt" 2>&1 && grep -q SUCCEEDED "$LOG/gripper.txt" \
    || { echo "gripper close failed:"; tail -5 "$LOG/gripper.txt"; exit 1; }
fi
HANDEYE_CFG=$(cd "$HERE/../../ci_mpc_perception/config" && pwd)/wrist_gemini_handeye.yaml
if [ "$PRESET" = c3push ] || [ "$PRESET" = pinpush ]; then
  mkdir -p "$D"; cp "$PARAMS" "$D/params.yaml"
  ZED_PIDFILE=$D/zed.pid
  # sg is setgid: the loader drops LD_LIBRARY_PATH, so rclpy cannot find librcl_action.so unless ROS is sourced INSIDE the
  # sg shell (2026-11-16, first c3push runs). PYTHONPATH cleared first: the numpy-1 shim breaks the ZED SDK (numpy 2).
  echo "--- ZED depth publisher (HD720 NEURAL, 640x360) -> /zed/depth/image_raw, log $LOG/zed.log"
  sg zed -c "bash -c 'unset PYTHONPATH; source /opt/ros/humble/setup.bash && source $HOME/franka_ros2_ws/install/setup.bash \
    && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION \
    && exec python3 -u $HERE/zed_publisher.py --pidfile $ZED_PIDFILE $([ "${ZED_RGB:-0}" = 1 ] && echo --rgb) \
       $([ "$PRESET" = pinpush ] && echo --save-dir $D/zed --save-period 1.0) \
       $([ "$PRESET" = pinpush ] && [ "${ZED_VIDEO:-1}" = 1 ] && echo --video $D/zed_video.avi)'" > "$LOG/zed.log" 2>&1 &
  for _ in $(seq 30); do grep -q "frames" "$LOG/zed.log" 2>/dev/null && break; sleep 0.5; done
  grep -q "zed_publisher: ZED" "$LOG/zed.log" || { echo "ZED publisher did not start:"; tail -5 "$LOG/zed.log"; exit 1; }
  if [ "$PRESET" = pinpush ]; then   # HD720 stills for the runner's pin detection (--pin-hint auto / hint snapping)
    for _ in $(seq 80); do [ -f "$D/zed/zed_0001.png" ] && break; sleep 0.5; done
    [ -f "$D/zed/zed_0001.png" ] || { echo "no ZED still after 40 s:"; tail -5 "$LOG/zed.log"; exit 1; }
    cp "$HERE/../../ci_mpc_perception/config/push_cams_real.yaml" "$D/push_cams_real_at_capture.yaml"
    # wrist Gemini colour videos for the run replay (ros_video_recorder.py; CAM_VIDEO=0 = off)
    VCAMS=$(awk '{print $1}' "$LOG/gemini_serials.txt" 2>/dev/null | tr '\n' ' ')
    if [ "${CAM_VIDEO:-1}" = 1 ] && [ -n "$VCAMS" ]; then
      VT=$(for c in $VCAMS; do printf "/%s/color/image_raw," "$c"; done); VN=$(echo $VCAMS | tr ' ' ',')
      setsid nice -n 10 python3 -u "$HERE/ros_video_recorder.py" --topics "${VT%,}" --names "$VN" --out-dir "$D" \
        > "$LOG/video_rec.log" 2>&1 &
      VREC_PID=$!
      echo "--- recording the wrist Gemini colour ($VN) for the replay, log $LOG/video_rec.log"
    fi
  fi
  echo "--- 4. push_c3plus_real.py $* -> $D"
  PIN_DEFAULTS=()
  if [ "$PRESET" = pinpush ]; then
    # C3+ pin push defaults (fake robot V6, 2026-11-17: reached; see PROGRESS): the user adds --tool, --pin-hint, --goal-rel
    PIN_DEFAULTS=(--object pin --mass 0.0226 --tracker pin --gripper-max-width -1 --z-push 0.008 --z-floor 0.006
                  --table-guard 0.004 --mu-ee 0.2 --max-speed 0.10 --timeout 120 --max-force 8.0
                  --set cp.w_Q=8000.0 --set cp.w_Q_pos=5000.0 --set cp.repos_height=0.04 --set cp.progress_loops=48
                  --set cp.buffer_distance=0.015 --set cp.sample_clearance=0.012 --set cp.ang_tol=0.2
                  --zed-stills "$D/zed")
  fi
  if [ "$PRESET" = pinpush ] && echo " $* " | grep -q -- " --pin-hint auto " && ! echo " $* " | grep -qE -- " --goal(-rel)? "; then
    # declutter loop (2026-11-17, pinpush_1646: one push per run left the cluster unfinished): ZED detect -> declutter
    # plan -> look / track / C3+ push -> clear pose (home, out of the ZED view) -> again, until every pin is graspable
    # ("nothing to push"), an abort, or PIN_LOOP pushes. From the 2nd push on the ZED searches only around the pins.
    # 2026-11-18: before every push a wrist SCAN (tool_session_real.py pinsee: ZED coarse region -> 4 wrist poses with the
    # tool beside the cluster -> SAM + CAD fit + fusion, >= 2 wrist views per pin) gives the pins the planner uses
    # (pinpush_1042: the ZED-only detection lost 2 of 6 touching pins and stopped "all graspable" at 0 pushes).
    # PIN_SCAN=0: the old ZED-only detection. A scan that is not trusted stops the loop (never "done" on it).
    TOOL_ARG=$(echo " $* " | grep -oE -- " --tool [^ ]+" | awk '{print $2}')
    # Re-scan only when needed (user 2026-11-18): after a push that reached its goal with no possible contact with the other
    # pins (pin_update.py: swept pin footprint + low pusher >= 3 mm from every other pin), the pushed pin's tracked pose
    # replaces its old one and the next push plans on that list; any possible contact / miss / abort / stale track -> scan.
    # "Done" on a tracked list is always confirmed by a scan.
    # Run PLAN (user 2026-11-19, pin_plan.py, PIN_PLAN=0 = off): numbered pins, the whole push sequence planned on each
    # trusted list (scan); after a push the next step is re-checked on the updated (tracked) list and the rest is only
    # re-planned when that step is no longer valid. plan.png (scan / push dirs) and final_graspable.png show what the
    # planner believes; the last one is written whenever the loop ends.
    ROI_ARGS=(); FAILS=0; i=0; NEED_SCAN=1; NSCAN=0; PJ=""; PLAN=""; LAST_AFTER=""; PLAN_DONE=0
    PLAN_ARGS=(--tool-r "$(python3 -c "import yaml; print(yaml.safe_load(open('$(echo " $* " | grep -oE -- " --tool [^ ]+" | awk '{print $2}')'))['radius'])" 2>/dev/null || echo 0.0031)")
    pin_plan() {   # pins.json, out plan.json, title, extra args
      [ "${PIN_PLAN:-1}" = 1 ] || return 0
      python3 -u "$HERE/pin_plan.py" --pins "$1" --out "$2" --img "${2%.json}.png" --title "$3" --zed-dir "$D/zed" \
        ${PLAN:+--prev "$PLAN"} "${PLAN_ARGS[@]}" "${@:4}" 2>&1 | tee -i -a "$LOG/c3push.out"
      [ -f "$2" ] && PLAN="$2"
    }
    while [ $i -lt "${PIN_LOOP:-8}" ]; do
      SRC_ARGS=()
      if [ "${PIN_SCAN:-1}" = 1 ]; then
        if [ $NEED_SCAN = 1 ]; then
          NSCAN=$((NSCAN + 1))
          echo "=== declutter scan $NSCAN -> $D/scan_$NSCAN"
          python3 -u "$HERE/tool_session_real.py" pinsee --out "$D/scan_$NSCAN" --tool "$TOOL_ARG" --zed-dir "$D/zed" \
            --zed-fresh 15 2>&1 | tee -i -a "$LOG/scan.out"
          PJ="$D/scan_$NSCAN/pinsee/pins.json"
          if [ ! -f "$PJ" ] || ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$PJ')).get('ok') else 1)"; then
            echo "=== stopped: scan $NSCAN not trusted or failed (see $D/scan_$NSCAN/pinsee)"; break
          fi
          pin_plan "$PJ" "$D/scan_$NSCAN/plan.json" "$(basename "$D") scan $NSCAN" \
            $([ -n "$LAST_AFTER" ] && [ -f "$LAST_AFTER" ] && echo --ref-pins "$LAST_AFTER") \
            $([ "$PLAN_DONE" = 1 ] && echo --done); PLAN_DONE=0
        else
          echo "=== no rescan: planning on the tracked pin list $PJ"
        fi
        SRC_ARGS=(--pins-json "$PJ")
        [ "${PIN_PLAN:-1}" = 1 ] && [ -n "$PLAN" ] && SRC_ARGS+=(--push-plan "$PLAN")
      fi
      i=$((i + 1))
      echo "=== declutter push $i (${PIN_LOOP:-8} max) -> $D/push_$i"
      # no --clear-pose when the pins come from the wrist scan (it was for the ZED-only loop: the next ZED still had to
      # see the table); the next push starts from the lifted end pose, a scan goes home itself (user, pinpush_1254)
      CLR=(); [ "${PIN_SCAN:-1}" = 1 ] || CLR=(--clear-pose 0.31,0.0,0.30)
      python3 -u "$HERE/push_c3plus_real.py" --out "$D/push_$i" "${PIN_DEFAULTS[@]}" --zed-fresh 15 \
        "${CLR[@]}" "${ROI_ARGS[@]}" "${SRC_ARGS[@]}" "$@" 2>&1 | tee -i -a "$LOG/c3push.out"
      # the runner sometimes does not see /joint_states within 20 s at start (DDS discovery; pinpush_1321 push 3, 1313):
      # it exits before any motion -> retry the same push once
      if [ ! -f "$D/push_$i/summary.json" ] && tail -3 "$LOG/c3push.out" | grep -q "no /joint_states" && [ "${JS_RETRY:-0}" = 0 ]; then
        JS_RETRY=1; echo "=== push $i: no /joint_states at start (nothing moved) -> retrying once"; i=$((i - 1)); sleep 3; continue
      fi
      JS_RETRY=0
      RES=$(python3 - "$D/push_$i/summary.json" <<'PYEOF'
import json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    print("error none"); sys.exit()
if s.get("nothing_to_do"):
    print("done none" if s.get("n_graspable", 0) >= s.get("n_pins", 0) else
          f"stuck none {s.get('n_graspable')}/{s.get('n_pins')}"); sys.exit()
P = s.get("zed_pins") or []
roi = "none"
if P:
    xs, ys = [p[0] for p in P], [p[1] for p in P]
    roi = f"{max(0.30, min(xs) - 0.08):.3f},{min(0.70, max(xs) + 0.08):.3f},{max(-0.30, min(ys) - 0.08):.3f},{min(0.30, max(ys) + 0.08):.3f}"
r = s.get("results") or []
print(("aborted" if s.get("aborted") else "reached" if r and r[0].get("success") else "missed") + " " + roi)
PYEOF
)
      STATE=${RES%% *}; R=${RES#* }
      if [ "$STATE" = stuck ]; then            # no valid push although pins are blocked: confirm with a scan, then stop
        NG=${R#* }; R=none; i=$((i - 1))
        if [ "${PIN_SCAN:-1}" = 1 ] && [ $NEED_SCAN = 0 ]; then
          echo "=== planner: no valid push on the TRACKED list ($NG graspable) -> confirming with a scan"; NEED_SCAN=1; continue
        fi
        echo "=== DECLUTTER STOPPED: no valid push left, $NG pins graspable after $i pushes ($NSCAN scans)"; break
      fi
      [ "$STATE" != done ] && PLAN_DONE=1      # the plan's first step was executed (or tried): drop it at the next plan
      echo "=== push $i: $STATE"
      [ "$R" != none ] && ROI_ARGS=(--zed-roi "$R")
      if [ "$STATE" = done ]; then
        i=$((i - 1))                                       # no push happened
        if [ "${PIN_SCAN:-1}" = 1 ] && [ $NEED_SCAN = 0 ]; then
          echo "=== planner: all graspable on the TRACKED list -> confirming with a scan"; NEED_SCAN=1; continue
        fi
        echo "=== DECLUTTER DONE: every pin graspable after $i pushes ($NSCAN scans)"; break
      fi
      case "$STATE" in
        aborted|error) echo "=== stopped: push $i $STATE (see $D/push_$i)"; break ;;
        missed) FAILS=$((FAILS + 1)); [ $FAILS -ge 2 ] && { echo "=== stopped: 2 pushes missed their goal"; break; } ;;
        reached) FAILS=0 ;;
      esac
      NEED_SCAN=1
      if [ "${PIN_SCAN:-1}" = 1 ] && [ -n "$PJ" ]; then
        python3 -u "$HERE/pin_update.py" --pins "$PJ" --push "$D/push_$i" --out "$D/push_$i/pins_after.json" \
          2>&1 | tee -i -a "$LOG/c3push.out"
        PU_RC=${PIPESTATUS[0]}                   # read FIRST: any command in between resets PIPESTATUS (pinpush_1310)
        LAST_AFTER="$D/push_$i/pins_after.json"
        [ "$PU_RC" = 0 ] && { NEED_SCAN=0; PJ="$D/push_$i/pins_after.json";
          pin_plan "$PJ" "$D/push_$i/plan.json" "$(basename "$D") after push $i (tracked list)" --done; PLAN_DONE=0; }
      fi
    done
    if [ -n "$PJ" ] && [ -f "$PJ" ]; then
      python3 -u "$HERE/pin_plan.py" --render-only --pins "$PJ" ${PLAN:+--prev "$PLAN"} --out "$D/final_graspable.png" \
        --title "$(basename "$D") END: $(basename "$(dirname "$PJ")")/$(basename "$PJ")" --zed-dir "$D/zed" "${PLAN_ARGS[@]}" \
        && echo "=== what the planner believes at the end: $D/final_graspable.png"
    fi
    exit
  fi
  python3 -u "$HERE/push_c3plus_real.py" --out "$D" "${PIN_DEFAULTS[@]}" "$@" 2>&1 | tee -i "$LOG/c3push.out"
  exit
fi
if [ "$PRESET" = tool ]; then  # pin sorting session 1 (tool_session_real.py): grip / tipcal / zedtip / pinscan, no pushing
  mkdir -p "$D"; ZED_PIDFILE=$D/zed.pid
  # ZED: zed_publisher.py (RGB + NEURAL depth on ROS at 5 Hz for gemini_live.sh's viewer) that ALSO saves the same HD720
  # grey stills / zed_calib.json / frames.json as zed_capture.py did (zedtip / pinscan / look inputs unchanged)
  echo "--- ZED publisher (RGB + depth 5 Hz) + HD720 stills every 0.5 s -> $D/zed, log $LOG/zed.log"
  sg zed -c "bash -c 'unset PYTHONPATH; source /opt/ros/humble/setup.bash && source $HOME/franka_ros2_ws/install/setup.bash \
    && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION \
    && exec python3 -u $HERE/zed_publisher.py --rgb --rate 5 --save-dir $D/zed --pidfile $ZED_PIDFILE'" > "$LOG/zed.log" 2>&1 &
  for _ in $(seq 80); do [ -f "$D/zed/zed_0000.png" ] && break; sleep 0.5; done     # NEURAL depth init takes a while
  [ -f "$D/zed/zed_0000.png" ] || { echo "no ZED frame after 40 s:"; tail -5 "$LOG/zed.log"; exit 1; }
  cp "$HERE/../../ci_mpc_perception/config/push_cams_real.yaml" "$D/push_cams_real_at_capture.yaml"
  echo "--- 4. tool_session_real.py $* -> $D"
  python3 -u "$HERE/tool_session_real.py" "$@" --out "$D" 2>&1 | tee -i "$LOG/tool.out"
  kill -INT "$(cat "$ZED_PIDFILE")" 2>/dev/null
  for _ in $(seq 20); do [ -f "$D/zed/frames.json" ] && break; sleep 0.5; done
  ZED_PIDFILE=
  if echo " $* " | grep -qE " zedtip | zedcheck "; then
    cleanup   # robot off before the offline solve
    python3 -u "$HERE/tool_session_real.py" zedsolve --out "$D" 2>&1 | tee -i "$LOG/tool_zedsolve.out"
  fi
  if echo " $* " | grep -qE " pinsee " && [ -f "$D/pinsee/shots.json" ] && [ ! -f "$D/pinsee/pins.json" ]; then
    cleanup   # the inline solve did not finish (abort / Ctrl-C): redo it offline
    python3 -u "$HERE/tool_session_real.py" pinsee_solve --out "$D" 2>&1 | tee -i "$LOG/tool_pinsee.out"
  fi
  exit
fi
if [ "$PRESET" = ringtest ]; then
  echo "--- 4. ring test: joint_calib_real.py --ring 8 (controller params: $PARAMS) -> $D"
  mkdir -p "$D"; cp "$PARAMS" "$D/params.yaml"
  if [ "${RING_LOAD:-0}" = 1 ]; then  # same machine load as boardcal: both Geminis + ZED HD2K PNGs every 0.5 s
    ZED_PIDFILE=$D/zed.pid
    sg zed -c "env -u PYTHONPATH python3 -u $HERE/zed_capture.py --out $D/zed --pidfile $ZED_PIDFILE" > "$LOG/zed.log" 2>&1 &
    sleep 3
  fi
  PARAMS="$PARAMS" python3 -u "$HERE/joint_calib_real.py" --out "$D" --cam-topic "" --ring 8 "$@" 2>&1 | tee -i "$LOG/arm_id.out"
  exit
fi
if [ "$PRESET" = boardcal ] || [ "$PRESET" = zedcal ] || [ "$PRESET" = boardguide ]; then
  mkdir -p "$D"
  cp "$LOG/gemini_serials.txt" "$D/"
  if [ "$PRESET" = zedcal ]; then
    [ -f "$HANDEYE_CFG" ] || { echo "zedcal: no saved hand-eye $HANDEYE_CFG: run boardcal first"; exit 1; }
    # finger masks on by default (finger tips over a board corner lost 33/36 views, 2026-11-16); PLAN_MASKS=none: off
    PLAN_MASKS=${PLAN_MASKS:-$(dirname "$HANDEYE_CFG")/wrist_finger_masks.npz}
    [ "$PLAN_MASKS" = none ] && PLAN_MASKS=
    PLAN="auto:${AUTO_PER_CAM:-8}"
    # board located by the ZED with its last pose (ZED_POSE, default: the newest zedcal_*/zed_static_camera.yaml);
    # the board only needs to be roughly right (~cm), so a slightly moved ZED still works. Falls back to the auto search.
    ZED_POSE=${ZED_POSE:-$(ls -t "$OUT"/zedcal_*/zed_static_camera.yaml 2>/dev/null | head -1)}
    if [ -n "$ZED_POSE" ] && [ "${ZEDCAL_LOCATE:-1}" = 1 ]; then
      sg zed -c "env -u PYTHONPATH python3 -u $HERE/zed_capture.py --out $D/zed_find --resolution HD720 --count 4" \
        > "$LOG/zed_find.log" 2>&1
      XY=$(env -u PYTHONPATH python3 "$HERE/board_calib.py" --board-from-zed "$D/zed_find" --zed-pose "$ZED_POSE" \
        2>>"$LOG/zed_find.log") && PLAN="xy:$XY,${AUTO_PER_CAM:-8}" \
        || echo "--- ZED could not locate the board (log $LOG/zed_find.log): auto search from home"
      # a ZED moved far from its last pose puts the board off the table (zedcal_0902: z 0.167 m, wrist cams saw 1/36)
      BZ=$(grep -o "centre \[[^]]*\]" "$LOG/zed_find.log" | tail -1 | tr -d '[],' | awk '{print $4}')
      if [ -n "$BZ" ] && ! awk -v z="$BZ" 'BEGIN{exit !(z > -0.03 && z < 0.05)}'; then
        echo "--- board from the stale ZED pose is at z $BZ m (not on the table): ZED moved, auto search from home"
        PLAN="auto:${AUTO_PER_CAM:-8}"
      fi
      echo "--- board from the ZED ($ZED_POSE): $PLAN"
    fi
    PLAN_ARGS=(--plan "$PLAN" --handeye "$HANDEYE_CFG" --serials "$D/gemini_serials.txt")
    [ -n "$PLAN_MASKS" ] && PLAN_ARGS+=(--masks "$PLAN_MASKS")
    SOLVE_ARGS=(--fixed-handeye "$HANDEYE_CFG")
  elif [ -n "$BOARD_XY" ]; then  # BOARD_XY=x,y[,yaw_deg[,per_cam]] or zed[:per_cam]; PLAN_HANDEYE=<rough hand-eye>
    if [[ "$BOARD_XY" == zed* ]]; then  # locate the board with the ZED (ZED_POSE: its pose in base)
      PER=${BOARD_XY#zed}; PER=${PER#:}
      sg zed -c "env -u PYTHONPATH python3 -u $HERE/zed_capture.py --out $D/zed_find --count 4" > "$LOG/zed_find.log" 2>&1
      BOARD_XY=$(env -u PYTHONPATH python3 "$HERE/board_calib.py" --board-from-zed "$D/zed_find" \
        --zed-pose "${ZED_POSE:?set ZED_POSE=<zed_static_camera.yaml>}" 2>>"$LOG/zed_find.log") \
        || { echo "ZED could not locate the board:"; tail -3 "$LOG/zed_find.log"; exit 1; }
      tail -1 "$LOG/zed_find.log"
      [ -n "$PER" ] && BOARD_XY="$BOARD_XY,$PER"
      echo "--- board from the ZED: BOARD_XY=$BOARD_XY"
    fi
    PLAN_ARGS=(--plan "xy:$BOARD_XY" --serials "$D/gemini_serials.txt")
    [ -n "$PLAN_HANDEYE" ] && PLAN_ARGS+=(--handeye "$PLAN_HANDEYE")
    [ -n "$PLAN_MASKS" ] && PLAN_ARGS+=(--masks "$PLAN_MASKS")  # board_calib.py --make-masks (fingers in view)
    SOLVE_ARGS=(--save-handeye "$HANDEYE_CFG")
  else  # board found by the wrist cameras (look poses); AUTO_PER_CAM views per camera
    PLAN_ARGS=(--plan "auto:${AUTO_PER_CAM:-12}" --serials "$D/gemini_serials.txt")
    [ -n "$PLAN_HANDEYE" ] && PLAN_ARGS+=(--handeye "$PLAN_HANDEYE")
    [ -n "$PLAN_MASKS" ] && PLAN_ARGS+=(--masks "$PLAN_MASKS")
    SOLVE_ARGS=(--save-handeye "$HANDEYE_CFG")
  fi
  [ "$PRESET" = boardguide ] && SOLVE_ARGS=(--save-handeye "$HANDEYE_CFG")
  ZED_PIDFILE=$D/zed.pid
  # HD720 = the tracker's resolution and the full field of view (HD2K is a narrower crop: run 1738 lost the board;
  # HD2K and HD720 rectified frames differ by ~2.6 mrad, so calibrate at the resolution that is used). ZED_RES overrides.
  echo "--- ZED capture (${ZED_RES:-HD720}, every 0.5 s) -> $D/zed, log $LOG/zed.log"
  sg zed -c "env -u PYTHONPATH python3 -u $HERE/zed_capture.py --out $D/zed --resolution ${ZED_RES:-HD720} --pidfile $ZED_PIDFILE" > "$LOG/zed.log" 2>&1 &
  for _ in $(seq 20); do [ -f "$D/zed/zed_0000.png" ] && break; sleep 0.5; done
  [ -f "$D/zed/zed_0000.png" ] || { echo "no ZED frame after 10 s:"; tail -5 "$LOG/zed.log"; exit 1; }
  if [ "$PRESET" = boardguide ]; then
    echo "--- 4. free float: gravity_compensation_example_controller (hold the arm!)"
    timeout 15 ros2 control set_controller_state cartesian_impedance_controller inactive > /dev/null 2>&1
    ros2 run controller_manager spawner gravity_compensation_example_controller -c /controller_manager \
      >> "$LOG/spawner.log" 2>&1 || { echo "gravity compensation spawner failed:"; tail -5 "$LOG/spawner.log"; exit 1; }
    python3 -u "$HERE/guided_capture.py" --out "$D" --cam-topic /camera_1/color,/camera_2/color "$@" \
      2>&1 | tee -i "$LOG/arm_id.out"
    echo "--- step OUT of the ZED's view now: last ZED frames for 8 s"
    sleep 8
  else
  echo "--- 4. joint_calib_real.py ${PLAN_ARGS[*]} (joint-space moves, move_to_start) -> $D"
  python3 -u "$HERE/joint_calib_real.py" --out "$D" --cam-topic "$(awk '{printf "%s/%s/color", (NR>1?",":""), $1}' "$D/gemini_serials.txt")" \
    "${PLAN_ARGS[@]}" "$@" 2>&1 | tee -i "$LOG/arm_id.out"
  fi
  kill -INT "$(cat "$ZED_PIDFILE")" 2>/dev/null
  for _ in $(seq 20); do [ -f "$D/zed/frames.json" ] && break; sleep 0.5; done
  ZED_PIDFILE=
  grep -q "RESULT DONE" "$LOG/arm_id.out" || { echo "arm run did not finish: no solve"; exit 1; }
  echo "--- ZED at HD720 (the tracker's resolution), 6 frames"
  sg zed -c "env -u PYTHONPATH python3 -u $HERE/zed_capture.py --out $D/zed_hd720 --resolution HD720 --count 6" \
    >> "$LOG/zed.log" 2>&1
  cleanup  # robot off before the solve (~1 min)
  if [ "$PRESET" = zedcal ]; then  # saved hand-eye + joint offsets (kin_calib.py); earlier zedcal runs with the same
    # ZED: ZEDCAL_WITH="<dir> <dir> ..." -> one fit over all placements, each held out once
    echo "--- solve: kin_calib.py --calib (hand-eye + joint offsets) ${ZEDCAL_WITH} $D"
    if [ "${ZEDCAL_REFIT:-0}" = 1 ]; then  # also re-fit wrist hand-eye + joint offsets on all placements (>= 3 advised);
      # saved into $HANDEYE_CFG only if every held-out camera_1-vs-camera_2 rms <= 1.5 mm (git diff shows the change)
      echo "--- refit: kin_calib.py --init-handeye --save-calib (hand-eye + joint offsets) ${ZEDCAL_WITH} $D"
      PYTHONPATH=~/.local/ros_numpy1:$PYTHONPATH python3 -u "$HERE/kin_calib.py" $ZEDCAL_WITH "$D" \
        --init-handeye "$HANDEYE_CFG" --save-calib "$HANDEYE_CFG" --out "$D/kin_refit.json" 2>&1 \
        | grep -vE "^ZED:|board in" | tee "$LOG/kin_refit.out"
    fi
    PYTHONPATH=~/.local/ros_numpy1:$PYTHONPATH python3 -u "$HERE/kin_calib.py" $ZEDCAL_WITH "$D" --calib "$HANDEYE_CFG" \
      --out "$D/zed_static_camera.yaml" 2>&1 | grep -v "^ZED:" | tee "$LOG/kin_calib.out"
    exit
  fi
  echo "--- solve: board_calib.py $D/handeye"
  RUNS=("$D/handeye")
  # BOARD_SAME_AS=<earlier boardguide dir>: same board placement, merge (e.g. camera_1 there, camera_2 here)
  [ -n "$BOARD_SAME_AS" ] && RUNS=("$BOARD_SAME_AS/handeye" "$D/handeye") && SOLVE_ARGS+=(--same-board)
  env -u PYTHONPATH python3 -u "$HERE/board_calib.py" "${RUNS[@]}" --out "$D" "${SOLVE_ARGS[@]}" 2>&1 \
    | tee "$LOG/board_calib.out"
  exit
fi
if [ -n "$DRIVER" ]; then
  echo "--- 4. arm_id_real.py $DRIVER (set-points straight to the controller, no MPC) -> $D"
  python3 -u "$HERE/arm_id_real.py" "$DRIVER" --out "$D" "$@" 2>&1 | tee -i "$LOG/arm_id.out"
  exit
fi
echo "--- 4. MPC tests ($TESTS) -> $D"
python3 -u "$HERE/mpc_free_space_real.py" --tests "$TESTS" --out "$D" "$@" 2>&1 | tee -i "$LOG/mpc_free_space.out"  # tee -i: Ctrl-C must not cut the results output
