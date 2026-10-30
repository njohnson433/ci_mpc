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
#   handeye no MPC: arm_id_real.py handeye: also starts the Orbbec driver (~/orbbec_ws, Gemini 305 colour 1280x800,
#           no depth); 22 poses around home over the checkerboard, image + q each; then handeye_calib.py   ~3 min
#   push    no MPC node: arm_id_real.py push: camera + gripper (closed before the push); look at the red cube from home,
#           push it --push-length along --push-dir with the stage-2 pushing MPC, look again (correction push);
#           --push-ctrl ci --ci-cores N: the pushing CI-MPC (solver process pinned to core N)
#   e.g. mpc_free_space_session.sh all --step 0.08 --path-speed 0.08
#        mpc_free_space_session.sh armid --axes x,z --freqs 0.5,2
#        mpc_free_space_session.sh armid --chirp-axes z   (+ a 2-6 Hz z chirp, 10 s; arm_model_fit.py scores it)
# Env: ROBOT_IP (192.168.1.200), ROS_DOMAIN_ID (61), GRIPPER=1 (load the Franka Hand gripper node), CAM_FPS (30;
#      10 if the camera is on USB 2: 1280x800 colour only at 10 fps there).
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
  handeye) DRIVER=handeye; CAMERA=1 ;;
  push) DRIVER=push; CAMERA=1; GRIPPER=1 ;;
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
cleanup() {
  trap - EXIT INT TERM
  [ -n "$CAM_PID" ] && kill -INT -- "-$CAM_PID" 2>/dev/null
  [ -n "$REC" ] && kill -INT "$REC" 2>/dev/null && wait "$REC" 2>/dev/null && tail -1 "$LOG/state_recorder.log"
  if [ -n "$LAUNCH_PID" ] && kill -0 "$LAUNCH_PID" 2>/dev/null; then
    echo "--- deactivating the controllers, stopping the launch"
    for c in cartesian_impedance_controller move_to_start_example_controller; do
      timeout 10 ros2 control set_controller_state $c inactive > /dev/null 2>&1
    done
    kill -INT -- "-$LAUNCH_PID" 2>/dev/null   # the launch's own process group (setsid)
    for _ in $(seq 20); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.5; done
    kill -KILL -- "-$LAUNCH_PID" 2>/dev/null
  fi
  grep -h "aborted by reflex" "$LOG/launch.log" 2>/dev/null | head -2 | sed 's/^/REFLEX: /'
  n=$(grep -c "no MPC command" "$LOG/launch.log" 2>/dev/null)
  [ "${n:-0}" -gt 0 ] && echo "controller: $n x 'no MPC command' (> 50 ms gap: held the pose; 1 at the end is normal)"
  echo "logs: $LOG"
}
trap cleanup EXIT INT TERM

echo "--- 1. franka_hardware on $ROBOT_IP (ROS_DOMAIN_ID $ROS_DOMAIN_ID), log $LOG/launch.log"
setsid ros2 launch franka_bringup franka.launch.py robot_type:=fr3 robot_ip:="$ROBOT_IP" load_gripper:=$([ "${GRIPPER:-0}" = 1 ] && echo true || echo false) \
  joint_state_rate:=200 use_rviz:=false > "$LOG/launch.log" 2>&1 &
LAUNCH_PID=$!
for i in $(seq 60); do
  timeout 5 ros2 control list_controllers > "$LOG/controllers.txt" 2>&1 && grep -q joint_state_broadcaster "$LOG/controllers.txt" && break
  kill -0 "$LAUNCH_PID" 2>/dev/null || { echo "launch exited:"; grep -E "ERROR|rror" "$LOG/launch.log" | head; exit 1; }
  sleep 1
done
grep -q joint_state_broadcaster "$LOG/controllers.txt" || { echo "controller manager not up after 60 s"; exit 1; }

if [ -n "$CAMERA" ]; then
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
python3 -u "$HERE/move_monitor.py" --target 0.0,-0.7854,0.0,-2.3562,0.0,1.5708,0.7854 --out "$LOG/move_home.npz" \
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

if [ "$PRESET" = push ]; then
  echo "--- closing the gripper (no object)"
  timeout 30 ros2 action send_goal /franka_gripper/move franka_msgs/action/Move "{width: 0.0, speed: 0.03}" \
    > "$LOG/gripper.txt" 2>&1 && grep -q SUCCEEDED "$LOG/gripper.txt" \
    || { echo "gripper close failed:"; tail -5 "$LOG/gripper.txt"; exit 1; }
fi
if [ -n "$DRIVER" ]; then
  echo "--- 4. arm_id_real.py $DRIVER (set-points straight to the controller, no MPC) -> $D"
  python3 -u "$HERE/arm_id_real.py" "$DRIVER" --out "$D" "$@" 2>&1 | tee -i "$LOG/arm_id.out"
  exit
fi
echo "--- 4. MPC tests ($TESTS) -> $D"
python3 -u "$HERE/mpc_free_space_real.py" --tests "$TESTS" --out "$D" "$@" 2>&1 | tee -i "$LOG/mpc_free_space.out"  # tee -i: Ctrl-C must not cut the results output
