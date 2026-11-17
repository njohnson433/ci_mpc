#!/bin/bash
# Live view of what the two wrist Geminis see (gemini_view.py): colour + depth, calibrated tool drawn in.
# Starts both Gemini drivers like `mpc_free_space_session.sh tool` (848x530 colour @ 30 + depth registered to colour,
# names by serial from wrist_gemini_handeye.yaml) unless the camera topics are already up (e.g. during a session: then
# it only opens the viewer). Ctrl-C / q stops the viewer and the drivers it started. No robot needed.
#   scripts/real/gemini_live.sh [--zed] [--tool path/to/tool_tip.yaml]
#   --zed: also start the static ZED (zed_publisher.py --rgb, 5 Hz) when no session runs (it publishes the ZED itself)
HERE=$(cd "$(dirname "$0")" && pwd)
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-61}
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
source /opt/ros/humble/setup.bash
source ~/franka_ros2_ws/install/setup.bash
source ~/orbbec_ws/install/local_setup.bash
[ -d ~/.local/ros_numpy1 ] && export PYTHONPATH=~/.local/ros_numpy1:$PYTHONPATH
LOG=~/ci_mpc_runs/real/gemini_live_$(date +%H%M%S); mkdir -p "$LOG"
WANT_ZED=0
if [ "$1" = "--zed" ]; then WANT_ZED=1; shift; fi
PIDS=""
cleanup() {
  for p in $PIDS; do kill -INT -- "-$p" 2>/dev/null; done
  sleep 1
  for p in $PIDS; do kill -KILL -- "-$p" 2>/dev/null; done
  echo "gemini_live: drivers stopped (logs $LOG)"
}
trap cleanup EXIT INT TERM
if timeout 3 ros2 topic list 2>/dev/null | grep -q "^/camera_1/color/image_raw"; then
  echo "gemini_live: camera topics already up (session running?): viewer only"
else
  python3 - "$HERE/../../ci_mpc_perception/config/wrist_gemini_handeye.yaml" > "$LOG/serials.txt" <<'PYEOF'
import sys, yaml
for c in yaml.safe_load(open(sys.argv[1]))["cameras"]:
    print(c["topic_name"], c["serial"])
PYEOF
  GEM_EXTRA=()                                    # same optional tuning as the session script
  [ -n "$GEMINI_PRESET" ] && GEM_EXTRA+=("device_preset:=$GEMINI_PRESET")
  [ "${GEMINI_FILTERS:-0}" = 1 ] && GEM_EXTRA+=("enable_temporal_filter:=true" "enable_spatial_filter:=true")
  while read -r NAME SER; do
    echo "gemini_live: starting $NAME (serial $SER) ${GEM_EXTRA[*]}, log $LOG/$NAME.log"
    setsid ros2 launch orbbec_camera gemini_301_series.launch.py camera_name:="$NAME" serial_number:="$SER" device_num:=2 \
      color_width:=848 color_height:=530 color_fps:=30 enable_depth:=true depth_fps:=30 depth_registration:=true \
      align_mode:=SW align_target_stream:=COLOR time_domain:=system enable_point_cloud:=false \
      enable_colored_point_cloud:=false "${GEM_EXTRA[@]}" > "$LOG/$NAME.log" 2>&1 &
    PIDS="$PIDS $!"
    sleep 2
  done < "$LOG/serials.txt"
fi
if [ "$WANT_ZED" = 1 ]; then
  if timeout 3 ros2 topic list 2>/dev/null | grep -q "^/zed/color/image_raw"; then
    echo "gemini_live: ZED already published (session running?)"
  else
    echo "gemini_live: starting the ZED publisher (RGB + depth, 5 Hz), log $LOG/zed.log"
    setsid sg zed -c "bash -c 'unset PYTHONPATH; source /opt/ros/humble/setup.bash && source $HOME/franka_ros2_ws/install/setup.bash \
      && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID RMW_IMPLEMENTATION=$RMW_IMPLEMENTATION \
      && exec python3 -u $HERE/zed_publisher.py --rgb --rate 5'" > "$LOG/zed.log" 2>&1 &
    PIDS="$PIDS $!"
  fi
fi
python3 -u "$HERE/gemini_view.py" "$@"
