#!/bin/bash
# Robot launch of the H1 test-stage winner for the pin (preset h1_pin_best = arm s 0.13 of batch h1t; source of truth
# scripts/real/presets/h1_pin_best.run_config.json, see scripts/real/robot_preset.py) in the full declutter loop
# (scan -> plan -> push -> ... until every pin is graspable, PIN_LOOP pushes at most). User 2026-12-15.
#
#   ROBOT:   scripts/real/h1_pin_best.sh --tool <tool_tip.yaml> [more runner args]
#            = mpc_free_space_session.sh pinpush --pin-hint auto + the preset (PIN_PRESET) + the loop settings
#              (robot_preset.py env) + the robot-only perception args below. Same rules as every pinpush session:
#              enabling device in hand, nothing else on the robot / FCI, no Isaac or heavy local jobs.
#   DRY RUN: scripts/real/h1_pin_best.sh --dry-run --tool <tool_tip.yaml> [--push <recorded push dir>]
#            no ROS, no robot, no motion: (1) the runner with the SAME argv dumps its effective planner cfg,
#            (2) robot_preset.py diff vs the sim run_config (exit 1 on any unexplained difference),
#            (3) preset_plan_check.py: the planner on a recorded robot state (default pinpush_1706 push_1).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PIN_PRESET=h1_pin_best
# ROS python needs the numpy-1 shim (CLAUDE.md; the ros_franka alias adds it): pinocchio fails under numpy 2
case ":${PYTHONPATH:-}:" in *ros_numpy1*) ;; *) [ -d ~/.local/ros_numpy1 ] && export PYTHONPATH=$HOME/.local/ros_numpy1${PYTHONPATH:+:$PYTHONPATH} ;; esac
eval "$(python3 "$HERE/robot_preset.py" env --preset "$PIN_PRESET")"
# robot-only perception args of the 12-03 sessions (pinpush_1706; no sim counterpart; robot_preset.ROBOT_ONLY reasons)
ROBOT_ARGS=(--pin-hint auto --gated-tracker on --tracker-hold 0.005 --neighbour-overlap 0.002
            --neighbour-contact continue --table-tilt-max 1.5 --flat-push on)

if [ "${1:-}" != --dry-run ]; then
  exec "$HERE/mpc_free_space_session.sh" pinpush "${ROBOT_ARGS[@]}" "$@"
fi
shift
PUSH=~/ci_mpc_runs/real/mpc_free/pinpush_1706/push_1
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --push) PUSH=$2; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
OUT=${DRY_OUT:-$HOME/ci_mpc_runs/real/preset_dryrun/h1_pin_best_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
D=$OUT
source "$HERE/pin_defaults.sh"                     # the session's PIN_DEFAULTS (+ --preset $PIN_PRESET)
TZ_=$(python3 -c "import json; print(json.load(open('$PUSH/summary.json'))['table_z'])")
# argv of a declutter-loop push (declutter_loop.sh: PIN_DEFAULTS --zed-fresh 15 ... <session args>), table height of
# the recorded run, then dump and exit before any ROS import
echo "=== (1) runner argv: ${PIN_DEFAULTS[*]} --zed-fresh 15 ${ROBOT_ARGS[*]} ${ARGS[*]} --table-z $TZ_"
python3 -u "$HERE/push_c3plus_real.py" --out "$OUT/push_dry" "${PIN_DEFAULTS[@]}" --zed-fresh 15 "${ROBOT_ARGS[@]}" \
  "${ARGS[@]}" --table-z "$TZ_" --dump-planner-cfg "$OUT/robot_planner_cfg.json" 2>&1 | tee "$OUT/dump.log"
echo "=== (2) robot preset vs sim run_config"
set +e
python3 "$HERE/robot_preset.py" diff --preset "$PIN_PRESET" --robot-dump "$OUT/robot_planner_cfg.json" | tee "$OUT/diff.txt"
DIFF_RC=${PIPESTATUS[0]}
echo "=== (3) planner on a recorded robot state ($PUSH)"
nice -n 10 python3 -u "$HERE/preset_plan_check.py" --dump "$OUT/robot_planner_cfg.json" --push "$PUSH" 2>&1 \
  | tee "$OUT/plan_check.txt"
PLAN_RC=${PIPESTATUS[0]}
echo "=== dry run: diff rc $DIFF_RC, plan check rc $PLAN_RC -> $OUT"
[ "$DIFF_RC" = 0 ] && [ "$PLAN_RC" = 0 ]
