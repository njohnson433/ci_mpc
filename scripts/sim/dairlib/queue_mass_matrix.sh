#!/usr/bin/env bash
# Closed-loop mass matrix in DAIRLab's exact Push-T sim (their image, their launch script, one stack at a time):
# sim mass x controller-model mass, plus scale_lcs off at the light / light cell.
# A robot session must not overlap (ci_mpc/CLAUDE.md): the queue waits while one runs and aborts the current sim run
# (kept under aborted/, repeated) when one starts. A run starts only after IDLE_S (default 600) robot-free seconds.
#   scripts/sim/dairlib/queue_mass_matrix.sh [out_dir] [duration_s] [run names...]
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HOME/ext/pa_runs/mass_matrix}"; DUR="${2:-900}"; shift 2 2>/dev/null || true
PY="$HOME/ext/pa_venv/bin/python"
IDLE_S="${IDLE_S:-600}"
mkdir -p "$OUT"
robot_busy() { ps -eo cmd | grep -Eq '[m]pc_free_space_session|[r]os2_control_node|[r]un_impedance_test'; }

# name | sim mass | model mass | scale_lcs ("" = theirs) | geom scale ("" = theirs; S3) | object ("" = t; pin) | extra run_pa_sim args
# RUNS_FILE=<file with one spec per line> replaces the default list below.
RUNS=(
  "light_true|0.0226|0.0226|"
  "light_nominal|0.0226|1.0|"
  "heavy_theirs|1.0|1.0|"
  "heavy_lightmodel|1.0|0.0226|"
  "light_true_noscale|0.0226|0.0226|0"
)
if [ -n "${RUNS_FILE:-}" ]; then mapfile -t RUNS < <(grep -v '^\s*#' "$RUNS_FILE" | grep -v '^\s*$'); fi
WANT=("$@")
for spec in "${RUNS[@]}"; do
  IFS='|' read -r name sm mm sl gs ob ex <<<"$spec"
  if [ ${#WANT[@]} -gt 0 ] && [[ ! " ${WANT[*]} " =~ " $name " ]]; then continue; fi
  attempt=0
  while true; do
    [ -f "$OUT/$name/summary.json" ] && [ ! -f "$OUT/$name/ABORTED_ROBOT" ] && break
    attempt=$((attempt + 1))
    # start only after the robot has been idle for IDLE_S in a row (sessions come in bursts a few minutes apart)
    idle=0
    while [ "$idle" -lt "$IDLE_S" ]; do
      if robot_busy; then idle=0; else idle=$((idle + 5)); fi
      sleep 5
    done
    if [ -d "$OUT/$name" ]; then mkdir -p "$OUT/aborted"; mv "$OUT/$name" "$OUT/aborted/${name}_$(date +%H%M%S)"; fi
    mkdir -p "$OUT/$name"
    echo "$(date +%T) START $name sim=$sm model=$mm scale_lcs=${sl:-theirs} geom=${gs:-1} object=${ob:-t} ${ex} attempt $attempt"
    "$PY" "$HERE/run_pa_sim.py" --docker --demo push_t --duration "$DUR" --lcmlog --out "$OUT/$name" \
      --sim-mass "$sm" --model-mass "$mm" ${sl:+--scale-lcs "$sl"} ${gs:+--geom-scale "$gs"} ${ob:+--object "$ob"} ${ex} >"$OUT/$name.out" 2>&1 &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
      if robot_busy; then
        echo "$(date +%T) robot session started: aborting $name"; touch "$OUT/$name/ABORTED_ROBOT"; kill -TERM "$pid"
        wait "$pid"; break
      fi
      sleep 2
    done
    wait "$pid" 2>/dev/null
    echo "$(date +%T) END $name: $(tail -1 "$OUT/$name.out")"
    sleep 5
  done
done
echo "$(date +%T) QUEUE DONE"
