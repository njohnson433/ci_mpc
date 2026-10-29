#!/bin/bash
# Overnight offline queue for the pushing CI-MPC (push_ci_offline.py; CPU only, no Isaac, no ROS).
# Phase 1: one lever at a time on the 16-scenario "mid" grid, ci_obs + ci_true (+ the line baseline).
# Phase 2: the full 405-scenario grid for line, base and the 2 best phase-1 configs (ci_obs score).
# Resumable (push_ci_offline.py skips finished cases). Slot (src-5a, 2026-10-29): cores 12-15, nice 10.
#   setsid nohup scripts/queue_push_ci.sh ~/ci_mpc_runs/push_ci > ~/ci_mpc_runs/push_ci.log 2>&1 < /dev/null &
OUT=${1:-~/ci_mpc_runs/push_ci}
CORES=${CORES:-12-15}
NSH=${NSH:-4}
HERE=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=$HERE/../ci_mpc_planner OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
BASE="--model eps=5e-4 skin=7.5e-4"
declare -A CFG=(
  [base]=""
  [eps1]="--model eps=1e-3 skin=2.25e-3"
  [eps2]="--model eps=2e-3 skin=5.9e-3"
  [nom0]="--set w_nom=0"
  [nom1]="--set w_nom=1"
  [gap0]="--set w_gap=0"
  [gap3]="--set w_gap=3"
  [rate01]="--set w_rate=0.1"
  [speed1]="--set w_speed=1"
  [lm6]="--set lm_iters=6"
  [H6]="--set H=6"
  [H15]="--set H=15"
  [th1]="--set w_th=1"
  [sp01]="--solve-period 0.1"
)

run_cfg() {  # name grid ctrls
  local name=$1 grid=$2 ctrls=$3 extra=${CFG[$1]}
  # a config's own --model replaces the base model
  local model=$BASE
  [[ "$extra" == --model* ]] && model=""
  echo "$(date +%H:%M) $name ($grid, $ctrls): $model $extra"
  for i in $(seq 0 $((NSH - 1))); do
    taskset -c "$CORES" nice -n 10 python3 "$HERE/push_ci_offline.py" --out "$OUT/$grid/$name.jsonl.part$i" \
      --grid "$grid" --ctrl "$ctrls" --shard "$i/$NSH" $model $extra > /dev/null 2> "$OUT/$grid/$name.err$i" &
  done
  wait
  cat "$OUT/$grid/$name.jsonl.part"* > "$OUT/$grid/$name.jsonl"
  grep -l -E "Traceback|Error" "$OUT/$grid/$name.err"* 2>/dev/null | sed 's/^/ERRORS in /'
}

mkdir -p "$OUT/mid" "$OUT/full"
echo "$(date +%H:%M) phase 1: ablation on mid"
CFG[line]=""
run_cfg line mid line
for name in base eps1 eps2 nom0 nom1 gap0 gap3 rate01 speed1 lm6 H6 H15 th1 sp01; do
  run_cfg "$name" mid ci_obs,ci_true
done
python3 "$HERE/push_ci_summary.py" "$OUT/mid" | tee "$OUT/mid_summary.txt"
BEST=$(python3 "$HERE/push_ci_summary.py" "$OUT/mid" --best 3 | tr ' ' '\n' | grep -v -x base | head -2)
echo "$(date +%H:%M) phase 2: full grid for line, base, $BEST"
run_cfg line full line
for name in base $BEST; do
  run_cfg "$name" full ci_obs,ci_true
done
python3 "$HERE/push_ci_summary.py" "$OUT/full" | tee "$OUT/full_summary.txt"
echo "$(date +%H:%M) DONE"
