#!/bin/bash
# Overnight executor ablation (2026-11-19): same planner + scenes, only the push executor and the push cap change.
#   exec_batch.sh OUT [JOBS]   scenes: 3 real robot scans x noise seeds 1-3 + random clusters seeds 1-9 (18)
#   configs: ideal / line / c3, each at PIN_LOOP 8 and 16
set -u
SIM=$(cd "$(dirname "$0")" && pwd)
OUT=${1:?out dir}; JOBS=${2:-6}
mkdir -p "$OUT"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
R=$HOME/ci_mpc_runs/real/mpc_free
jobs_list() {
  for ex in ideal line c3; do for cap in 8 16; do
    for sc in 1310 1321 1345; do for s in 1 2 3; do
      echo "$ex $cap $s $R/pinpush_$sc/scan_1/pinsee/pins.json real$sc"; done; done
    for s in 1 2 3 4 5 6 7 8 9; do echo "$ex $cap $s - rand"; done
  done; done
}
run_one() {
  ex=$1; cap=$2; s=$3; from=$4; nm=$5
  d=$OUT/${ex}_c${cap}_${nm}_s$s
  [ -f "$d.log" ] && grep -q TRUTH "$d.log" && return
  FROMARG=(); [ "$from" != "-" ] && FROMARG=(--from "$from")
  PIN_LOOP=$cap timeout 5400 bash "$SIM/declutter_e2e.sh" --seed "$s" "${FROMARG[@]}" --out "$d" -- --executor "$ex" > "$d.log" 2>&1
  echo "$(date +%H:%M) $(basename $d): $(grep TRUTH $d.log || echo 'NO TRUTH (rc '$?')')"
}
export -f run_one; export OUT SIM
jobs_list | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "BATCH DONE $(date +%H:%M)"
