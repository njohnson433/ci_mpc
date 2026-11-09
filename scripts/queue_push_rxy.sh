#!/bin/bash
# 2026-11-09: after the clutter batch (WAIT_PID): router xy-mode (D+clutterRxy, 5 seeds), corner ground support on the
# shapes (D+Tc D+Lc D+boxc), then the perception batch.
HERE="$(cd "$(dirname "$0")" && pwd)"
B=~/ci_mpc_runs/isaac_c3plus
log() { echo "$(date '+%F %T') $*" >> ~/ci_mpc_runs/push_queue2.log; }
while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
log "push clutter Rxy"
mkdir -p $B/clutter_rxy
python3 "$HERE/isaac/c3plus_batch.py" --out $B/clutter_rxy --configs D+clutterRxy --parallel 3 > $B/clutter_rxy.out 2>&1
log "push shapes corner support (Tc Lc boxc)"
python3 "$HERE/isaac/c3plus_batch.py" --out $B/shapes --configs D+Tc D+Lc D+boxc --parallel 3 >> $B/shapes.out 2>&1
log "push obs"
mkdir -p $B/obs
python3 "$HERE/isaac/c3plus_batch.py" --out $B/obs --configs D+box D+obsL D+obsV D+obsN2 D+obsCAM D+obsN5 --parallel 3 \
  > $B/obs.out 2>&1
log "push queue done"
