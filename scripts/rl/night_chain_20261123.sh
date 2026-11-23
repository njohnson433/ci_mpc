#!/bin/bash
# 2026-11-23 night pipeline (src-f1): Isaac night1 -> robot-log replay calibration -> stack choice -> RL level 2.
# Every heavy step runs under guard.sh (SIGSTOP of its whole process group while franka.launch runs).
set -u
RL=~/ci_mpc_runs/rl; ISA=~/ci_mpc_runs/isaac_c3plus/night1; CI=~/franka_ros2_ws/src/ci_mpc
G=/home/njohnson/.claude/jobs/4881d0c6/tmp/guard.sh
log() { echo "[chain] $(date +%T) $*"; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

log "step 1: waiting for Isaac night1 to finish"
while true; do
  if [ -f $ISA/batch.log ] && grep -q "ALL DONE" $ISA/batch.log; then break; fi
  sleep 120
done
log "Isaac done: $(tail -1 $ISA/batch.log)"

log "step 2/3: robot-log replay calibration"
cd $CI/scripts/rl && $G nice -n 5 python3 robot_replay_calib.py --workers 14 --seeds 2 2>&1 | grep --line-buffered -v Warning

log "step 3: stack choice from night1"
STACK=$(python3 - <<'PY'
import re, glob, os
tot = {}
for c in ("PDGffa", "PDGexec", "PDGffaMulti"):
    g = n = 0
    for f in glob.glob(os.path.expanduser(f"~/ci_mpc_runs/isaac_c3plus/night1/{c}/s*/run.log")):
        m = [l for l in open(f) if l.startswith("SUMMARY isaac declutter")]
        if m:
            mm = re.search(r"-> (\d+)/(\d+) graspable", m[-1]); g += int(mm[1]); n += int(mm[2])
    tot[c] = (g, n)
import sys
print("exec" if tot.get("PDGexec", (0, 0))[0] >= tot.get("PDGffa", (0, 0))[0] else "lean")
print(tot, file=sys.stderr)
PY
)
log "stack: $STACK"

log "step 4: RL level 2 (learned decision rule), stack $STACK"
cd $CI/scripts/rl && $G nice -n 5 python3 cma_policy.py --out $RL/pol1_$STACK --stack $STACK \
  --recal $RL/robot_replay_calib.json --gens 30 --lam 12 --scenes 16 --workers 14 2>&1 | grep --line-buffered -v Warning
log "all done"
