#!/bin/bash
# Offline end-to-end test of the pin declutter loop: the real declutter_loop.sh / pin_plan.py / pin_update.py with the
# robot + camera steps replaced by declutter_e2e.py (simulated pin world, real SamplingC3 + QSPin plant). No ROS.
#   declutter_e2e.sh [--seed N | --from <pins.json>] [--out DIR] [-- <extra runner args>]
#   PIN_LOOP=8 (default) as on the robot. Ends with the TRUE world state (graspable / collisions).
set -u
SIM=$(cd "$(dirname "$0")" && pwd)
HERE=$(cd "${E2E_REAL:-$SIM/../real}" && pwd)
SEED=0; FROM=""; OUT=""
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) SEED=$2; shift 2 ;;
    --from) FROM=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --) shift; break ;;
    *) break ;;
  esac
done
D=${OUT:-$HOME/ci_mpc_runs/declutter_e2e/run_$(date +%H%M%S)_s$SEED}
LOG=$D/logs; mkdir -p "$LOG"
export DECLUTTER_WORLD=$D/world.json
export PIN_SIGMA_MODEL=${PIN_SIGMA_MODEL:-$D/pin_sigma_model.json}   # sim learns its own error model, never the robot file
python3 "$SIM/declutter_e2e.py" init --world "$DECLUTTER_WORLD" --seed "$SEED" ${FROM:+--from-pins "$FROM"} | tee "$LOG/e2e.out"
TOOL=$(ls -d $HOME/ci_mpc_runs/real/mpc_free/tool_1305/tipcal/tool_tip.yaml 2>/dev/null || echo "")
PIN_DEFAULTS=()
SCAN_CMD=(python3 -u "$SIM/declutter_e2e.py")
PUSH_CMD=(python3 -u "$SIM/declutter_e2e.py" push)
source "$HERE/declutter_loop.sh"
declutter_loop --pin-hint auto --tool "$TOOL" --admm 8 --declutter-cost "$@" 2>&1 | tee -a "$LOG/e2e.out"
python3 "$SIM/declutter_e2e.py" report --world "$DECLUTTER_WORLD" | tee -a "$LOG/e2e.out"
echo "e2e run: $D"
