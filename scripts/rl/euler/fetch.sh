#!/bin/bash
# From the WORKSTATION: copy a run's shard results back and merge them in job order.
#   scripts/rl/euler/fetch.sh NAME [LOCAL_DIR=~/ci_mpc_runs/rl/euler/NAME]
set -euo pipefail
NAME=$1; HOST=${EULER_HOST:-euler}; L=${2:-$HOME/ci_mpc_runs/rl/euler/$NAME}
R=$(ssh "$HOST" 'echo $SCRATCH')/push_env/$NAME
mkdir -p "$L"
rsync -az "$HOST:$R/jobs.pkl" "$HOST:$R/out" "$HOST:$R/logs" "$L/"
python3 "$(dirname "$0")/../push_env_dist.py" merge --jobs "$L/jobs.pkl" --out "$L/out"
