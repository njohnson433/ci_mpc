#!/bin/bash
# From the WORKSTATION: copy the push_env code + a job file to Euler and submit a Slurm array (one shard per task).
#   scripts/rl/euler/submit.sh JOBS.pkl NAME [NSHARDS=20] [CPUS=32] [TIME=04:00:00]
# Results: $SCRATCH/push_env/NAME/out on Euler; fetch.sh NAME copies them back and merges.
# Needs: ssh alias EULER_HOST (default "euler") with key login; setup_env.sh run once on Euler.
# GPUs (opt-in): GPUS=N per array task, GPU_TYPE (Euler names, e.g. nvidia_geforce_rtx_4090, nvidia_geforce_rtx_3090, nvidia_a100_80gb_pcie, nvidia_geforce_rtx_2080_ti; empty = any), GPU_MEM (e.g. 20g,
# min memory per GPU). push_env itself is CPU-only (C3+ / OSQP); GPUs are for GPU workloads run through this path.
set -euo pipefail
JOBS=$1; NAME=$2; NSHARDS=${3:-20}; CPUS=${4:-32}; TIME=${5:-04:00:00}
HOST=${EULER_HOST:-euler}
GPUS=${GPUS:-0}; GPU_TYPE=${GPU_TYPE:-}; GPU_MEM=${GPU_MEM:-}
GPU_LINES=""
if [ "$GPUS" -gt 0 ]; then
  GPU_LINES="#SBATCH --gpus=${GPU_TYPE:+$GPU_TYPE:}$GPUS"
  [ -n "$GPU_MEM" ] && GPU_LINES="$GPU_LINES
#SBATCH --gres=gpumem:$GPU_MEM"
fi
PY_MODULES=${PY_MODULES:-"stack/2024-06 python/3.11.6"}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
R=$(ssh "$HOST" 'echo $SCRATCH')/push_env
ssh "$HOST" "mkdir -p $R/code $R/$NAME/out $R/$NAME/logs"
# code bundle (~4 MB): planner, scripts, mujoco_push/*.py (c3plus / lcs / controller import shims) + diag helpers
rsync -az --delete --exclude __pycache__ --exclude '*.npz' --exclude '*.mp4' \
  --include 'ci_mpc_planner/***' --include 'scripts/***' \
  --include 'mujoco_push/' --include 'mujoco_push/*.py' --include 'mujoco_push/diag/' --include 'mujoco_push/diag/*.py' --exclude '*' \
  "$ROOT/" "$HOST:$R/code/"
rsync -az "$JOBS" "$HOST:$R/$NAME/jobs.pkl"
[ -f "$HOME/ci_mpc_runs/rl/push_scenes.json" ] && rsync -az "$HOME/ci_mpc_runs/rl/push_scenes.json" "$HOST:$R/push_scenes.json"
ssh "$HOST" bash -s <<EOS
cat > $R/$NAME/job.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=pe_$NAME
#SBATCH --array=0-$((NSHARDS - 1))
#SBATCH --cpus-per-task=$CPUS
#SBATCH --mem-per-cpu=500M
#SBATCH --time=$TIME
#SBATCH --output=$R/$NAME/logs/%a.out
$GPU_LINES
module load $PY_MODULES
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PUSH_SCENES=$R/push_scenes.json
\$HOME/venvs/push_env/bin/python $R/code/scripts/rl/push_env_dist.py run --jobs $R/$NAME/jobs.pkl --out $R/$NAME/out \
  --nshards $NSHARDS --shard \$SLURM_ARRAY_TASK_ID
EOJ
sbatch $R/$NAME/job.sbatch
EOS
