#!/bin/bash
# WORKSTATION: benchmark batched C3+ (torch vs fused Triton, P1b) on Euler GPUs.
#   scripts/rl/euler/c3gpu_bench.sh [GPU_TYPE ...]     default: nvidia_geforce_rtx_4090 nvidia_a100_80gb_pcie
# Needs (once): $SCRATCH/c3gpu_venv (python 3.11 venv: torch, numpy, scipy, osqp, pyyaml) and the regression set
# synced to $SCRATCH/c3gpu/regset (rsync ~/ci_mpc_runs/c3gpu/regset). Logs: $SCRATCH/c3gpu/logs/<gpu>.out
set -euo pipefail
HOST=${EULER_HOST:-euler}
TYPES=${*:-"nvidia_geforce_rtx_4090 nvidia_a100_80gb_pcie"}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH')/c3gpu
ssh "$HOST" "mkdir -p $S/code $S/logs"
rsync -az --delete --exclude __pycache__ --exclude '*.npz' --exclude '*.mp4' \
  --include 'ci_mpc_planner/***' --include 'scripts/***' \
  --include 'mujoco_push/' --include 'mujoco_push/*.py' --exclude '*' "$ROOT/" "$HOST:$S/code/"
for T in $TYPES; do
ssh "$HOST" bash -s <<EOS
cat > $S/bench_$T.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=c3gpu_$T
#SBATCH --gpus=$T:1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=6G
#SBATCH --time=01:00:00
#SBATCH --output=$S/logs/$T.out
module load stack/2024-06 python/3.11.6
export OMP_NUM_THREADS=4
. \$SCRATCH/c3gpu_venv/bin/activate
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd $S/code/scripts/rl
python c3_triton_check.py qp --reg $S/regset --max-solves 20 --max-batch 12000
for n in 3000 12000; do for be in torch triton; do
  echo "== p2 \$n solves backend \$be"
  python c3_batched_check.py p2 --reg $S/regset --max-solves \$n --it-warm 150 --it-final 300 --backend \$be 2>&1 | tail -1
done; done
EOJ
sbatch $S/bench_$T.sbatch
EOS
done
