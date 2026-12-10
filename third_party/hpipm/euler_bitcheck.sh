#!/bin/bash
# WORKSTATION: cross-CPU bit-identity check of the pinned HPIPM path on ONE Euler CPU node (AMD EPYC 9654, Zen 4, AVX-512:
# the most different CPU from the i9-13900K). One short CPU-only job (1 core, ~5 min). Compare its hashes with the local run:
#   PYTHONPATH=ci_mpc_planner python3 third_party/hpipm/bitcheck.py run <inputs.npz>
#   third_party/hpipm/euler_bitcheck.sh <inputs.npz>          (prints the job id; results in $SCRATCH/hpipm_bitcheck/out.txt)
# Uses the Euler venv ~/venvs/push_env (numpy 2.2.6 / scipy 1.15.3 / osqp 1.1.3 = the workstation's; scripts/rl/euler/setup_env.sh).
set -euo pipefail
HOST=${EULER_HOST:-euler}
INPUTS=${1:?inputs npz (bitcheck.py dump)}
CONSTRAINT=${CONSTRAINT:-EPYC_9654}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH')/hpipm_bitcheck
ssh "$HOST" "mkdir -p $S/code"
rsync -az --delete --exclude __pycache__ --include 'ci_mpc_planner/***' --include 'third_party/***' --exclude '*' "$ROOT/" "$HOST:$S/code/"
rsync -az "$INPUTS" "$HOST:$S/inputs.npz"
ssh "$HOST" bash -s <<EOS
cat > $S/job.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=hpipm_bitcheck
#SBATCH --constraint=$CONSTRAINT
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:20:00
#SBATCH --output=$S/out.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 XDG_CACHE_HOME=$S/cache
export PYTHONPATH=$S/code/ci_mpc_planner
PY=\$HOME/venvs/push_env/bin/python
grep -m1 "model name" /proc/cpuinfo; grep -o -m1 avx512f /proc/cpuinfo || echo "no avx512f"
\$PY $S/code/third_party/hpipm/bitcheck.py run $S/inputs.npz
OPENBLAS_CORETYPE=Haswell \$PY $S/code/third_party/hpipm/bitcheck.py run $S/inputs.npz
OPENBLAS_CORETYPE=Haswell NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR" \$PY $S/code/third_party/hpipm/bitcheck.py run $S/inputs.npz
EOJ
sbatch -p normal.4h $S/job.sbatch
EOS
