#!/bin/bash
# WORKSTATION: build the Isaac image on Euler (no sudo / docker needed here).
#   scripts/isaac/euler/build.sh            -> make_payload.sh, rsync to $SCRATCH/isaac_build, sbatch the build job
# Image: $SCRATCH/isaac_build/isaac_euler.sif (scratch is purged after ~2 weeks: rebuild or copy elsewhere).
# The job runs `apptainer build --fakeroot` on a compute node (local $TMPDIR for the build tree, eth_proxy for apt / pip).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${EULER_HOST:-euler}
PAY=${OUT:-$HOME/ci_mpc_runs/euler_isaac/payload}
[ "${SKIP_PAYLOAD:-0}" = 1 ] || OUT=$PAY "$HERE/make_payload.sh"
R=$(ssh "$HOST" 'echo $SCRATCH')/isaac_build
ssh "$HOST" "mkdir -p $R/logs"
rsync -az --delete "$PAY/" "$HOST:$R/payload/"
rsync -az "$HERE/isaac_euler.def" "$HOST:$R/"
ssh "$HOST" bash -s <<EOS
cat > $R/build.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=isaac_sif_build
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --tmp=150G
#SBATCH --time=06:00:00
#SBATCH --output=$R/logs/build_%j.out
set -euo pipefail
module load eth_proxy
export APPTAINER_TMPDIR=\$TMPDIR/apptainer_tmp APPTAINER_CACHEDIR=\$TMPDIR/apptainer_cache
mkdir -p \$APPTAINER_TMPDIR \$APPTAINER_CACHEDIR
cd $R
apptainer build --fakeroot --force \$TMPDIR/isaac_euler.sif isaac_euler.def
mv \$TMPDIR/isaac_euler.sif $R/isaac_euler.sif
ls -la $R/isaac_euler.sif
EOJ
sbatch $R/build.sbatch
EOS
