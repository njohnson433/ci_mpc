#!/bin/bash
# WORKSTATION: rebuild ONLY cartesian_impedance_control for Euler inside the existing image (minutes, no image rebuild).
#   scripts/isaac/euler/build_ctrl.sh            -> $SCRATCH/isaac_ctrl/install/cartesian_impedance_control
# run_batch.sh CTRL_OVERLAY=1 bind-mounts that install over /opt/franka_ros2_ws/install/cartesian_impedance_control.
# Source: the local ../cartesian_impedance_control working tree (its current commit; check `git status` there first).
# No --symlink-install: the overlay holds real files (config yaml, plugin xml), independent of the image's src tree.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
HOST=${EULER_HOST:-euler}
SRC=$(cd "$HERE/../../../../cartesian_impedance_control" && pwd)
S=$(ssh "$HOST" 'echo $SCRATCH')
R=$S/isaac_ctrl
SIF=${SIF:-$S/isaac_build/isaac_euler.sif}
ssh "$HOST" "mkdir -p $R/src $R/logs"
rsync -az --delete --exclude .git --exclude build --exclude install --exclude log "$SRC/" "$HOST:$R/src/cartesian_impedance_control/"
echo "$(git -C "$SRC" rev-parse --short HEAD)$(git -C "$SRC" diff --quiet || echo +dirty)" | ssh "$HOST" "cat > $R/src/COMMIT"
ssh "$HOST" bash -s <<EOS
cat > $R/build.sbatch <<'EOJ'
#!/bin/bash
#SBATCH --job-name=isaac_ctrl_build
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --time=00:45:00
#SBATCH --output=$R/logs/build_%j.out
#SBATCH --exclude=eu-g3-062
set -euo pipefail
cd $R
rm -rf build install.new
apptainer exec --bind $S $SIF bash -c "source /opt/ros/humble/setup.bash && source /opt/franka_ros2_ws/install/setup.bash \
  && colcon build --base-paths src --build-base build --install-base install.new --packages-select cartesian_impedance_control \
  --event-handlers console_direct- --cmake-args -DCMAKE_BUILD_TYPE=Release"
test -f install.new/cartesian_impedance_control/lib/libcartesian_impedance_control.so
rm -rf install && mv install.new install
cp src/COMMIT install/COMMIT
echo "BUILD OK \$(cat install/COMMIT)"
EOJ
sbatch $R/build.sbatch
EOS
