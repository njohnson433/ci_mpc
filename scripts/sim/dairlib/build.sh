#!/bin/bash
# Native build of DAIRLab dairlib push_anything_dev (9d988c8) sampling_c3 sim stack on Ubuntu 22.04.
# Deviations from their docker (ubuntu noble): no Gurobi/SNOPT (C3+ path does not use them),
# c3 @5c08cb2 + c3_no_gurobi.patch (MIQP stub compile fix only), via local override ~/ext/c3_pa.
set -eo pipefail
export PATH=$HOME/bin:$PATH
cd ~/ext/dairlib_pa
bazel build --define=WITH_GUROBI=OFF --override_module=c3=$HOME/ext/c3_pa \
  --jobs=24 "$@" \
  //examples/sampling_c3:franka_sim //examples/sampling_c3:franka_osc_controller \
  //examples/sampling_c3:franka_sampling_c3_controller //examples/sampling_c3:franka_visualizer \
  //examples/sampling_c3:franka_joint_osc_controller
