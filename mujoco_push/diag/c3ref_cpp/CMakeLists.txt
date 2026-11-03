# Reference C3+ driver: DAIRLab/c3 @5c08cb2 core compiled against a Drake binary release (no Bazel, no Gurobi).
#   git clone https://github.com/DAIRLab/c3.git && git -C c3 checkout 5c08cb2
#   curl -LO https://github.com/RobotLocomotion/drake/releases/download/v1.51.1/drake-1.51.1-jammy.tar.gz && tar xzf ...
#   cmake -S . -B build -DDRAKE_DIR=<.../drake> -DC3_SRC=<.../c3> && cmake --build build -j8
# Run (diag/c3ref.py): C3REF_BIN=build/c3ref C3REF_QP=<qp settings yaml> RUNFILES_DIR=<dir with
#   _main/core/configs/solver_options_default.yaml>. dairlib's sampling_c3_qp_settings.yaml has time_limit 0, which
#   this OSQP rejects (every QP then falls back to "x0, zero input"): set time_limit to e.g. 1e6.
cmake_minimum_required(VERSION 3.16)
project(c3ref CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(drake CONFIG REQUIRED PATHS ${DRAKE_DIR})
find_package(OpenMP REQUIRED)
# c3_miqp_no_gurobi.cc does not compile at 5c08cb2 (optional<double> -> int); MIQP is not needed for C3+
add_executable(c3ref c3ref.cc ${C3_SRC}/core/c3.cc ${C3_SRC}/core/c3_plus.cc ${C3_SRC}/core/c3_qp.cc
               ${C3_SRC}/core/lcs.cc)
target_include_directories(c3ref PRIVATE ${C3_SRC} ${C3_SRC}/core)
target_link_libraries(c3ref drake::drake OpenMP::OpenMP_CXX)
set_target_properties(c3ref PROPERTIES BUILD_RPATH ${DRAKE_DIR}/lib)
