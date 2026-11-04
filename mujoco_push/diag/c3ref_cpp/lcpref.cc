// Batch LCP reference: Drake MobyLcpSolver::SolveLcpLemkeRegularized with the settings dairlib's CalcCost
// uses for the cost rollout (LCSSimulateConfig regularized = true, min_exp = -8, step_exp 1, max_exp 1,
// piv_tol = zero_tol = -1), i.e. what c3::LCS::Simulate does per step.
// Input:  int32 count, then per problem: int32 n, M (n x n, column-major f64), q (n f64).
// Output: per problem: int32 ok, z (n f64).
#include <fstream>
#include <iostream>

#include <Eigen/Dense>

#include "drake/solvers/moby_lcp_solver.h"

int main(int argc, char** argv) {
  if (argc < 3) { std::cerr << "usage: lcpref in.bin out.bin\n"; return 2; }
  std::ifstream f(argv[1], std::ios::binary);
  std::ofstream o(argv[2], std::ios::binary);
  int count;
  f.read(reinterpret_cast<char*>(&count), 4);
  drake::solvers::MobyLcpSolver lcp;
  for (int k = 0; k < count; ++k) {
    int n;
    f.read(reinterpret_cast<char*>(&n), 4);
    Eigen::MatrixXd M(n, n);
    Eigen::VectorXd q(n), z;
    f.read(reinterpret_cast<char*>(M.data()), 8 * n * n);
    f.read(reinterpret_cast<char*>(q.data()), 8 * n);
    int ok = lcp.SolveLcpLemkeRegularized(M, q, &z, -8, 1, 1, -1, -1) ? 1 : 0;
    if (z.size() != n) z = Eigen::VectorXd::Zero(n);
    o.write(reinterpret_cast<const char*>(&ok), 4);
    o.write(reinterpret_cast<const char*>(z.data()), 8 * n);
  }
  return 0;
}
