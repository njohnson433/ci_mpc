// Reference run of DAIRLab/c3 @5c08cb2 C3Plus on one problem read from a binary file
// (written by ci_mpc/mujoco_push/diag/c3ref.py). Column-major float64, int32 header.
#include <fstream>
#include <iostream>
#include <vector>

#include <Eigen/Dense>

#include "core/c3_plus.h"
#include "core/solver_options_io.h"
#include "drake/common/yaml/yaml_io.h"
#include "drake/solvers/osqp_solver.h"

using Eigen::MatrixXd;
using Eigen::VectorXd;

struct Reader {
  std::ifstream f;
  explicit Reader(const char* p) : f(p, std::ios::binary) {}
  int i() { int v; f.read(reinterpret_cast<char*>(&v), 4); return v; }
  double d() { double v; f.read(reinterpret_cast<char*>(&v), 8); return v; }
  MatrixXd m(int r, int c) { MatrixXd M(r, c); f.read(reinterpret_cast<char*>(M.data()), 8 * r * c); return M; }
  VectorXd v(int n) { VectorXd x(n); f.read(reinterpret_cast<char*>(x.data()), 8 * n); return x; }
};

int main(int argc, char** argv) {
  if (argc < 4) { std::cerr << "usage: c3ref in.bin out.bin qp_settings.yaml\n"; return 2; }
  Reader r(argv[1]);
  const int nx = r.i(), nu = r.i(), nl = r.i(), N = r.i();
  const double dt = r.d();
  MatrixXd A = r.m(nx, nx), B = r.m(nx, nu), D = r.m(nx, nl);
  VectorXd d = r.v(nx);
  MatrixXd E = r.m(nl, nx), F = r.m(nl, nl), H = r.m(nl, nu);
  VectorXd c = r.v(nl);
  const int nz = nx + 2 * nl + nu;
  std::vector<MatrixXd> Q, R, G, U;
  for (int k = 0; k <= N; ++k) Q.push_back(r.m(nx, nx));
  for (int k = 0; k < N; ++k) R.push_back(r.m(nu, nu));
  for (int k = 0; k < N; ++k) G.push_back(r.m(nz, nz));
  for (int k = 0; k < N; ++k) U.push_back(r.m(nz, nz));
  std::vector<VectorXd> xdes;
  for (int k = 0; k <= N; ++k) xdes.push_back(r.v(nx));
  VectorXd x0 = r.v(nx);

  c3::C3Options o;
  o.admm_iter = r.i();
  o.rho_scale = r.d();
  o.scale_lcs = r.i();
  o.end_on_qp_step = r.i();
  o.warm_start = r.i();
  o.penalize_input_change = static_cast<bool>(r.i());
  o.delta_option = r.i();
  o.final_augmented_cost_contact_scaling = r.d();
  const int nfi = r.i();
  std::vector<int> fi(nfi);
  for (int k = 0; k < nfi; ++k) fi[k] = r.i();
  o.final_augmented_cost_contact_indices = fi;
  o.num_threads = 1;
  o.gamma = 1.0;
  o.Q = Q[0]; o.R = R[0]; o.G = G[0]; o.U = U[0];

  c3::LCS lcs(A, B, D, d, E, F, H, c, N, dt);
  c3::C3::CostMatrices costs(Q, R, G, U);
  c3::C3Plus solver(lcs, costs, xdes, o);

  const int ncon = r.i();
  for (int k = 0; k < ncon; ++k) {
    const int type = r.i(), len = r.i();
    Eigen::RowVectorXd row = r.v(len).transpose();
    const double lb = r.d(), ub = r.d();
    solver.AddLinearConstraint(row, lb, ub, static_cast<c3::ConstraintVariable>(type));
  }
  auto so = drake::yaml::LoadYamlFile<c3::SolverOptionsFromYaml>(argv[3])
                .GetAsSolverOptions(drake::solvers::OsqpSolver::id());
  solver.SetSolverOptions(so);
  solver.Solve(x0);

  std::ofstream out(argv[2], std::ios::binary);
  auto wv = [&](const std::vector<VectorXd>& vs) {
    const int n = vs.size(), m = vs.empty() ? 0 : vs[0].size();
    out.write(reinterpret_cast<const char*>(&n), 4);
    out.write(reinterpret_cast<const char*>(&m), 4);
    for (const auto& v : vs) out.write(reinterpret_cast<const char*>(v.data()), 8 * m);
  };
  wv(solver.GetStateSolution());
  wv(solver.GetInputSolution());
  wv(solver.GetForceSolution());
  wv(solver.GetFullSolution());
  wv(solver.GetDualDeltaSolution());
  wv(solver.GetDualWSolution());
  return 0;
}
