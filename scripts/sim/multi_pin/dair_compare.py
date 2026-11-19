"""DAIRLab C3+ (pyc3, c3 @ 5c08cb2) on OUR exported problems (ci_mpc scripts/sim/multi_pin/export_case.py):
same LCS, x0, Q / R, targets, G / U weights, ADMM schedule, bounds. Prints the complementarity mismatch of the final
solution, the planned pin / neighbour motion, and our solver's numbers for the same problem."""
import os, sys
import numpy as np
from pyc3 import c3 as C

D_ = os.path.expanduser("~/ci_mpc_runs/multi_pin")
FINAL = "--no-final" not in sys.argv


def run(name, admm=None, rho=None):
    z = np.load(os.path.join(D_, f"case_{name}.npz"))
    N, nx, nl, nu = int(z["N"]), z["A"].shape[0], z["D"].shape[1], z["B"].shape[1]
    lcs = C.LCS(z["A"], z["B"], z["D"], z["d"], z["E"], z["F"], z["H"], z["c"], N, float(z["dt"]))
    nz = nx + 2 * nl + nu
    G = np.zeros(nz); G[nx:nx + nl] = z["g_lam"]; G[nx + nl + nu:] = z["g_eta"]
    U = np.zeros(nz); U[nx:nx + nl] = z["u_lam"]; U[nx + nl + nu:] = z["u_eta"]
    costs = C.CostMatrices([z["Q"]] * (N + 1), [z["R"]] * N, [np.diag(G)] * N, [np.diag(U)] * N)
    o = C.C3Options()
    o.admm_iter = int(admm or z["admm"]); o.rho_scale = float(rho or z["rho"])
    o.warm_start = False; o.penalize_input_change = False; o.end_on_qp_step = False; o.scale_lcs = True
    o.num_threads = 0; o.delta_option = 1; o.gamma = 1.0
    if FINAL and hasattr(o, "final_augmented_cost_contact_scaling"):
        o.final_augmented_cost_contact_scaling = float(z["final_scaling"])
        o.final_augmented_cost_contact_indices = [int(i) for i in z["final_idx"]]
    c3 = C.C3Plus(lcs, costs, [z["xg"]] * (N + 1), o)
    c3.AddLinearConstraint(np.eye(nu), np.array([-z["u_xy"], -z["u_xy"], -z["u_z"]]),
                           np.array([z["u_xy"], z["u_xy"], z["u_z"]]), C.ConstraintVariable.INPUT)
    S = np.zeros((9, nx)); S[0:3, 10:13] = np.eye(3); S[3:6, 0:3] = np.eye(3); S[6:9, 7:10] = np.eye(3)
    lo = np.r_[[-z["v_ee"]] * 3, z["ws_lo"], z["ws_lo"]]; hi = np.r_[[z["v_ee"]] * 3, z["ws_hi"], z["ws_hi"]]
    c3.AddLinearConstraint(S, lo, hi, C.ConstraintVariable.STATE)
    c3.Solve(z["x0"])
    X = np.array(c3.GetStateSolution()); LAM = np.array(c3.GetForceSolution()); UU = np.array(c3.GetInputSolution())
    Z = np.array(c3.GetFullSolution()); DL = np.array(c3.GetDualDeltaSolution())
    viol = float(np.abs(Z[:, nx:] - DL[:, nx:]).max()) if DL.shape == Z.shape else float("nan")
    eta = np.array([z["E"] @ X[k] + z["F"] @ LAM[k] + z["H"] @ UU[k] + z["c"] for k in range(N)])
    comp = float(np.abs(LAM * eta).max())
    d = z["xg"][7:9] - z["x0"][7:9]; d = d / max(np.linalg.norm(d), 1e-9)
    Xe = X if len(X) == N + 1 else np.vstack([X, X[-1]])
    pin = 1e3 * (Xe[-1, 7:9] - Xe[0, 7:9]) @ d
    msg = f"DAIR {name:6s} admm {o.admm_iter} rho {o.rho_scale}: z-delta mismatch {viol:8.2f}, max |lam*eta| {comp:.2e}, pin toward goal {pin:5.1f} mm"
    if nx > 19:
        msg += f", neighbour {1e3 * np.linalg.norm(Xe[-1, 23:25] - Xe[0, 23:25]):.1f} mm"
    oX = z["ours_X"]
    msg += f"   | OURS: last-round viol {z['ours_viol'][-1]:.1f}, pin {1e3 * (oX[-1, 7:9] - oX[0, 7:9]) @ d:.1f} mm"
    if nx > 19:
        msg += f", neighbour {1e3 * np.linalg.norm(oX[-1, 23:25] - oX[0, 23:25]):.1f} mm"
    print(msg, flush=True)


for name in ("single", "multi"):
    for admm, rho in ((None, None), (16, None), (3, 3.0)):
        try:
            run(name, admm, rho)
        except Exception as e:
            print(f"DAIR {name} admm {admm}: FAILED {e}", flush=True)
