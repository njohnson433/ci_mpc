"""Propulsion check on DAIRLab's own Push Anything scene (2026-11-23, ci_mpc src-40132).

Their LCS plant (dairlib push_anything_dev 9d988c8, examples/sampling_c3): end_effector_simple_model.urdf (sphere
r 19.5 mm, 57 g, x/y/z prismatic, actuated) + ground.urdf (welded, z offset -0.029) + push_t_control.sdf (2 x 0.5 kg
links, 3 ground spheres r 1 mm). Contacts as their push_t list [0, 1, 3, 0]: EE-nearest T link, 3 sphere-ground;
anitescu, 2 friction directions -> 4 lam per contact; mu per pair type (ee-object 0.42, object-ground 0.46).
Their push_t sampling_c3plus_options: N 10, dt 0.075, ADMM 3, rho 3, position cost (w_Q 50, q_vector_position,
w_R 6, r [0.01 0.01 1]), G 0.18 x (lam 2, eta 1), U 0.26 x (lam 1000, eta 1), final x1000 on lam 0-3,
|u_xy| <= 10, |u_z| <= 3, |v_ee| <= 0.14. Solved with their C3Plus (pyc3).

Per plan: the same contact-force decomposition as ci_mpc scripts/real/propulsion_budget.py (object planar velocity
change from the pusher block vs the ground block of D lam; table friction against the planned sliding / mu m g) and
an exact-LCP rollout of the plan's inputs through the same LCS.
    bazel run --define=WITH_GUROBI=OFF //compare:pa_pusht
"""
import math
import os
import sys

import numpy as np
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph  # pydrake.all pulls system matplotlib (numpy-1 ABI)
from pydrake.multibody.parsing import Parser
from pydrake.multibody.tree import SpatialInertia
from pydrake.systems.framework import DiagramBuilder, System
from pydrake.math import RigidTransform
SortedPair = lambda a, b: (a, b)  # noqa: E731  (pydrake's SortedPair type caster takes a 2-tuple)
from pyc3 import c3 as C
from pyc3 import multibody as MB

sys.path.insert(0, os.path.expanduser("~/franka_ros2_ws/src/ci_mpc/ci_mpc_planner"))
from ci_mpc_planner.c3plus.c3plus import solve_lcp  # noqa: E402  (numpy Lemke, regularised retry)

DL = os.path.expanduser("~/ext/dairlib_pa/examples/sampling_c3/urdf")
N, DT = 10, 0.075
MASS = float(os.environ.get("PA_MASS", "0"))           # 0 = the SDF's 1.0 kg


def build():
    b = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(b, 0.0)
    p = Parser(plant, sg)
    p.SetAutoRenaming(True)
    p.AddModels(os.path.join(DL, "end_effector_simple_model.urdf"))
    p.AddModels(os.path.join(DL, "ground.urdf"))
    p.AddModels(os.path.join(DL, "push_t_control.sdf"))
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link"), RigidTransform())
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("ground"), RigidTransform([0, 0, -0.029]))
    plant.Finalize()
    d = b.Build()
    ctx = d.CreateDefaultContext()
    pctx = d.GetMutableSubsystemContext(plant, ctx)
    pad = System.ToAutoDiffXd(plant)
    pctx_ad = pad.CreateDefaultContext()
    if MASS > 0:                                       # mass test: both T links, unit inertia kept (scales with m)
        from pydrake.autodiffutils import AutoDiffXd
        for name in ("vertical_link", "horizontal_link"):
            plant.GetBodyByName(name).SetMass(pctx, MASS / 2)
            pad.GetBodyByName(name).SetMass(pctx_ad, AutoDiffXd(MASS / 2))
    return plant, pctx, pad, pctx_ad


def geoms(plant):
    g = lambda body, i=0: plant.GetCollisionGeometriesForBody(plant.GetBodyByName(body))[i]  # noqa: E731
    return dict(EE=g("end_effector_simple"), GROUND=g("ground"), V=g("vertical_link", 0), H=g("horizontal_link", 0),
                S1=g("vertical_link", 1), S2=g("vertical_link", 2), S3=g("vertical_link", 3))


def main():
    plant, pctx, pad, pctx_ad = build()
    G_ = geoms(plant)
    names = plant.GetStateNames(False)
    print("state:", [n.split("_")[-1] if len(n) > 30 else n for n in names])
    nx, nu = plant.num_positions() + plant.num_velocities(), plant.num_actuators()
    m_obj = sum(plant.GetBodyByName(n).get_mass(pctx) for n in ("vertical_link", "horizontal_link"))
    mu_g = 0.46
    # scenarios: T at (0.55, 0), yaw psi; EE touching a face, goal 15 cm along the push direction (their lookahead)
    T_z = -0.029 + 0.021
    scen = []
    for psi in (0.0, 0.6, -0.9):
        R = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
        for face, (ex, ey), push, link in (("stem tip", (0.08 + 0.0195 + 0.0005, 0.0), (-1.0, 0.0), "V"),
                                           ("bar back", (-0.12 - 0.0195 - 0.0005, 0.0), (1.0, 0.0), "H"),
                                           ("stem side", (0.02, 0.02 + 0.0195 + 0.0005), (0.0, -1.0), "V")):
            scen.append((psi, face, R @ np.array([ex, ey]), R @ np.array(push), link))
    rows = []
    for psi, face, e_off, pdir, link in scen:
        To = np.array([0.55, 0.0])
        x0 = np.zeros(nx)
        x0[0:3] = [To[0] + e_off[0], To[1] + e_off[1], -0.004]
        x0[3:7] = [math.cos(psi / 2), 0, 0, math.sin(psi / 2)]
        x0[7:10] = [To[0], To[1], T_z]
        xg = x0.copy()
        xg[7:9] = To + 0.15 * pdir
        xg[0:3] = [xg[7], xg[8], T_z + 0.06]
        pairs = [SortedPair(G_["EE"], G_[link])] + [SortedPair(G_[s], G_["GROUND"]) for s in ("S1", "S2", "S3")]
        o = MB.LCSFactoryOptions()
        o.dt, o.N, o.contact_model = DT, N, "anitescu"
        o.num_contacts = 4
        o.num_friction_directions_per_contact = [2, 2, 2, 2]
        o.mu_per_contact = [0.42, mu_g, mu_g, mu_g]
        o.planar_normal_direction_per_contact = [[0.0, 0.0, 1.0]] * 4
        fac = MB.LCSFactory(plant, pctx, pad, pctx_ad, pairs, o)
        fac.UpdateStateAndInput(x0, np.zeros(nu))
        lcs = fac.GenerateLCS()
        A, B, D, d = (np.array(getattr(lcs, k)()[0]) for k in ("A", "B", "D", "d"))
        E, F, H, c = (np.array(getattr(lcs, k)()[0]) for k in ("E", "F", "H", "c"))
        nl = D.shape[1]
        q_pos = np.array([0.01, 0.01, 0.01, 0, 0, 0, 0, 200, 200, 120, 15, 15, 10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05])
        Q = 50 * np.diag(q_pos)
        Rm = 6 * np.diag([0.01, 0.01, 1.0])
        nz = nx + 2 * nl + nu
        Gv = np.zeros(nz)
        Gv[nx:nx + nl] = 2
        Gv[nx + nl + nu:] = 1
        Uv = np.zeros(nz)
        Uv[nx:nx + nl] = 1000
        Uv[nx + nl + nu:] = 1
        costs = C.CostMatrices([Q] * (N + 1), [Rm] * N, [0.18 * np.diag(Gv)] * N, [0.26 * np.diag(Uv)] * N)
        co = C.C3Options()
        co.admm_iter, co.rho_scale = int(os.environ.get("PA_ADMM", "3")), 3.0
        co.warm_start = False
        co.penalize_input_change = False
        co.end_on_qp_step = False
        co.scale_lcs = True
        co.num_threads = 0
        co.delta_option = 1
        co.gamma = 1.0
        co.final_augmented_cost_contact_scaling = 1000.0
        co.final_augmented_cost_contact_indices = [0, 1, 2, 3]
        solver = C.C3Plus(lcs, costs, [xg] * (N + 1), co)
        solver.AddLinearConstraint(np.eye(nu), np.array([-10, -10, -3.0]), np.array([10, 10, 3.0]),
                                   C.ConstraintVariable.INPUT)
        S = np.zeros((3, nx))
        S[0:3, 10:13] = np.eye(3)
        solver.AddLinearConstraint(S, -0.14 * np.ones(3), 0.14 * np.ones(3), C.ConstraintVariable.STATE)
        solver.Solve(x0)
        X = np.array(solver.GetStateSolution())
        U = np.array(solver.GetInputSolution())
        LAM = np.array(solver.GetForceSolution())
        if len(X) == N:
            X = np.vstack([X, A @ X[-1] + B @ U[-1] + D @ LAM[-1] + d])
        IV = slice(16, 18)
        ie, ig = list(range(0, 4)), list(range(4, nl))
        res, fric, fe, fg = [], [], [], []
        for k in range(N):
            dve = D[IV][:, ie] @ LAM[k][ie]
            dvg = D[IV][:, ig] @ LAM[k][ig]
            free = (A @ X[k] + B @ U[k] + d)[IV] - X[k][IV]
            res.append(float(np.linalg.norm(X[k + 1][IV] - X[k][IV] - free - dve - dvg)))
            fe.append(m_obj * dve / DT)
            fg.append(m_obj * dvg / DT)
            vm = 0.5 * (X[k][IV] + X[k + 1][IV])
            if np.linalg.norm(vm) > 1e-3:
                fric.append(float(-(m_obj * dvg / DT) @ (vm / np.linalg.norm(vm))) / (mu_g * m_obj * 9.81))
        # exact LCP rollout of the plan's inputs through the same LCS
        xr = x0.copy()
        vr = []
        for k in range(N):
            lt = solve_lcp(F, E @ xr + H @ U[k] + c)
            xr = A @ xr + B @ U[k] + (D @ lt if lt is not None else 0) + d
            vr.append(float(xr[IV] @ pdir))
        mumg = mu_g * m_obj * 9.81
        r = dict(psi=psi, face=face, res=max(res), v_obj=float(X[1][IV] @ pdir), v_ee=float((X[1, 0:2] - X[0, 0:2]) @ pdir / DT),
                 fe0=float(fe[0] @ pdir) / mumg, fg0=float(fg[0] @ pdir) / mumg, fric=float(np.median(fric)) if fric else np.nan,
                 trav=float((X[-1, 7:9] - X[0, 7:9]) @ pdir), ee_trav=float((X[-1, 0:2] - X[0, 0:2]) @ pdir),
                 v_exact=vr[0], trav_exact=float((xr[7:9] - x0[7:9]) @ pdir), nl=nl)
        rows.append(r)
        print(f"psi {psi:+.1f} {face:9s}: plan obj v1 {1e3 * r['v_obj']:+7.1f} mm/s, travel {1e3 * r['trav']:+6.1f} mm | "
              f"pusher v1 {1e3 * r['v_ee']:+7.1f} mm/s, travel {1e3 * r['ee_trav']:+6.1f} mm | first knot F/mu m g: "
              f"pusher {r['fe0']:+.3f} table {r['fg0']:+.3f} | table friction vs sliding {r['fric']:.3f} | exact: obj v1 "
              f"{1e3 * r['v_exact']:+.1f} mm/s travel {1e3 * r['trav_exact']:+.1f} mm | residual {r['res']:.1e}", flush=True)
    g = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    print(f"\nPush-T ({m_obj:.2f} kg, mu m g {mu_g * m_obj * 9.81:.2f} N), {len(rows)} scenarios, medians: plan obj v1 "
          f"{1e3 * np.median(g('v_obj')):.1f} mm/s vs exact {1e3 * np.median(g('v_exact')):.1f}; pusher v1 "
          f"{1e3 * np.median(g('v_ee')):.1f} mm/s; pusher force {np.median(g('fe0')):.3f} / table {np.median(g('fg0')):.3f} "
          f"x mu m g; table friction vs sliding {np.nanmedian(g('fric')):.3f} (physics 1.0)")


if __name__ == "__main__":
    main()
