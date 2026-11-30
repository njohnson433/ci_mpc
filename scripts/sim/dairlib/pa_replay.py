"""Replay logged DAIRLab Push-T solves through their own C3Plus (pyc3) and split the plan's forces (ci_mpc, 2026-11-26).

Input: cases.npz from ci_mpc scripts/sim/dairlib/pa_extract_cases.py (exact run: their docker image, dairlib 9d988c8,
c3 5c08cb2). Per case the solve is rebuilt as in SamplingC3Controller (sampling_based_c3_controller.cc):
  - LCS plant: end_effector_simple_model.urdf + ground.urdf (welded at kWorldToGroundOffset z -0.029) +
    push_t_control.sdf; context from x0 with u = 1000 (their UpdateContext); contacts resolved with
    LCSFactory.GetNClosestContactPairs per group, push_t list [0, 1, 3, 0] = 1 of {EE-horizontal, EE-vertical},
    3 of the 3 sphere-ground pairs; anitescu, 2 friction dirs, mu [0.42, 0.46 x3], dt 0.075, N 10;
  - C3Options / Q R G U from their sampling_c3plus_options.yaml, pose or position set by the logged
    in_pose_tracking_mode; in pose mode the quaternion block of Q = 1000 x (Hessian of the squared angle error,
    numerically, + max(0, -min eig) I) as UpdateCostMatrices;
  - constraints: workspace limits +- margin on EE xyz and object xyz, |v_ee| <= 0.14, |u_xy| <= 10, |u_z| <= 3;
  - OSQP settings from sampling_c3_qp_settings.yaml.
Validation: replayed X vs logged X (same x0, same x_des). Decomposition (only if they match): object planar
velocity change knot 0 -> 1 from the pusher block vs the ground block of D lam (QP lam = what rolled X out),
F = m dv / dt (m = 1.0 kg model = sim), table friction vs the planned slip / (mu m g).
    cd ~/ext/c3 && bazel run --define=WITH_GUROBI=OFF //compare:pa_replay -- <cases.npz>
"""
import math
import os
import sys

import numpy as np
import yaml
from pydrake.math import RigidTransform
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import AddMultibodyPlantSceneGraph
from pydrake.solvers import OsqpSolver, SolverOptions
from pydrake.systems.framework import DiagramBuilder, System

from pyc3 import c3 as C
from pyc3 import multibody as MB

DL = os.path.expanduser("~/ext/dairlib_docker")
URDF = os.path.join(DL, "examples/sampling_c3/urdf")
OPT = yaml.safe_load(open(os.path.join(DL, "examples/sampling_c3/push_t/parameters/sampling_c3plus_options.yaml")))
QPS = yaml.safe_load(open(os.path.join(DL, "examples/sampling_c3/shared_parameters/sampling_c3_qp_settings.yaml")))
N, DT = OPT["N"], OPT["planning_dt_position"]
assert OPT["planning_dt_pose"] == DT


def build():
    b = DiagramBuilder()
    plant, sg = AddMultibodyPlantSceneGraph(b, 0.0)
    p = Parser(plant, sg)
    p.SetAutoRenaming(True)
    p.AddModels(os.path.join(URDF, "end_effector_simple_model.urdf"))
    p.AddModels(os.path.join(URDF, "ground.urdf"))
    p.AddModels(os.path.join(URDF, "push_t_control.sdf"))
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base_link"), RigidTransform())
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("ground"), RigidTransform([0, 0, -0.029]))
    plant.Finalize()
    d = b.Build()
    ctx = d.CreateDefaultContext()
    pctx = d.GetMutableSubsystemContext(plant, ctx)
    pad = System.ToAutoDiffXd(plant)
    return plant, pctx, pad, pad.CreateDefaultContext()


def sq_angle(q, r):
    q = q / np.linalg.norm(q)
    r = r / np.linalg.norm(r)
    # angle between orientations as their closed form: 2 * atan2(|vec(r^-1 q)|, <q, r>)
    w = q[0] * r[0] + q[1] * r[1] + q[2] * r[2] + q[3] * r[3]
    v = np.array([q[0] * r[1] - q[1] * r[0] + q[2] * r[3] - q[3] * r[2],
                  q[0] * r[2] - q[1] * r[3] - q[2] * r[0] + q[3] * r[1],
                  q[0] * r[3] + q[1] * r[2] - q[2] * r[1] - q[3] * r[0]])
    return (2.0 * math.atan2(np.linalg.norm(v), w)) ** 2


def hess_sq_angle(q, r, h=1e-4):
    H = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            ei, ej = np.eye(4)[i] * h, np.eye(4)[j] * h
            H[i, j] = (sq_angle(q + ei + ej, r) - sq_angle(q + ei - ej, r) - sq_angle(q - ei + ej, r)
                       + sq_angle(q - ei - ej, r)) / (4 * h * h)
    return 0.5 * (H + H.T)


def costs(pose, x0, xdes, nx, nl, nu):
    sfx = "" if pose else "_position"
    lst = lambda k: OPT[k + sfx + "_list"][OPT["num_contacts_index"]]  # noqa: E731
    Q = OPT["w_Q" + sfx] * np.diag(OPT["q_vector" + sfx])
    R = OPT["w_R" + sfx] * np.diag(OPT["r_vector" + sfx])
    g = np.concatenate([OPT["g_x" + sfx], lst("g_lambda"), OPT["g_u" + sfx], lst("g_eta")])
    u = np.concatenate([OPT["u_x" + sfx], lst("u_lambda"), OPT["u_u" + sfx], lst("u_eta")])
    assert len(g) == nx + 2 * nl + nu, (len(g), nx, nl, nu)
    G = OPT["w_G" + sfx] * np.diag(g)
    U = OPT["w_U" + sfx] * np.diag(u)
    Qs = [Q.copy() for _ in range(N + 1)]
    if pose and OPT["use_quaternion_dependent_cost"]:
        Hq = hess_sq_angle(x0[3:7], xdes[3:7])
        reg = max(0.0, -np.linalg.eigvalsh(Hq).min()) * np.eye(4)
        frac = OPT["q_quaternion_dependent_regularizer_fraction"] * np.outer(xdes[3:7], xdes[3:7])
        for Qk in Qs:
            Qk[3:7, 3:7] = OPT["q_quaternion_dependent_weight"] * (Hq + reg + frac)
    return C.CostMatrices(Qs, [R] * N, [G] * N, [U] * N)


def solver_options():
    so = SolverOptions()
    sid = OsqpSolver().solver_id()
    for k, v in QPS["int_options"].items():
        so.SetOption(sid, k, int(v))
    for k, v in QPS["double_options"].items():
        if k == "time_limit" and float(v) == 0:
            continue                                   # 0 = no limit; OSQP rejects an explicit 0
        so.SetOption(sid, k, float(v))
    return so


_LCP = {}
exec(open(os.path.join(os.path.dirname(os.path.realpath(__file__)), "lcp_np_src.txt")).read()
     if os.path.exists(os.path.join(os.path.dirname(os.path.realpath(__file__)), "lcp_np_src.txt"))
     else open(os.path.expanduser("~/ext/c3/compare/lcp_np_src.txt")).read(), _LCP)   # ci_mpc solve_lcp (Lemke, regularised)
MASS = float(os.environ.get("PA_MASS", "0"))          # > 0: model mass of the T [kg] (inertia scales with it)
GOAL_K = float(os.environ.get("PA_GOAL_K", "1"))      # scale the object's goal offset from x0 (1 = logged sub-goal)
MAXC = int(os.environ.get("PA_MAXC", "100000"))


def main():
    cases = np.load(sys.argv[1])
    plant, pctx, pad, pctx_ad = build()
    if MASS > 0:
        from pydrake.autodiffutils import AutoDiffXd
        for name in ("vertical_link", "horizontal_link"):
            plant.GetBodyByName(name).SetMass(pctx, MASS / 2)
            pad.GetBodyByName(name).SetMass(pctx_ad, AutoDiffXd(MASS / 2))
    gb = lambda body, i=0: plant.GetCollisionGeometriesForBody(plant.GetBodyByName(body))[i]  # noqa: E731
    EE, GR = gb("end_effector_simple"), gb("ground")
    groups = [[(EE, GR)], [(EE, gb("horizontal_link")), (EE, gb("vertical_link"))],
              [(gb("vertical_link", i), GR) for i in (1, 2, 3)]]
    resolve = OPT["resolve_contacts_to_lists"][OPT["num_contacts_index"]][:3]   # [0, 1, 3]
    nx, nu = plant.num_positions() + plant.num_velocities(), plant.num_actuators()
    m_obj = sum(plant.GetBodyByName(n).get_mass(pctx) for n in ("vertical_link", "horizontal_link"))
    mu_g = OPT["mu_per_pair_type"][2]
    so = solver_options()
    rows = []
    for c in range(min(MAXC, len(cases["t"]))):
        Xl, xdes, pose = cases["X"][c], cases["xdes"][c].astype(float).copy(), bool(cases["pose"][c])
        x0 = Xl[:, 0].astype(float)
        if GOAL_K != 1:
            xdes[7:9] = x0[7:9] + GOAL_K * (xdes[7:9] - x0[7:9])
        plant.SetPositionsAndVelocities(pctx, x0)
        plant.get_actuation_input_port().FixValue(pctx, 1000 * np.ones(nu))
        pairs = []
        for grp, n in zip(groups, resolve):
            if n:
                pairs += list(MB.LCSFactory.GetNClosestContactPairs(plant, pctx, grp, n))
        mu = [OPT["mu_per_pair_type"][1]] + [mu_g] * 3
        o = MB.LCSFactoryOptions()
        o.dt, o.N, o.contact_model = DT, N, OPT["contact_model"]
        o.num_contacts = len(pairs)
        o.num_friction_directions_per_contact = [OPT["num_friction_directions"]] * len(pairs)
        o.mu_per_contact = mu
        o.planar_normal_direction_per_contact = [OPT["planar_normal_direction"]] * len(pairs)
        fac = MB.LCSFactory(plant, pctx, pad, pctx_ad, pairs, o)
        fac.UpdateStateAndInput(x0, 1000 * np.ones(nu))
        lcs = fac.GenerateLCS()
        A, B, D, d = (np.array(getattr(lcs, k)()[0]) for k in ("A", "B", "D", "d"))
        nl = D.shape[1]
        co = C.C3Options()
        co.admm_iter, co.rho_scale = OPT["admm_iter"], float(OPT["rho_scale"])
        co.warm_start, co.penalize_input_change = OPT["warm_start"], OPT["penalize_input_change"]
        co.end_on_qp_step = OPT["end_on_qp_step"]
        co.scale_lcs = OPT["scale_lcs"] if os.environ.get("PA_SCALE_LCS", "") == "" else bool(int(os.environ["PA_SCALE_LCS"]))
        co.num_threads, co.delta_option, co.gamma = 0, OPT["delta_option"], float(OPT["gamma"])
        co.final_augmented_cost_contact_scaling = float(OPT["final_augmented_cost_contact_scaling"])
        co.final_augmented_cost_contact_indices = list(OPT["final_augmented_cost_contact_indices"])
        solver = C.C3Plus(lcs, costs(pose, x0, xdes, nx, nl, nu), [xdes.astype(float)] * (N + 1), co)
        for lim in OPT["workspace_limits"]:
            for off in (0, 7):                      # EE xyz, object xyz
                Arow = np.zeros((1, nx))
                Arow[0, off:off + 3] = lim[:3]
                solver.AddLinearConstraint(Arow, np.array([lim[3] - OPT["workspace_margins"]]),
                                           np.array([lim[4] + OPT["workspace_margins"]]), C.ConstraintVariable.STATE)
        for i in range(3):
            Arow = np.zeros((1, nx))
            Arow[0, plant.num_positions() + i] = 1
            solver.AddLinearConstraint(Arow, np.array([OPT["ee_velocity_limits"][0]]),
                                       np.array([OPT["ee_velocity_limits"][1]]), C.ConstraintVariable.STATE)
        for i, lim in ((0, OPT["u_horizontal_limits"]), (1, OPT["u_horizontal_limits"]), (2, OPT["u_vertical_limits"])):
            Arow = np.zeros((1, nu))
            Arow[0, i] = 1
            solver.AddLinearConstraint(Arow, np.array([lim[0]]), np.array([lim[1]]), C.ConstraintVariable.INPUT)
        solver.SetSolverOptions(so)
        solver.Solve(x0)
        X = np.array(solver.GetStateSolution()).T        # (nx, N)
        U = np.array(solver.GetInputSolution())
        LAM = np.array(solver.GetForceSolution())      # QP lam (physical units, AnDn undone)
        match = float(np.abs(X[7:9] - Xl[7:9]).max())  # object xy over the horizon [m]
        IV = slice(16, 18)
        ie, ig = list(range(0, 4)), list(range(4, nl))
        Xs = X.T
        dve = D[IV][:, ie] @ LAM[0][ie]
        dvg = D[IV][:, ig] @ LAM[0][ig]
        free = (A @ Xs[0] + B @ U[0] + d)[IV] - Xs[0][IV]
        res = float(np.linalg.norm(Xs[1][IV] - Xs[0][IV] - free - dve - dvg))
        disp = Xs[-1, 7:9] - Xs[0, 7:9]
        pdir = disp / max(np.linalg.norm(disp), 1e-9)
        vm = 0.5 * (Xs[0][IV] + Xs[1][IV])
        mumg = mu_g * m_obj * 9.81
        fric = float(-(m_obj * dvg / DT) @ (vm / np.linalg.norm(vm))) / mumg if np.linalg.norm(vm) > 1e-3 else np.nan
        # --- tip gap / mode breakdown (2026-11-27): which costs keep the tip from closing the gap ---
        E_, F_, H_, c_ = (np.array(getattr(lcs, k)()[0]) for k in ("E", "F", "H", "c"))
        s_ = (np.linalg.norm(A) / np.linalg.norm(D)) if co.scale_lcs else 1.0
        DEL = np.array(solver.GetDualDeltaSolution())          # (N, nz) solver (scaled) units
        G0 = np.diag(costs(pose, x0, xdes, nx, nl, nu).G[0])
        Gf = G0 * co.rho_scale ** co.admm_iter                 # G after the ADMM iterations (final QP)
        Qm = costs(pose, x0, xdes, nx, nl, nu).Q[0]
        Rm = costs(pose, x0, xdes, nx, nl, nu).R[0]
        Xq = [x0]
        for i in range(N - 1):                                   # QP state rollout (QP lam)
            Xq.append(A @ Xq[-1] + B @ U[i] + D @ LAM[i] + d)
        eta_ph = [E_ @ Xq[i] + F_ @ LAM[i] + H_ @ U[i] + c_ for i in range(N)]
        blk = dict(tipL=0.0, tabL=0.0, tipE=0.0, tabE=0.0, tipL1000=0.0, tipE1000=0.0)
        rel = 0
        KN = []
        for i in range(N):
            dl, de = DEL[i][nx:nx + nl], DEL[i][nx + nl + nu:nx + 2 * nl + nu]
            zl, ze = LAM[i] / s_, eta_ph[i] / s_
            gl, ge = Gf[nx:nx + nl], Gf[nx + nl + nu:nx + 2 * nl + nu]
            released = np.all(dl[0:4] == 0)
            rel += released
            gl, ge = gl.copy(), ge.copy()
            for j in co.final_augmented_cost_contact_indices:   # final-QP lock: lam x1000 if released, else eta x1000
                if dl[j] == 0:
                    gl[j] *= co.final_augmented_cost_contact_scaling
                else:
                    ge[j] *= co.final_augmented_cost_contact_scaling
            el, ee = gl * (zl - dl) ** 2, ge * (ze - de) ** 2
            # per-knot force split on the object (2026-11-30): pusher vs table along the knot's planned motion
            Xn = A @ Xq[i] + B @ U[i] + D @ LAM[i] + d
            vmk = 0.5 * (Xq[i][IV] + Xn[IV])
            vhk = vmk / np.linalg.norm(vmk) if np.linalg.norm(vmk) > 1e-4 else pdir
            fek = float(m_obj * (D[IV][:, ie] @ LAM[i][ie]) / DT @ vhk)
            fgk = float(m_obj * (D[IV][:, ig] @ LAM[i][ig]) / DT @ vhk)
            KN.append(dict(dl=dl[0:4].copy(), de=de[0:4].copy(), zl=zl[0:4].copy(), ze=ze[0:4].copy(),
                           eta_ph=eta_ph[i][0:4].copy(), lam_ph=LAM[i][0:4].copy(),
                           fe=fek, fg=fgk, v=float(np.linalg.norm(vmk)), dx=float(np.linalg.norm(Xn[7:9] - Xq[i][7:9])),
                           mumg=mumg,
                           # the projection's forces (delta lam, physical = scaled * s) along the same direction (11-30)
                           fe_d=float(m_obj * (D[IV][:, ie] @ (dl[ie] * s_)) / DT @ vhk),
                           fg_d=float(m_obj * (D[IV][:, ig] @ (dl[ig] * s_)) / DT @ vhk)))
            blk["tipL"] += el[0:4].sum(); blk["tabL"] += el[4:].sum()
            blk["tipE"] += ee[0:4].sum(); blk["tabE"] += ee[4:].sum()
        eta0 = (E_ @ x0 + c_)[0:4]                              # free tip slack at knot 0 (lam = 0, u = 0)
        qo = plant.get_geometry_query_input_port().Eval(pctx)   # true tip-T signed distance at x0
        sdp = min((qo.ComputeSignedDistancePairClosestPoints(EE, gb(b)) for b in ("horizontal_link", "vertical_link")),
                  key=lambda r_: r_.distance)
        dist0 = sdp.distance
        n_in = -np.asarray(sdp.nhat_BA_W)                        # tip -> T (into the object)
        for i, kd in enumerate(KN):                              # planned tip velocity rel. to the T at the tip (11-30)
            xa = Xq[i]
            xb = A @ Xq[i] + B @ U[i] + D @ LAM[i] + d
            xm = 0.5 * (xa + xb)
            vp = xm[16:19] + np.cross(xm[13:16], xm[0:3] - xm[7:10])
            vr = xm[10:13] - vp
            vn = float(vr @ n_in)
            vt = vr - vn * n_in
            vt[2] = 0.0
            kd["vn"], kd["vt"] = vn, float(np.linalg.norm(vt))
        iee = np.r_[0:3, 10:13]                                  # EE position + velocity
        iob = np.setdiff1d(np.arange(nx), iee)
        qc = lambda idx: sum((Xq[i] - xdes)[idx] @ Qm[np.ix_(idx, idx)] @ (Xq[i] - xdes)[idx] for i in range(N))  # noqa: E731
        task_obj, task_ee = qc(iob), qc(iee)
        ucost = sum(U[i][:2] @ Rm[:2, :2] @ U[i][:2] for i in range(N))
        uz = sum(U[i][2] * Rm[2, 2] * U[i][2] for i in range(N))
        ee_des_mm = 1e3 * float(np.linalg.norm(xdes[0:2] - x0[0:2]))
        ee_des_obj_mm = 1e3 * float(np.linalg.norm(xdes[0:2] - x0[7:9]))
        gap = dict(s=s_, dist0_mm=1e3 * float(dist0), gap0_mm=1e3 * DT * float(eta0.min()), tipF=float(LAM[:, 0:4].sum()),
                   tip_rel_knots=int(rel), KN=KN, Xq=np.array(Xq), dist0=float(dist0), task_obj=float(task_obj), task_ee=float(task_ee), ucost=float(ucost), uz=float(uz), ee_des_mm=ee_des_mm, ee_des_obj_mm=ee_des_obj_mm,
                   **{k: float(v) for k, v in blk.items()})
        # --- goal-direction comparison metrics (2026-11-30, same definitions as propulsion_budget.py) ---
        ug = xdes[7:9] - x0[7:9]
        ug = ug / max(np.linalg.norm(ug), 1e-9)
        nk = Xs.shape[0] - 1                                     # plan steps covered by the state solution
        fgl = lambda i, idx: float(m_obj * (D[IV][:, idx] @ LAM[i][idx]) / DT @ ug) / mumg  # noqa: E731
        xr = x0.copy()
        for i in range(nk):                                      # exact LCP rollout of the plan's inputs (frozen LCS)
            lt = _LCP["solve_lcp"](F_, E_ @ xr + H_ @ U[i] + c_)
            xr = A @ xr + B @ U[i] + D @ lt + d
        act_v = np.asarray(cases["act"][c], float)
        cmp_g = dict(g_T=nk * DT, g_vee0=1e3 * float((Xs[1, 0:2] - Xs[0, 0:2]) @ ug) / DT, g_fe0=fgl(0, ie), g_fg0=fgl(0, ig),
                     g_feh=float(np.mean([fgl(i, ie) for i in range(nk)])), g_fgh=float(np.mean([fgl(i, ig) for i in range(nk)])),
                     g_plan=1e3 * float((Xs[-1, 7:9] - Xs[0, 7:9]) @ ug), g_tip=1e3 * float((Xs[-1, 0:2] - Xs[0, 0:2]) @ ug),
                     g_exact=1e3 * float((xr[7:9] - x0[7:9]) @ ug), g_act=1e3 * float(act_v[:2] @ ug) if act_v.size >= 2 else np.nan)
        rows.append(dict(t=float(cases["t"][c]), pose=pose, match_mm=1e3 * match, res=res, **gap, **cmp_g,
                         plan_mm=1e3 * np.linalg.norm(disp), act_mm=1e3 * float(np.linalg.norm(cases["act"][c])),
                         fe=float(m_obj * dve / DT @ pdir) / mumg, fg=float(m_obj * dvg / DT @ pdir) / mumg,
                         free=float(m_obj * free / DT @ pdir) / mumg, fric=fric,
                         v_ee=float((Xs[1, 10:12]) @ pdir), ee_trav_mm=1e3 * float((Xs[-1, 0:2] - Xs[0, 0:2]) @ pdir)))
        r = rows[-1]
        print(f"{c:3d} t {r['t']:7.2f} {'pose' if pose else 'pos '} match {r['match_mm']:6.2f} mm | plan {r['plan_mm']:6.1f} "
              f"act {r['act_mm']:6.1f} mm | F/mu m g pusher {r['fe']:+.3f} table {r['fg']:+.3f} free {r['free']:+.3f} | "
              f"fric {r['fric']:+.3f} | v_ee {1e3 * r['v_ee']:+6.1f} mm/s | res {res:.1e}", flush=True)
    tag = os.environ.get("PA_TAG", "")
    np.save(sys.argv[1].replace("cases.npz", f"replay_rows{tag}.npy"), rows, allow_pickle=True)
    ok = [r for r in rows if r["match_mm"] < 1.0]
    print(f"\n{len(ok)}/{len(rows)} cases reproduce the logged plan within 1 mm (object xy over the horizon)")
    for name, sel in (("all", rows), ("reproduced", ok)):
        if not sel:
            continue
        g = lambda k: np.array([r[k] for r in sel])  # noqa: E731
        ph = np.mean((g("plan_mm") > 2) & (g("act_mm") < 1))
        print(f"{name:10s} n {len(sel)}: plan {np.median(g('plan_mm')):.1f} mm, actual {np.median(g('act_mm')):.1f} mm, "
              f"phantom {100 * ph:.0f} % | first knot F / mu m g: pusher {np.median(g('fe')):+.3f} table "
              f"{np.median(g('fg')):+.3f} | table friction vs sliding {np.nanmedian(g('fric')):.3f} (physics 1.0) | "
              f"pusher v1 {1e3 * np.median(g('v_ee')):.0f} mm/s, pusher travel {np.median(g('ee_trav_mm')):.0f} mm, "
              f"share with pusher travel > 5 mm {100 * np.mean(g('ee_trav_mm') > 5):.0f} %, "
              f"goal dist {np.median([np.linalg.norm(cases['xdes'][i][7:9] - cases['X'][i][7:9, 0]) for i in range(len(sel))]) * GOAL_K * 1e3:.0f} mm")


if __name__ == "__main__":
    main()
