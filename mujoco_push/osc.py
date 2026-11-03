"""Operational-space controller (torque) tracking the C3+ pusher trajectory on the FR3.

Gains after dairlib examples/sampling_c3/shared_parameters/osc_params.yaml: translation Kp 200 / Kd 20 (commanded
acceleration bounded to +-10 m/s^2), rotation Kp 800 / Kd 40 (pusher held pointing down), joint posture in the
nullspace. The C3 input u (force on the planner's pusher point mass, which includes holding its own 57 g) is fed
forward as J^T (u - m_ee g); the real pusher's weight is in qfrc_bias already.

    tau = J^T [Lambda a_des + f_ff] + N^T M (Kp_n (q_n - q) - Kd_n qd) + bias
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from scene import TAU_MAX, Fr3Ids


@dataclass
class OSCGains:
    kp: float = 200.0
    kd: float = 20.0
    a_max: float = 10.0
    kp_rot: float = 800.0
    kd_rot: float = 40.0
    kp_null: float = 25.0
    kd_null: float = 8.0
    ff_force: bool = True
    friction_comp: float = 0.0       # fraction of the Menagerie joint frictionloss to feed forward (sign(qd))


class OSC:
    def __init__(self, m: mujoco.MjModel, ids: Fr3Ids, gains: OSCGains | None = None, m_ee_plan: float = 0.057):
        self.m, self.ids, self.g = m, ids, gains or OSCGains()
        self.m_ee_plan = m_ee_plan
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.M = np.zeros((m.nv, m.nv))
        self.R_des = None
        self.q_null = None
        self.fric = m.dof_frictionloss[ids.vadr].copy()

    def ee_state(self, d):
        mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.ids.site)
        v = self.ids.vadr
        qd = d.qvel[v]
        return d.site_xpos[self.ids.site].copy(), self.jp[:, v] @ qd, self.jr[:, v] @ qd

    def torque(self, d, p_d, v_d, f_ff):
        g, ids = self.g, self.ids
        v = ids.vadr
        p, vel, w = self.ee_state(d)
        J = np.vstack([self.jp[:, v], self.jr[:, v]])
        mujoco.mj_fullM(self.m, d, self.M)
        M = self.M[np.ix_(v, v)]
        Minv = np.linalg.inv(M)
        Lam = np.linalg.inv(J @ Minv @ J.T + 1e-4 * np.eye(6))
        a = g.kp * (p_d - p) + g.kd * (v_d - vel)
        na = np.linalg.norm(a)
        if na > g.a_max:
            a *= g.a_max / na
        R = d.site_xmat[ids.site].reshape(3, 3)
        if self.R_des is None:
            self.R_des = R.copy()
        e_r = 0.5 * (np.cross(R[:, 0], self.R_des[:, 0]) + np.cross(R[:, 1], self.R_des[:, 1]) +
                     np.cross(R[:, 2], self.R_des[:, 2]))
        alpha = g.kp_rot * e_r - g.kd_rot * w
        F = Lam @ np.r_[a, alpha]
        if g.ff_force:
            F[:3] += f_ff - np.array([0, 0, self.m_ee_plan * 9.81])
        q, qd = d.qpos[ids.qadr], d.qvel[v]
        if self.q_null is None:
            self.q_null = q.copy()
        Jbar = Minv @ J.T @ Lam
        Nt = np.eye(7) - J.T @ Jbar.T
        tau_null = M @ (g.kp_null * (self.q_null - q) - g.kd_null * qd)
        tau = J.T @ F + Nt @ tau_null + d.qfrc_bias[v]
        if g.friction_comp > 0:
            tau += g.friction_comp * self.fric * np.tanh(qd / 0.01)
        return np.clip(tau, -TAU_MAX, TAU_MAX)


def ik(m, d, ids, p_target, R_target, q_init, iters=300, lock=()):
    """Damped least-squares IK for the pusher site (position + orientation); joints in `lock` (0-based) stay at
    q_init."""
    d.qpos[ids.qadr] = q_init
    jp = np.zeros((3, m.nv))
    jr = np.zeros((3, m.nv))
    for _ in range(iters):
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        p = d.site_xpos[ids.site]
        R = d.site_xmat[ids.site].reshape(3, 3)
        e = np.r_[p_target - p, 0.5 * sum(np.cross(R[:, i], R_target[:, i]) for i in range(3))]
        if np.linalg.norm(e) < 1e-7:
            break
        mujoco.mj_jacSite(m, d, jp, jr, ids.site)
        J = np.vstack([jp[:, ids.vadr], jr[:, ids.vadr]])
        J[:, list(lock)] = 0.0
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        q = d.qpos[ids.qadr] + dq
        lo = m.jnt_range[[m.joint(f"fr3_joint{i}").id for i in range(1, 8)], 0]
        hi = m.jnt_range[[m.joint(f"fr3_joint{i}").id for i in range(1, 8)], 1]
        d.qpos[ids.qadr] = np.clip(q, lo + 1e-3, hi - 1e-3)
    return d.qpos[ids.qadr].copy()


# --------------------------------------------------------------------------------------------- dairlib OSC (QP)
@dataclass
class DairOSCParams:
    """examples/sampling_c3/shared_parameters/osc_params.yaml (push_anything_dev)."""
    kp: float = 200.0                 # EndEffectorKp
    kd: float = 20.0                  # EndEffectorKd
    w_pos: float = 1.0                # EndEffectorW
    a_max: float = 10.0               # end_effector_acceleration (elementwise clamp of yddot_cmd)
    kp_rot: float = 800.0             # EndEffectorRotKp
    kd_rot: float = 40.0              # EndEffectorRotKd
    w_rot: float = 10.0               # EndEffectorRotW (target: fixed orientation, track_end_effector_orientation false)
    kp_elbow: float = 200.0           # elbow_kp, joint2 held at a constant
    kd_elbow: float = 10.0            # elbow_kd
    w_elbow: float = 1.0              # w_elbow
    w_accel: float = 1e-7             # w_accel 1e-5 x W_accel 0.01
    # w_input = 0, w_input_reg = 0; the force-tracking cost has no effect (lambda_e not in the dynamics, below)


class DairOSC:
    """Port of dairlib's OperationalSpaceControl as configured in examples/sampling_c3/franka_osc_controller.cc:

        min_{dv, u}  sum_tasks (J dv + Jdot v - yddot_cmd)' W (J dv + Jdot v - yddot_cmd) + dv' W_accel dv
        s.t.         M dv + bias = u   (bias = C v - tau_g: gravity compensated),  |u| <= effort limits
    tasks: EE position (yddot_cmd = Kp e + Kd edot, clamped to +-10 per axis; y_des / ydot_des from the
    first-order-hold knots), EE orientation to a fixed target (angle-axis error of q_des q^-1), joint2 to a
    constant. dairlib also adds an ExternalForceTrackingData on the EE, but SolveQp calls
    UpdateDynamics(x, contacts, {}) with no active external forces: lambda_e is not in the dynamics, so the C3
    force knots do not affect the torques. Hence no feed-forward force here.
    Jdot v from a backward difference of J (MuJoCo has no Jdot); the QP is solved in closed form when the
    torque limits are inactive, else by OSQP (same problem)."""

    def __init__(self, m: mujoco.MjModel, ids: Fr3Ids, params: DairOSCParams | None = None, elbow_target=None):
        self.m, self.ids, self.p = m, ids, params or DairOSCParams()
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.Mfull = np.zeros((m.nv, m.nv))
        self.R_des = None
        self.q_elbow = elbow_target
        self.J_prev = None
        self.t_prev = None
        self.n_qp = 0

    def ee_state(self, d):
        mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.ids.site)
        v = self.ids.vadr
        qd = d.qvel[v]
        return d.site_xpos[self.ids.site].copy(), self.jp[:, v] @ qd, self.jr[:, v] @ qd

    def torque(self, d, p_d, v_d, f_ff=None):
        p_, ids = self.p, self.ids
        v = ids.vadr
        q, qd = d.qpos[ids.qadr], d.qvel[v]
        pos, vel, w = self.ee_state(d)
        Jp, Jr = self.jp[:, v].copy(), self.jr[:, v].copy()
        Je = np.zeros((1, 7))
        Je[0, 1] = 1.0
        J = np.vstack([Jp, Jr])
        if self.J_prev is not None and d.time > self.t_prev:
            Jdot_v = (J - self.J_prev) / (d.time - self.t_prev) @ qd
        else:
            Jdot_v = np.zeros(6)
        self.J_prev, self.t_prev = J, d.time
        R = d.site_xmat[ids.site].reshape(3, 3)
        if self.R_des is None:
            self.R_des = R.copy()
        if self.q_elbow is None:
            self.q_elbow = q[1]
        # task commands
        a_pos = np.clip(p_.kp * (p_d - pos) + p_.kd * (v_d - vel), -p_.a_max, p_.a_max)
        Rerr = self.R_des @ R.T                                   # q_des q^-1 as a rotation
        ang = np.arccos(np.clip((np.trace(Rerr) - 1) / 2, -1, 1))
        if ang < 1e-9:
            e_rot = np.zeros(3)
        else:
            axis = np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]])
            e_rot = ang * axis / (2 * np.sin(ang)) if ang < np.pi - 1e-6 else ang * _axis_pi(Rerr)
        a_rot = p_.kp_rot * e_rot - p_.kd_rot * w
        a_elb = p_.kp_elbow * (self.q_elbow - q[1]) - p_.kd_elbow * qd[1]
        # least squares in dv
        rows = [(Jp, a_pos - Jdot_v[:3], p_.w_pos), (Jr, a_rot - Jdot_v[3:], p_.w_rot), (Je, np.array([a_elb]), p_.w_elbow)]
        Hm = p_.w_accel * np.eye(7)
        g = np.zeros(7)
        for Jt, yd, wt in rows:
            Hm += wt * Jt.T @ Jt
            g += wt * Jt.T @ yd
        mujoco.mj_fullM(self.m, d, self.Mfull)
        M = self.Mfull[np.ix_(v, v)]
        bias = d.qfrc_bias[v]                                    # C v + gravity (MuJoCo sign: M qacc + bias = tau)
        dv = np.linalg.solve(Hm, g)
        u = M @ dv + bias
        if np.any(np.abs(u) > TAU_MAX):
            dv = self._qp(Hm, g, M, bias)
            u = M @ dv + bias
            self.n_qp += 1
        return np.clip(u, -TAU_MAX, TAU_MAX)

    def _qp(self, Hm, g, M, bias):
        import osqp
        import scipy.sparse as sp
        s = osqp.OSQP()
        s.setup(sp.csc_matrix(np.triu(Hm)), -g, sp.csc_matrix(M), -TAU_MAX - bias, TAU_MAX - bias, verbose=False,
                eps_abs=1e-5, eps_rel=1e-5, max_iter=1000, polishing=True, rho=1e-3, sigma=1e-6)
        r = s.solve(raise_error=False)
        return r.x if r.x is not None else np.linalg.solve(Hm, g)


def _axis_pi(Rm):
    B = (Rm + np.eye(3)) / 2
    i = int(np.argmax(np.diag(B)))
    a = B[:, i] / np.sqrt(max(B[i, i], 1e-12))
    return a / np.linalg.norm(a)


@dataclass
class ImpedanceParams:
    """cartesian_impedance_control (branch isaac-sim-pinocchio) CartesianImpedanceController::update, with the real
    FR3 parameters (config/real_robot_controllers.yaml) and the stiffness the MPC commands (ci_mpc_planner
    config/mpc_real.yaml)."""
    K: tuple = (2500.0, 2500.0, 2500.0, 130.0, 130.0, 45.0)
    D: tuple | None = None                  # None: controller's own 2 sqrt(K Lambda_ii) (+ rotational scale / rz floor)
    rotational_damping_scale: float = 0.65
    rz_damping_floor: float = 0.5
    F_clamp: float = 18.0                   # |F| per axis [N]
    T_clamp: float = 9.0                    # |torque| per axis [Nm]; z 2 Nm
    Tz_clamp: float = 2.0
    nullspace_damping: float = 2.0
    nullspace_stiffness: float = 0.0        # posture spring toward q_null in the nullspace [Nm/rad]; 0 = robot code
                                            # (its stiffness term is commented out; only damping is active)
    friction: str = "hybrid"                # none | velocity | hybrid
    friction_scale: float = 0.75
    friction_scale_rest: float = 0.5
    friction_coulomb: tuple = (0.815, 0.701, 0.770, 0.882, 1.159, 0.713, 0.395)
    friction_viscous: tuple = (0.41, 0.618, 0.393, 0.994, 0.0, 0.279, 0.075)
    friction_tau_eps: float = 0.3
    friction_vel_eps: float = 0.02
    integral: bool = True                   # MpcCommand.integral_enabled (mpc_real.yaml: true)
    integrator_weights: tuple = (3000.0, 3000.0, 3000.0, 50.0, 50.0, 50.0)
    integrator_limits: tuple = (8.0, 8.0, 8.0, 1.5, 1.5, 0.5)
    integrator_windows: tuple = (0.003, 0.003, 0.003, 0.02, 0.02, 0.02)
    integrator_velocity_window: float = 0.01
    integrator_leak: float = 2.0
    delta_tau_max: float = 1.0              # torque-rate limit per 1 ms
    ff_force: bool = False                  # F_ff = C3 force (u - m_ee g); off: position / twist tracking only


class ImpedanceController:
    """Our real-robot Cartesian impedance controller as the low-level controller:

        F   = -(D (J dq - twist_d) + K e + I) + F_ff,  clamped (+-18 N, +-9 Nm, z torque +-2 Nm)
        tau = J^T F + (I - J^T pinv(J^T)) (-d_null dq) + C dq + tau_friction,  torque-rate limited (1 Nm/ms)

    e = [p - p_d; -R vec(q^-1 q_d)], D = 2 sqrt(K Lambda_ii) (rotation x 0.65, rz >= 0.5 * 2 sqrt(K_rz)). The real FR3
    compensates gravity itself; here gravity (qfrc_bias, incl. the pusher) is added on top, as the robot would.
    No posture task (as on the robot): the redundant DOF is only damped."""

    def __init__(self, m: mujoco.MjModel, ids: Fr3Ids, params: ImpedanceParams | None = None, m_ee_plan: float = 0.057):
        self.m, self.ids, self.p = m, ids, params or ImpedanceParams()
        self.m_ee_plan = m_ee_plan
        self.jp = np.zeros((3, m.nv))
        self.jr = np.zeros((3, m.nv))
        self.M = np.zeros((m.nv, m.nv))
        self.R_des = None
        self.dt = m.opt.timestep
        self.I = np.zeros(6)
        self.F_sat = np.zeros(6, bool)
        self.tau_prev = None
        self.K = np.diag(self.p.K)
        self.q_null = None

    def ee_state(self, d):
        mujoco.mj_jacSite(self.m, d, self.jp, self.jr, self.ids.site)
        v = self.ids.vadr
        qd = d.qvel[v]
        return d.site_xpos[self.ids.site].copy(), self.jp[:, v] @ qd, self.jr[:, v] @ qd

    def torque(self, d, p_d, v_d, f_ff=None):
        P, ids = self.p, self.ids
        v = ids.vadr
        qd = d.qvel[v]
        pos, _, _ = self.ee_state(d)
        J = np.vstack([self.jp[:, v], self.jr[:, v]])
        R = d.site_xmat[ids.site].reshape(3, 3)
        if self.R_des is None:
            self.R_des = R.copy()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, R.reshape(9))
        qdes = np.zeros(4)
        mujoco.mju_mat2Quat(qdes, self.R_des.reshape(9))
        if q @ qdes < 0:
            q = -q
        qe = np.zeros(4)
        qinv = q * np.array([1, -1, -1, -1])
        mujoco.mju_mulQuat(qe, qinv, qdes)                       # orientation^-1 * orientation_d
        e = np.r_[pos - p_d, -R @ qe[1:]]

        mujoco.mj_fullM(self.m, d, self.M)
        Mq = self.M[np.ix_(v, v)]
        Lam = np.linalg.inv(J @ np.linalg.solve(Mq, J.T))
        if P.D is not None:
            D = np.diag(P.D)
        else:
            dd = 2.0 * np.sqrt(np.maximum(np.diag(self.K), 0)) * np.sqrt(np.maximum(np.diag(Lam), 0))
            dd[3:] *= P.rotational_damping_scale
            dd[5] = max(dd[5], P.rz_damping_floor * 2 * np.sqrt(self.K[5, 5]))
            D = np.diag(dd)

        # integral (only near the target, slow EE, not while clamped; otherwise leaks)
        twist = J @ qd
        slow = P.integrator_velocity_window <= 0 or np.linalg.norm(twist[:3]) < P.integrator_velocity_window
        decay = np.exp(-P.integrator_leak * self.dt)
        win = np.asarray(P.integrator_windows)
        for i in range(6):
            in_win = win[i] <= 0 or abs(e[i]) < win[i]
            if P.integral and slow and in_win and not self.F_sat[i]:
                self.I[i] += P.integrator_weights[i] * e[i] * self.dt
            else:
                self.I[i] *= decay
        lim = np.asarray(P.integrator_limits)
        self.I = np.clip(self.I, -lim, lim)

        twist_d = np.r_[v_d, 0, 0, 0]
        F = -(D @ (twist - twist_d) + self.K @ e + self.I)
        if P.ff_force and f_ff is not None:
            F[:3] += np.asarray(f_ff) - np.array([0, 0, self.m_ee_plan * 9.81])
        Fu = F.copy()
        F[:3] = np.clip(F[:3], -P.F_clamp, P.F_clamp)
        F[3:] = np.clip(F[3:], -P.T_clamp, P.T_clamp)
        F[5] = np.clip(F[5], -P.Tz_clamp, P.Tz_clamp)
        self.F_sat = np.abs(Fu - F) > 1e-9

        tau_imp = J.T @ F
        tau_null = np.zeros(7)
        if P.nullspace_damping > 0 or P.nullspace_stiffness > 0:
            qj = d.qpos[ids.qadr]
            if self.q_null is None:
                self.q_null = qj.copy()
            JtPinv = np.linalg.pinv(J.T)
            # commented-out robot code: N (k_null (q_d - q) - 2 sqrt(k_null) dq); here + the active damping term
            tau_null = (np.eye(7) - J.T @ JtPinv) @ (P.nullspace_stiffness * (self.q_null - qj)
                                                     - (P.nullspace_damping + 2 * np.sqrt(P.nullspace_stiffness)) * qd)
        fc, fv = np.asarray(P.friction_coulomb), np.asarray(P.friction_viscous)
        if P.friction == "velocity":
            tau_f = P.friction_scale * (fc * np.tanh(qd / P.friction_vel_eps) + fv * qd)
        elif P.friction == "hybrid":
            s = np.tanh(qd / P.friction_vel_eps)
            tau_f = (fc * (P.friction_scale * s + (1 - np.abs(s)) * P.friction_scale_rest *
                           np.tanh(tau_imp / P.friction_tau_eps)) + P.friction_scale * fv * qd)
        else:
            tau_f = np.zeros(7)
        bias = d.qfrc_bias[v]                     # C dq (controller) + gravity (FR3-internal compensation)
        tau = tau_imp + tau_null + bias + tau_f
        if self.tau_prev is not None:             # torque-rate limit (on the commanded torque, as the controller)
            step = P.delta_tau_max * self.dt / 0.001
            tau = self.tau_prev + np.clip(tau - self.tau_prev, -step, step)
        tau = np.clip(tau, -TAU_MAX, TAU_MAX)
        self.tau_prev = tau.copy()
        return tau
