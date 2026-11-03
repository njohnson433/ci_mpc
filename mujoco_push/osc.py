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
