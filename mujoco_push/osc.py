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


def ik(m, d, ids, p_target, R_target, q_init, iters=300):
    """Damped least-squares IK for the pusher site (position + orientation)."""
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
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        q = d.qpos[ids.qadr] + dq
        lo = m.jnt_range[[m.joint(f"fr3_joint{i}").id for i in range(1, 8)], 0]
        hi = m.jnt_range[[m.joint(f"fr3_joint{i}").id for i in range(1, 8)], 1]
        d.qpos[ids.qadr] = np.clip(q, lo + 1e-3, hi - 1e-3)
    return d.qpos[ids.qadr].copy()
