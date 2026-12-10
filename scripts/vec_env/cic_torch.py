"""Batched port of CartesianImpedanceController::update (cartesian_impedance_control, branch isaac-sim-pinocchio,
f06caf1, llc_mode impedance) for N envs, float64, with the parameters of
scripts/isaac/controller_configs/isaac_sim_controllers_spacer3_posture20_Dhalf.yaml (the S1 pin push config).

Full MpcCommand path: pose, twist (damping acts on J dq - twist), feed-forward wrench, stiffness (all zero = keep K),
damping (all zero = D from K and Lambda), integral_enabled (off -> the integral decays with mpc_integral_off_leak),
mpc_timeout (no new command for > 50 ms -> hold the current pose, twist / F_ff / commanded D dropped, integral on and
reset). Then: D = 2 sqrt(K) sqrt(diag Lambda) x (0.5 trans, 0.325 rot), D_rz >= 0.25 * 2 sqrt(K_rz); integral (weights
350 350 0 50 50 50, limits 2.5 2.5 2.5 1.5 1.5 0.5, no windows / velocity window / freeze / leak); F clamp 18 N, 9 Nm,
2 Nm about z; tau = J^T F + null-space posture spring (k 20 to the activation pose, critical damping, J^T pseudo-inverse
by damped SVD with lambda 0.01) + C dq + velocity friction compensation (coulomb tanh(dq / 0.02) + beta dq) ; torque
rate limit 1 Nm per ms.
Model = Pinocchio on the same URDF as the C++ (fr3_spacer3.urdf, fingers locked at neutral, frame fr3_hand_tcp,
LOCAL_WORLD_ALIGNED), so M, C dq, J and the TCP pose are the controller's own, not PhysX's.
Not ported (does not change the torque): the momentum observer / external wrench estimate, logging, the joint_position
LLC, reference_pose / control_mode topics (unused by push_c3plus).
"""
import numpy as np
import pinocchio as pin
import torch

URDF = "/home/njohnson/ci_mpc_assets/fr3_spacer3.urdf"
ARM = [f"fr3_joint{i}" for i in range(1, 8)]
# cartesian_impedance_controller.hpp
COULOMB = (1.025412896, 1.259913793, 0.8380147058, 0.96, 1.2928, 0.41525, 0.5341655)
BETA = (1.18, 0.0, 0.55, 0.87, 0.935, 0.54, 0.45)
Q_HOME = (0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4)


class PinModel:
    """Pinocchio model as PinocchioModel (C++): reduced to the 7 arm joints, no armature."""

    def __init__(self, urdf=URDF, ee="fr3_hand_tcp"):
        full = pin.buildModelFromUrdf(urdf)
        lock = [j for j in range(1, full.njoints) if full.names[j] not in ARM]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        self.fid = self.model.getFrameId(ee)
        self.vidx = [self.model.joints[self.model.getJointId(n)].idx_v for n in ARM]
        self.qidx = [self.model.joints[self.model.getJointId(n)].idx_q for n in ARM]
        assert self.vidx == list(range(7)) and self.qidx == list(range(7))

    def compute(self, q, dq):
        """q, dq (N, 7) numpy float64 -> M (N,7,7), c = C dq (N,7), J (N,6,7), pos (N,3), R (N,3,3)."""
        m, d = self.model, self.data
        n = q.shape[0]
        M, c, J = np.empty((n, 7, 7)), np.empty((n, 7)), np.empty((n, 6, 7))
        pos, R = np.empty((n, 3)), np.empty((n, 3, 3))
        for i in range(n):
            pin.crba(m, d, q[i])
            Mi = np.triu(d.M)
            M[i] = Mi + np.triu(Mi, 1).T
            C = pin.computeCoriolisMatrix(m, d, q[i], dq[i])
            c[i] = C @ dq[i]
            pin.computeJointJacobians(m, d, q[i])
            pin.updateFramePlacements(m, d)
            J[i] = pin.getFrameJacobian(m, d, self.fid, pin.LOCAL_WORLD_ALIGNED)
            pos[i] = d.oMf[self.fid].translation
            R[i] = d.oMf[self.fid].rotation
        return M, c, J, pos, R


def _quat_from_R(R):
    """(N,3,3) -> (N,4) x y z w (Eigen's Quaterniond(Matrix3d) algorithm, both branches computed, selected per row)."""
    n = R.shape[0]
    ar = torch.arange(n, device=R.device)
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    # trace > 0 branch
    s1 = torch.sqrt((tr + 1.0).clamp(min=1e-300))
    w1 = 0.5 * s1
    i1 = 0.5 / s1
    q1 = torch.stack(((R[:, 2, 1] - R[:, 1, 2]) * i1, (R[:, 0, 2] - R[:, 2, 0]) * i1, (R[:, 1, 0] - R[:, 0, 1]) * i1, w1), 1)
    # else: a = largest diagonal entry (Eigen's tie rule), b, c the next ones cyclically
    a = torch.where(R[:, 1, 1] > R[:, 0, 0], 1, 0)
    a = torch.where(R[:, 2, 2] > R[ar, a, a], 2, a)
    b, cc = (a + 1) % 3, (a + 2) % 3
    s2 = torch.sqrt((R[ar, a, a] - R[ar, b, b] - R[ar, cc, cc] + 1.0).clamp(min=1e-300))
    va = 0.5 * s2
    i2 = 0.5 / s2
    w2 = (R[ar, cc, b] - R[ar, b, cc]) * i2
    vb = (R[ar, b, a] + R[ar, a, b]) * i2
    vc = (R[ar, cc, a] + R[ar, a, cc]) * i2
    q2 = torch.zeros(n, 4, dtype=R.dtype, device=R.device)
    q2[ar, a], q2[ar, b], q2[ar, cc], q2[:, 3] = va, vb, vc, w2
    return torch.where((tr > 0)[:, None], q1, q2)


def _qmul(a, b):
    """Hamilton product, x y z w."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), -1)


class BatchedCIC:
    def __init__(self, n, device="cpu", dt=1.0 / 240.0, posture_k=20.0, mpc_timeout=0.05,
                 trans_d_scale=0.5, rot_d_scale=0.325, rz_floor=0.25,
                 integrator_weights=(350.0, 350.0, 0.0, 50.0, 50.0, 50.0),
                 integrator_limits=(2.5, 2.5, 2.5, 1.5, 1.5, 0.5), integral_off_leak=5.0,
                 friction_vel_eps=0.02, friction_scale=1.0, delta_tau_max=1.0, model=None):
        f = dict(device=device, dtype=torch.float64)
        self.n, self.dev, self.dt, self.f = n, device, dt, f
        self.model = model or PinModel()
        self.posture_k, self.timeout = posture_k, mpc_timeout
        self.tds, self.rds, self.rzf = trans_d_scale, rot_d_scale, rz_floor
        self.wI, self.limI = torch.tensor(integrator_weights, **f), torch.tensor(integrator_limits, **f)
        self.off_leak = integral_off_leak
        self.coulomb = friction_scale * torch.tensor(COULOMB, **f)
        self.beta = friction_scale * torch.tensor(BETA, **f)
        self.vel_eps, self.max_step = friction_vel_eps, delta_tau_max * dt / 0.001
        self.dtau_max = delta_tau_max
        self.f_clamp = torch.tensor((18.0, 18.0, 18.0, 9.0, 9.0, 2.0), **f)
        z = lambda *s: torch.zeros(n, *s, **f)  # noqa: E731
        # controller state
        self.pos_d, self.quat_d = z(3), z(4)
        self.twist_d, self.F_ff, self.D_cmd = z(6), z(6), z(6)
        self.D_set = torch.zeros(n, dtype=torch.bool, device=device)
        self.K0 = torch.tensor((2500.0, 2500.0, 1000.0, 130.0, 130.0, 45.0), **f)   # config stiffness
        self.K = self.K0.repeat(n, 1)
        self.integral_enabled = torch.ones(n, dtype=torch.bool, device=device)
        self.mpc_active = torch.zeros(n, dtype=torch.bool, device=device)
        self.mpc_age = z()
        self.I, self.tau_prev, self.q_posture = z(6), z(7), z(7)
        self.last = {}

    # ---- lifecycle
    def activate(self, env_ids, q, dq, tau_prev=None, q_posture=None, K=None):
        """on_activate (hold the current pose, clean torque / integral) or a reset to a logged state: tau_prev = the
        last applied torque, q_posture = the posture target (C++: q at activation), K = the current stiffness."""
        M, c, J, pos, R = self.model.compute(q[env_ids].cpu().numpy(), dq[env_ids].cpu().numpy())
        t = lambda x: torch.as_tensor(x, **self.f)  # noqa: E731
        self.pos_d[env_ids] = t(pos)
        self.quat_d[env_ids] = _quat_from_R(t(R))
        for x in (self.twist_d, self.F_ff, self.D_cmd, self.I, self.mpc_age):
            x[env_ids] = 0.0
        self.tau_prev[env_ids] = 0.0 if tau_prev is None else tau_prev[env_ids].to(**self.f)
        self.q_posture[env_ids] = (q[env_ids] if q_posture is None else q_posture[env_ids]).to(**self.f)
        # per-env reset: back to the config stiffness unless a logged one is given (a command's K persisted before)
        self.K[env_ids] = self.K0 if K is None else K[env_ids].to(**self.f)
        self.D_set[env_ids] = False
        self.mpc_active[env_ids] = False
        self.integral_enabled[env_ids] = True

    def command(self, mask, pose_p, pose_q_xyzw, twist, wrench, stiffness, damping, integral):
        """A NEW MpcCommand for the envs in mask (bool (N,)); tensors (N, k) (rows outside mask ignored)."""
        m = mask
        if not bool(m.any()):
            return
        self.mpc_age[m] = 0.0
        self.mpc_active[m] = True
        self.pos_d[m] = pose_p[m].to(**self.f)
        qn = pose_q_xyzw[m].to(**self.f)
        nq = qn.norm(dim=1, keepdim=True)
        ok = nq[:, 0] > 1e-6
        qd = self.quat_d[m]
        qd[ok] = qn[ok] / nq[ok]
        self.quat_d[m] = qd
        self.twist_d[m] = twist[m].to(**self.f)
        self.F_ff[m] = wrench[m].to(**self.f)
        k = stiffness[m].to(**self.f)
        kset = (k != 0).any(1)
        Km = self.K[m]
        Km[kset] = k[kset]
        self.K[m] = Km
        d = damping[m].to(**self.f)
        self.D_cmd[m] = d
        self.D_set[m] = (d != 0).any(1)
        self.integral_enabled[m] = integral[m].to(torch.bool)

    # ---- one control cycle
    def set_dt(self, dt):
        """the C++ uses the MEASURED controller period (dt_ = period.seconds(), <= 0 or > 0.1 -> 0.001) for the integral,
        the integral decay, mpc_age and the torque-rate limit. Isaac ros2_control: /clock advances once per 60 Hz frame,
        so the period is 1/60 on one physics step of four and 0 -> 0.001 on the other three."""
        if dt <= 0.0 or dt > 0.1:
            dt = 0.001
        self.dt = dt
        self.max_step = self.dtau_max * dt / 0.001

    def step(self, q, dq, new_cmd_mask=None, model_out=None):
        """q, dq (N, 7) -> tau (N, 7). new_cmd_mask: envs that got a new command THIS cycle (command() called before);
        the others age their command and may time out. model_out: precomputed self.model.compute(q, dq) (e.g. one row
        broadcast when all rows share the state)."""
        f = self.f
        q, dq = q.to(**f), dq.to(**f)
        Mn, cn, Jn, posn, Rn = self.model.compute(q.cpu().numpy(), dq.cpu().numpy()) if model_out is None else model_out
        t = lambda x: torch.as_tensor(x, **f)  # noqa: E731
        M, cor, J, pos, R = t(Mn), t(cn), t(Jn), t(posn), t(Rn)
        quat = _quat_from_R(R)
        # timeout (C++: in the same update, before the error)
        fresh = torch.zeros(self.n, dtype=torch.bool, device=self.dev) if new_cmd_mask is None else new_cmd_mask
        aging = self.mpc_active & ~fresh
        self.mpc_age = torch.where(aging, self.mpc_age + self.dt, self.mpc_age)
        to = aging & (self.mpc_age > self.timeout)
        if bool(to.any()):
            self.mpc_active[to] = False
            self.pos_d[to], self.quat_d[to] = pos[to], quat[to]
            self.twist_d[to], self.F_ff[to] = 0.0, 0.0
            self.D_set[to] = False
            self.integral_enabled[to] = True
            self.I[to] = 0.0
        # error
        e = torch.empty(self.n, 6, **f)
        e[:, :3] = pos - self.pos_d
        flip = (self.quat_d * quat).sum(1) < 0
        qo = torch.where(flip[:, None], -quat, quat)
        qinv = torch.cat((-qo[:, :3], qo[:, 3:]), 1)          # unit quaternion
        eq = _qmul(qinv, self.quat_d)
        e[:, 3:] = -(R @ eq[:, :3, None])[..., 0]
        # damping
        Minv = torch.linalg.inv(M)
        Lam = torch.linalg.inv(J @ Minv @ J.transpose(1, 2))
        Kc = self.K.clamp(min=0.0)
        D = 2.0 * Kc.sqrt() * torch.diagonal(Lam, dim1=1, dim2=2).clamp(min=0.0).sqrt()
        D[:, :3] *= self.tds
        D[:, 3:] *= self.rds
        D[:, 5] = torch.maximum(D[:, 5], self.rzf * 2 * self.K[:, 5].sqrt())
        D = torch.where((self.mpc_active & self.D_set)[:, None], self.D_cmd, D)
        # integral
        decay = torch.exp(torch.tensor(-self.off_leak * self.dt, **f))
        self.I = torch.where(self.integral_enabled[:, None], self.I + self.wI * e * self.dt, self.I * decay)
        self.I = torch.maximum(torch.minimum(self.I, self.limI), -self.limI)
        # task force
        v = (J @ dq[..., None])[..., 0]
        F = -(D * (v - self.twist_d) + self.K * e + self.I) + self.F_ff
        F = torch.maximum(torch.minimum(F, self.f_clamp), -self.f_clamp)
        tau_imp = (J.transpose(1, 2) @ F[..., None])[..., 0]
        # null space: (I - J^T pinv(J^T)) (k (q_d - q) - 2 sqrt(k) dq), pinv by damped SVD (lambda 0.01)
        Jt = J.transpose(1, 2)                                   # (N, 7, 6)
        U, S, Vh = torch.linalg.svd(Jt, full_matrices=False)    # Jt = U diag(S) Vh
        lam = 0.01
        Sp = S / (S * S + lam * lam)
        Jt_pinv = Vh.transpose(1, 2) @ torch.diag_embed(Sp) @ U.transpose(1, 2)   # (N, 6, 7)
        Nproj = torch.eye(7, **f) - Jt @ Jt_pinv
        k = self.posture_k
        tau_ns = (Nproj @ (k * (self.q_posture - q) - 2.0 * np.sqrt(k) * dq)[..., None])[..., 0]
        tau_f = self.coulomb * torch.tanh(dq / self.vel_eps) + self.beta * dq
        tau = tau_imp + tau_ns + cor + tau_f
        tau = self.tau_prev + torch.clamp(tau - self.tau_prev, -self.max_step, self.max_step)
        self.tau_prev = tau
        self.last = dict(pos=pos, R=R, e=e, F=F, D=D, tau_ns=tau_ns)
        return tau
