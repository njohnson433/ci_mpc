#!/usr/bin/env python3
"""CI-MPC stage B2 on the real FR3: the coupled operational-space arm model, fitted on arm_id_real.py arm data
(armid_1639: per axis x y z rx ry rz steps +-1 cm / +-0.05 rad, then sines 0.3-5 Hz; integral off).
Model (6D, world frame, the TCP of the Desk profile; b2a2_predict.py's arm, plus rotation and the real controller):
    S Lambda(q) S v' = clip(-D (v - v_d) - K e(x, u)) + Jbar^T (tau_ns + tau_fc - tau_f) + b
  e: the controller's pose error (position; -R vec(quat(R)^-1 q_d), i.e. sin(theta / 2) for the rotation);
  K, D: the commanded values (cmd_K / cmd_D, MPC damping overrides the controller's 2 sqrt(K Lambda));
  clip: +-18 N, +-9 Nm, rz +-2 Nm; tau_ns = (I - J^T pinv_0.2(J^T)) (-2.0 dq) (nullspace_damping);
  tau_fc: the controller's hybrid friction compensation (0.75 moving / 0.5 at rest, real_robot_controllers.yaml);
  tau_f: the true joint friction, fitted: c_i F_c,i tanh(dq_i / eps) + s_v beta_i dq_i (F_c, beta = the identified
  values the controller uses); Jbar = M^-1 J^T Lambda; Lambda = (J (M + diag(a))^-1 J^T)^-1 with fitted joint armatures
  a (--inertia armature, default; URDF M has no rotor inertia) or S Lambda_URDF S, S = diag(sqrt s_t x3, sqrt s_r x3)
  (--inertia scale); b: 6 fitted constant wrenches. Lambda, J, M at the logged q of each sample; the joint
  velocity is dq_log + Jbar (v - v_log) (nullspace motion from the log). Semi-implicit Euler at the robot-state rate
  (1 kHz) with the damper implicit.
Fit (least squares): one-step (0.1 s) pose errors, every --stride s inside the step segments. Score: the sine
segments (validation): one-step and 0.6 s RMS, and gain / phase of the whole simulated segment vs the measured one
(and vs the command). Windows within +-0.2 s of a sender stall (command gap > 20 ms) are masked.
Checks first: the reconstructed controller torque vs the logged tau_J_d (catches frame / sign / convention bugs).
    python3 scripts/real/arm_model_fit.py ~/ci_mpc_runs/real/mpc_free/armid_1639 [--out DIR]
Light: single thread (set OMP / MKL threads to 1 before numpy), a few minutes.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pinocchio as pin  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner.ee_model import EeModel  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("run", help="arm_id_real.py arm output (raw.npz + arm_id.json)")
p.add_argument("--out", default="", help="results dir (default: <run>/arm_model)")
p.add_argument("--horizon", type=float, default=0.1, help="one-step horizon [s] (B2a: 0.1)")
p.add_argument("--long", type=float, default=0.6, help="multi-step horizon [s] (the MPC horizon)")
p.add_argument("--stride", type=float, default=0.05, help="window start spacing [s]")
p.add_argument("--stall-gap", type=float, default=0.02, help="command gap counted as a sender stall [s]")
p.add_argument("--stall-pad", type=float, default=0.2, help="mask +- this around a stall [s]")
p.add_argument("--rot-weight", type=float, default=0.1, help="fit weight: 1 mrad counts as this many mm")
p.add_argument("--max-nfev", type=int, default=60)
p.add_argument("--frozen", default="", help="arm_model.json of an earlier fit: score its theta on this run, no refit\n"
               "(re-validation of the armid_1639 model on fresh data)")
p.add_argument("--cmd-delay", type=float, default=0.0,
               help="the controller applies a command this long after its logged send time [s] (transport delay)")
p.add_argument("--inertia", default="armature", choices=["armature", "scale"],
               help="fitted inertia: per-joint armature a_i (Lambda from M + diag(a); the real j7 has 0.046 kg m^2,\n"
                    "real_fr3_20261028.yaml) or two Lambda scales (translation / rotation)")
p.add_argument("--controller-yaml", default=os.path.join(HERE, "..", "..", "..", "cartesian_impedance_control", "config",
                                                          "real_robot_controllers.yaml"))
args = p.parse_args()
OUT = args.out or os.path.join(args.run, "arm_model")
os.makedirs(OUT, exist_ok=True)


# --- controller parameters (real_robot_controllers.yaml; flat "key: value" lines)
def ctrl_params(path):
    P = {}
    for line in open(path):
        s = line.split("#")[0].strip()
        if ":" in s:
            k, v = s.split(":", 1)
            v = v.strip()
            if v:
                try:
                    P[k.strip()] = json.loads(v)
                except ValueError:
                    P[k.strip()] = v
    return P


CP = ctrl_params(args.controller_yaml)
assert CP["friction_compensation"] == "hybrid", CP["friction_compensation"]
FC = np.array(CP["friction_coulomb"])
BETA = np.array(CP["friction_viscous"])
SC, SR = CP["friction_scale"], CP["friction_scale_rest"]
TAU_EPS, VEL_EPS = CP.get("friction_tau_eps", 0.3), CP.get("friction_vel_eps", 0.02)
NS_D = CP["nullspace_damping"]
TAU_OFF = np.array(CP["joint_torque_offset"])
F_LIM = np.array([18.0, 18.0, 18.0, 9.0, 9.0, 2.0])

# --- data
raw = np.load(os.path.join(args.run, "raw.npz"))
meta = json.load(open(os.path.join(args.run, "arm_id.json")))
assert not meta["integral_enabled"] and not bool(raw["cmd_integral"]), "integral on: not modelled here"
t = raw["rs_t"]
q_log, dq_log, tauJd = raw["rs_q"], raw["rs_dq"], raw["rs_tau_J_d"]
N = len(t)
dt_rs = np.diff(t)
DT = float(np.median(dt_rs))
K6, D6 = raw["cmd_K"].astype(float), raw["cmd_D"].astype(float)
# the command the controller holds at each robot-state sample (zero-order hold on the receive times)
ci = np.clip(np.searchsorted(raw["cmd_t"] + args.cmd_delay, t, side="right") - 1, 0, len(raw["cmd_t"]) - 1)
u_p = raw["cmd_pose"][ci, :3]
u_qwxyz = raw["cmd_pose"][ci, 3:]
u_R = np.stack([pin.Quaternion(w, x, y, z).normalized().toRotationMatrix() for w, x, y, z in u_qwxyz])
u_tw = raw["cmd_twist"][ci]
c0 = np.clip(np.searchsorted(raw["cmd_t"], t, side="right") - 1, 0, len(raw["cmd_t"]) - 1)  # undelayed: gain reference
# sender stalls (the controller holds the current pose after mpc_timeout 50 ms: not this model)
gap = np.diff(raw["cmd_t"])
stalls = [(raw["cmd_t"][i], raw["cmd_t"][i + 1]) for i in np.nonzero(gap > args.stall_gap)[0]]
bad = np.zeros(N, bool)
for a, b_ in stalls:
    bad |= (t > a - args.stall_pad) & (t < b_ + args.stall_pad)
bad |= raw["rs_mode"] != 2  # not in Move
bad[1:] |= dt_rs > 5 * DT  # robot-state drop-outs
print(f"{N} robot-state samples, dt {DT * 1e3:.2f} ms; {len(stalls)} sender stalls "
      f"({', '.join(f'{(b_ - a) * 1e3:.0f}' for a, b_ in stalls)} ms) -> {bad.mean() * 100:.1f} % masked", flush=True)

# --- kinematics / dynamics along the log (pinocchio, the controller's reduction, Desk TCP)
ee = EeModel(meta["args"]["urdf"], ee_profile=meta["args"]["ee_profile"])
m, d = ee.model, ee.data
P = np.zeros((N, 3))
R = np.zeros((N, 3, 3))
J = np.zeros((N, 6, 7))
Lam = np.zeros((N, 6, 6))
Mq = np.zeros((N, 7, 7))
JbT = np.zeros((N, 6, 7))  # Jbar^T = Lambda J M^-1
Nns = np.zeros((N, 7, 7))  # I - J^T pinv_0.2(J^T)
cor = np.zeros((N, 7))
for k in range(N):
    q = q_log[k]
    pin.computeJointJacobians(m, d, q)
    pin.framesForwardKinematics(m, d, q)
    Jk = pin.getFrameJacobian(m, d, ee.ee, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    M = pin.crba(m, d, q)
    M = np.triu(M) + np.triu(M, 1).T
    MiJT = np.linalg.solve(M, Jk.T)
    L = np.linalg.inv(Jk @ MiJT)
    P[k], R[k], J[k], Lam[k], Mq[k] = d.oMf[ee.ee].translation, d.oMf[ee.ee].rotation, Jk, L, M
    JbT[k] = L @ MiJT.T
    U, s, Vt = np.linalg.svd(Jk.T, full_matrices=False)  # damped pinv of J^T (controller pseudoInverse, lambda 0.2)
    Nns[k] = np.eye(7) - Jk.T @ (Vt.T @ np.diag(s / (s * s + 0.04)) @ U.T)
    cor[k] = pin.nonLinearEffects(m, d, q, dq_log[k]) - pin.computeGeneralizedGravity(m, d, q)
V = np.einsum("nij,nj->ni", J, dq_log)
print("pinocchio along the log done", flush=True)


def quat_vec(Rm):
    """xyz of the unit quaternion of Rm (..., 3, 3), w >= 0 (sign fixed against identity)."""
    tr = np.trace(Rm, axis1=-2, axis2=-1)
    w = 0.5 * np.sqrt(np.maximum(1.0 + tr, 1e-12))
    v = np.stack([Rm[..., 2, 1] - Rm[..., 1, 2], Rm[..., 0, 2] - Rm[..., 2, 0], Rm[..., 1, 0] - Rm[..., 0, 1]], -1)
    return v / (4.0 * w[..., None])


def pose_err(p_, R_, k):
    """the controller's error: [p - p_d; -R vec(quat(R)^-1 q_d)] (q_d sign-aligned, so vec of R^T R_d with w >= 0)"""
    e_r = -np.einsum("...ij,...j->...i", R_, quat_vec(np.einsum("...ji,...jk->...ik", R_, u_R[k])))
    return np.concatenate([p_ - u_p[k], e_r], -1)


def ctrl(p_, R_, v, dq, k):
    """-> (F_imp clamped, tau_fc, tau_ns) of the controller at samples k with state (p, R, v), joint velocity dq"""
    F = np.clip(-(D6 * (v - u_tw[k]) + K6 * pose_err(p_, R_, k)), -F_LIM, F_LIM)
    tau_imp = np.einsum("...ji,...j->...i", J[k], F)
    s = np.tanh(dq / VEL_EPS)
    tau_fc = FC * (SC * s + (1.0 - np.abs(s)) * SR * np.tanh(tau_imp / TAU_EPS)) + SC * BETA * dq
    tau_ns = np.einsum("...ij,...j->...i", Nns[k], -NS_D * dq)
    return F, tau_imp, tau_fc, tau_ns


# --- check: the reconstructed command torque (no gravity) vs the logged tau_J_d
k_all = np.arange(N)
F_r, ti_r, tfc_r, tns_r = ctrl(P, R, V, dq_log, k_all)
tau_rec = ti_r + tns_r + cor + tfc_r + TAU_OFF
res_tau = tauJd - tau_rec
ok = ~bad
chk = {"tauJd_rms": np.sqrt((tauJd[ok] ** 2).mean(0)).round(3).tolist(),
       "residual_rms": np.sqrt((res_tau[ok] ** 2).mean(0)).round(3).tolist(),
       "residual_median": np.median(res_tau[ok], 0).round(3).tolist()}
print("controller reconstruction vs tau_J_d [Nm] per joint:\n"
      f"  tau_J_d rms   {chk['tauJd_rms']}\n  residual rms  {chk['residual_rms']}\n  residual med  {chk['residual_median']}",
      flush=True)

# --- windows
segs = [s for s in meta["segments"] if "axis" in s]
steps_ = [s for s in segs if "_step" in s["name"]]
sines = [s for s in segs if "_sin" in s["name"] and "settle" not in s["name"]]
chirps = [s for s in segs if "_chirp" in s["name"] and "settle" not in s["name"]]  # arm_id_real.py --chirp-axes
cum_bad = np.concatenate([[0], np.cumsum(bad)])


def windows(seglist, H):
    n = int(round(H / DT))
    st = int(round(args.stride / DT))
    out = []
    for s in seglist:
        i0, i1 = np.searchsorted(t, s["t0"]), np.searchsorted(t, s["t1"])
        for i in range(i0, i1 - n, st):
            if cum_bad[i + n + 1] - cum_bad[i] == 0:
                out.append(i)
    return np.array(out, int), n


def simulate(theta, idx, n, keep=False):
    """batched rollouts from the logged state at idx over n samples; -> final (p, R) (or every sample if keep)"""
    c, eps, sv, iner, b = unpack(theta)
    p_, R_, v = P[idx].copy(), R[idx].copy(), V[idx].copy()
    traj = []
    for j in range(n):
        k = idx + j
        if args.inertia == "armature":
            Mi = np.linalg.inv(Mq[k] + np.diag(iner))
            L = np.linalg.inv(J[k] @ Mi @ np.transpose(J[k], (0, 2, 1)))
            jbt = L @ J[k] @ Mi
        else:
            Ssq = np.sqrt(np.r_[[iner[0]] * 3, [iner[1]] * 3])
            L, jbt = Ssq[:, None] * Lam[k] * Ssq[None, :], JbT[k]  # Jbar^T unscaled (diagnostic model)
        dq = dq_log[k] + np.einsum("nji,nj->ni", jbt, v - V[k])  # dq = Jbar v (+ the logged nullspace motion)
        F, _, tau_fc, tau_ns = ctrl(p_, R_, v, dq, k)
        tau_f = c * FC * np.tanh(dq / eps) + sv * BETA * dq
        Ftot = F + np.einsum("nij,nj->ni", jbt, tau_ns + tau_fc - tau_f) + b
        A = L + DT * np.diag(D6)  # damper implicit (D v at v_new)
        h = dt_rs[np.minimum(k, N - 2)][:, None]
        v = v + np.linalg.solve(A, (h * Ftot)[..., None])[..., 0]
        p_ = p_ + v[:, :3] * h
        w = v[:, 3:] * h
        th = np.linalg.norm(w, axis=1)
        Kx = np.zeros((len(idx), 3, 3))
        Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 2] = -w[:, 2], w[:, 1], -w[:, 0]
        Kx = Kx - np.transpose(Kx, (0, 2, 1))
        th_ = np.maximum(th, 1e-12)[:, None, None]
        Rw = np.eye(3) + np.sin(th_) / th_ * Kx + (1 - np.cos(th_)) / th_ ** 2 * (Kx @ Kx)
        R_ = Rw @ R_
        if keep:
            traj.append((p_.copy(), R_.copy()))
    return traj if keep else (p_, R_)


def errors(theta, idx, n):
    p_, R_ = simulate(theta, idx, n)
    ep = (p_ - P[idx + n]) * 1e3  # mm
    Rerr = np.einsum("nij,nkj->nik", R_, R[idx + n])
    er = np.stack([pin.log3(r) for r in Rerr]) * 1e3  # mrad
    return ep, er


def zero_order(idx, n):
    """baseline: the pose stays where it is"""
    ep = (P[idx] - P[idx + n]) * 1e3
    er = np.stack([pin.log3(a @ b_.T) for a, b_ in zip(R[idx], R[idx + n])]) * 1e3
    return ep, er


def rms(x):
    return np.sqrt((x ** 2).mean(0))


# --- fit on the steps
fit_idx, n1 = windows(steps_, args.horizon)
print(f"fit: {len(fit_idx)} step windows of {n1} samples", flush=True)
NI = 7 if args.inertia == "armature" else 2


def unpack(theta):
    return theta[0:7], theta[7], theta[8], theta[9:9 + NI], theta[9 + NI:15 + NI]


# residual friction 1 - 0.75; armature: j7 the identified 0.046, the others a guess; scale: the URDF Lambda
iner0, ilo, ihi, isc = ((np.r_[np.full(6, 0.05), 0.046], np.zeros(7), np.full(7, 1.0), np.full(7, 0.02)) if NI == 7 else
                        (np.ones(2), np.full(2, 0.3), np.full(2, 3.0), np.full(2, 0.2)))
theta0 = np.r_[np.full(7, 0.25), 0.01, 0.25, iner0, np.zeros(6)]
lo = np.r_[np.zeros(7), 0.003, 0.0, ilo, [-10.0] * 3, [-2.0] * 3]
hi = np.r_[np.full(7, 3.0), 0.1, 3.0, ihi, [10.0] * 3, [2.0] * 3]


def resid(theta):
    ep, er = errors(theta, fit_idx, n1)
    return np.concatenate([ep.ravel(), args.rot_weight * er.ravel()])


r0 = resid(theta0)
print(f"theta0 cost {0.5 * (r0 ** 2).sum():.1f}", flush=True)
names = ([f"c{i + 1}" for i in range(7)] + ["eps", "s_visc"]
         + ([f"a{i + 1}" for i in range(7)] if NI == 7 else ["s_lam_t", "s_lam_r"]) + ["bx", "by", "bz", "brx", "bry", "brz"])
if args.frozen:
    fz = json.load(open(args.frozen))
    assert fz["inertia"] == args.inertia and fz.get("cmd_delay", 0.0) == args.cmd_delay, "frozen model: other settings"
    th = np.array([fz["theta"][a] for a in names])
    sol = type("Frozen", (), {"cost": 0.5 * float((resid(th) ** 2).sum())})()
    print(f"frozen theta from {args.frozen} (no fit)", flush=True)
else:
    sol = least_squares(resid, theta0, bounds=(lo, hi), x_scale=np.r_[np.full(7, 0.1), 0.005, 0.1, isc, [1.0] * 3, [0.1] * 3],
                        max_nfev=args.max_nfev, verbose=1)
    th = sol.x
print("fitted: " + ", ".join(f"{a} {v:.4g}" for a, v in zip(names, th)), flush=True)


def score(idx, n, theta):
    ep, er = errors(theta, idx, n)
    zp, zr = zero_order(idx, n)
    return {"n": int(len(idx)), "pos_rms_mm": rms(ep).round(4).tolist(), "rot_rms_mrad": rms(er).round(3).tolist(),
            "hold_pos_rms_mm": rms(zp).round(4).tolist(), "hold_rot_rms_mrad": rms(zr).round(3).tolist()}


res = {"run": args.run, "frozen": args.frozen, "inertia": args.inertia, "cmd_delay": args.cmd_delay, "controller": os.path.abspath(args.controller_yaml), "check_tau_J_d": chk,
       "stalls_ms": [round((b_ - a) * 1e3, 1) for a, b_ in stalls], "masked_frac": float(bad.mean()),
       "theta": dict(zip(names, map(float, th))), "fit_cost": float(sol.cost), "theta0_cost": float(0.5 * (r0 ** 2).sum())}
sin_idx, _ = windows(sines, args.horizon)
sin_idx6, n6 = windows(sines, args.long)
fit_idx6, _ = windows(steps_, args.long)
res["steps_1step"] = score(fit_idx, n1, th)
res["steps_long"] = score(fit_idx6, n6, th)
res["sines_1step"] = score(sin_idx, n1, th)
res["sines_long"] = score(sin_idx6, n6, th)
res["sines_1step_theta0"] = score(sin_idx, n1, theta0)
sets = ["steps_1step", "steps_long", "sines_1step", "sines_long", "sines_1step_theta0"]
if chirps:
    res["chirps_1step"] = score(windows(chirps, args.horizon)[0], n1, th)
    res["chirps_long"] = score(windows(chirps, args.long)[0], n6, th)
    sets += ["chirps_1step", "chirps_long"]
for k_ in sets:
    s = res[k_]
    print(f"{k_:20s} n {s['n']:5d}  pos rms {s['pos_rms_mm']} mm (hold {s['hold_pos_rms_mm']}), "
          f"rot rms {s['rot_rms_mrad']} mrad (hold {s['hold_rot_rms_mrad']})", flush=True)


# --- sines: gain / phase of the whole segment (from its start, open loop), measured vs model, both vs the command
def sinefit(tt, y, f):
    A = np.column_stack([np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt), np.ones_like(tt), tt])
    c_ = np.linalg.lstsq(A, y, rcond=None)[0]
    return complex(c_[0], c_[1])  # a sin + b cos = Im((a + i b) e^{i w t})... phase = angle(a + i b)


def axis_disp(p_, R_, ax, k0):
    if ax < 3:
        return p_[:, ax] - P[k0, ax]
    return np.stack([pin.log3(r @ R[k0].T) for r in R_])[:, ax - 3]


gp = []
for s in sines:
    i0, i1 = np.searchsorted(t, s["t0"]), np.searchsorted(t, s["t1"])
    ax, f = s["axis"], s["freq"]
    T_ = t[i1 - 1] - t[i0]
    inner = (t[i0:i1] > t[i0] + 0.5 + 1.0 / f) & (t[i0:i1] < t[i0] + T_ - 0.5)  # skip the ramps and the first cycle
    nb = int(bad[i0:i1].sum())
    traj = simulate(th, np.array([i0]), i1 - i0 - 1, keep=True)
    ps = np.concatenate([P[i0:i0 + 1]] + [a[0] for a in traj])
    Rs = np.concatenate([R[i0:i0 + 1]] + [a[1] for a in traj])
    tt = t[i0:i1][inner]
    y_meas = axis_disp(P[i0:i1], R[i0:i1], ax, i0)[inner]
    y_mod = axis_disp(ps, Rs, ax, i0)[inner]
    u_R0 = np.stack([pin.Quaternion(w, x, y, z).normalized().toRotationMatrix() for w, x, y, z in raw["cmd_pose"][c0[i0:i1], 3:]])
    y_cmd = axis_disp(raw["cmd_pose"][c0[i0:i1], :3], u_R0, ax, i0)[inner]
    cm, cmo, cc = sinefit(tt, y_meas, f), sinefit(tt, y_mod, f), sinefit(tt, y_cmd, f)
    row = {"name": s["name"], "axis": ax, "freq": f, "masked_samples": nb,
           "gain_meas": abs(cm / cc), "phase_meas_deg": float(np.degrees(np.angle(cm / cc))),
           "gain_model": abs(cmo / cc), "phase_model_deg": float(np.degrees(np.angle(cmo / cc))),
           "track_rms_model_vs_meas": float(rms(y_mod - y_meas) * (1e3 if ax < 3 else 1e3))}
    gp.append(row)
    print(f"{s['name']:10s} gain meas {row['gain_meas']:.3f} model {row['gain_model']:.3f}  phase meas "
          f"{row['phase_meas_deg']:+6.1f} model {row['phase_model_deg']:+6.1f} deg  model-vs-meas rms "
          f"{row['track_rms_model_vs_meas']:.3f} {'mm' if ax < 3 else 'mrad'}{'  (stall masked: %d)' % nb if nb else ''}",
          flush=True)
res["sine_gain_phase"] = gp
json.dump(res, open(os.path.join(OUT, "arm_model.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "tau_check.npz"), t=t, tau_J_d=tauJd, tau_rec=tau_rec, bad=bad)
print(f"-> {OUT}/arm_model.json", flush=True)
