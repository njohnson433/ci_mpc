"""(src-88 2026-12-03) Honest quasi-static rollout of a PLANNED pusher path, for scoring C3+ candidate spots
(cp.rank_rollout = "qs", hook in controller.py by src-99).

Why: the C3+ plan's own state trajectory, and the LCS rollout of its inputs, forecast pin motion that the planner's own
contact model forbids (phantom forecasts: unconverged ADMM leaves fake table force; PROGRESS 12-01 / 12-02). On the
logged robot decisions of 12-02 / 12-03, 53-65 % of the solves where C3 stayed on a contact forecast >= 3 mm of pin
travel while the pin moved < 1 mm (PROGRESS 12-03 "model-error track step 5"). This rollout cannot move the object
without contact: the object moves only when the pusher path pushes INTO it.

Model (offline on clean real pushes, PROGRESS 12-03 steps 2 / 4: the best single predictor on both days, significantly
better than the planner LCS; direction error 6-7 vs 16 deg; no table-friction magnitude, no per-object constant):
  * contact geometry = the planner's ObjectGeometry (nearest_to_sphere, primitives from the object spec), gap =
    phi - ee_radius;
  * de-penetration at the start: a measured pusher inside the object is a perception / latency error, so the whole
    pusher path is shifted out along the contact normal by the penetration (without it the contact normal is wrong;
    on 12-03 the tip sat p50 2.9 mm inside the raw track);
  * quasi-static pusher-slider (Mason; Lynch & Mason 1996; Hogan & Rodriguez 2016): ellipsoidal limit surface about
    the centre of friction = the object's COM (planar), radius c = mean distance from the COM over the footprint of
    the ground-supporting parts (uniform pressure); pusher-object friction mu_ee: sticking inside the motion cone,
    sliding on its edge otherwise; the pusher's normal advance sets the magnitude. Only the table-friction
    DISTRIBUTION enters (c), never its magnitude.
Scope: the pushed object only (object-object contacts are not modelled here; the controller's neighbour term applies
to the returned states as for the LCS rollout).

    python -m ci_mpc_planner.c3plus.qs_rollout      (selftest)
"""
import math

import numpy as np

from .lcs import IPE, IPO, IQ, IVE, IVO, IW, quat_to_mat, quat_yaw, yaw_of


def support_radius(geom, n=21):
    """c = mean |r - com| over the footprint of the ground-supporting parts (all parts if none is flagged)."""
    parts = [p for p in geom.obj.parts if getattr(p, "support", True)] or list(geom.obj.parts)
    pts = []
    for p in parts:
        if p.kind == "box":
            hx, hy = p.size[0], p.size[1]
            xs, ys = np.meshgrid(np.linspace(-hx, hx, n), np.linspace(-hy, hy, n))
            pts.append(np.c_[xs.ravel() + p.pos[0], ys.ravel() + p.pos[1]])
        else:
            r = p.size[0]
            xs, ys = np.meshgrid(np.linspace(-r, r, n), np.linspace(-r, r, n))
            m = xs ** 2 + ys ** 2 <= r * r
            pts.append(np.c_[xs[m] + p.pos[0], ys[m] + p.pos[1]])
    P = np.vstack(pts)
    return float(np.mean(np.linalg.norm(P - np.asarray(geom.com)[:2], axis=1)))


def _contact(geom, tip_w, pose, z_o, ee_radius):
    """gap, contact point (world xy), inward normal (pusher -> object, unit xy) for a planar object pose (x, y, yaw)."""
    R = quat_to_mat(quat_yaw(pose[2]))
    p_o = np.array([pose[0], pose[1], z_o])
    phi, q_w, n = geom.nearest_to_sphere(np.asarray(tip_w, float), R, p_o)
    n = np.asarray(n, float)[:2]
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        d = p_o[:2] - np.asarray(tip_w, float)[:2]
        n, nn = d, max(float(np.linalg.norm(d)), 1e-9)
    return float(phi - ee_radius), np.asarray(q_w, float)[:2], n / nn


def qs_step(geom, pose, tip0, tip1, z_o, ee_radius, mu, c):
    """One quasi-static step of the object pose (x, y, yaw) for the pusher moving tip0 -> tip1 (world, 3D)."""
    g, cpt, n_in = _contact(geom, tip1, pose, z_o, ee_radius)
    if g > 0:
        return pose
    dv = (np.asarray(tip1, float) - np.asarray(tip0, float))[:2]
    if dv @ n_in <= 0:
        return pose
    cy, sy = math.cos(pose[2]), math.sin(pose[2])
    Rw = np.array([[cy, -sy], [sy, cy]])
    com_b = np.asarray(geom.com, float)[:2]
    pb = Rw.T @ (cpt - np.asarray(pose[:2])) - com_b              # contact point relative to the COF, body frame
    nb = Rw.T @ n_in
    tb = np.array([-nb[1], nb[0]])
    vb = Rw.T @ dv
    A = np.diag([1.0, 1.0, 1.0 / (c * c)])
    Jc = np.array([[1.0, 0.0, -pb[1]], [0.0, 1.0, pb[0]]])
    f = np.linalg.solve(Jc @ A @ Jc.T, vb)
    fn, ft = f @ nb, f @ tb
    if fn > 0 and abs(ft) <= mu * fn:
        V = A @ Jc.T @ f
    else:
        fe = nb + math.copysign(mu, ft) * tb
        Ve = A @ Jc.T @ fe
        vn = (Jc @ Ve) @ nb
        if vn <= 1e-12:
            return pose
        V = Ve * ((vb @ nb) / vn)
    v_origin = V[:2] + V[2] * np.array([com_b[1], -com_b[0]])     # v_cof + w x (origin - cof), origin - cof = -com_b
    out = np.array(pose, float).copy()
    out[:2] += Rw @ v_origin
    out[2] += V[2]
    return out


def rollout(x0, tip_path, geom, ee_radius, mu_ee, sub=4, depenetrate=True):
    """Object poses (len(tip_path), 3) = (x, y, yaw) along a planned pusher path tip_path (K, 3) in the planner's frame
    (same frame as x0[IPE] / x0[IPO]); row 0 = the start pose. sub: linear sub-steps per path segment."""
    tip = np.array(tip_path, float).copy()
    z_o = float(x0[IPO][2])
    pose = np.array([x0[IPO][0], x0[IPO][1], yaw_of(np.asarray(x0[IQ], float))], float)
    if depenetrate:
        g0, _, n_in = _contact(geom, tip[0], pose, z_o, ee_radius)
        if g0 < 0:
            tip[:, :2] -= (-g0) * n_in                            # out along the outward normal (-n_in)
    c = support_radius(geom)
    out = [pose.copy()]
    for k in range(len(tip) - 1):
        for j in range(sub):
            a0, a1 = j / sub, (j + 1) / sub
            pose = qs_step(geom, pose, tip[k] + a0 * (tip[k + 1] - tip[k]), tip[k] + a1 * (tip[k + 1] - tip[k]),
                           z_o, ee_radius, mu_ee, c)
        out.append(pose.copy())
    return np.array(out)


def states(x0, tip_path, poses, dt):
    """Full planner states per knot from the rollout (object pose + finite-difference velocities, pusher = path)."""
    X = []
    for k in range(len(poses)):
        x = np.array(x0, float).copy()
        x[IPO][:2] = poses[k][:2]
        x[IQ] = quat_yaw(poses[k][2])
        x[IPE] = tip_path[k]
        if k > 0:
            x[IVO][:2] = (poses[k][:2] - poses[k - 1][:2]) / dt
            x[IW][2] = (poses[k][2] - poses[k - 1][2]) / dt
            x[IVE] = (np.asarray(tip_path[k]) - np.asarray(tip_path[k - 1])) / dt
        X.append(x)
    return X


def rollout_cost(x0, tip_path, geom, ee_radius, mu_ee, Q, xg, dt, sub=4):
    """Same terms as SamplingC3._rollout_cost: sum over the N+1 knots of (x - xg)' Qo (x - xg) with the pusher blocks
    of Q zeroed (Qo[0:3, 0:3] = Qo[10:13, 10:13] = 0) and R = 0; xg (19,) or per-knot (N+1, 19). Returns (cost, X)."""
    Qo = np.array(Q, float).copy()
    Qo[0:3, 0:3] = 0
    Qo[10:13, 10:13] = 0
    poses = rollout(x0, tip_path, geom, ee_radius, mu_ee, sub=sub)
    X = states(x0, np.asarray(tip_path, float), poses, dt)
    xgs = np.asarray(xg, float)
    cost = 0.0
    for k, x in enumerate(X):
        g = xgs[min(k, len(xgs) - 1)] if xgs.ndim == 2 else xgs
        e = x - g
        cost += float(e @ Qo @ e)
    return cost, X


def _selftest():
    from .lcs import NX, ObjectGeometry, PlannerParams
    from .objects import make_object
    pp = PlannerParams(m_obj=0.0226, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=0.00306)
    geom = ObjectGeometry(make_object("pin", pp.m_obj), pp.n_ground, pp.ground_support)
    c = support_radius(geom)
    ok = True

    def x_at(px, py, yaw, tip):
        x = np.zeros(NX)
        x[IQ] = quat_yaw(yaw)
        x[IPO] = [px, py, geom.h]
        x[IPE] = tip
        return x

    def path(a, b, k=8):
        return np.array([np.asarray(a, float) + (np.asarray(b, float) - np.asarray(a, float)) * i / (k - 1) for i in range(k)])
    z = 0.008
    cases = []
    # 1 far: the tip moves 20 mm well clear of the pin -> no motion
    P = rollout(x_at(0.5, 0.0, 0.0, [0.5, 0.05, z]), path([0.5, 0.05, z], [0.52, 0.05, z]), geom, pp.ee_radius, pp.mu_ee)
    cases.append(("far: no motion", float(np.abs(P[-1] - P[0]).max()) < 1e-12))
    # 2 axial push on the head end face (head x in [-0.004, 0.016]): pin translates ~ tip advance beyond contact, no yaw
    t0 = [0.5 + 0.016 + 0.00306 + 0.002, 0.0, z]
    P = rollout(x_at(0.5, 0.0, 0.0, t0), path(t0, [t0[0] - 0.012, 0.0, z]), geom, pp.ee_radius, pp.mu_ee)
    dx, dyaw = P[-1, 0] - P[0, 0], P[-1, 2] - P[0, 2]
    cases.append((f"axial: dx {1e3 * dx:+.2f} mm (expect ~ -10), yaw {math.degrees(dyaw):+.2f} deg",
                  abs(dx + 0.010) < 0.0015 and abs(dyaw) < 1e-6))
    # 3 side push off the COM (on the head, +x side): the pin turns, sign consistent with the lever
    t0 = [0.5 + 0.012, 0.005 + 0.00306 + 0.001, z]
    P = rollout(x_at(0.5, 0.0, 0.0, t0), path(t0, [t0[0], t0[1] - 0.008, z]), geom, pp.ee_radius, pp.mu_ee)
    cases.append((f"side push at +x: dy {1e3 * (P[-1, 1] - P[0, 1]):+.2f} mm, yaw {math.degrees(P[-1, 2] - P[0, 2]):+.2f} deg (expect dy < 0, yaw < 0)",
                  P[-1, 1] < P[0, 1] and P[-1, 2] < P[0, 2]))
    # 4 start penetrated by 3 mm, tip static -> no motion (de-penetration); without it: still no motion (no advance)
    t0 = [0.5 + 0.0, 0.005 + 0.00306 - 0.003, z]
    P = rollout(x_at(0.5, 0.0, 0.0, t0), np.array([t0] * 8), geom, pp.ee_radius, pp.mu_ee)
    cases.append(("penetrated, static tip: no motion", float(np.abs(P[-1] - P[0]).max()) < 1e-12))
    # 5 penetrated by 3 mm then advancing 4 mm: moves ~4 mm (path shifted out to contact first), not 7
    P = rollout(x_at(0.5, 0.0, 0.0, t0), path(t0, [t0[0], t0[1] - 0.004, z]), geom, pp.ee_radius, pp.mu_ee)
    d = float(np.linalg.norm(P[-1, :2] - P[0, :2]))
    cases.append((f"penetrated 3 mm + advance 4 mm: travel {1e3 * d:.2f} mm (expect 2.5-4.2)", 0.0025 < d < 0.0042))
    # 6 cost helper: pushing toward the goal lowers the cost vs a static tip
    Q = np.zeros((NX, NX))
    Q[IPO, IPO] = np.eye(3)                                       # pose terms only (velocity terms would charge the push)
    Q[IQ, IQ] = np.eye(4)
    xg = x_at(0.48, 0.0, 0.0, [0, 0, 0])
    t0 = [0.5 + 0.016 + 0.00306 + 0.0005, 0.0, z]
    c_push, _ = rollout_cost(x_at(0.5, 0.0, 0.0, t0), path(t0, [t0[0] - 0.012, 0, z]), geom, pp.ee_radius, pp.mu_ee, Q, xg, 0.075)
    c_stay, _ = rollout_cost(x_at(0.5, 0.0, 0.0, t0), np.array([t0] * 8), geom, pp.ee_radius, pp.mu_ee, Q, xg, 0.075)
    cases.append((f"cost: push {c_push:.3e} < static {c_stay:.3e}", c_push < c_stay))
    print(f"qs_rollout selftest (pin, support radius c {1e3 * c:.2f} mm, COM {np.round(1e3 * np.asarray(geom.com)[:2], 2).tolist()} mm):")
    for name, good in cases:
        ok &= bool(good)
        print(f"  {'ok  ' if good else 'FAIL'} {name}")
    print("selftest", "PASSED" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
