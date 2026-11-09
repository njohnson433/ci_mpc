"""Planner model: Anitescu linear complementarity system (LCS) of pusher point mass + one rigid object on a table.

State (nx = 19, as Push Anything's 1-object setting):
    x = [p_e (3), q_o (4, wxyz), p_o (3), v_e (3), w_o (3, world), v_o (3)]
Input u (3): Cartesian force on the pusher (pusher gravity is compensated by the low-level controller).
Contacts (4 pairs, 4 friction-cone edges each -> n_lam = 16, = dairlib push_t C3 LCS resolve_contacts_to_lists [0, 1, 3, 0]):
    pusher-object (nearest pair), 3 object-table pairs (support points of the bottom face).
    Optional (clutter-aware, 2026-11-09): + min(n_obstacle, #discs) object-obstacle pairs, the nearest static obstacle
    discs (LCSFactory.obstacles, vertical cylinders covering the clutter items, re-read every replan).

Discrete dynamics (semi-implicit Euler, contact geometry and Jacobians frozen at the linearization point x0):
    v+ = v + dt M^-1 (f_g + B_u u + J^T lam)
    p+ = p + dt v+,   q+ = q + dt/2 [0, w+] (x) q          (bilinear term linearized at x0)
Anitescu complementarity per cone edge c_i = n + mu d_i (force on the object = lam_i c_i):
    0 <= lam_i  _|_  phi(q_k)/dt + c_i^T (v_b - v_a)(p)_{k+1} >= 0,  phi(q) ~ phi0 + J_n N (q - q0)
    -> eta = E x + F lam + H u + c with F = dt J M^-1 J^T (PSD).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .objects import ObjectSpec

G = 9.81
NX, NU = 19, 3
IPE, IQ, IPO, IVE, IW, IVO = slice(0, 3), slice(3, 7), slice(7, 10), slice(10, 13), slice(13, 16), slice(16, 19)


@dataclass
class LCS:
    A: np.ndarray
    B: np.ndarray
    D: np.ndarray
    d: np.ndarray
    E: np.ndarray
    F: np.ndarray
    H: np.ndarray
    c: np.ndarray
    dt: float
    phi: np.ndarray          # gap per pair at x0
    pts: np.ndarray          # contact point per pair (world)
    normals: np.ndarray      # normal per pair (from the pushing body to the object)
    n_edges: int = 4


@dataclass
class PlannerParams:
    m_ee: float = 0.057      # pusher point mass in the plan [kg] (dairlib end_effector_simple_model.urdf)
    ee_gravity: bool = True  # dairlib's plant keeps gravity on the pusher: u_z holds m_ee g
    m_obj: float = 1.0       # Push Anything: every object model has mass 1 kg ...
    inertia: tuple | None = (0.003, 0.003, 0.006)   # ... and inertia diag(0.003, 0.003, 0.006) (controller SDFs)
    mu_ee: float = 0.42      # mu_per_pair_type: EE-object 0.42, object-ground 0.46
    mu_ground: float = 0.46
    ee_radius: float = 0.0195
    dt: float = 0.075
    n_ground: int = 3
    n_obstacle: int = 2      # object-obstacle pairs (nearest obstacle discs) when LCSFactory.obstacles is set
    mu_obstacle: float = 0.46


def obstacle_discs(spec: ObjectSpec, x: float, y: float, yaw: float, r_min: float = 0.012):
    """Discs [(centre_xy, r)] covering the footprint of an object (clutter item) at (x, y, yaw): a cylinder part is one
    disc; a box part is a row of discs along its long side, radius = the short half extent (>= r_min: thin parts are
    inflated), centre spacing <= the radius (covers >= 0.87 of the width between centres)."""
    c, s_ = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s_], [s_, c]])
    out = []
    for p in spec.parts:
        ctr = np.array([x, y]) + R @ np.array(p.pos[:2])
        if p.kind != "box":
            out.append((ctr, float(p.size[0])))
            continue
        a, b = p.size[0], p.size[1]
        long_ax = R @ (np.array([1.0, 0.0]) if a >= b else np.array([0.0, 1.0]))
        r, L = max(min(a, b), r_min), max(a, b)
        n = int(np.ceil(2 * (L - r) / r)) + 1 if L > r else 1     # centre spacing <= r
        for t in (np.linspace(-(L - r), L - r, n) if n > 1 else [0.0]):
            out.append((ctr + t * long_ax, float(r)))
    return out


# --------------------------------------------------------------------------------------------- quaternion helpers
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def yaw_of(q):
    w, x, y, z = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_yaw(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def xi(q):
    """q_dot = 0.5 * Xi(q) @ w for world-frame angular velocity w ([0, w] (x) q)."""
    w, x, y, z = q
    return np.array([[-x, -y, -z], [w, z, -y], [-z, w, x], [y, -x, w]])


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# --------------------------------------------------------------------------------------------- geometry
class ObjectGeometry:
    """Distance queries and support points for an object made of box / cylinder parts (body frame)."""

    def __init__(self, obj: ObjectSpec, n_ground: int = 3):
        self.obj = obj
        self.h = obj.half_height
        vols = []
        for p in obj.parts:
            vols.append(8 * np.prod(p.size) if p.kind == "box" else np.pi * p.size[0] ** 2 * 2 * p.size[1])
        vols = np.array(vols)
        self.com = sum(v * np.array(p.pos) for v, p in zip(vols, obj.parts)) / vols.sum()
        self.inertia = self._inertia(vols)
        self.ground_pts = self._support_points(n_ground)

    def _inertia(self, vols):
        m = self.obj.mass * vols / vols.sum()
        Ib = np.zeros((3, 3))
        for mi, p in zip(m, self.obj.parts):
            if p.kind == "box":
                a, b, c = 2 * np.array(p.size)
                I = mi / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])
            else:
                r, hh = p.size
                I = np.diag([mi * (3 * r * r + 4 * hh * hh) / 12] * 2 + [mi * r * r / 2])
            r_ = np.array(p.pos) - self.com
            Ib += I + mi * (r_ @ r_ * np.eye(3) - np.outer(r_, r_))
        return Ib

    def _support_points(self, n):
        cand = []
        for p in self.obj.parts:
            px, py, pz = p.pos
            zb = pz - (p.size[2] if p.kind == "box" else p.size[1])
            if p.kind == "box":
                a, b = p.size[0], p.size[1]
                for sx, sy in itertools.product([-1, 0, 1], repeat=2):
                    if sx == 0 and sy == 0:
                        continue
                    cand.append([px + sx * a, py + sy * b, zb])
            else:
                for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    cand.append([px + p.size[0] * np.cos(t), py + p.size[0] * np.sin(t), zb])
        cand = np.array(cand)
        c2 = self.com[:2]
        best, best_s = None, -np.inf
        for tri in itertools.combinations(range(len(cand)), n):
            P = cand[list(tri), :2]
            s = _tri_interior_margin(P, c2)
            if s > best_s + 1e-9:
                best, best_s = tri, s
        return cand[list(best)]

    def nearest_to_sphere(self, centre_w, R, p_o):
        """Nearest point on the object to a sphere centre (world). Returns (phi, point on object, normal ee->obj)."""
        cl = R.T @ (centre_w - p_o)
        best = None
        for p in self.obj.parts:
            loc = cl - np.array(p.pos)
            if p.kind == "box":
                s = np.array(p.size)
                q = np.clip(loc, -s, s)
                if np.all(np.abs(loc) <= s):          # centre inside: push out through the nearest face
                    i = np.argmin(s - np.abs(loc))
                    q = loc.copy()
                    q[i] = np.sign(loc[i]) * s[i]
                    dist = -(s[i] - abs(loc[i]))
                else:
                    dist = np.linalg.norm(loc - q)
            else:
                r, hh = p.size
                rad = np.linalg.norm(loc[:2])
                qxy = loc[:2] * min(1.0, r / max(rad, 1e-12))
                q = np.array([qxy[0], qxy[1], np.clip(loc[2], -hh, hh)])
                dist = np.linalg.norm(loc - q)
                if rad <= r and abs(loc[2]) <= hh:
                    dist = -min(r - rad, hh - abs(loc[2]))
            if best is None or dist < best[0]:
                best = (dist, q + np.array(p.pos))
        dist, q_b = best
        q_w = p_o + R @ q_b
        nvec = q_w - centre_w
        nn = np.linalg.norm(nvec)
        if dist < 0 or nn < 1e-9:     # degenerate: fall back to the horizontal direction to the object centre
            nvec = p_o - centre_w
            nvec[2] = 0
            nn = np.linalg.norm(nvec)
        n = nvec / nn
        return dist, q_w, n


def _tri_interior_margin(P, c):
    """Signed min distance of c to the triangle's edges (positive inside)."""
    area2 = (P[1, 0] - P[0, 0]) * (P[2, 1] - P[0, 1]) - (P[1, 1] - P[0, 1]) * (P[2, 0] - P[0, 0])
    if abs(area2) < 1e-9:
        return -np.inf
    sgn = np.sign(area2)
    m = np.inf
    for i in range(3):
        a, b = P[i], P[(i + 1) % 3]
        e = b - a
        nrm = np.linalg.norm(e)
        dist = sgn * (e[0] * (c[1] - a[1]) - e[1] * (c[0] - a[0])) / nrm
        m = min(m, dist)
    return m


# --------------------------------------------------------------------------------------------- LCS factory
class LCSFactory:
    def __init__(self, geom: ObjectGeometry, pp: PlannerParams):
        self.geom, self.pp = geom, pp
        self.obstacles = []          # [(centre_xy, r)] static obstacle discs (clutter-aware planning)

    def contacts(self, x):
        """[(phi, point, normal a->b, mu, kind)] with kind 'ee' (a = pusher), 'ground' (a = table) or 'obs' (a = a
        static obstacle disc; normal horizontal, at the object's origin height)."""
        pp, g = self.pp, self.geom
        q = x[IQ] / np.linalg.norm(x[IQ])
        R = quat_to_mat(q)
        p_o = x[IPO]
        out = []
        dist, pt, n = g.nearest_to_sphere(x[IPE], R, p_o)
        out.append((dist - pp.ee_radius, pt, n, pp.mu_ee, "ee"))
        for sp in g.ground_pts:
            pw = p_o + R @ sp
            out.append((pw[2], pw, np.array([0.0, 0, 1]), pp.mu_ground, "ground"))
        if self.obstacles and pp.n_obstacle > 0:
            obs = []
            for c, r in self.obstacles:
                cw = np.array([c[0], c[1], p_o[2]])
                dist, pt, n = g.nearest_to_sphere(cw, R, p_o)
                n = n.copy()
                n[2] = 0.0
                nn = np.linalg.norm(n)
                n = n / nn if nn > 1e-9 else np.array([1.0, 0.0, 0.0])
                obs.append((dist - r, pt, n, pp.mu_obstacle, "obs"))
            out += sorted(obs, key=lambda o: o[0])[:pp.n_obstacle]
        return out

    def build(self, x0, u0=None):
        pp, g = self.pp, self.geom
        dt = pp.dt
        q0 = x0[IQ] / np.linalg.norm(x0[IQ])
        R = quat_to_mat(q0)
        p_o = x0[IPO]
        com_w = p_o + R @ g.com
        Ib = np.diag(pp.inertia) if pp.inertia is not None else g.inertia
        I_w = R @ Ib @ R.T
        # velocity-space mass matrix [v_e, w, v_o]; the object's twist is taken about its COM
        M = np.zeros((9, 9))
        M[0:3, 0:3] = pp.m_ee * np.eye(3)
        M[3:6, 3:6] = I_w
        M[6:9, 6:9] = pp.m_obj * np.eye(3)
        Minv = np.linalg.inv(M)
        fg = np.zeros(9)
        fg[8] = -pp.m_obj * G
        if pp.ee_gravity:
            fg[2] = -pp.m_ee * G
        Bu = np.zeros((9, 3))
        Bu[0:3] = np.eye(3)
        # map state velocities to [v_e, w, v_com]: v_com = v_o + w x (com_w - p_o)
        r_c = com_w - p_o
        Tv = np.eye(9)
        Tv[6:9, 3:6] = -skew(r_c)            # v_com = v_o - r_c x w ... (w x r_c = -r_c x w)
        Tv_inv = np.linalg.inv(Tv)

        cts = self.contacts(x0)
        nc = len(cts)
        nl = 4 * nc
        Jrows = np.zeros((nl, 9))            # in [v_e, w, v_com]
        Jn = np.zeros((nc, 9))
        phi = np.zeros(nc)
        pts, normals = np.zeros((nc, 3)), np.zeros((nc, 3))
        for i, (ph, pt, n, mu, kind) in enumerate(cts):
            Jb = np.zeros((3, 9))            # velocity of the object's material point at pt
            Jb[:, 3:6] = -skew(pt - com_w)
            Jb[:, 6:9] = np.eye(3)
            Ja = np.zeros((3, 9))
            if kind == "ee":
                Ja[:, 0:3] = np.eye(3)
            Jrel = Jb - Ja
            t1 = np.cross(n, [0, 0, 1.0])
            if np.linalg.norm(t1) < 1e-6:
                t1 = np.array([1.0, 0, 0])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n, t1)
            for j, dvec in enumerate([t1, -t1, t2, -t2]):
                Jrows[4 * i + j] = (n + mu * dvec) @ Jrel
            Jn[i] = n @ Jrel
            phi[i] = ph
            pts[i], normals[i] = pt, n
        # convert J to state velocity coordinates [v_e, w, v_o]
        J = Jrows @ Tv
        Jn_s = Jn @ Tv
        # velocity update in state coordinates: v+ = v + dt Tv^-1 Minv (fg + Bu u + Jc^T lam), Jc in com coords
        Mi_s = Tv_inv @ Minv
        Vv = np.eye(9)
        Vu = dt * Mi_s @ Bu
        Vl = dt * Mi_s @ Jrows.T
        Vc = dt * Mi_s @ fg
        # positions: generalized position increments dP = [dp_e, dtheta, dp_o]; dtheta = 2 Xi(q0)^T dq
        nxq = 10
        A = np.zeros((NX, NX))
        B = np.zeros((NX, NU))
        D = np.zeros((NX, nl))
        d = np.zeros(NX)
        # velocity rows (state index 10:19)
        A[10:19, 10:19] = Vv
        B[10:19] = Vu
        D[10:19] = Vl
        d[10:19] = Vc
        # position rows: p+ = p + dt v+
        Xq = xi(q0)
        for rows, vsl in ((IPE, slice(0, 3)), (IPO, slice(6, 9))):
            A[rows, rows] += np.eye(3)
            A[rows, 10:19] += dt * Vv[vsl]
            B[rows] += dt * Vu[vsl]
            D[rows] += dt * Vl[vsl]
            d[rows] += dt * Vc[vsl]
        # q+ = q + dt/2 Xi(q) w+ ; linearize at (q0, w0+)
        A[IQ, IQ] += np.eye(4)                # Drake: q+ = q + dt N(q0) v+ (N not linearized in q)
        A[IQ, 10:19] += dt / 2 * Xq @ Vv[3:6]
        B[IQ] += dt / 2 * Xq @ Vu[3:6]
        D[IQ] += dt / 2 * Xq @ Vl[3:6]
        d[IQ] += dt / 2 * Xq @ Vc[3:6]
        # complementarity: eta_i = phi(q_k)/dt + J_i v_{k+1}
        # phi(q) ~ phi0 + Jn_s[pos part] dP,  dP = [dp_e, 2 Xi^T dq, dp_o]
        Npos = np.zeros((9, nxq))
        Npos[0:3, 0:3] = np.eye(3)
        Npos[3:6, 3:7] = 2 * Xq.T
        Npos[6:9, 7:10] = np.eye(3)
        Jpos = np.repeat(Jn_s, 4, axis=0) @ Npos     # each edge row uses its pair's normal gap
        E = np.zeros((nl, NX))
        E[:, 0:10] = Jpos / dt
        E[:, 10:19] = J @ Vv
        F = J @ Vl
        H = J @ Vu
        c = np.repeat(phi, 4) / dt - Jpos @ x0[0:10] / dt + J @ Vc
        return LCS(A, B, D, d, E, F, H, c, dt, phi, pts, normals)


def _dxi_w_dq(w):
    """d(Xi(q) w)/dq: Xi(q) w = [0, w] (x) q is linear in q."""
    wx, wy, wz = w
    return np.array([[0, -wx, -wy, -wz], [wx, 0, -wz, wy], [wy, wz, 0, -wx], [wz, -wy, wx, 0]])


# --------------------------------------------------------------------------------------------- reference plant
def lcs_step(lcs: LCS, x, u, lam):
    return lcs.A @ x + lcs.B @ u + lcs.D @ lam + lcs.d
