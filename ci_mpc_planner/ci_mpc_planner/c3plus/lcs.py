"""Planner model: Anitescu linear complementarity system (LCS) of pusher point mass + one rigid object on a table.

State (nx = 19, as Push Anything's 1-object setting):
    x = [p_e (3), q_o (4, wxyz), p_o (3), v_e (3), w_o (3, world), v_o (3)]
Input u (3): Cartesian force on the pusher (pusher gravity is compensated by the low-level controller).
Contacts (4 pairs, 4 friction-cone edges each -> n_lam = 16, = dairlib push_t C3 LCS resolve_contacts_to_lists [0, 1, 3, 0]):
    pusher-object (nearest pair), 3 object-table pairs (support points of the bottom face).
    Optional (clutter-aware, 2026-11-09): + min(n_obstacle, #discs) object-obstacle pairs, the nearest static obstacle
    discs (LCSFactory.obstacles, vertical cylinders covering the clutter items, re-read every replan).
Multi-object (Push Anything, arXiv 2510.19974 §IV-B.2 / Fig. 7; 2026-11-09): LCSFactory.extras = m more free objects,
    appended to the state, 13 each: [q (4), p (3), w (3, world), v (3)] -> nx = 19 + 13 m (19 / 32 / 45 / 58 as the
    paper's Table I). Contacts: pusher - NEAREST object (one pair), 3 ground pairs per object, one pair per object pair
    (planar footprints, horizontal normal); the primary object keeps indices 3:10 / 13:19.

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
    ground_support: str = "best"   # ObjectGeometry support points: best n_ground subset | corners | all (see there)
    n_obstacle: int = 2      # object-obstacle pairs (nearest obstacle discs) when LCSFactory.obstacles is set
    mu_obstacle: float = 0.46
    # pusher as a PAD (src-eb, 2026-11-17): the real pusher is the closed Franka fingertips. franka_description collision
    # boxes ("rubber tip with which to grasp"): 17.5 (hand x) x 15.2 (hand y) x 18.5 (z) mm per finger, centred 7.58 mm off
    # the finger axis -> closed: ONE flat block 17.5 x 30.4 x 18.5 mm. The runner turns the hand so hand x is the pushed
    # face's normal (push_c3plus.face_yaw): the cube is pushed by the flat 30.4 mm wide face, 8.75 mm in front of the
    # pusher centre (= ee_radius). > 0: two contact spheres (radius ee_radius) at +- this half width along the pad axis;
    # 0.0152 puts them at the edges of that flat face (flat-on-flat contact resists rotation with the real 15.2 mm arm;
    # the rounded ends reach 8.8 mm further sideways than the real block). Pad axis: LCSFactory.pad_axis if set (fixed
    # hand yaw), else along the nearest face (the runner's hand-yaw rule). 0 = one sphere (point contact, the original).
    pusher_half_width: float = 0.0
    # multi-object: "nearest" = one pusher pair with the nearest object (Push Anything); "all" = one pusher pair per
    # object, the primary first (2026-11-19: with a neighbour 16 mm from the pushed pin the nearest-only rule dropped
    # the pusher-pin contact whenever the neighbour was nearer -> the multi-object C3 could not push, e2e sweep)
    ee_contacts: str = "nearest"
    mu_oo: float = 0.0               # object-object friction (0 = mu_ground); DAIRLab Push Anything multi-object: 0.3
    # QUASI-DYNAMIC model (src-f1, 2026-11-21; Pang, Suh, Yang, Tedrake, T-RO 2023 "Global planning for contact-rich
    # manipulation via local smoothing of quasi-dynamic contact models", eq. 2). The dynamic model above makes a 22 g pin
    # a step function of force (stuck below mu m g, runaway above: 0.12 N -> 18 cm in 0.9 s), so converged C3+ plans no
    # push (2026-11-21 scale_pair_test). Here no velocity is carried between steps:
    #   pusher (impedance-controlled, as the real Cartesian impedance controller):  K (dt v_e - u) = J_e^T lam
    #       -> u = COMMANDED pusher displacement per step [m] (not a force), contact force = stiffness x lag
    #   objects:  (eps / dt) M v = f_g + J^T lam  (force balance; eps / dt M = regularizing damping, no inertia carried)
    # Positions update as before (p+ = p + dt v+). The velocity entries of x hold v+ of the last step only.
    quasi_dynamic: bool = False
    qd_k_ee: float = 1000.0          # pusher stiffness in the plan [N/m] (horizontal and vertical)
    qd_eps: float = 1.0              # object regularization: damping eps M / dt [kg/s] per body
    # residual friction of the real ARM at the pusher (2026-11-20): the FR3 keeps ~0.74-0.9 N breakaway at the tip with
    # the controller's friction compensation on (push_ci_mpc F_s), while the plan's pusher is an ideal 57 g point mass ->
    # C3+ planned |f_xy| ~0.02 N on pins and the arm never broke away. > 0: Coulomb friction on the pusher's horizontal
    # motion with this breakaway force [N], as a virtual support pair under the pusher (phi 0, normal +z, friction
    # ee_friction_mu) carrying a virtual load ee_friction / ee_friction_mu; the pusher's vertical input is removed (the
    # runner holds the push height; else the plan could "lift off" the support to dodge the friction). A small mu keeps
    # the Anitescu sliding lift (v_z = mu |v_t|) small. 0 = off (ideal pusher, as before).
    ee_friction: float = 0.0
    ee_friction_mu: float = 0.1
    # GROUND MODEL (2026-11-23, docs/research/planar_multi_pin_c3plus.md). "contact" = each support point is an
    # Anitescu cone pair whose normal force is a complementarity variable (default, as before). "fixed_load" (needs
    # quasi_dynamic) = planar quasi-static objects: z, roll, pitch frozen (zero mobility), gravity balanced by the table,
    # and per support point i a KNOWN normal load N_i = m g / n with planar LCP friction (4 directions d_j in the plane):
    #     0 <= lam_ij  _|_  gamma_i + d_j . v_i+ >= 0,      0 <= gamma_i  _|_  mu N_i - sum_j lam_ij >= 0
    # (Stewart-Trinkle friction with a fixed normal; gamma_i = slip speed). N_i from statics (support_loads): sum = m g,
    # centre of pressure at the COM (an equal split put it at the support centroid: the pin's supports are all on the
    # head, so a push through the COM spun it, fl_physics.py 2026-11-23). No table normal forces in the LCS. Layout,
    # 4 lam entries per block as everywhere else: per body one "gf" block per support point (lam_i1..4) and
    # ceil(n / 4) "gs" blocks holding the gamma_i (unused slots: eta = 1 -> lam = 0).
    ground_model: str = "contact"
    # "limit_surface" (needs quasi_dynamic; 2026-11-23, after fixed_load's friction variables acted as propulsion in the
    # C3+ QP): NO table contacts in the LCS. Each object is planar with a linear mobility from the ELLIPSOIDAL LIMIT
    # SURFACE (Goyal et al. 1991, Lynch et al. 1992; Hogan & Rodriguez 2016 pusher-slider MPC): twist about the COM
    #     V = ls_v_nom * f_max * A * F,   A = diag(1/f_max^2, 1/f_max^2, 1/m_max^2),
    # f_max = mu m g, m_max = sum mu N_i |r_i - com| (support_loads). V's direction (parallel to A F) is the quasi-static
    # sliding direction of the ellipsoidal limit surface, rate independent; the speed is set by the pusher / contact
    # kinematics, ls_v_nom only scales the force (|F| = f_max at ls_v_nom; no stiction threshold). With no friction
    # variables an untouched body cannot be propelled by its own table friction.
    ls_v_nom: float = 0.03
    # object-object contact points per object pair (2026-11-23): 1 = the nearest witness point (as before); 2 = LINE
    # contact: two pairs at the ends of the face overlap (vertex-face witnesses within oo_line_tol of the minimum
    # distance and 15 deg of its normal; one witness -> both pairs at it). Two flush pins touched at ONE corner point
    # spin each other (chain push A -> B: +-8..45 deg yaw chatter, tip force 0.4 mu m g instead of 2, fl_physics.py).
    oo_points: int = 1
    oo_line_tol: float = 0.001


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


def body_slices(b):
    """state slices (q, p, w, v) of body b: 0 = the primary object, 1.. = LCSFactory.extras."""
    if b == 0:
        return IQ, IPO, IW, IVO
    o = NX + 13 * (b - 1)
    return slice(o, o + 4), slice(o + 4, o + 7), slice(o + 7, o + 10), slice(o + 10, o + 13)


def _part_shapes_2d(geom, R, p_o):
    """world footprint shapes of an object's parts: ("rect", centre, half, yaw) | ("disc", centre, r)."""
    yaw = np.arctan2(R[1, 0], R[0, 0])
    out = []
    for p in geom.obj.parts:
        ctr = (p_o + R @ np.array(p.pos))[:2]
        out.append(("rect", ctr, np.array(p.size[:2]), yaw) if p.kind == "box" else ("disc", ctr, p.size[0]))
    return out


def _rect_axes(yaw):
    c, s_ = np.cos(yaw), np.sin(yaw)
    return np.array([c, s_]), np.array([-s_, c])


def _rect_verts(ctr, half, yaw):
    ax, ay = _rect_axes(yaw)
    return np.array([ctr + sx * half[0] * ax + sy * half[1] * ay for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def _closest_on_rect(p, ctr, half, yaw):
    ax, ay = _rect_axes(yaw)
    d = p - ctr
    lx, ly = d @ ax, d @ ay
    inside = abs(lx) <= half[0] and abs(ly) <= half[1]
    if inside:      # push out through the nearest side
        if half[0] - abs(lx) < half[1] - abs(ly):
            lx = np.sign(lx) * half[0]
        else:
            ly = np.sign(ly) * half[1]
    else:
        lx, ly = np.clip(lx, -half[0], half[0]), np.clip(ly, -half[1], half[1])
    return ctr + lx * ax + ly * ay, inside


def _pair_shape(a, b):
    """signed distance and witness points of two 2D convex shapes: (dist, pa, pb, n_ab) with n_ab the unit normal
    from a to b (dist < 0: penetration depth along n_ab)."""
    if a[0] == "disc" and b[0] == "disc":
        d = b[1] - a[1]
        L = np.linalg.norm(d)
        n = d / L if L > 1e-9 else np.array([1.0, 0.0])
        return L - a[2] - b[2], a[1] + a[2] * n, b[1] - b[2] * n, n
    if a[0] == "disc":                       # flip so a is the rect
        dist, pb, pa, n = _pair_shape(b, a)
        return dist, pa, pb, -n
    if b[0] == "disc":
        q, inside = _closest_on_rect(b[1], *a[1:])
        d = b[1] - q
        L = np.linalg.norm(d)
        if inside:
            n = -d / max(L, 1e-9)
            return -L - b[2], q, b[1] - b[2] * n, n
        n = d / L if L > 1e-9 else (b[1] - a[1]) / max(np.linalg.norm(b[1] - a[1]), 1e-9)
        return L - b[2], q, b[1] - b[2] * n, n
    va, vb = _rect_verts(*a[1:]), _rect_verts(*b[1:])
    axes = list(_rect_axes(a[3])) + list(_rect_axes(b[3]))
    best_ov, best_n = np.inf, None
    for ax in axes:                          # SAT
        pa_, pb_ = va @ ax, vb @ ax
        ov = min(pa_.max() - pb_.min(), pb_.max() - pa_.min())
        if ov <= 0:
            best_n = None
            break
        if ov < best_ov:
            best_ov, best_n = ov, (ax if (b[1] - a[1]) @ ax >= 0 else -ax)
    if best_n is not None:                   # overlapping: depth along the min-overlap axis
        pb = vb[np.argmin(vb @ best_n)]
        return -best_ov, pb + best_ov * best_n, pb, best_n
    best = None                              # separated: min over vertex-to-rect distances (2D convex polygons)
    for v in va:
        q, _ = _closest_on_rect(v, *b[1:])
        L = np.linalg.norm(q - v)
        if best is None or L < best[0]:
            best = (L, v, q)
    for v in vb:
        q, _ = _closest_on_rect(v, *a[1:])
        L = np.linalg.norm(v - q)
        if best is None or L < best[0]:
            best = (L, q, v)
    L, pa, pb = best
    n = (pb - pa) / L if L > 1e-9 else (b[1] - a[1]) / max(np.linalg.norm(b[1] - a[1]), 1e-9)
    return L, pa, pb, n


def object_pair(ga, Ra, pa, gb, Rb, pb):
    """nearest pair between two objects resting on the table (planar footprints): (phi, point on b (3D, at the lower
    object's mid height), unit horizontal normal a -> b)."""
    best = None
    for sa in _part_shapes_2d(ga, Ra, pa):
        for sb in _part_shapes_2d(gb, Rb, pb):
            r = _pair_shape(sa, sb)
            if best is None or r[0] < best[0]:
                best = r
    dist, _, wb, n = best
    z = min(ga.h, gb.h)
    return dist, np.array([wb[0], wb[1], z]), np.array([n[0], n[1], 0.0])


def _rect_faces(ctr, half, yaw):
    """outward normals, offsets (n . p <= h inside) and end vertices of a rect's 4 faces."""
    ax, ay = _rect_axes(yaw)
    out = []
    for n, h, t, ht in ((ax, half[0], ay, half[1]), (-ax, half[0], -ay, half[1]),
                        (ay, half[1], -ax, half[0]), (-ay, half[1], ax, half[0])):
        c = ctr + h * n
        out.append((n, n @ c, c - ht * t, c + ht * t))
    return out


def _rect_manifold(ra, rb):
    """Box2D-style polygon manifold (b2CollidePolygons: max-separation reference face, incident face clipped to the
    reference face's side planes) of two rects, separated or overlapping: [(sep, point on b, normal a->b)] (1-2)."""
    fa, fb = _rect_faces(*ra[1:]), _rect_faces(*rb[1:])
    va, vb = _rect_verts(*ra[1:]), _rect_verts(*rb[1:])
    sa = [(min(vb @ n) - h, i) for i, (n, h, _, _) in enumerate(fa)]
    sb = [(min(va @ n) - h, i) for i, (n, h, _, _) in enumerate(fb)]
    sepA, ia = max(sa)
    sepB, ib = max(sb)
    flip = sepB > sepA + 1e-5
    ref, inc = (fb[ib], fa) if flip else (fa[ia], fb)
    n_ref, h_ref, r1, r2 = ref
    _, _, v1, v2 = min(inc, key=lambda f: f[0] @ n_ref)
    t = (r2 - r1) / np.linalg.norm(r2 - r1)
    lo, hi = t @ r1, t @ r2
    s1, s2 = t @ v1, t @ v2
    pts = []
    a_, b_ = (v1, v2) if s1 <= s2 else (v2, v1)
    sa_, sb_ = min(s1, s2), max(s1, s2)
    if sb_ < lo or sa_ > hi or sb_ - sa_ < 1e-12:
        return []
    for s_t in (max(sa_, lo), min(sb_, hi)):
        p = a_ + (b_ - a_) * (s_t - sa_) / (sb_ - sa_)
        pts.append(p)
    out = []
    for p in pts:
        sep = n_ref @ p - h_ref
        if flip:      # reference = b, incident points on a: witness on b = p moved onto b's face; normal a->b = -n_ref
            out.append((float(sep), p - sep * n_ref, -n_ref))
        else:
            out.append((float(sep), p, n_ref))
    return out


def object_pair_line(ga, Ra, pa, gb, Rb, pb, tol=0.001):
    """two contact points of a line (face-face) contact between two resting objects: [(phi, point on b, normal a->b)]
    x 2 from the polygon manifold (_rect_manifold) of the nearest rect part pair, for separated and overlapping parts;
    falls back to the nearest pair twice (disc parts, empty clip). tol: unused (kept for the signature)."""
    phi0, pt0, n0 = object_pair(ga, Ra, pa, gb, Rb, pb)
    z = pt0[2]
    best = None
    for sa in _part_shapes_2d(ga, Ra, pa):
        for sb in _part_shapes_2d(gb, Rb, pb):
            if sa[0] != "rect" or sb[0] != "rect":
                continue
            d_ = _pair_shape(sa, sb)[0]
            if best is None or d_ < best[0]:
                best = (d_, sa, sb)
    if best is None or best[0] > phi0 + 1e-9:
        return [(phi0, pt0, n0)] * 2
    m = _rect_manifold(best[1], best[2])
    if not m:
        return [(phi0, pt0, n0)] * 2
    if len(m) == 1:
        m = m * 2
    return [(sep, np.array([q[0], q[1], z]), np.array([n[0], n[1], 0.0])) for sep, q, n in m]


# --------------------------------------------------------------------------------------------- geometry
class ObjectGeometry:
    """Distance queries and support points for an object made of box / cylinder parts (body frame)."""

    def __init__(self, obj: ObjectSpec, n_ground: int = 3, support: str = "best"):
        self.obj = obj
        self.h = obj.half_height
        vols = []
        for p in obj.parts:
            vols.append(8 * np.prod(p.size) if p.kind == "box" else np.pi * p.size[0] ** 2 * 2 * p.size[1])
        vols = np.array(vols)
        self.com = sum(v * np.array(p.pos) for v, p in zip(vols, obj.parts)) / vols.sum()
        self.inertia = self._inertia(vols)
        if getattr(obj, "com", None) is not None:        # explicit mass properties (object_set, e.g. the wrench from
            self.com = np.array(obj.com, float)          # its mesh at uniform density, user 2026-12-11)
        if getattr(obj, "inertia", None) is not None:
            self.inertia = np.array(obj.inertia, float)
        self.ground_pts = self._support_points(n_ground) if support == "best" else self._support_set(support)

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

    def _support_set(self, support):
        """distributed support (2026-11-09): 'corners' = the 4 bottom corners of every box part (8 rim points of a
        cylinder), 'all' = corners + edge midpoints + part centres. The best-margin 3-point triangle puts the whole
        friction at the extremities: right for a box, but a T / L then turns too little per push in the model vs a
        distributed patch (Isaac) and stalls ~12 mm from the goal (mujoco_push/diag/obstacle_lcs_test.py
        --plant-ground all)."""
        pts = []
        for p in (q for q in self.obj.parts if q.support):
            px, py, pz = p.pos
            if p.kind == "box":
                zb = pz - p.size[2]
                grid = (-1, 1) if support == "corners" else (-1, 0, 1)
                pts += [[px + sx * p.size[0], py + sy * p.size[1], zb] for sx in grid for sy in grid]
            else:
                zb = pz - p.size[1]
                pts += [[px + p.size[0] * np.cos(t), py + p.size[0] * np.sin(t), zb]
                        for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
                if support == "all":
                    pts.append([px, py, zb])
        return np.array(pts)

    def _support_points(self, n):
        cand = []
        for p in (q for q in self.obj.parts if q.support):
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
        self.extras = []             # [ObjectGeometry] more free objects (multi-object state, Push Anything)
        self.pad_axis = None         # fixed horizontal pad axis (unit xy) for pusher_half_width > 0; None = along the face
        self.pad_axis_at = None      # xy: use pad_axis only for a pusher within 2 cm of here (the hand as it is now); other
                                     # candidates get the face-aligned axis the runner will turn the hand to there

    def geoms(self):
        return [self.geom] + list(self.extras)

    def contacts(self, x):
        """[(phi, point, normal a->b, mu, kind, a, b)]: kind 'ee' (a = pusher, b = the nearest object), 'ground'
        (a = table), 'obs' (a = a static obstacle disc; normal horizontal, at the object's origin height) or 'oo'
        (a, b = two objects). a / b: "ee", body index (0 = primary, 1.. = extras) or None (static)."""
        pp = self.pp
        gs = self.geoms()
        Rs, ps = [], []
        for b in range(len(gs)):
            sq, sp_, _, _ = body_slices(b)
            Rs.append(quat_to_mat(x[sq] / np.linalg.norm(x[sq])))
            ps.append(x[sp_])
        out = []
        best = None
        for b, g in enumerate(gs):                       # pusher - nearest object
            dist, pt, n = g.nearest_to_sphere(x[IPE], Rs[b], ps[b])
            if best is None or dist < best[0]:
                best = (dist, pt, n, b)
        if pp.pusher_half_width > 0:
            # two spheres along the pad axis (a capsule); both always in the list (fixed LCS size: 2 pusher pairs)
            b = best[3]
            if self.pad_axis is not None and (self.pad_axis_at is None
                                              or np.linalg.norm(x[IPE][:2] - np.asarray(self.pad_axis_at)) < 0.02):
                ax = np.array([self.pad_axis[0], self.pad_axis[1], 0.0])
            else:
                nh = np.array([best[2][0], best[2][1], 0.0])
                nn = np.linalg.norm(nh)
                nh = nh / nn if nn > 1e-9 else np.array([1.0, 0.0, 0.0])
                ax = np.array([-nh[1], nh[0], 0.0])           # along the face the pusher is nearest to
            for sgn in (-1.0, 1.0):
                c_ = x[IPE] + sgn * pp.pusher_half_width * ax
                d_, pt_, n_ = gs[b].nearest_to_sphere(c_, Rs[b], ps[b])
                out.append((d_ - pp.ee_radius, pt_, n_, pp.mu_ee, "ee", "ee", b))
        elif pp.ee_contacts == "all" and len(gs) > 1:
            for b, g in enumerate(gs):
                d_, pt_, n_ = g.nearest_to_sphere(x[IPE], Rs[b], ps[b])
                out.append((d_ - pp.ee_radius, pt_, n_, pp.mu_ee, "ee", "ee", b))
        else:
            out.append((best[0] - pp.ee_radius, best[1], best[2], pp.mu_ee, "ee", "ee", best[3]))
        for b, g in enumerate(gs):
            for sp in g.ground_pts:
                pw = ps[b] + Rs[b] @ sp
                out.append((pw[2], pw, np.array([0.0, 0, 1]), pp.mu_ground, "ground", None, b))
        if pp.ee_friction > 0:                           # arm friction at the pusher (virtual support, see PlannerParams)
            out.append((0.0, np.asarray(x[IPE], float).copy(), np.array([0.0, 0, 1]), pp.ee_friction_mu, "eef", None, "ee"))
        if self.obstacles and pp.n_obstacle > 0:
            g, R, p_o = gs[0], Rs[0], ps[0]
            obs = []
            for c, r in self.obstacles:
                cw = np.array([c[0], c[1], p_o[2]])
                dist, pt, n = g.nearest_to_sphere(cw, R, p_o)
                n = n.copy()
                n[2] = 0.0
                nn = np.linalg.norm(n)
                n = n / nn if nn > 1e-9 else np.array([1.0, 0.0, 0.0])
                obs.append((dist - r, pt, n, pp.mu_obstacle, "obs", None, 0))
            out += sorted(obs, key=lambda o: o[0])[:pp.n_obstacle]
        for i in range(len(gs)):                         # one pair per object pair
            for j in range(i + 1, len(gs)):
                mu_oo = getattr(pp, "mu_oo", 0.0) or pp.mu_ground
                if getattr(pp, "oo_points", 1) == 2:
                    for dist, pt, n in object_pair_line(gs[i], Rs[i], ps[i], gs[j], Rs[j], ps[j], pp.oo_line_tol):
                        out.append((dist, pt, n, mu_oo, "oo", i, j))
                    continue
                dist, pt, n = object_pair(gs[i], Rs[i], ps[i], gs[j], Rs[j], ps[j])
                out.append((dist, pt, n, mu_oo, "oo", i, j))
        return out

    def ls_params(self, b, x0, com_w):
        """(f_max, m_max) of body b's ellipsoidal limit surface: mu m g and sum mu N_i |r_i - com| (statics loads)."""
        pp = self.pp
        g = self.geoms()[b]
        sq, sp_, _, _ = body_slices(b)
        R = quat_to_mat(x0[sq] / np.linalg.norm(x0[sq]))
        P = (x0[sp_] + (R @ g.ground_pts.T).T)[:, :2]
        m_b = pp.m_obj if b == 0 else g.obj.mass
        N = support_loads(P, com_w[:2], m_b * G)
        return pp.mu_ground * m_b * G, float(pp.mu_ground * N @ np.linalg.norm(P - com_w[:2], axis=1))

    def _ls_mobility(self, b, x0, com_w):
        """3x3 mobility in (w_z, v_x, v_y) [com coordinates]: ls_v_nom f_max diag(1/m_max^2, 1/f_max^2, 1/f_max^2)."""
        f_max, m_max = self.ls_params(b, x0, com_w)
        v = self.pp.ls_v_nom
        return np.diag([v * f_max / m_max ** 2, v / f_max, v / f_max])

    def build(self, x0, u0=None):
        pp = self.pp
        dt = pp.dt
        gs = self.geoms()
        nb = len(gs)
        nx = NX + 13 * (nb - 1)
        nv = 3 + 6 * nb                                  # [v_e, (w_b, v_com_b) per body]
        Ms = np.zeros((nv, nv))
        Ms[0:3, 0:3] = pp.m_ee * np.eye(3)
        fg = np.zeros(nv)
        if pp.ee_gravity:
            fg[2] = -pp.m_ee * G
        if pp.ee_friction > 0:
            fg[2] = -pp.ee_friction / pp.ee_friction_mu     # virtual load on the support: mu x load = breakaway
        Tv = np.eye(nv)
        com_w, Xq, vel_idx, pos_idx = [], [], list(range(10, 13)), list(range(0, 3))
        for b, g in enumerate(gs):
            sq, sp_, sw, sv = body_slices(b)
            q0 = x0[sq] / np.linalg.norm(x0[sq])
            R = quat_to_mat(q0)
            cw = x0[sp_] + R @ g.com
            com_w.append(cw)
            Xq.append(xi(q0))
            m_b = pp.m_obj if b == 0 else g.obj.mass
            Ib = (np.diag(pp.inertia) if (pp.inertia is not None and b == 0) else g.inertia)
            o = 3 + 6 * b
            Ms[o:o + 3, o:o + 3] = R @ Ib @ R.T
            Ms[o + 3:o + 6, o + 3:o + 6] = m_b * np.eye(3)
            fg[o + 5] = -m_b * G
            Tv[o + 3:o + 6, o:o + 3] = -skew(cw - x0[sp_])       # v_com = v_o - r_c x w
            vel_idx += list(range(sw.start, sw.stop)) + list(range(sv.start, sv.stop))
            pos_idx += list(range(sq.start, sq.stop)) + list(range(sp_.start, sp_.stop))
        Minv = np.linalg.inv(Ms)
        Tv_inv = np.linalg.inv(Tv)
        qd = bool(getattr(pp, "quasi_dynamic", False))
        gm = getattr(pp, "ground_model", "contact")
        fl, ls = gm == "fixed_load", gm == "limit_surface"
        if (fl or ls) and not qd:
            raise ValueError(f"ground_model='{gm}' needs quasi_dynamic=True")
        if qd:   # mobility instead of dt M^-1: pusher 1 / (dt K), objects dt / eps M^-1; pusher gravity held by the controller
            W = (dt / pp.qd_eps) * Minv
            W[0:3, 0:3] = np.eye(3) / (dt * pp.qd_k_ee)
            if fl or ls:   # planar objects: mobility only in (w_z, v_x, v_y), gravity carried by the table
                for b in range(nb):
                    o = 3 + 6 * b
                    W[o:o + 6, :] = 0.0
                    W[:, o:o + 6] = 0.0
                    ix = np.array([o + 2, o + 3, o + 4])
                    if fl:
                        W[np.ix_(ix, ix)] = (dt / pp.qd_eps) * np.linalg.inv(Ms[np.ix_(ix, ix)])
                    else:
                        W[np.ix_(ix, ix)] = self._ls_mobility(b, x0, com_w[b])
                    fg[o + 5] = 0.0
            Minv = W / dt                                  # so that dt * Minv below is the mobility W
            fg[0:3] = 0.0
        Bu = np.zeros((nv, 3))
        Bu[0:3] = np.eye(3)
        if pp.ee_friction > 0:
            Bu[2, 2] = 0.0                               # no vertical pusher input (held by the runner)

        cts = self.contacts(x0)
        if ls:
            cts = [ct for ct in cts if ct[4] != "ground"]
        gload = {}                                       # fixed_load: block index -> (gamma column, mu N_i) / gs slots
        if fl:   # replace each body's ground pairs by gf blocks (one per support point) + gs blocks (the gammas)
            new, done = [], set()
            for ct in cts:
                if ct[4] != "ground":
                    new.append(ct)
                    continue
                b = ct[6]
                if b in done:
                    continue
                done.add(b)
                gpts = [c_ for c_ in cts if c_[4] == "ground" and c_[6] == b]
                m_b = pp.m_obj if b == 0 else gs[b].obj.mass
                Nis = support_loads(np.array([c_[1][:2] for c_ in gpts]), com_w[b][:2], m_b * G)
                i0 = len(new)
                ngs = -(-len(gpts) // 4)
                for k, c_ in enumerate(gpts):
                    gload[i0 + k] = ("gf", 4 * (i0 + len(gpts) + k // 4) + k % 4)
                    new.append((0.0, c_[1], np.array([0.0, 0, 1]), c_[3], "gf", None, b))
                for k in range(ngs):
                    slots = [(4 * (i0 + j), c_[3] * Nis[j]) for j, c_ in enumerate(gpts) if j // 4 == k]
                    gload[len(new)] = ("gs", slots)
                    new.append((0.0, np.asarray(x0[body_slices(b)[1]], float).copy(), np.array([0.0, 0, 1]), 0.0, "gs", None, b))
            cts = new
        nc = len(cts)
        nl = 4 * nc
        Jrows = np.zeros((nl, nv))                       # in [v_e, (w, v_com)] coordinates
        Jn = np.zeros((nc, nv))
        phi = np.zeros(nc)
        pts, normals = np.zeros((nc, 3)), np.zeros((nc, 3))

        def point_jac(who, pt):
            J = np.zeros((3, nv))
            if who == "ee":
                J[:, 0:3] = np.eye(3)
            elif who is not None:
                o = 3 + 6 * who
                J[:, o:o + 3] = -skew(pt - com_w[who])
                J[:, o + 3:o + 6] = np.eye(3)
            return J

        for i, ct in enumerate(cts):
            ph, pt, n, mu, kind = ct[:5]
            a, b = ct[5:7] if len(ct) > 5 else (("ee", 0) if kind == "ee" else (None, 0))
            Jrel = point_jac(b, pt) - point_jac(a, pt)
            if kind in ("gf", "gs"):                     # fixed-load friction: tangential rows only, no gap term
                if kind == "gf":
                    for j, dvec in enumerate(([1.0, 0, 0], [-1.0, 0, 0], [0, 1.0, 0], [0, -1.0, 0])):
                        Jrows[4 * i + j] = np.array(dvec) @ Jrel
                pts[i], normals[i] = pt, n
                continue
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
        J = Jrows @ Tv
        Jn_s = Jn @ Tv
        Mi_s = Tv_inv @ Minv
        Vu = dt * Mi_s @ Bu
        if qd:                                             # v_e = u / dt (+ compliance term in Vl): u = displacement
            Vu = Tv_inv @ np.vstack([np.eye(3) / dt, np.zeros((nv - 3, 3))])
        Vl = dt * Mi_s @ Jrows.T
        Vc = dt * Mi_s @ fg
        A = np.zeros((nx, nx))
        B = np.zeros((nx, NU))
        D = np.zeros((nx, nl))
        d = np.zeros(nx)
        vi = np.array(vel_idx)
        A[np.ix_(vi, vi)] = 0.0 if qd else np.eye(nv)     # quasi-dynamic: no velocity carried
        B[vi] = Vu
        D[vi] = Vl
        d[vi] = Vc
        # positions: p+ = p + dt v+ (pusher, every body), q+ = q + dt/2 Xi(q0) w+
        lin = [(IPE, slice(0, 3))] + [(body_slices(b)[1], slice(3 + 6 * b + 3, 3 + 6 * b + 6)) for b in range(nb)]
        for rows, vsl in lin:
            A[rows, rows] += np.eye(3)
            if not qd:
                A[rows, vi] += dt * np.eye(nv)[vsl]
            B[rows] += dt * Vu[vsl]
            D[rows] += dt * Vl[vsl]
            d[rows] += dt * Vc[vsl]
        for b in range(nb):
            sq = body_slices(b)[0]
            wsl = slice(3 + 6 * b, 3 + 6 * b + 3)
            A[sq, sq] += np.eye(4)
            if not qd:
                A[sq, vi] += dt / 2 * Xq[b] @ np.eye(nv)[wsl]
            B[sq] += dt / 2 * Xq[b] @ Vu[wsl]
            D[sq] += dt / 2 * Xq[b] @ Vl[wsl]
            d[sq] += dt / 2 * Xq[b] @ Vc[wsl]
        # complementarity: eta_i = phi(q_k)/dt + J_i v_{k+1}; phi(q) ~ phi0 + Jn_s[pos] dP, dP = [dp_e, (2 Xi^T dq, dp)]
        pi = np.array(pos_idx)
        Npos = np.zeros((nv, len(pi)))
        Npos[0:3, 0:3] = np.eye(3)
        for b in range(nb):
            o, c0 = 3 + 6 * b, 3 + 7 * b
            Npos[o:o + 3, c0:c0 + 4] = 2 * Xq[b].T
            Npos[o + 3:o + 6, c0 + 4:c0 + 7] = np.eye(3)
        Jpos = np.repeat(Jn_s, 4, axis=0) @ Npos
        E = np.zeros((nl, nx))
        E[:, pi] = Jpos / dt
        E[:, vi] = 0.0 if qd else J
        F = J @ Vl
        H = J @ Vu
        c = np.repeat(phi, 4) / dt - Jpos @ x0[pi] / dt + J @ Vc
        for i, (kd, info) in gload.items():
            if kd == "gf":                               # eta_ij = gamma_i + d_j . v_i+
                F[4 * i:4 * i + 4, info] += 1.0
            else:                                        # eta_gamma_i = mu N_i - sum_j lam_ij; unused slots eta = 1
                c[4 * i:4 * i + 4] = 1.0
                for k, (col0, muN) in enumerate(info):
                    F[4 * i + k, col0:col0 + 4] -= 1.0
                    c[4 * i + k] = muN
        L_ = LCS(A, B, D, d, E, F, H, c, dt, phi, pts, normals)
        L_.kinds = [ct[4] for ct in cts] if "cts" in locals() else None    # contact type per pair (C3 per-type weights)
        L_.pair_b = [ct[6] if len(ct) > 6 else None for ct in cts] if "cts" in locals() else None   # body b per pair
        return L_


def support_loads(P, c, total):
    """normal loads N_i >= 0 on support points P (n, 2) with sum N = total and sum N_i P_i = total c (moment balance
    of a body resting on the table, centre of pressure at the COM c). Minimum deviation from the equal split (exact
    barycentric weights for 3 points); NNLS if that goes negative (COM outside the support hull: clipped balance)."""
    n = len(P)
    u = np.full(n, total / n)
    A = np.vstack([np.ones(n), P.T])
    b = total * np.r_[1.0, c]
    try:
        N = u + A.T @ np.linalg.solve(A @ A.T, b - A @ u)
    except np.linalg.LinAlgError:
        return u
    if N.min() < 0:
        from scipy.optimize import nnls
        N = nnls(A, b)[0]
        N *= total / max(N.sum(), 1e-12)
    return N


def _dxi_w_dq(w):
    """d(Xi(q) w)/dq: Xi(q) w = [0, w] (x) q is linear in q."""
    wx, wy, wz = w
    return np.array([[0, -wx, -wy, -wz], [wx, 0, -wz, wy], [wy, wz, 0, -wx], [wz, -wy, wx, 0]])


# --------------------------------------------------------------------------------------------- reference plant
def lcs_step(lcs: LCS, x, u, lam):
    return lcs.A @ x + lcs.B @ u + lcs.D @ lam + lcs.d
