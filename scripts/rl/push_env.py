#!/usr/bin/env python3
"""Abstract C3+ push environment for policy search / RL over C3+'s decision rules (src-f1, 2026-11-20).

Design: docs/research/rl_switching_env.md. One episode = one declutter push (pin -> its planned target), C3+ unchanged
(same settings as declutter_e2e / the real runner), but a FORCE-LEVEL pusher instead of declutter_e2e's kinematic one,
because QSPin alone moves the pin whenever the pusher penetrates it and so can never show the real failure (the tip
at the pin with too little force to break the arm's friction, PROGRESS 2026-11-20 patch audit):

  pusher (planar, z held = flat push): m a = K (sp - p) + D (v_sp - v) + F_ff - F_arm_friction - F_contact
      K 2500 N/m, D 110 Ns/m (real push gains), m 1.5 kg (effective EE mass), arm Coulomb friction with stiction
      F_s (identified ~0.74-0.9 N at the tip with friction compensation on) and sliding 0.8 F_s;
  contact: tip disc (radius r) vs the pin's footprint rectangle, penalty stiffness k_c; the pin only moves when the
      contact force exceeds its table friction F_res = mu_g m_pin g (quasi-static; QSPin resolves the motion with the
      pushed-back tip, so the limit surface / tip friction are as in declutter_e2e); pin-pin contact = shove_pins;
  perception: tracked pin pose = truth + N(0, 0.7 mm / 1 deg) at 10 Hz with 80 ms latency (declutter_e2e);
  C3+ re-plans every `plan_period` s of sim time (lockstep: the real robot solves at ~4-6 Hz);
  ForceAdapt (push_c3plus) on the tracked pose + C3+'s contact gap, feed-forward added to the pusher force;
  stop rules = DC.push_status (graspable + neighbour guard) + timeout, as on the robot.

theta: dict of ControllerParams overrides (the decision rules) + "ffa" (ForceAdapt kwargs or None = off).
rand: per-episode domain randomization (pin mass / friction, arm breakaway, K, tracker noise, latency, tool offset).
episode(scene, theta, rand, seed) -> metrics dict (success, time, near-pin static share, repositions, neighbour contacts,
peak contact force, ...). Pure function: parallelize with a process pool (run_batch).
"""
import math
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for p_ in (os.path.join(ROOT, "ci_mpc_planner"), os.path.join(ROOT, "scripts", "real"), os.path.join(ROOT, "scripts", "isaac"),
           os.path.join(ROOT, "scripts", "sim"), os.path.join(ROOT, "mujoco_push", "diag")):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

G = 9.81
PIN_HALF = np.array([0.0195, 0.005])          # QSPin footprint half extents (39 x 10 mm)
# footprint centre in the pin frame (2026-11-25 fix): the parts (objects.make_object "pin": head x -4..16 mm, shank
# -23..-4 mm) span -23..16 mm -> centre -3.5 mm, as the runner's footprint box and declutter.pin_polys. Was 0, so the
# rectangle stuck 3.5 mm out past the head face (phantom contact / landing there) and missed 3.5 mm of the shank.
PIN_C = np.array([-0.0035, 0.0])
HEAD_C, HEAD_HALF, HEAD_TOP = np.array([0.006, 0.0]), np.array([0.010, 0.005]), 0.010   # head box, top 10 mm

# calibrated 2026-11-20 against the robot (calibrate_env.py): tool offset 7 mm + f_s 1.4 N + 0.2 s solve latency ->
# near-pin static 45 % (robot 64-71 %), repos/push 1.0 (1-2), landing err 24 mm (13-39); with ff-adapt the env is
# optimistic (11 % vs the robot's 54 %: no neighbour resistance / jams, no first-touch rotation, no track swaps)
DEFAULT_RAND = dict(m_pin=0.0226, mu_g=0.46, f_s=1.4, k_imp=2500.0, d_imp=110.0, m_ee=1.5, trk_pos=0.0007,
                    trk_yaw=math.radians(1.0), trk_rate=10.0, latency=0.08, tool_off=(0.0, 0.0), k_c=2.0e4,
                    plan_lat=0.2)   # C3+ solve latency [s]: a plan computed from the state at t applies from t + plan_lat
RAND_RANGES = dict(m_pin=(0.5, 2.0), mu_g=(0.5, 1.5), f_s=(0.8, 1.8), k_imp=(0.8, 1.2), trk_pos=(0.5, 2.0),
                   latency=(0.05, 0.15), tool_off=(0.003, 0.007), plan_lat=(0.1, 0.25))   # x-scales except f_s [N], latency [s], tool_off [m] radius


def sample_rand(rng, ranges=RAND_RANGES):
    """Per-episode domain randomization around DEFAULT_RAND."""
    r = dict(DEFAULT_RAND)
    for k, s in (("m_pin", "m_pin"), ("mu_g", "mu_g"), ("k_imp", "k_imp"), ("trk_pos", "trk_pos")):
        lo, hi = ranges[s]
        r[k] = DEFAULT_RAND[k] * math.exp(rng.uniform(math.log(lo), math.log(hi)))
    r["f_s"] = rng.uniform(*ranges["f_s"])
    r["latency"] = rng.uniform(*ranges["latency"])
    a_, rr = rng.uniform(0, 2 * math.pi), rng.uniform(*ranges["tool_off"])
    r["tool_off"] = (rr * math.cos(a_), rr * math.sin(a_))
    r["plan_lat"] = rng.uniform(*ranges["plan_lat"])
    return r


def _rect_sd(p, pose, centre=None, half=None):
    """signed distance from point p (xy) to the pin footprint rectangle at pose (x, y, yaw); outward normal (world).
    centre / half: a box in the pin frame (default: the whole footprint PIN_C / PIN_HALF)."""
    centre = PIN_C if centre is None else centre
    half = PIN_HALF if half is None else half
    c, s = math.cos(pose[2]), math.sin(pose[2])
    d = np.asarray(p, float)[:2] - pose[:2]
    loc = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) - centre
    q = np.abs(loc) - half
    if q[0] > 0 or q[1] > 0:
        qq = np.maximum(q, 0.0)
        dist = float(np.linalg.norm(qq))
        nl = np.sign(loc) * qq / max(dist, 1e-12)
    else:                                       # inside: nearest face
        if q[0] > q[1]:
            dist, nl = float(q[0]), np.array([math.copysign(1.0, loc[0]), 0.0])
        else:
            dist, nl = float(q[1]), np.array([0.0, math.copysign(1.0, loc[1])])
    return dist, np.array([c * nl[0] - s * nl[1], s * nl[0] + c * nl[1]])


SETPOINT_ROBOT = dict(leash=0.006, z_first=0.0, plan_blend=0.12, max_speed=0.10, max_speed_z=0.05, cmd_rate=200.0,
                      flat_push=True)   # the real runner's set-point shaping as used in the pin runs (sp_guards off -> z_first 0)


def _act(t, c, tip, trk):
    """a plan activation for the switch statistics (c3_replay.switch_stats): time, knots, measured tip, tracked pin."""
    return dict(ta=float(t), t=np.asarray(c.t, float).copy(), p=np.asarray(c.p, float).copy(), mode=c.mode,
                tip=np.asarray(tip, float)[:2].copy(), obj=None if trk is None else np.asarray(trk, float).copy())


def _plan_pv(c, t):
    """push_c3plus.interp for push_env's plan objects (attributes): first-order hold of the knots -> position, velocity
    (segment slope; zero before / after the plan)."""
    tk = c.t
    if t <= tk[0]:
        return np.asarray(c.p[0], float), np.zeros(3)
    if t >= tk[-1]:
        return np.asarray(c.p[-1], float), np.zeros(3)
    i = int(np.searchsorted(tk, t, side="right") - 1)
    a = (t - tk[i]) / (tk[i + 1] - tk[i])
    p0_, p1_ = np.asarray(c.p[i], float), np.asarray(c.p[i + 1], float)
    return (1 - a) * p0_ + a * p1_, (p1_ - p0_) / (tk[i + 1] - tk[i])


def build_controller(theta, planner, seed, others_scan, target, clutter_aware=True):
    """push_env's C3+ (SamplingC3) for one push: the cp / planner / C3Options construction of episode(), shared with the
    robot-log replay (c3_replay.py). theta: ControllerParams overrides (ffa / ff_plan already removed)."""
    import push_c3plus as pc
    from ci_mpc_planner.c3plus.c3plus import C3Options
    from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
    from ci_mpc_planner.c3plus.lcs import ObjectGeometry, PlannerParams, obstacle_discs
    from ci_mpc_planner.c3plus.objects import make_object
    # ---- C3+ exactly as declutter_e2e / the real runner (declutter cost, admm 8, N 12, head-only samples) + theta
    r_tool, z_push = 0.0031, 0.008
    cp = dict(n_samples_c3=4, g_scale=0.1, radius_lim=(0.28, 0.78), pos_tol=0.005, ang_tol=0.2, repos_speed=0.1,
              yaw_symmetry=2 * math.pi, w_Q=8000.0, w_Q_pos=5000.0, repos_height=0.04, progress_loops=64,
              progress_drop=0.1, buffer_distance=0.010, sample_clearance=0.008, obstacle_clearance=0.004,
              sample_parts=(0,), z_push=z_push, seed=int(seed) % 100000)
    pl = dict(dict(qd=False, admm=8, rho=1.73), **(planner or {}))     # planner model / ADMM (2026-11-21 qd A/B)
    # planner "declutter_cost" / "N" (opt-in, 2026-11-26): the runner applies DECLUTTER_CP (position-only cost) and
    # N = DECLUTTER_N only with --declutter-cost; 24 of 60 logged pin runs ran WITHOUT it at N 7 (pinpush_0908 ... 1905).
    # Defaults = the former behaviour ("position", N 12).
    if pl.get("declutter_cost", "position"):
        cp.update(pc.DECLUTTER_CP)
    cp.update(theta)
    m_plan = float(pl.get("mass", 0.0226))   # PLANNER's pin mass only (2026-11-23 nominal-mass test); plant keeps r["m_pin"]
    pp = PlannerParams(m_obj=m_plan, inertia=None, mu_ee=0.2, mu_ground=0.46, ee_radius=r_tool)
    pp.n_obstacle = 0
    pp.quasi_dynamic = bool(pl["qd"])
    for k_, v_ in (pl.get("pp") or {}).items():
        assert hasattr(pp, k_), f"PlannerParams has no field {k_}"
        setattr(pp, k_, v_)
    # multi-object planner keys (ci-mpc-e2, 2026-11-23, planar_multi_pin_c3plus criterion 4; all opt-in): ground_model /
    # ls_v_nom (PlannerParams), x_rollout (C3Options.x_from_rollout; SamplingC3 sets relin), multi = K nearest SCAN
    # neighbours appended to the planner state (static scan poses, as the robot runner's --multi)
    if "ground_model" in pl:
        pp.ground_model = str(pl["ground_model"])
    if "ls_v_nom" in pl:
        pp.ls_v_nom = float(pl["ls_v_nom"])
    c3o = C3Options(N=int(pl.get("N", pc.DECLUTTER_N)), admm_iter=int(pl["admm"]), rho_scale=float(pl["rho"]))
    if pl.get("x_rollout"):
        c3o.x_from_rollout = True
    # planner "c3" / "pp": any C3Options / PlannerParams field (src-pa 2026-12-02: G-weight search on the R1844 setup;
    # e.g. {"c3": {"scale_fixed": 0.043, "seed_oo": True, "g_lam": ..., "u_lam": ...}, "pp": {"mu_oo": 0.3}})
    for k_, v_ in (pl.get("c3") or {}).items():
        assert hasattr(c3o, k_), f"C3Options has no field {k_}"
        setattr(c3o, k_, v_)
    geom = ObjectGeometry(make_object("pin", m_plan), pp.n_ground)
    ctrl = SamplingC3(geom, pp, c3o, ControllerParams(**cp))
    n_multi = int(pl.get("multi", 0))
    if n_multi > 0:
        ctrl.set_extras([ObjectGeometry(make_object("pin", m_plan), pp.n_ground) for _ in range(n_multi)])
    if clutter_aware:   # False = Isaac PDG configs (no --clutter-aware): C3+ samples without neighbour discs
        ctrl.set_obstacles([d for o in others_scan for d in obstacle_discs(make_object("pin"), o[0], o[1], o[2], r_min=0.004)])
    ctrl.reset_goal(target[:2], float(target[2]))
    return dict(r_tool=r_tool, z_push=z_push, pl=pl, m_plan=m_plan, pp=pp, c3o=c3o, geom=geom, ctrl=ctrl, n_multi=n_multi,
                cp=cp)


def episode(scene, theta=None, rand=None, seed=0, t_lim=60.0, plan_period=0.2, dt=0.001, record=False, start_tip=None,
            nb_resist=True, planner=None, stop_rules=True, clutter_aware=True, plant="lcs", contact_dt=0.01, landing=False,
            setpoint=None):
    """scene: dict(pins=[(x, y, yaw)...], pin=index, target=(x, y, yaw)). Returns a metrics dict."""
    from ci_mpc_planner import declutter as DC
    from ci_mpc_planner.c3plus.c3plus import C3Options
    from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
    from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, IVE, IVO, IW, NX, ObjectGeometry, PlannerParams, quat_yaw, obstacle_discs
    from ci_mpc_planner.c3plus.objects import make_object
    from pin_qs_plant import QSPin
    import push_c3plus as pc
    from declutter_e2e import shove_pins
    from multi_lcs_test import interp

    theta = dict(theta or {})
    ffa_kw = theta.pop("ffa", None)
    # planned-force feed-forward (runner --ff-force, Push Anything's OSC feed-forward; src-f1 / src-40132 2026-11-23):
    # C3+'s planned pusher force in C3 mode, clipped to this many N; None = off. Exclusive with ffa (ffa wins).
    ff_plan_max = theta.pop("ff_plan", None)
    r = dict(DEFAULT_RAND, **(rand or {}))
    rng = np.random.default_rng(seed)
    W = [np.asarray(q, float).copy() for q in scene["pins"]]
    k = int(scene["pin"])
    target = np.asarray(scene["target"], float)
    others_scan = [W[j].copy() for j in range(len(W)) if j != k]
    g = DC.Gripper(margin=0.012)
    need = DC.freed_by(W[k], target, others_scan, g)
    gap0 = DC.min_pin_dist(0, [W[k]] + others_scan)

    # ---- C3+ exactly as declutter_e2e / the real runner (build_controller: shared with c3_replay.py)
    _bc = build_controller(theta, planner, seed, others_scan, target, clutter_aware)
    r_tool, z_push, pl, m_plan, pp, c3o, geom, ctrl, n_multi = (_bc[k] for k in (
        "r_tool", "z_push", "pl", "m_plan", "pp", "c3o", "geom", "ctrl", "n_multi"))
    # executor (2026-11-24, robot line-executor port): "line" = push_c3plus._line_step (Isaac PDGc8L / the runner's
    # --executor line) instead of C3+; line_lead / line_clear as the runner (robot defaults 2 mm / 2 mm)
    exe = str(pl.get("executor", "c3"))
    if exe == "line":
        pc._C.clear()
        pc._C.update(ctrl=ctrl, final=(target[:2].copy(), float(target[2])), executor="line")
        pc._C["line"] = dict(sp=None, mode="up", n=0, bk=None, v=float(pl.get("line_v", 0.04)),
                             k=float(pl.get("line_k", 3.0)), lat=float(pl.get("line_lat", 0.006)), dt=plan_period,
                             lead=pl.get("line_lead"), clear=float(pl.get("line_clear", 0.0)),
                             others=[np.asarray(o, float) for o in others_scan], tool_r=r_tool,
                             fixdir=bool(pl.get("line_fixdir", False)))
        ffa_kw, ff_plan_max = None, None
    ffa = pc.ForceAdapt(**ffa_kw) if ffa_kw is not None else None
    h = geom.h
    qs = QSPin(r=r_tool)
    # PLANT (2026-11-22): "lcs" = pin-tip-table contact by the validated quasi-dynamic LCS (exact LCP, rebuilt every
    # contact_dt around the current state: pin rigid body on 3 support points, Coulomb table friction mu_g m g, tip
    # friction mu_ee, off-centre pushes rotate; the arm's tip motion over the step is the commanded pusher displacement,
    # the contact force is the arm's reaction for the next step). "qs" = the former kinematic QSPin + penalty contact,
    # which let pins slide / rotate off far too freely vs Isaac (isaac_calib smoke: env reached 0-6 % vs 56-84 %).
    if plant == "lcs":
        from ci_mpc_planner.c3plus.lcs import LCSFactory, yaw_of
        from ci_mpc_planner.c3plus.c3plus import solve_lcp
        # plant tip-pin friction: rand "mu_ee_plant" (2026-11-24 honest calibration: robot pins pushed at their end
        # translated with the tip, the env pin at 0.2 slid sideways off it); default 0.2 = as before
        ppp = PlannerParams(m_obj=r["m_pin"], inertia=None, mu_ee=float(r.get("mu_ee_plant", 0.2)), mu_ground=r["mu_g"],
                            ee_radius=r_tool, dt=contact_dt)
        ppp.n_obstacle = 0
        # contact compliance of the lcs plant: rand "qd_k_plant" (opt-in, 2026-11-25 sbi prior; k_c is the qs plant's only)
        ppp.quasi_dynamic, ppp.qd_k_ee, ppp.qd_eps = True, float(r.get("qd_k_plant", 1000.0)), 1.0
        pgeom = ObjectGeometry(make_object("pin", r["m_pin"]), ppp.n_ground)
        pfac = LCSFactory(pgeom, ppp)
        n_c = max(1, int(round(contact_dt / dt)))
        p_c = None                                    # tip position at the last contact step
        F_c = np.zeros(2)

    # ---- pusher state (planar; z held at z_push = flat push), start 4 cm behind the pin along the push, at push height
    d_ = target[:2] - W[k][:2]
    d_ /= max(np.linalg.norm(d_), 1e-9)
    tool_off = np.asarray(r["tool_off"], float)       # true tip = commanded / believed tip + offset (calibration error)
    start = np.asarray(start_tip, float)[:2] if start_tip is not None else W[k][:2] - 0.04 * d_   # believed tip start
    p = start + tool_off
    v = np.zeros(2)
    sp = start.copy()
    vmax = 0.10
    # setpoint (opt-in, 2026-11-26, src-58 finding: C3 approach set-point 6.9 mm/s on the robot vs 19.4 mm/s here): the real
    # runner's publish() shaping (push_c3plus_real.py ~1040-1095, plan blend ~1637-1650), at cmd_rate: plan p / v
    # (segment slope) cross-faded from the previous plan over plan_blend (smoothstep); flat_push: z = z_push, vz = 0 in
    # C3 mode; z_first (height first, xy waits); step limited by max_speed * dt and max_speed_z * dt; set-point leashed
    # per axis to the MEASURED tip +- leash, velocity ff = the plan velocity (clipped to max_speed) zeroed on leashed
    # axes. setpoint={} = SETPOINT_ROBOT. None = the former shaping (xy rate limit, ff = set-point rate).
    spc = None if setpoint is None else dict(SETPOINT_ROBOT, **setpoint)
    sp_v, next_pub, blend, cmd_seen, t_pub = np.zeros(2), 0.0, None, None, 0.0
    # tip height (2026-11-22): a real state, tracking the set-point z at the runner's --max-speed-z 0.05 m/s. Formerly
    # reset to z_push at every replan -> each repositioning plan restarted its lift phase and the tip never moved
    # sideways (C3+ parked in repos mode; isaac_calib debug PDGc8d1p64/s4 push 0)
    pz = float(start_tip[2]) if (start_tip is not None and len(start_tip) > 2) else z_push
    vz_max, z_touch = 0.05, 0.012                     # tip centre below z_touch can touch the pin (pin top ~10 mm + r_tool)
    F_res0 = r["mu_g"] * r["m_pin"] * G
    n_touch = 0                                       # neighbours the pushed pin drove in the last shove (chains incl.)
    hist, trk, next_track, next_plan, cmd, t = [], None, 0.0, 0.0, None, 0.0
    trk_tw = None
    lat_samples = r.get("plan_lat_samples")
    lat_prev = lat_cur = float(r["plan_lat"])
    pending = None                                    # (t_apply, cmd, ee) while the robot "solves" (plan_lat > 0)
    acts = []                                         # record=True: every plan activation (switch statistics, c3_replay)
    m = dict(n_plans=0, n_repos=0, mode_prev=None, near_t=0.0, near_static_t=0.0, contact_t=0.0, peak_fc=0.0,
             nb_contacts=0, solve_ms=[], ff_max=0.0, ff_sum=0.0)
    win = []                                          # (t, pin xy) for the near-pin static share (3 mm / 3 s rule)
    stop, success = None, False
    rec = [] if record else None
    # robot-log recalibration (2026-11-23, opt-in): impact launch (rand "restitution" e: a still pin struck by the tip
    # takes (1 + e) x the tip's normal speed and slides on with table friction once it leaves the tip) and landing
    # (landing=True: the tip descending onto the pin's top ends the push as a failure, the runner's force abort)
    v_pin, in_contact_prev, pz_prev = np.zeros(2), False, pz
    e_rest = float(r.get("restitution", 0.0))
    tip_bias = np.asarray(r.get("tip_bias", (0.0, 0.0)), float)
    # ---- identified-model keys (Phase 0.4 of docs/PLAN_principled_2026-11-26.md, src-f1 2026-11-25; all opt-in, absent =
    # unchanged). Controller integral (runner --push-integral on): I += int_gain * e * dt per axis, clipped to +-int_cap
    # (integrator_limits xy), e = set-point - measured tip, active in every mode (c3 / repos / hold), added to the drive.
    int_gain, int_cap = float(r.get("int_gain", 0.0)), float(r.get("int_cap", 0.0))
    I_int = np.zeros(2)
    # tip disturbance: Ornstein-Uhlenbeck force (sd tip_dist_sd N, correlation time tip_dist_tau s) for the free-space
    # tracking residual the bias + lag model leaves (0.2: resid sd 1.45 mm); 0 = off
    tip_dist_sd, tip_dist_tau = float(r.get("tip_dist_sd", 0.0)), float(r.get("tip_dist_tau", 0.1))
    F_dist = np.zeros(2)
    # perception: "perc" = perception_model.json dict (or its path). Per tracker sample: bin by the TRUE tip-centre to
    # pin-outline distance; one camera with the bin's one-camera share, else two; per-axis noise = the measured untouched
    # noise (1 cam 1.50 mm / 6.8 deg, 2 cams 0.60 mm / 1.2 deg) scaled by the bin's two-camera disagreement relative to the
    # far bin (fused sd = disagreement median / 2.355 for two independent cameras, Rayleigh); within perc_bias_d (10 mm)
    # of the outline a contact-normal bias toward the tip b ~ N(perc_bias_mu, perc_bias_sd) [m] (the 31 % tip-in-pin
    # overlap of the logs; sbi infers mu / sd). Replaces trk_pos / trk_yaw / trk_near; trk_rate / latency still apply.
    perc = r.get("perc")
    if isinstance(perc, str):
        import json as _json
        perc = _json.load(open(os.path.expanduser(perc)))
    perc_sd, perc_bias_d = [], float(r.get("perc_bias_d", 0.010))
    if perc is not None:
        far = perc["bins"][-1]["disagree_med_mm"]
        for b in perc["bins"]:
            sc = b["disagree_med_mm"] / far
            perc_sd.append({c: (1e-3 * perc["noise"][str(c)]["pos_sd_mm"] * sc,
                                math.radians(perc["noise"][str(c)]["yaw_sd_deg"]) * sc) for c in (1, 2)})
    # time-structured perception error (opt-in, src-58 2026-11-26 measurements: end-of-push track vs scan offset sd
    # ~1.5 mm per push, untouched-pin residual autocorrelation 0.9 @ 0.1 s / 0.7 @ 1 s -> tau ~3.5 s, along-axis bias
    # -0.9 mm toward the shank, two-camera flip-flop near the tip). All in the PIN frame (x = axis, + toward the head):
    #   perc_ou_sd [m] (or perc_ou_sd_along / perc_ou_sd_across), perc_ou_yaw_sd [rad], perc_ou_tau [s, 3.5]: OU pose
    #     error, stationary start, advanced at every tracker sample;
    #   perc_bias_along [m]: constant offset along the pin axis;
    #   perc_flip_sd [m], perc_flip_yaw_sd [rad], perc_flip_p [0.5]: within perc_bias_d of the outline and with two
    #     cameras (perc model only), a per-push second-camera hypothesis h ~ N(0, sd); each sample takes it with prob p.
    ou_along = float(r.get("perc_ou_sd_along", r.get("perc_ou_sd", 0.0)))
    ou_across = float(r.get("perc_ou_sd_across", r.get("perc_ou_sd", 0.0)))
    ou_yaw, ou_tau = float(r.get("perc_ou_yaw_sd", 0.0)), float(r.get("perc_ou_tau", 3.5))
    bias_along = float(r.get("perc_bias_along", 0.0))
    flip_sd, flip_yaw, flip_p = float(r.get("perc_flip_sd", 0.0)), float(r.get("perc_flip_yaw_sd", 0.0)), float(r.get("perc_flip_p", 0.5))
    ou_on, flip_on = (ou_along > 0 or ou_across > 0 or ou_yaw > 0), (flip_sd > 0 or flip_yaw > 0)
    perc_time = ou_on or bias_along != 0.0 or flip_on
    ou_sd3 = np.array([ou_along, ou_across, ou_yaw])
    ou = ou_sd3 * rng.standard_normal(3) if ou_on else np.zeros(3)
    flip_h = np.r_[flip_sd * rng.standard_normal(2), flip_yaw * rng.standard_normal()] if flip_on else np.zeros(3)
    two_near = False
    # tracker twist (opt-in, src-58 2026-11-26): the robot's pin_tracker publishes a finite-difference velocity of its
    # own track, smoothed v <- ema v + (1 - ema) v_fd (pin_tracker.py ~211-215, ema 0.6), and the runner feeds it to C3+
    # as the object velocity (x[13:19]); push_env gave C3+ zero object velocity. rand "trk_twist_ema" = ema (absent = off).
    tw_ema = r.get("trk_twist_ema")
    tw_v, tw_w = np.zeros(2), 0.0
    while t < t_lim:
        # tracker
        if t >= next_track:
            if perc is not None:     # identified perception model (Phase 0.3 perception_model.json), opt-in rand "perc"
                sd_t, nrm_t = _rect_sd(p, W[k])
                b_ = next(i_ for i_, b in enumerate(perc["bins"]) if sd_t < 1e-3 * b["hi_mm"] or i_ == len(perc["bins"]) - 1)
                one_ = rng.random() < perc["bins"][b_]["one_cam"]
                s_xy, s_yaw = perc_sd[b_][1 if one_ else 2]
                noise = np.r_[rng.normal(0, s_xy, 2), rng.normal(0, s_yaw)]
                if sd_t < perc_bias_d:   # contact-normal bias toward the tip (occluded side), b ~ N(mu_b, sd_b)
                    noise[:2] += rng.normal(r.get("perc_bias_mu", 0.0), r.get("perc_bias_sd", 0.0)) * nrm_t
                two_near = (sd_t < perc_bias_d) and not one_
                hist.append((t, W[k] + noise))
            elif "trk_near" in r:      # fitted robot tracker (tracker_model.json): noisier with the tip near the pin, jumps
                near_ = float(np.linalg.norm(p - W[k][:2])) < 0.03
                noise = np.r_[rng.normal(0, r["trk_near"] if near_ else r["trk_pos"], 2),
                              rng.normal(0, r["trk_near_yaw"] if near_ else r["trk_yaw"])]
                if near_ and rng.random() < r.get("trk_jump_rate", 0.0) / r["trk_rate"]:
                    a_, mag_ = rng.uniform(0, 2 * math.pi), rng.uniform(0.003, 0.006)
                    noise[:2] += mag_ * np.array([math.cos(a_), math.sin(a_)])
                hist.append((t, W[k] + noise))
            else:
                hist.append((t, W[k] + np.r_[rng.normal(0, r["trk_pos"], 2), rng.normal(0, r["trk_yaw"])]))
            if perc_time:
                c_, s_ = math.cos(W[k][2]), math.sin(W[k][2])
                Rp = np.array([[c_, -s_], [s_, c_]])
                extra = np.zeros(3)
                if ou_on:
                    a_ = math.exp(-1.0 / (r["trk_rate"] * ou_tau))
                    ou = a_ * ou + math.sqrt(1.0 - a_ * a_) * ou_sd3 * rng.standard_normal(3)
                    extra += np.r_[Rp @ ou[:2], ou[2]]
                if bias_along != 0.0:
                    extra[:2] += Rp @ np.array([bias_along, 0.0])
                if flip_on and two_near and rng.random() < flip_p:
                    extra += np.r_[Rp @ flip_h[:2], flip_h[2]]
                hist[-1] = (hist[-1][0], hist[-1][1] + extra)
            if tw_ema is not None:
                if len(hist) > 1:
                    dt_ = hist[-1][0] - hist[-2][0]
                    v_fd = (hist[-1][1][:2] - hist[-2][1][:2]) / dt_
                    w_fd = ((hist[-1][1][2] - hist[-2][1][2] + math.pi) % (2 * math.pi) - math.pi) / dt_
                    tw_v = float(tw_ema) * tw_v + (1.0 - float(tw_ema)) * v_fd
                    tw_w = float(tw_ema) * tw_w + (1.0 - float(tw_ema)) * w_fd
                hist[-1] = (hist[-1][0], hist[-1][1], (tw_v.copy(), tw_w))
            next_track = t + 1.0 / r["trk_rate"]
        av = [s_ for s_ in hist if s_[0] <= t - r["latency"]]
        if av:
            trk = av[-1][1]
            trk_tw = av[-1][2] if len(av[-1]) > 2 else None
        # a plan whose (simulated) solve has finished takes over BEFORE the next solve starts (else a plan due exactly
        # at the next solve time was overwritten and never applied: plan_lat = plan_period froze the tip, 97 % "stall")
        if pending is not None and t >= pending[0]:
            cmd, ee, pending = pending[1], pending[2], None
            if record:
                acts.append(_act(t, cmd, p - tool_off, trk))
        # planner (lockstep)
        if t >= next_plan and trk is not None:
            # stop_rules=False: Isaac per-push rule (target reached or timeout only; no graspable / neighbour stop)
            st_, gap_ = (DC.push_status(trk, others_scan, g, start_gap=gap0, stop_buffer=0.002, guard=0.0015, need=need)
                         if stop_rules else (None, None))
            if st_ is not None:
                stop, success = dict(reason=st_, gap_mm=float(1e3 * gap_), t=float(t)), st_ == "graspable"
                break
            x = np.zeros(NX)
            x[IPE] = np.r_[sp if cmd is None else p - tool_off, pz]
            x[IVE] = np.r_[v, 0.0]
            if tw_ema is not None and trk_tw is not None:
                x[IW] = [0.0, 0.0, trk_tw[1]]
                x[IVO] = [trk_tw[0][0], trk_tw[0][1], 0.0]
            x[IQ] = quat_yaw(trk[2])
            x[IPO] = [trk[0], trk[1], h]
            if n_multi > 0:
                near = sorted(others_scan, key=lambda o: float(np.hypot(o[0] - trk[0], o[1] - trk[1])))[:n_multi]
                xm = np.zeros(NX + 13 * n_multi)
                xm[:NX] = x
                for i_, o_ in enumerate(near):
                    xm[NX + 13 * i_:NX + 13 * i_ + 4] = quat_yaw(o_[2])
                    xm[NX + 13 * i_ + 4:NX + 13 * i_ + 7] = [o_[0], o_[1], h]
                x = xm
            if ctrl.at_goal(x):
                stop, success = dict(reason="at_goal", t=float(t)), True
                break
            # per-cycle latency (opt-in rand "plan_lat_samples", 2026-11-26): one draw from the run's measured solve times
            # per replan; as the runner, C3+ times its knots with the PREVIOUS cycle's latency (w_cycle last_solve), the
            # current draw sets when this plan takes over and when the next solve starts. Absent: both = plan_lat.
            if lat_samples is not None:
                lat_prev, lat_cur = lat_cur, float(lat_samples[int(rng.integers(len(lat_samples)))])
            if lat_prev > 0:
                ctrl.record_solve_time(lat_prev)  # as the real runner: C3+ times its knots for the solve latency
            t_s = time.perf_counter()
            if exe == "line":
                from types import SimpleNamespace
                rl_ = pc._line_step(x, t, 0.0, 0.0)
                cmd_new = SimpleNamespace(mode=rl_["mode"], t=rl_["t"], p=rl_["p"], f=rl_["f"], info=dict(reason=rl_["reason"]))
                m["line_reason"] = rl_["reason"]
            else:
                cmd_new = ctrl.step(x, t)
            m["solve_ms"].append(1e3 * (time.perf_counter() - t_s))
            m["n_plans"] += 1
            if cmd_new.mode == "repos" and m["mode_prev"] != "repos":
                m["n_repos"] += 1
            m["mode_prev"] = cmd_new.mode
            ee_new = pc._ee_contact(ctrl, x)
            if lat_cur > 0 and cmd is not None:
                pending = (t + lat_cur, cmd_new, ee_new)   # the old plan keeps running while "solving"
            else:
                cmd, ee = cmd_new, ee_new
                if record:
                    acts.append(_act(t, cmd, p - tool_off, trk))
            next_plan = t + max(plan_period, lat_cur)
        # set-point (rate-limited, like the runner) and feed-forward
        F_ff, v_sp = np.zeros(2), np.zeros(2)
        if cmd is not None and spc is not None:
            if cmd is not cmd_seen:                   # a new plan took over: cross-fade from the previous one
                blend = (cmd_seen, t) if (cmd_seen is not None and spc["plan_blend"] > 0) else None
                cmd_seen = cmd
            if t >= next_pub:
                dtp = min(max(t - t_pub, 1e-4), 0.05)
                t_pub = t
                pp_, vp_ = _plan_pv(cmd, t)
                if blend is not None:
                    w_ = (t - blend[1]) / spc["plan_blend"]
                    if w_ >= 1.0:
                        blend = None
                    else:
                        w_ = w_ * w_ * (3 - 2 * w_)
                        po_, vo_ = _plan_pv(blend[0], t)
                        pp_, vp_ = (1 - w_) * po_ + w_ * pp_, (1 - w_) * vo_ + w_ * vp_
                if spc["flat_push"] and cmd.mode == "c3":
                    pp_, vp_ = np.r_[pp_[:2], z_push], np.r_[vp_[:2], 0.0]
                sp3 = np.r_[sp, pz]
                step = pp_ - sp3
                if spc["z_first"] > 0 and abs(step[2]) > spc["z_first"]:
                    step[:2] = 0.0
                n_ = float(np.linalg.norm(step))
                if n_ > spc["max_speed"] * dtp:
                    step *= spc["max_speed"] * dtp / n_
                if abs(step[2]) > spc["max_speed_z"] * dtp:
                    step *= spc["max_speed_z"] * dtp / abs(step[2])
                sp3 = sp3 + step
                vv_ = np.asarray(vp_, float).copy()
                if np.linalg.norm(vv_) > spc["max_speed"]:
                    vv_ *= spc["max_speed"] / np.linalg.norm(vv_)
                if spc["leash"] > 0:
                    meas = np.r_[p - tool_off, pz]       # the robot's measured pusher (kinematics in its own frame)
                    lo_, hi_ = meas - spc["leash"], meas + spc["leash"]
                    leashed = (sp3 < lo_) | (sp3 > hi_)
                    sp3 = np.clip(sp3, lo_, hi_)
                    vv_[leashed] = 0.0
                sp, pz, sp_v = sp3[:2].copy(), float(sp3[2]), vv_[:2].copy()
                next_pub = max(next_pub + 1.0 / spc["cmd_rate"], t)
            v_sp = sp_v
        elif cmd is not None:
            pd, _ = interp(cmd, t)
            step = pd[:2] - sp
            n_ = float(np.linalg.norm(step))
            if n_ > vmax * dt:
                step *= vmax * dt / n_
            sp = sp + step
            v_sp = step / dt
            pz += float(np.clip(pd[2] - pz, -vz_max * dt, vz_max * dt))
        if cmd is not None:
            pd, _ = interp(cmd, t)
            if ffa is not None and trk is not None:
                act_ = cmd.mode == "c3"
                if cmd.mode == "repos":
                    ffa.reset()
                ffa.update(t, act_, ee.get("ee_gap"), trk[:2], target[:2])
                if act_:
                    i_f = int(np.clip(np.searchsorted(cmd.t, t, side="right") - 1, 0, len(cmd.f) - 1))
                    F_ff = ffa.force(np.asarray(cmd.f[i_f], float)[:2], ee.get("ee_normal"))[:2]
                    nf = float(np.linalg.norm(F_ff))
                    if nf > ffa.kmax:
                        F_ff *= ffa.kmax / nf
            elif ff_plan_max is not None and cmd.mode == "c3" and getattr(cmd, "f", None) is not None and len(cmd.f):
                i_f = int(np.clip(np.searchsorted(cmd.t, t, side="right") - 1, 0, len(cmd.f) - 1))
                F_ff = np.asarray(cmd.f[i_f], float)[:2].copy()
                nf = float(np.linalg.norm(F_ff))
                if nf > float(ff_plan_max):
                    F_ff *= float(ff_plan_max) / nf
        # contact force on the tip and pin motion
        sd, nrm = _rect_sd(p, W[k])
        pen = r_tool - sd
        if plant == "lcs":
            step_i = int(round(t / dt))
            if p_c is None:
                p_c = p.copy()
            if step_i % n_c == 0:
                F_c = np.zeros(2)
                # landing = the robot's definition (robot_replay_calib: f_z < -4 N with the tip above 9.5 mm): the tip
                # comes down onto the HEAD top (10 mm; the shank top is 9 mm, below that threshold)
                if (landing and pz > z_push + 0.0015 and pz < z_touch + 0.001 and pz < pz_prev - 1e-6
                        and _rect_sd(p, W[k], HEAD_C, HEAD_HALF)[0] < r_tool):
                    stop, success = dict(reason="landing", t=float(t)), False      # came down onto the pin
                    break
                pz_prev = pz
                touched = False
                if pz < z_touch and (sd - r_tool < 0.01 or float(np.linalg.norm(p - p_c)) > 0.01):   # contact possible
                    ppp.mu_ground = r["mu_g"] * (1 + (n_touch if nb_resist else 0))   # neighbours add their friction
                    xq = np.zeros(NX)
                    xq[IPE] = [p_c[0], p_c[1], z_push]
                    xq[IQ] = quat_yaw(W[k][2])
                    xq[IPO] = [W[k][0], W[k][1], pgeom.h]
                    Lq = pfac.build(xq)
                    uq = np.r_[p - p_c, 0.0]
                    lam = solve_lcp(Lq.F, Lq.E @ xq + Lq.H @ uq + Lq.c)
                    xn = Lq.A @ xq + Lq.B @ uq + Lq.D @ lam + Lq.d
                    lam_ee = lam[:4]
                    if lam_ee.sum() > 1e-9:            # tip in contact: pin moves, tip held where the contact allows
                        W[k] = np.array([xn[IPO][0], xn[IPO][1], yaw_of(xn[IQ] / np.linalg.norm(xn[IQ]))])
                        p = xn[IPE][:2].copy()
                        n0, tq = Lq.normals[0], np.cross(Lq.normals[0], [0, 0, 1.0])
                        tq = tq / max(np.linalg.norm(tq), 1e-9)
                        f3 = sum(lam_ee[j] * (n0 + 0.2 * dv) for j, dv in enumerate([tq, -tq, np.cross(n0, tq), -np.cross(n0, tq)]))
                        F_c = -f3[:2]                  # reaction on the tip (normal points tip -> pin)
                        m["contact_t"] += contact_dt
                        m["peak_fc"] = max(m["peak_fc"], float(np.linalg.norm(F_c)))
                        touched = True
                        if e_rest > 0 and not in_contact_prev:          # impact on a still pin: launch
                            vn_ = max(0.0, float(v @ n0[:2]))
                            v_pin = (1.0 + e_rest) * vn_ * n0[:2]
                        elif e_rest > 0:
                            v_pin = np.zeros(2)
                if not touched and float(np.linalg.norm(v_pin)) > 1e-6:  # launched pin slides on, friction decelerates
                    W[k][:2] = W[k][:2] + v_pin * contact_dt
                    sp_ = float(np.linalg.norm(v_pin))
                    v_pin = v_pin * max(0.0, sp_ - r["mu_g"] * G * contact_dt) / sp_
                in_contact_prev = touched
                p_c = p.copy()
        elif pen > 0 and pz < z_touch:
            m["contact_t"] += dt
            fc = r["k_c"] * pen
            # neighbour resistance: pushing the pin into neighbours (and their neighbours) must also overcome THEIR
            # table friction (2026-11-21: the kinematic shove moved them for free -> clusters could never jam)
            F_res = F_res0 * (1 + (n_touch if nb_resist else 0))
            if fc > F_res:                             # pin slides: QSPin moves it, the tip feels the pin's resistance
                back = p - nrm * (F_res / r["k_c"])
                qs.step(W[k], np.r_[back, z_push], 0.0)
                fc = F_res
            F_c = fc * nrm
            m["peak_fc"] = max(m["peak_fc"], fc)
        else:
            F_c = np.zeros(2)
        # pusher dynamics with arm stiction
        # tip_bias (opt-in, 2026-11-24 robot fit): constant offset of the impedance equilibrium (the robot's measured tip
        # rests ~2.3 mm short of a still set-point in base x, no integral outside hold mode) - the planner sees it
        F_drive = r["k_imp"] * ((sp + tool_off - tip_bias) - p) + r["d_imp"] * (v_sp - v) + F_ff + F_c
        if int_gain > 0 and cmd is not None:
            I_int = np.clip(I_int + int_gain * ((sp + tool_off) - p) * dt, -int_cap, int_cap)
            F_drive = F_drive + I_int
        if tip_dist_sd > 0:
            a_ou = dt / tip_dist_tau
            F_dist = F_dist * (1 - a_ou) + tip_dist_sd * math.sqrt(2 * a_ou) * rng.standard_normal(2)
            F_drive = F_drive + F_dist
        sv = float(np.linalg.norm(v))
        if sv < 1e-4 and float(np.linalg.norm(F_drive)) <= r["f_s"]:
            v = np.zeros(2)                            # stuck: stiction holds
        else:
            fric = -0.8 * r["f_s"] * (v / sv if sv > 1e-9 else F_drive / max(np.linalg.norm(F_drive), 1e-9))
            v_new = v + (F_drive + fric) / r["m_ee"] * dt
            v = np.zeros(2) if (sv > 1e-9 and float(np.dot(v_new, v)) < 0) else v_new   # friction cannot reverse v
        p = p + v * dt
        # pin-pin contact
        if int(round(t / dt)) % 10 == 0:              # every 10 ms (the pin moves < 1 mm in that time)
            before = [q.copy() for q in W]
            shove_pins(W, pusher=k)
            moved = [j for j in range(len(W)) if j != k and np.linalg.norm(W[j][:2] - before[j][:2]) > 1e-6]
            n_touch = len(moved)
            if moved:
                m["nb_contacts"] += 1
        # metrics: near-pin static share (tip within 6 mm of the pin outline, pin < 3 mm net in 3 s)
        if cmd is not None and cmd.mode == "c3" and sd - r_tool < 0.006 and pz < 0.02:
            m["near_t"] += dt
            win.append((t, W[k][:2].copy()))
            while win and t - win[0][0] > 3.0:
                win.pop(0)
            if t - win[0][0] > 1.5 and np.linalg.norm(W[k][:2] - win[0][1]) < 0.003:
                m["near_static_t"] += dt
        nf = float(np.linalg.norm(F_ff))
        m["ff_max"], m["ff_sum"] = max(m["ff_max"], nf), m["ff_sum"] + nf * dt
        if record and int(round(t / dt)) % 20 == 0:
            # appended fields (2026-11-26, src-58): [8] the TRACKED pin pose the planner saw (the robot's traj.npz logs the
            # tracked pose, rec[1] is the truth -> compute robot-comparable pin statistics on [8]); [9] C3+'s current
            # config cost (what the progress rule compares; the robot logs it as log.jsonl sw.cfg)
            prog_ = getattr(ctrl, "progress", None)
            rec.append((t, W[k].copy(), p.copy(), sp.copy(), F_ff.copy(), float(np.linalg.norm(F_c)),
                        cmd.mode if cmd is not None else None, (cmd.info.get("reason") if cmd is not None else None),
                        None if trk is None else np.array(trk, float).copy(),
                        float(prog_[-1]) if prog_ else None))
        t += dt
    land_err = float(np.linalg.norm(W[k][:2] - target[:2]))
    out = dict(success=bool(success), stop=(stop or {}).get("reason", "timeout"), t=float(t), land_err_mm=1e3 * land_err,
               n_plans=m["n_plans"], n_repos=m["n_repos"], near_t=m["near_t"],
               near_static_share=m["near_static_t"] / max(m["near_t"], 1e-9), contact_t=m["contact_t"],
               peak_fc=m["peak_fc"], nb_contacts=m["nb_contacts"], ff_max=m["ff_max"],
               solve_ms=float(np.median(m["solve_ms"])) if m["solve_ms"] else None,
               all_graspable=bool(all(DC.graspable(W, g))))
    if record:
        out["rec"] = rec
        out["acts"] = acts
    return out


def _run_one(job):
    try:
        return episode(**job)
    except Exception as e:                              # a failing episode must not kill the batch
        return dict(success=False, stop="error", error=repr(e), t=0.0)


def run_batch(jobs, workers=32):
    """jobs: list of episode() kwargs -> list of metrics, in order (process pool, one BLAS thread per worker)."""
    import multiprocessing as mp
    if workers <= 1:
        return [_run_one(j) for j in jobs]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_run_one, jobs, chunksize=1)


def scenes_from_scans(paths, rng=None, jitter=(0.0, 0.0)):
    """One push scene per scan: the planner's first step (greedy, as pin_plan) on the scanned pins (+ optional jitter)."""
    import json
    from ci_mpc_planner import declutter as DC
    rng = rng or np.random.default_rng(0)
    out = []
    for pth in paths:
        d = json.load(open(pth))
        P = [np.array(q["pose"] if isinstance(q, dict) else q, float) for q in d["pins"]]
        if jitter[0] > 0:
            P = [q + np.r_[rng.normal(0, jitter[0], 2), rng.normal(0, jitter[1])] for q in P]
        pl = DC.plan_push(P, DC.Gripper(margin=0.012), reach=((0.30, 0.70), (-0.30, 0.30)), tool_r=0.0031, w_sep=1.0)
        if pl is not None:
            out.append(dict(pins=[q.tolist() for q in P], pin=int(pl.pin), target=[float(v_) for v_ in pl.target],
                            src=os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(pth))))))
    return out


if __name__ == "__main__":
    import argparse
    import glob
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--scans", default=os.path.expanduser("~/ci_mpc_runs/real/mpc_free/pinpush_1*/scan_1/pinsee/pins.json"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ffa", action="store_true")
    ap.add_argument("--rand", action="store_true")
    a = ap.parse_args()
    sc = scenes_from_scans(sorted(glob.glob(a.scans)))[: a.n]
    rng = np.random.default_rng(1)
    jobs = [dict(scene=s, theta=dict(ffa={} if a.ffa else None), rand=sample_rand(rng) if a.rand else None, seed=i)
            for i, s in enumerate(sc)]
    t0 = time.time()
    res = run_batch(jobs, a.workers)
    for s, r_ in zip(sc, res):
        print(s["src"], {k_: (round(v_, 3) if isinstance(v_, float) else v_) for k_, v_ in r_.items() if k_ != "rec"})
    print(f"{len(res)} episodes in {time.time() - t0:.0f} s wall")
