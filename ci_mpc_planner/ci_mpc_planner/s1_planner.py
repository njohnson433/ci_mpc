"""S1 planner side of the episode module (2026-12-10): everything between an s1_episode request and its answer, shared by
the Isaac pipeline and the vectorized envs. No module-level state: every instance holds its own.

  planner_state(req, ...)   PlanRequest -> C3+ state x (primary object = the OBSERVED target) + clutter items
  C3Planner(cfg)            the C3+ glue of scripts/isaac/push_c3plus.py (w_init / _clutter_update / _multi_state /
                            w_plan_sg) as one object: plan(req) -> s1_episode.Plan. Latency compensation OFF: the
                            filtered solve time stays 0 (knots start AT the planning moment), cp.use_predicted_x0 must be
                            False (plan from the measured state), t = req.t_planner (= sim time, plain lockstep). The
                            planner's wall time is measured and logged only.
  PlanPushGoalSetter(...)   high level (declutter.plan_push) for GoalRequests; its own avoid list
  CoalGraspChecker()        3-D hand check (grasp_check.check, coal with qhull)
  label_attempts(rows, ...) hand_graspable / planner_graspable / goal_pose_graspable from the logged poses (post hoc)
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from ci_mpc_planner import episode_rules as ER
from ci_mpc_planner import s1_episode as SE


def planner_state(req: SE.PlanRequest, table_z: float, kinds, masses):
    """(x (19,), clutter [dict(kind, pos, quat_wxyz, lin_vel, ang_vel, mass)]) for C3+: pusher (planner frame), the
    OBSERVED target pose (req.obs_*), the pusher's and target's true velocities (plain lockstep: moving), the clutter of the
    request (snapshot at goal set with cfg.clutter_snapshot)."""
    from ci_mpc_planner.c3plus.lcs import NX
    s, k = req.state, req.target
    x = np.zeros(NX)
    x[0:3] = s.pusher
    x[3:7] = req.obs_quat
    x[7:10] = np.asarray(req.obs_pos, float) - [0.0, 0.0, table_z]
    x[10:13] = s.pusher_vel
    x[13:16] = s.ang_vel[k]
    x[16:19] = s.lin_vel[k]
    clutter = [dict(kind=kinds[j], pos=np.asarray(p, float).tolist(), quat_wxyz=np.asarray(q, float).tolist(),
                    lin_vel=np.asarray(lv, float).tolist(), ang_vel=np.asarray(av, float).tolist(), mass=masses[j])
               for j, p, q, lv, av in req.clutter]
    return x, clutter


def _decision(inf):
    """the switching decision of this step (cycle log + replay check): reason, previous mode, current / best cost."""
    f = lambda v: None if v is None else float(v)  # noqa: E731
    return dict(reason=inf.get("reason", ""), mode_prev=inf.get("mode_prev"), curr_cost=f(inf.get("curr")),
                best_cost=f(inf.get("best")))


class C3Planner:
    """cfg = push_c3plus's planner cfg dict (object, mass, mu_ee, mu_ground, ee_radius, N, admm, samples, seed, g_scale,
    over {pp, c3, cp}, aware, route, route_mode, multi, table_z, obs_r_min); kinds / masses per object id (clutter
    geometry for --multi). art_args: runner args dict for the artifact-travel model (None = no artifact travel)."""

    def __init__(self, cfg: dict, kinds=None, masses=None, art_args: dict | None = None):
        from ci_mpc_planner.c3plus.c3plus import C3Options
        from ci_mpc_planner.c3plus.controller import ControllerParams, SamplingC3
        from ci_mpc_planner.c3plus.lcs import ObjectGeometry, PlannerParams
        from ci_mpc_planner.c3plus.objects import make_object
        self.cfg, self.kinds, self.masses = cfg, list(kinds or []), list(masses or [])
        pp = PlannerParams(m_obj=cfg["mass"], inertia=None, mu_ee=cfg["mu_ee"], mu_ground=cfg["mu_ground"],
                           ee_radius=cfg["ee_radius"])
        for k, v in cfg["over"]["pp"].items():
            setattr(pp, k, v)
        self.geom = ObjectGeometry(make_object(cfg.get("object", "box"), pp.m_obj), pp.n_ground, pp.ground_support)
        self.aware, self.route_on = cfg.get("aware", False), cfg.get("route", False)
        self.multi, self.geoms, self.n_ground = cfg.get("multi", 0), {}, pp.n_ground
        # an explicit planner object model (pp.inertia set) applies to EVERY object in the LCS (PA's *_controller.sdf)
        self.obj_model = (pp.m_obj, np.diag(pp.inertia)) if pp.inertia is not None else None
        self.table_z = cfg.get("table_z", 0.2)
        self.obs_r_min = cfg.get("obs_r_min", 0.012)
        self.route_mode = cfg.get("route_mode", "pose")
        self.route, self.route_items, self.n_route, self.final = None, None, 0, None
        if self.route_on:
            from ci_mpc_planner.c3plus.router import Router
            cpd = ControllerParams(**cfg["over"]["cp"])
            self.router = Router(make_object(cfg.get("object", "box")), radius_lim=(cpd.radius_lim[0], cpd.radius_lim[1] - 0.02))
        self.ctrl = SamplingC3(self.geom, pp, C3Options(**{"N": cfg["N"], "admm_iter": cfg["admm"], **cfg["over"]["c3"]}),
                               ControllerParams(**{"n_samples_c3": cfg["samples"], "seed": cfg["seed"],
                                                   "g_scale": cfg["g_scale"], **cfg["over"]["cp"]}))
        # travel height rule (user 2026-12-11): C3+'s lift-over-lower repositioning stays >= tallest top + rod r +
        # 10 mm; pin scenes keep cp.repos_height (travel_z returns it unchanged)
        from ci_mpc_planner import pin_approach as PA
        self.ctrl.cp.repos_height = PA.travel_z(self.kinds, self.ctrl.cp.repos_height)
        self.art = None
        if art_args is not None:
            from ci_mpc_planner.c3plus import artifact_travel as AT
            self.AT, self.art = AT, AT.model_from_args(art_args)

    # ---- goal / clutter (push_c3plus w_reset_goal, _clutter_update, _wp_goal, _multi_state)
    def reset_goal(self, g, yaw):
        self.final = (np.asarray(g, float), float(yaw))
        self.route, self.route_items, self.n_route = None, None, 0
        self.ctrl.reset_goal(np.asarray(g, float), float(yaw))

    def _wp_goal(self):
        wx, wy, wyaw = self.route[0]
        if self.route_mode == "xy":
            wyaw = self.final[1]
        return np.array([wx, wy]), wyaw

    def clutter_update(self, x, clutter):
        from ci_mpc_planner.c3plus.lcs import IPO, IQ, obstacle_discs, yaw_of
        from ci_mpc_planner.c3plus.objects import make_object
        c = self.ctrl
        if self.aware:
            c.set_obstacles([d for k, ox, oy, oyaw in clutter
                             for d in obstacle_discs(make_object(k), ox, oy, oyaw, r_min=self.obs_r_min)])
        if not self.route_on:
            return
        wrap = ER.wrap
        pose = np.array([x[IPO][0], x[IPO][1], yaw_of(x[IQ])])
        items = np.array([[ox, oy, oyaw] for _, ox, oy, oyaw in clutter])
        moved = self.route_items is None or np.any(np.linalg.norm(items[:, :2] - self.route_items[:, :2], axis=1) > 0.02) \
            or np.any(np.abs(wrap(items[:, 2] - self.route_items[:, 2])) > 0.2)
        off = self.route is not None and len(self.route) > 1 and np.linalg.norm(pose[:2] - np.array(self.route[0][:2])) > 0.15
        if moved or off:
            self.router.set_items(clutter)
            gxy, gyaw = self.final
            wps = self.router.plan(pose, (gxy[0], gxy[1], gyaw))
            self.route = wps if wps else [(gxy[0], gxy[1], gyaw)]
            self.route_items, self.n_route = items, self.n_route + 1
            c.reset_goal(*self._wp_goal())
        while len(self.route) > 1:
            wx, wy, wyaw = self.route[0]
            sym = c.cp.yaw_symmetry
            dyaw = wrap(pose[2] - wyaw)
            if sym > 0:
                dyaw = (dyaw + sym / 2) % sym - sym / 2
            ok = np.hypot(pose[0] - wx, pose[1] - wy) < 0.04 if self.route_mode == "xy" else \
                np.hypot(pose[0] - wx, pose[1] - wy) < 0.03 and abs(dyaw) < 0.35
            if not ok:
                break
            self.route.pop(0)
            c.reset_goal(*self._wp_goal())

    def multi_state(self, x, clutter):
        from ci_mpc_planner.c3plus.lcs import IPO, NX, ObjectGeometry
        from ci_mpc_planner.c3plus.objects import make_object
        po = x[IPO][:2]
        near = sorted(clutter, key=lambda c: np.hypot(c["pos"][0] - po[0], c["pos"][1] - po[1]))[:self.multi]
        xs = np.zeros(NX + 13 * len(near))
        xs[:NX] = x[:NX]
        geoms = []
        for i, c in enumerate(near):
            o = NX + 13 * i
            xs[o:o + 4] = c["quat_wxyz"]
            xs[o + 4:o + 7] = np.array(c["pos"]) - [0, 0, self.table_z]
            xs[o + 7:o + 10] = c["ang_vel"]
            xs[o + 10:o + 13] = c["lin_vel"]
            key = (c["kind"], c.get("mass", 0.1))
            if key not in self.geoms:
                if self.obj_model:
                    g_ = ObjectGeometry(make_object(c["kind"], self.obj_model[0]), self.n_ground)
                    g_.inertia = self.obj_model[1]
                    self.geoms[key] = g_
                else:
                    self.geoms[key] = ObjectGeometry(make_object(c["kind"], key[1]), self.n_ground)
            geoms.append(self.geoms[key])
        self.ctrl.set_extras(geoms)
        return xs

    # ---- replay (user 2026-12-10): the planner's state before a call; restore() + plan(req) = the logged decision
    def snapshot(self):
        import copy
        return dict(ctrl=self.ctrl.state_dict(),
                    planner=copy.deepcopy(dict(final=self.final, route=self.route, route_items=self.route_items,
                                               n_route=self.n_route)))

    def restore(self, snap):
        import copy
        self.ctrl.load_state_dict(snap["ctrl"])
        for k, v in copy.deepcopy(snap["planner"]).items():
            setattr(self, k, v)

    # ---- one plan
    def plan(self, req: SE.PlanRequest) -> SE.Plan:
        from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, yaw_of
        c = self.ctrl
        assert c.fst == 0.0 and not c.cp.use_predicted_x0, "S1 lockstep: latency compensation must be off"
        if req.new_goal:
            self.reset_goal(req.goal[:2], req.goal[2])
        c.exec_clock = getattr(req, "t_exec", 0.0)     # cp.progress_window_s: seconds of executed pushing (old pickles: 0)
        x, clutter = planner_state(req, self.table_z, self.kinds, self.masses)
        if clutter and (self.aware or self.route_on):
            self.clutter_update(x, [(k["kind"], k["pos"][0], k["pos"][1], SE.planar_yaw(k["quat_wxyz"])) for k in clutter])
        if clutter and self.multi > 0:
            x = self.multi_state(x, clutter)
        w0 = time.perf_counter()
        cmd = c.step(x, req.t_planner)
        wall_ms = (time.perf_counter() - w0) * 1e3
        inf = cmd.info
        pl = inf.get("plan") or {}
        Xp = Xo = None
        if pl.get("X") is not None:
            X = np.asarray(pl["X"])
            Xp = X[:, IPE].copy()
            Xo = np.c_[X[:, IPO][:, :2], [yaw_of(q) for q in X[:, IQ]]]
        art = None
        if self.art is not None and cmd.mode == "c3" and Xo is not None:
            try:
                m = self.AT.plan_metrics(self.art, Xo, Xp, self.art["z_push"], goal_xy=list(req.goal[:2]))
                art = None if m is None else 1e-3 * m["art"]
            except Exception:  # noqa: BLE001  (a metric must never stop a run)
                art = None
        return SE.Plan(t_rel=np.asarray(cmd.t, float) - req.t_planner, p=np.asarray(cmd.p, float),
                       f=np.asarray(cmd.f, float), mode=cmd.mode, pred_pusher=Xp,
                       pred_obj=Xo if cmd.mode == "c3" else None,
                       repos_target=None if c.repos_target is None else np.array(c.repos_target, float),
                       artifact_travel=art, solve=dict(inf.get("timing", {}), wall_ms=wall_ms,
                                                       **_decision(inf)))


class PlanPushGoalSetter:
    """GoalRequest -> (target, goal) by declutter.plan_push on the TRUE poses (as the runner did); remembers pushes
    that failed (report()) so plan_push skips targets within 15 mm of them. region = (x_min, x_max, y_min, y_max)."""

    def __init__(self, margin=0.012, region=(0.28, 0.78, -0.35, 0.35), select="score", tool_r=0.0031, keep_free=False,
                 w_sep=0.0, r_cap=0.03, table_z=0.2, max_pushes=0, reach_map=None):
        from ci_mpc_planner import declutter as DC
        self.DC, self.g = DC, DC.Gripper(margin=margin)
        self.region, self.select, self.tool_r, self.keep_free = region, select, tool_r, keep_free
        self.w_sep, self.r_cap, self.table_z, self.max_pushes = w_sep, r_cap, table_z, max_pushes
        self.failed, self.n, self.last_why = [], 0, {}
        self.reach_map = reach_map                 # per-object map file (None = env / pin default, "" = none)

    def next_goal(self, state: SE.SimState):
        P, Z = state.poses, np.asarray(state.pos)[:, 2]
        if self.max_pushes and self.n >= self.max_pushes:
            return None
        r = self.region
        movable = [i for i, p in enumerate(P) if r[0] <= p[0] <= r[1] and r[2] <= p[1] <= r[3] and Z[i] - self.table_z > -0.01]
        why = {}
        pl = self.DC.plan_push(list(P), self.g, select=self.select, reach=((r[0], r[1]), (r[2], r[3])), why=why,
                               movable=movable, tool_r=self.tool_r, keep_free=self.keep_free, avoid=list(self.failed),
                               w_sep=self.w_sep, r_cap=self.r_cap, reach_map=self.reach_map)
        self.last_why = why
        if pl is None:
            return None
        self.n += 1
        return int(pl.pin), np.asarray(pl.target, float)

    def report(self, target, goal, success):
        if not success:
            self.failed.append((int(target), np.asarray(goal, float)[:2]))

    def planner_graspable(self, k, poses) -> bool:
        return bool(self.DC.graspable(list(np.asarray(poses, float)), self.g)[k])


class FixedGoalSetter(PlanPushGoalSetter):
    """a fixed list of goals (x, y, yaw) for ONE object (single-object push scenes, e.g. the mustard tipping check);
    planner_graspable as PlanPushGoalSetter."""

    def __init__(self, goals, target=0, margin=0.012):
        super().__init__(margin=margin)
        self.goals, self.target = [np.asarray(g, float) for g in goals], int(target)

    def next_goal(self, state):
        if not self.goals:
            return None
        self.n += 1
        return self.target, self.goals.pop(0)

    def report(self, target, goal, success):
        pass


class _SimArm:
    """hand_yaw.YawChooser's arm interface on the SIM's FR3 model (URDF with the fingers locked, TCP fr3_hand_tcp):
    fk(q) -> (TCP position, rotation); ee.model / ee.data / ee.ee for the Jacobian."""

    def __init__(self, urdf):
        import types

        import pinocchio as pin
        full = pin.buildModelFromUrdf(urdf)
        lock = [full.getJointId(n) for n in full.names if n.startswith("fr3_finger")]
        model = pin.buildReducedModel(full, lock, pin.neutral(full)) if lock else full
        self.pin, self.ee = pin, types.SimpleNamespace(model=model, data=model.createData(),
                                                       ee=model.getFrameId("fr3_hand_tcp"))

    def fk(self, q):
        q_ = self.pin.neutral(self.ee.model)
        q_[:7] = q
        self.pin.framesForwardKinematics(self.ee.model, self.ee.data, q_)
        M = self.ee.data.oMf[self.ee.ee]
        return M.translation.copy(), M.rotation.copy()


class RobotApproach:
    """answers s1_episode.ApproachRequest like the real-robot runner (first contact "runner"): start point =
    pin_approach.start_point (verified against 140 hardware pushes, <= 0.06 mm); hand yaw = the robot's cost
    (scripts/real/hand_yaw.YawChooser: joint travel + joint-limit barrier + wrist-camera view with the robot's tool mask
    + turn), evaluated on the SIM arm (urdf, pusher at pusher_offset along the TCP z) from the current joint state.
    yaw=None: no yaw (hand_yaw_rule face). Needs pinocchio (ROS python) for the yaw."""

    def __init__(self, ee_radius, sample_clearance, ws_lo, ws_hi, reach=(0.25, 0.80), start_head=0.025, start_z=0.03,
                 table_z=0.2, yaw=None, kinds=None, sample_parts=None):
        # kinds: per body id (generalized approach rule for non-pins, pin_approach.push_faces); sample_parts = the
        # planner's cp.sample_parts (pins: the head, as the robot runner forces)
        self.kw = dict(ee_radius=ee_radius, sample_clearance=sample_clearance, ws_lo=ws_lo, ws_hi=ws_hi, reach=reach,
                       start_head=start_head)
        self.kinds, self.sample_parts = (list(kinds) if kinds else None), sample_parts
        self.start_z, self.table_z, self.yc = start_z, table_z, None
        if yaw is not None:
            import os
            import sys

            import yaml
            sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts", "real"))
            import hand_yaw as HY
            tl = yaml.safe_load(open(yaw["tool"]))
            self.HY = HY
            self.yc = HY.YawChooser(_SimArm(yaw["urdf"]), np.array([0.0, 0.0, float(yaw["pusher_offset"])]),
                                    (np.array(tl["tip_flange"], float), np.array(tl["axis_flange"], float),
                                     float(tl["radius"])), HY.load_handeye(), HY.INTR_DEFAULT, table_z)

    def plan(self, req: SE.ApproachRequest):
        from ci_mpc_planner import pin_approach as PA
        s, k = req.state, req.target
        P = s.poses
        others = [P[j] for j in range(len(P)) if j != k]
        kd = self.kinds or ["pin"] * len(P)
        start, info = PA.start_point(P[k][:2], P[k][2], req.goal[:2], others, **self.kw, kind=kd[k],
                                     other_kinds=[kd[j] for j in range(len(P)) if j != k], sample_parts=self.sample_parts)
        psi = None
        if self.yc is not None:
            assert s.q is not None, "hand-yaw cost needs SimState.q"
            p_world = np.r_[start, self.table_z + self.start_z]
            psi, rows = self.yc.choose(np.asarray(s.q, float), p_world, (P[k][0], P[k][1], P[k][2]), s.hand_yaw)
            best = min(rows, key=lambda r: r["cost"])
            info.update(yaw_cost=float(best["cost"]), yaw_margin=float(best["margin"]),
                        yaw_feasible=int(sum(np.isfinite(r["cost"]) for r in rows)))
            if psi is None:                                  # robot: abort; sim: keep the current yaw, logged
                psi, info["yaw_fallback"] = float(s.hand_yaw), True
        return start, psi, info


class CoalGraspChecker:
    """grasp_check.check (version "v1", the H1 label) or grasp_check.check_v2 ("v2", 2026-12-13) (coal; needs a build
    with qhull) with object ids: closest = object id."""

    def __init__(self, version="v1"):
        assert version in ("v1", "v2"), version
        self.version = version

    def check(self, k, kinds, poses, pose_k=None):
        from ci_mpc_planner import grasp_check as GC
        P = np.asarray(poses, float)
        ids = [j for j in range(len(kinds)) if j != k]
        fn = GC.check if self.version == "v1" else GC.check_v2
        r = fn(kinds[k], P[k] if pose_k is None else np.asarray(pose_k, float), [(kinds[j], P[j]) for j in ids])
        for c in r["candidates"]:
            c["closest"] = None if c.get("closest") is None else ids[c["closest"]]
        return r


def _grasp_cols(tag, g):
    if g is None:
        return {f"grasp_{tag}": None, f"grasp_{tag}_best_clearance": None, f"grasp_{tag}_closest_id": None,
                f"table_contact_{tag}": None}
    cands = g.get("candidates", [])
    best = max(cands, key=lambda q: q["clearance_mm"]) if cands else None
    return {f"grasp_{tag}": json.dumps([dict(cand=i, grasp_yaw=math.radians(q["yaw_deg"]), clearance=q["clearance_mm"],
                                             closest_id=q["closest"], table_clearance=q["table_clearance_mm"])
                                        for i, q in enumerate(cands)]),
            f"grasp_{tag}_best_clearance": None if best is None else best["clearance_mm"],
            f"grasp_{tag}_closest_id": None if best is None else best["closest"],
            f"table_contact_{tag}": bool(g.get("table_contact", False))}


def label_attempts(rows, checker=None, goal_setter=None):
    """add SE.LABEL_FIELDS to attempt rows from their logged poses: hand check at the final pose (others final), at the
    goal pose (others where they were when the goal was set), the planner's 2-D rule at the final poses. Pure function
    of the logged poses: the same labels online or afterwards."""
    checker = checker or CoalGraspChecker()
    out = []
    for r in rows:
        kinds = json.loads(r["kinds"])
        F, G = np.array(json.loads(r["final_poses"])), np.array(json.loads(r["goal_set_poses"]))
        k = int(r["target_id"])
        gf = checker.check(k, kinds, F)
        gg = checker.check(k, kinds, G, pose_k=[r["goal_x"] * 1e-3, r["goal_y"] * 1e-3, r["goal_yaw"]])
        r2 = dict(r, hand_graspable=gf["graspable"], goal_pose_graspable=gg["graspable"],
                  graspable_na=gf["graspable"] is None,
                  planner_graspable=None if goal_setter is None else goal_setter.planner_graspable(k, F),
                  **_grasp_cols("final", gf), **_grasp_cols("goal", gg))
        out.append(r2)
    return out
