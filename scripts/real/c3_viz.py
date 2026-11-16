"""Live viewer topics for the C3+ push runners (2026-11-16): what the planner plans and what the robot is told to do.

Draw-only; the runner calls plan() on every solve result and state() at the trajectory-log rate (20 Hz). Everything
is in frame "base"; planner-frame z (table-relative) is shifted by table_z here. View with scripts/real/viewer.sh
(RViz2, config scripts/real/viewer.rviz) or foxglove_bridge.

  /c3plus/viz/plan   visualization_msgs/MarkerArray, one per solve (starts with DELETEALL), namespaces:
                       lookahead  yellow ghost box: the goal C3 is asked to reach this loop (<= 15 cm / 2 rad ahead)
                       obj_plan   violet ghost boxes + line: the object poses C3 predicts over its N knots
                       ee_plan    magenta knots: the pusher states in the C3 plan
                       cmd_path   orange line: the knots actually sent (c3: plan, repos: repositioning path)
                       samples    candidate pusher spots, labelled with their rollout cost: blue = current spot,
                                  cyan = repositioning target, white = new sample, grey = buffered, red = solve failed;
                                  the cheapest non-current candidate is drawn larger
  /c3plus/viz/state  MarkerArray, 20 Hz, fixed ids:
                       goal (green footprint), box (camera estimate, blue; red when the track is older than perc_hold),
                       pusher (measured, green) + setpoint (orange) + lag line, force (O_F_ext_hat_K, 1 cm/N),
                       region (workspace), hud (mode / reason / errors / solve time / track age)
  /c3plus/status     std_msgs/String, JSON of the hud numbers (for Foxglove / logging)
  /c3plus/dash/plan, /c3plus/dash/state   std_msgs/String, the same content as compact JSON (base frame) for the
                     localhost dashboard (scripts/real/dashboard.py); /c3plus/events std_msgs/String, runner events
                     (goal reached / timeout, abort)
  log_path           every dashboard message also goes to this jsonl ({"ts": wall s, "type": state|plan|event, "data"}),
                     the run's replay file for dashboard.py (the runner writes <out>/dash.jsonl)
"""
import json
import math
import time

import numpy as np
from geometry_msgs.msg import Point
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

FRAME = "base"
TAG_RGBA = {"curr": (0.2, 0.4, 1.0, 0.95), "target": (0.1, 0.9, 0.9, 0.95), "new": (0.92, 0.92, 0.92, 0.85),
            "buffer": (0.55, 0.55, 0.55, 0.7)}
MODE_RGBA = {"c3": (0.95, 0.3, 0.9, 1.0), "repos": (1.0, 0.6, 0.1, 1.0), "hold": (0.9, 0.2, 0.2, 1.0)}


def _rgba(c):
    return ColorRGBA(r=float(c[0]), g=float(c[1]), b=float(c[2]), a=float(c[3]))


def _pt(p):
    return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))


def _quat_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)     # x y z w


class C3Viz:
    def __init__(self, node, table_z, half, region=None, pusher_r=0.012, perc_hold=1.0, log_path=None):
        """half = object half extents (x, y, z) [m]; region = (x0, x1, y0, y1) or None; log_path = replay jsonl."""
        self.node, self.tz, self.half = node, float(table_z), np.asarray(half, float)
        self.region, self.pr, self.perc_hold = region, float(pusher_r), float(perc_hold)
        self.pub_plan = node.create_publisher(MarkerArray, "/c3plus/viz/plan", 2)
        self.pub_state = node.create_publisher(MarkerArray, "/c3plus/viz/state", 2)
        self.pub_status = node.create_publisher(String, "/c3plus/status", 10)
        self.pub_dplan = node.create_publisher(String, "/c3plus/dash/plan", 5)
        self.pub_dstate = node.create_publisher(String, "/c3plus/dash/state", 5)
        self.pub_event = node.create_publisher(String, "/c3plus/events", 20)
        self.hud = {}
        self.n_fail = 0
        self.log = open(log_path, "a") if log_path else None
        self._flush_t = 0.0

    def _log(self, kind, payload_json):
        """append one replay line (payload already JSON); flushed once a second, never raises"""
        if self.log is None:
            return
        try:
            now = time.time()
            self.log.write(f'{{"ts": {now:.4f}, "type": "{kind}", "data": {payload_json}}}\n')
            if now - self._flush_t > 1.0:
                self.log.flush()
                self._flush_t = now
        except Exception:  # noqa: BLE001
            pass

    def close(self):
        if self.log is not None:
            try:
                self.log.close()
            except Exception:  # noqa: BLE001
                pass
            self.log = None

    # ------------------------------------------------------------------ helpers
    def _m(self, ns, mid, mtype, rgba, scale=(0.01, 0.01, 0.01), stamp=None):
        m = Marker()
        m.header.frame_id = FRAME
        m.header.stamp = stamp if stamp is not None else self.node.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, int(mid), mtype, Marker.ADD
        m.scale.x, m.scale.y, m.scale.z = (float(s) for s in scale)
        m.color = _rgba(rgba)
        m.pose.orientation.w = 1.0
        return m

    def _box(self, ns, mid, pos, q_xyzw, rgba, scale=None, stamp=None):
        m = self._m(ns, mid, Marker.CUBE, rgba, 2 * self.half if scale is None else scale, stamp)
        m.pose.position = _pt(pos)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = (float(v) for v in q_xyzw)
        return m

    def _text(self, ns, mid, pos, txt, rgba=(1, 1, 1, 1), h=0.015, stamp=None):
        m = self._m(ns, mid, Marker.TEXT_VIEW_FACING, rgba, (0, 0, h), stamp)
        m.pose.position = _pt(pos)
        m.text = txt
        return m

    def _z(self, p):
        p = np.asarray(p, float).copy()
        p[..., 2] += self.tz
        return p

    # ------------------------------------------------------------------ per solve
    def plan(self, r, solve_s=None):
        """r = w_cycle result (push_c3plus.w_cycle). Never raises."""
        try:
            self._plan(r, solve_s)
        except Exception as e:  # noqa: BLE001
            self.n_fail += 1
            if self.n_fail <= 3:
                print(f"c3_viz: plan markers failed: {e!r}", flush=True)

    def _plan(self, r, solve_s):
        st = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        clr = Marker()
        clr.header.frame_id, clr.action = FRAME, Marker.DELETEALL
        arr.markers.append(clr)
        v = r.get("viz") or {}
        mode = r.get("mode", "?")
        if v.get("xg_pos") is not None:
            q = v["xg_quat"]                                       # wxyz
            arr.markers.append(self._box("lookahead", 0, self._z(v["xg_pos"]), (q[1], q[2], q[3], q[0]),
                                         (0.95, 0.85, 0.1, 0.30), stamp=st))
        if v.get("obj") is not None:
            O, Q = self._z(v["obj"]), v["quat"]
            n = len(O)
            for k in range(1, n):
                a_ = 0.10 + 0.25 * k / max(n - 1, 1)
                arr.markers.append(self._box("obj_plan", k, O[k], (Q[k][1], Q[k][2], Q[k][3], Q[k][0]),
                                             (0.55, 0.3, 1.0, a_), stamp=st))
            ln = self._m("obj_plan", 0, Marker.LINE_STRIP, (0.55, 0.3, 1.0, 0.9), (0.003, 0, 0), st)
            ln.points = [_pt(p) for p in O]
            arr.markers.append(ln)
        if v.get("ee") is not None:
            E = self._z(v["ee"])
            sp = self._m("ee_plan", 0, Marker.SPHERE_LIST, (0.95, 0.3, 0.9, 0.8), (0.008,) * 3, st)
            sp.points = [_pt(p) for p in E]
            arr.markers.append(sp)
        if r.get("p") is not None:
            P = self._z(r["p"])
            ln = self._m("cmd_path", 0, Marker.LINE_STRIP, MODE_RGBA.get(mode, (1, 1, 1, 1)), (0.004, 0, 0), st)
            ln.points = [_pt(p) for p in P]
            arr.markers.append(ln)
        C, costs, tags = v.get("cands"), v.get("costs"), v.get("tags") or []
        if C is not None and len(C):
            C = self._z(C)
            costs = np.asarray(costs, float) if costs is not None and len(costs) == len(C) else np.full(len(C), np.nan)
            fin = [i for i in range(1, len(C)) if np.isfinite(costs[i])]
            ib = min(fin, key=lambda i: costs[i]) if fin else -1
            for i, (c, cost) in enumerate(zip(C, costs)):
                tag = tags[i] if i < len(tags) else "new"
                rgba = TAG_RGBA.get(tag, (1, 1, 1, 0.8)) if np.isfinite(cost) else (1.0, 0.15, 0.15, 0.9)
                d = 2 * self.pr * (1.6 if i == ib else 1.0)
                s = self._m("samples", i, Marker.SPHERE, rgba, (d, d, d), st)
                s.pose.position = _pt(c)
                arr.markers.append(s)
                lbl = f"{tag} {cost:.3g}" if np.isfinite(cost) else f"{tag} FAIL"
                arr.markers.append(self._text("samples", 100 + i, c + [0, 0, 0.025], lbl, rgba[:3] + (1.0,), 0.012, st))
        self.pub_plan.publish(arr)

        def _xyyaw(P, Q):
            return [[round(float(p[0]), 4), round(float(p[1]), 4), round(2 * math.atan2(q[3], q[0]), 4)] for p, q in zip(P, Q)]
        d = dict(t=self._now(), mode=mode, reason=r.get("reason", ""), plan_ms=r.get("wall_ms"), qp_ok=v.get("ok"),
                 solve_s=solve_s, curr=r.get("curr"), best=r.get("best"),
                 obj=None if v.get("obj") is None else _xyyaw(v["obj"], v["quat"]),
                 ee=None if v.get("ee") is None else np.round(np.asarray(v["ee"])[:, :2], 4).tolist(),
                 path=None if r.get("p") is None else np.round(np.asarray(r["p"])[:, :2], 4).tolist(),
                 lookahead=None if v.get("xg_pos") is None else _xyyaw([v["xg_pos"]], [v["xg_quat"]])[0],
                 cands=[] if C is None or not len(C) else
                 [[round(float(c[0]), 4), round(float(c[1]), 4), tags[i] if i < len(tags) else "new",
                   float(costs[i]) if np.isfinite(costs[i]) else None] for i, c in enumerate(C)])
        js = json.dumps(_clean(d), default=_json_default)
        self.pub_dplan.publish(String(data=js))
        self._log("plan", js)
        self.hud.update(mode=mode, reason=r.get("reason", ""), plan_ms=r.get("wall_ms"), qp_ok=v.get("ok"),
                        solve_s=solve_s, curr=r.get("curr"), best=r.get("best"))

    # ------------------------------------------------------------------ 20 Hz
    def state(self, obj, quat_wxyz, ee, sp_base, goal_xy, goal_yaw, gi, n_goals, pos_err, ang_err, track_age,
              f_ext=None, held=False, t=None, cmd_mode=None):
        try:
            self._state(obj, quat_wxyz, ee, sp_base, goal_xy, goal_yaw, gi, n_goals, pos_err, ang_err, track_age,
                        f_ext, held, t, cmd_mode)
        except Exception as e:  # noqa: BLE001
            self.n_fail += 1
            if self.n_fail <= 3:
                print(f"c3_viz: state markers failed: {e!r}", flush=True)

    def _state(self, obj, quat_wxyz, ee, sp_base, goal_xy, goal_yaw, gi, n_goals, pos_err, ang_err, track_age,
               f_ext, held, t, cmd_mode):
        st = self.node.get_clock().now().to_msg()
        arr = MarkerArray()
        h = self.half
        arr.markers.append(self._box("goal", 0, [goal_xy[0], goal_xy[1], self.tz + 0.001], _quat_yaw(goal_yaw),
                                     (0.1, 0.85, 0.2, 0.45), (2 * h[0], 2 * h[1], 0.002), st))
        # goal front-face tick (yaw is visible for non-square objects only through this)
        gt = self._m("goal", 1, Marker.ARROW, (0.1, 0.85, 0.2, 0.9), (0.004, 0.008, 0.008), st)
        gp = np.array([goal_xy[0], goal_xy[1], self.tz + 0.002])
        gt.points = [_pt(gp), _pt(gp + [h[0] * 1.4 * math.cos(goal_yaw), h[0] * 1.4 * math.sin(goal_yaw), 0])]
        arr.markers.append(gt)
        stale = track_age > self.perc_hold
        q = quat_wxyz
        bo = self._z(obj)
        arr.markers.append(self._box("box", 0, bo, (q[1], q[2], q[3], q[0]),
                                     (0.9, 0.2, 0.2, 0.75) if stale else (0.2, 0.45, 1.0, 0.75), stamp=st))
        yaw = 2 * math.atan2(q[3], q[0])
        ba = self._m("box", 1, Marker.ARROW, (1, 1, 1, 0.9), (0.004, 0.008, 0.008), st)
        top = bo + [0, 0, h[2] + 0.001]
        ba.points = [_pt(top), _pt(top + [h[0] * 1.2 * math.cos(yaw), h[0] * 1.2 * math.sin(yaw), 0])]
        arr.markers.append(ba)
        e = self._z(ee)
        d = 2 * self.pr
        pm = self._m("pusher", 0, Marker.SPHERE, (0.1, 0.9, 0.3, 0.9), (d, d, d), st)
        pm.pose.position = _pt(e)
        arr.markers.append(pm)
        sm = self._m("setpoint", 0, Marker.SPHERE, (1.0, 0.55, 0.1, 0.6), (d * 0.7,) * 3, st)
        sm.pose.position = _pt(sp_base)
        arr.markers.append(sm)
        lag = self._m("setpoint", 1, Marker.LINE_LIST, (1.0, 0.55, 0.1, 0.9), (0.002, 0, 0), st)
        lag.points = [_pt(e), _pt(sp_base)]
        arr.markers.append(lag)
        fn = 0.0
        if f_ext is not None and len(f_ext) >= 3:
            f = np.asarray(f_ext[:3], float)
            fn = float(np.linalg.norm(f))
            fa = self._m("force", 0, Marker.ARROW, (1.0, 0.2, 0.2, 0.9), (0.005, 0.01, 0.012), st)
            fa.points = [_pt(e), _pt(e + 0.01 * f)]
            if fn < 0.5:
                fa.action = Marker.DELETE
            arr.markers.append(fa)
        if self.region is not None:
            x0, x1, y0, y1 = self.region
            rg = self._m("region", 0, Marker.LINE_STRIP, (0.6, 0.6, 0.6, 0.6), (0.002, 0, 0), st)
            rg.points = [_pt((x, y, self.tz + 0.0005)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
            arr.markers.append(rg)
        self.hud.update(t=t, goal=f"{gi + 1}/{n_goals}", pos_err_mm=1e3 * pos_err, ang_err_deg=math.degrees(ang_err),
                        track_age=track_age, f_ext_N=fn, held=bool(held), lag_mm=1e3 * float(np.linalg.norm(e - sp_base)),
                        cmd_mode=cmd_mode)
        hd = self.hud
        lines = [f"goal {hd['goal']}  mode {hd.get('mode', '-')}{'  HELD (stale track)' if held else ''}",
                 f"err {hd['pos_err_mm']:.1f} mm / {hd['ang_err_deg']:.1f} deg   track age {track_age:.2f} s",
                 f"plan {hd.get('plan_ms') or float('nan'):.0f} ms   lag {hd['lag_mm']:.1f} mm   |F| {fn:.1f} N",
                 f"{hd.get('reason', '')}"]
        hud_rgba = (1.0, 0.35, 0.35, 1.0) if (held or stale) else (1, 1, 1, 1)
        arr.markers.append(self._text("hud", 0, [bo[0], bo[1], self.tz + 0.20], "\n".join(lines), hud_rgba, 0.018, st))
        self.pub_state.publish(arr)
        self.pub_status.publish(String(data=json.dumps(self.hud, default=_json_default)))
        d = dict(t=t, wall=self._now(), box=[float(bo[0]), float(bo[1]), yaw], half=self.half.tolist(),
                 goal=[float(goal_xy[0]), float(goal_xy[1]), float(goal_yaw)], gi=int(gi), n_goals=int(n_goals),
                 ee=e.tolist(), sp=np.asarray(sp_base, float).tolist(), f=None if f_ext is None else
                 np.asarray(f_ext[:3], float).tolist(), fn=fn, pos_err=float(pos_err), ang_err=float(ang_err),
                 track_age=float(track_age), held=bool(held), lag=float(np.linalg.norm(e - sp_base)),
                 cmd_mode=cmd_mode, region=self.region, perc_hold=self.perc_hold, table_z=self.tz,
                 pusher_r=self.pr)
        js = json.dumps(_clean(d), default=_json_default)
        self.pub_dstate.publish(String(data=js))
        self._log("state", js)

    def event(self, text, level="info"):
        """one line for the dashboard's event log (goal results, aborts). Never raises."""
        try:
            js = json.dumps(dict(wall=self._now(), level=level, text=str(text)))
            self.pub_event.publish(String(data=js))
            self._log("event", js)
        except Exception:  # noqa: BLE001
            pass

    def _now(self):
        return self.node.get_clock().now().nanoseconds * 1e-9


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _clean(o):
    """NaN / inf -> None, numpy -> python: browsers' JSON.parse rejects NaN (the message would be dropped)"""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o
