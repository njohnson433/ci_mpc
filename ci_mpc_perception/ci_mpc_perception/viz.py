"""Live viewer topics for object_tracker (parameter viz, default off; 2026-11-16): what the vision pipeline sees.

  /perception/viz              visualization_msgs/MarkerArray per processed frame (one namespace per camera):
                                 fit_<cam>       top-face fits that passed the object gate (green outline at the top
                                                 height, label = side lengths, point count, arrow yaw if any)
                                 rejected_<cam>  fits dropped by the gate (red outline, label = the reason: top / size)
                                 tracks          Kalman tracks (blue box: measured within 0.3 s; yellow: frozen / held
                                                 by contact or hand-over; grey: coasting), label = id, age, n_meas,
                                                 1-sigma xy / yaw
                                 camera_<cam>    camera optical centre + view axis (wrist cameras move with the hand)
  /perception/viz/points_<cam> sensor_msgs/PointCloud2 (x y z float32, frame base), the object points left after the
                               table / hand / arm removal = what the fitter clusters; decimated to <= max_points, every
                               points_every-th frame of that camera.
  /perception/dash             std_msgs/String, compact JSON of the same per frame (fits, rejected, tracks, camera
                               position, <= 300 top-down object points every points_every-th frame) for the localhost
                               dashboard (scripts/real/dashboard.py). log_path (tracker param viz_log): the same as
                               replay jsonl ({"ts", "type": "perc", "data"}), <= 10 Hz per camera + every point frame.
Draw-only and cheap: the marker build is ~0.2 ms; the cloud is one tobytes(). Never raises into the tracker.
"""
import json
import math

import numpy as np
from geometry_msgs.msg import Point
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray

FRAME = "base"


def _pt(x, y, z):
    return Point(x=float(x), y=float(y), z=float(z))


def _rect(cx, cy, yaw, ext, z):
    c, s = math.cos(yaw), math.sin(yaw)
    hx, hy = ext[0] / 2, ext[1] / 2
    pts = [(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy), (hx, hy)]
    return [_pt(cx + c * a - s * b, cy + s * a + c * b, z) for a, b in pts]


class TrackerViz:
    def __init__(self, node, cams, table_z, points_every=3, max_points=4000, log_path=None):
        self.node, self.tz = node, float(table_z)
        self.log = open(log_path, "a") if log_path else None
        self._log_t, self._flush_t = {}, 0.0
        self.pub = node.create_publisher(MarkerArray, "/perception/viz", 5)
        self.pub_dash = node.create_publisher(String, "/perception/dash", 10)
        self.pub_pts = {c: node.create_publisher(PointCloud2, f"/perception/viz/points_{c}", 2) for c in cams}
        self.every, self.max_points = int(points_every), int(max_points)
        self.n = {c: 0 for c in cams}
        self.n_fail = 0
        self.n_ids = {}                  # ns -> number of ids published last time (delete the surplus)

    def _m(self, ns, mid, mtype, rgba, scale, stamp):
        m = Marker()
        m.header.frame_id, m.header.stamp = FRAME, stamp
        m.ns, m.id, m.type, m.action = ns, int(mid), mtype, Marker.ADD
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in scale)
        m.color = ColorRGBA(r=float(rgba[0]), g=float(rgba[1]), b=float(rgba[2]), a=float(rgba[3]))
        m.pose.orientation.w = 1.0
        m.lifetime.sec = 1               # a camera that stops sending leaves nothing stale behind
        return m

    def _text(self, ns, mid, x, y, z, txt, rgba, stamp, h=0.011):
        m = self._m(ns, mid, Marker.TEXT_VIEW_FACING, rgba, (0, 0, h), stamp)
        m.pose.position = _pt(x, y, z)
        m.text = txt
        return m

    def frame(self, cam, stamp, T_wc, P_obj, fits, rejected, tracks, t_now):
        """tracks = [(tid, track)] (tracking.Track); P_obj = (n, 3) object points in base."""
        try:
            self._frame(cam, stamp, T_wc, P_obj, fits, rejected, tracks, t_now)
        except Exception as e:  # noqa: BLE001
            self.n_fail += 1
            if self.n_fail <= 3:
                self.node.get_logger().warn(f"viz failed: {e!r}")

    def _ns_done(self, arr, ns, n_now, stamp):
        for i in range(n_now, self.n_ids.get(ns, 0)):
            m = self._m(ns, i, Marker.LINE_STRIP, (0, 0, 0, 0), (0.001, 0, 0), stamp)
            m.action = Marker.DELETE
            arr.markers.append(m)
        self.n_ids[ns] = n_now

    def _frame(self, cam, stamp, T_wc, P_obj, fits, rejected, tracks, t_now):
        arr = MarkerArray()
        for ns_base, lst, rgba in (("fit", fits, (0.15, 0.95, 0.3, 1.0)), ("rejected", rejected, (1.0, 0.2, 0.2, 1.0))):
            ns = f"{ns_base}_{cam}"
            for i, f in enumerate(lst):
                ln = self._m(ns, 2 * i, Marker.LINE_STRIP, rgba, (0.0025, 0, 0), stamp)
                ln.points = _rect(f["xy"][0], f["xy"][1], f["yaw"], f["ext"], f["top"] + 0.001)
                arr.markers.append(ln)
                if ns_base == "fit":
                    lbl = f"{cam} {1e3 * f['ext'][0]:.0f}x{1e3 * f['ext'][1]:.0f} n{f['n']}"
                    if f.get("arrow") is not None:
                        lbl += f" arrow {math.degrees(f['arrow']):.0f}"
                else:
                    lbl = f"{cam} REJ {f.get('gate', '')} {1e3 * f['ext'][0]:.0f}x{1e3 * f['ext'][1]:.0f} top+{1e3 * (f['top'] - self.tz):.0f}"
                arr.markers.append(self._text(ns, 2 * i + 1, f["xy"][0], f["xy"][1], f["top"] + 0.012, lbl, rgba, stamp))
            self._ns_done(arr, ns, 2 * len(lst), stamp)
        # tracks
        ns = "tracks"
        k = 0
        for tid, tr in tracks:
            if tr.n_meas < 3:
                continue
            _, x, P = tr.estimate()
            ext = next(iter(tr.size_cam.values()), tr.last_ext)
            age = t_now - tr.last_meas
            frozen = bool(getattr(tr, "frozen", False))
            rgba = (0.95, 0.85, 0.1, 0.55) if frozen else ((0.2, 0.45, 1.0, 0.55) if age < 0.3 else (0.6, 0.6, 0.6, 0.45))
            b = self._m(ns, k, Marker.CUBE, rgba, (ext[0], ext[1], 0.004), stamp)
            b.pose.position = _pt(x[0], x[1], self.tz + 0.003)
            b.pose.orientation.z, b.pose.orientation.w = math.sin(x[2] / 2), math.cos(x[2] / 2)
            arr.markers.append(b)
            sx, sy, syaw = (math.sqrt(max(P[i, i], 0.0)) for i in range(3))
            lbl = (f"track_{tid}{' FROZEN' if frozen else ''}  age {age:.2f}s  n{tr.n_meas}\n"
                   f"sd {1e3 * sx:.1f}/{1e3 * sy:.1f} mm {math.degrees(syaw):.1f} deg  v {1e3 * math.hypot(x[3], x[4]):.0f} mm/s")
            arr.markers.append(self._text(ns, k + 1, x[0], x[1], self.tz + 0.10, lbl, rgba[:3] + (1.0,), stamp, 0.012))
            k += 2
        self._ns_done(arr, ns, k, stamp)
        # camera pose
        o, zax = T_wc[:3, 3], T_wc[:3, 2]
        ca = self._m(f"camera_{cam}", 0, Marker.ARROW, (0.9, 0.9, 0.9, 0.8), (0.006, 0.012, 0.015), stamp)
        ca.points = [_pt(*o), _pt(*(o + 0.12 * zax))]
        arr.markers.append(ca)
        arr.markers.append(self._text(f"camera_{cam}", 1, o[0], o[1], o[2] + 0.03, cam, (0.9, 0.9, 0.9, 1.0), stamp))
        self.pub.publish(arr)
        self._dash(cam, stamp, T_wc, P_obj, fits, rejected, tracks, t_now)
        # object points
        self.n[cam] = self.n.get(cam, 0) + 1
        if cam in self.pub_pts and self.n[cam] % self.every == 0 and P_obj is not None:
            Q = np.asarray(P_obj, np.float32)
            if len(Q) > self.max_points:
                Q = Q[:: int(math.ceil(len(Q) / self.max_points))]
            pc = PointCloud2()
            pc.header.frame_id, pc.header.stamp = FRAME, stamp
            pc.height, pc.width = 1, len(Q)
            pc.fields = [PointField(name=n_, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                         for i, n_ in enumerate("xyz")]
            pc.is_bigendian, pc.point_step, pc.row_step, pc.is_dense = False, 12, 12 * len(Q), True
            pc.data = np.ascontiguousarray(Q).tobytes()
            self.pub_pts[cam].publish(pc)

    def _dash(self, cam, stamp, T_wc, P_obj, fits, rejected, tracks, t_now):
        r4 = lambda v: round(float(v), 4)  # noqa: E731

        def fit(f):
            return dict(xy=[r4(f["xy"][0]), r4(f["xy"][1])], yaw=r4(f["yaw"]), ext=[r4(f["ext"][0]), r4(f["ext"][1])],
                        top=r4(f["top"] - self.tz), n=int(f["n"]), gate=f.get("gate", ""),
                        arrow=None if f.get("arrow") is None else r4(f["arrow"]))
        trs = []
        for tid, tr in tracks:
            if tr.n_meas < 3:
                continue
            _, x, P = tr.estimate()
            ext = next(iter(tr.size_cam.values()), tr.last_ext)
            trs.append(dict(id=int(tid), xy=[r4(x[0]), r4(x[1])], yaw=r4(x[2]), ext=[r4(ext[0]), r4(ext[1])],
                            v=[r4(x[3]), r4(x[4])], age=r4(t_now - tr.last_meas), n=int(tr.n_meas),
                            frozen=bool(getattr(tr, "frozen", False)),
                            sd=[r4(math.sqrt(max(P[i, i], 0.0))) for i in range(3)]))
        d = dict(cam=cam, t=t_now, wall=self.node.get_clock().now().nanoseconds * 1e-9, fits=[fit(f) for f in fits],
                 rejected=[fit(f) for f in rejected], tracks=trs, cam_xyz=[r4(v) for v in T_wc[:3, 3]],
                 cam_dir=[r4(v) for v in T_wc[:3, 2]], table_z=self.tz)
        if P_obj is not None and len(P_obj) and self.n.get(cam, 0) % self.every == self.every - 1:
            Q = np.asarray(P_obj)
            Q = Q[:: max(1, int(math.ceil(len(Q) / 300)))]
            d["pts"] = np.round(np.c_[Q[:, :2], Q[:, 2] - self.tz], 4).tolist()
        js = json.dumps(d).replace("NaN", "null").replace("Infinity", "null")   # browsers reject NaN
        self.pub_dash.publish(String(data=js))
        if self.log is not None:
            import time
            now = time.time()
            if "pts" in d or now - self._log_t.get(cam, 0.0) >= 0.1:
                self._log_t[cam] = now
                self.log.write(f'{{"ts": {now:.4f}, "type": "perc", "data": {js}}}\n')
                if now - self._flush_t > 1.0:        # the runner kills the tracker at the end: lose <= 1 s
                    self.log.flush()
                    self._flush_t = now
