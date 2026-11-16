#!/usr/bin/env python3
"""Localhost dashboard for the C3+ push runners (2026-11-16): a top-down table view, time-series and an event log in
the browser. Complements the RViz viewer (viewer.launch.py), which stays the tool for 3D / point-cloud checks.

  python3 scripts/real/dashboard.py                 # http://127.0.0.1:8770 (same ROS_DOMAIN_ID as the runner)
  python3 scripts/real/dashboard.py --host 0.0.0.0  # reachable from a laptop on the lab network (no auth: lab only)

Reads the JSON topics published next to the viewer markers: /c3plus/dash/state (20 Hz), /c3plus/dash/plan (per
solve), /c3plus/events (runner: goal results, holds, aborts) and /perception/dash (tracker, per camera frame; needs
the tracker param viz, which push_c3plus_real.py sets unless --no-viz). Standard library only (http.server +
server-sent events); the page draws with plain canvas, so it works offline.
Server-side events (kept across page reloads): goal change, mode change, hold on / off, QP failure, planner reason
changes, |F| above --force-warn, track appeared / lost / frozen, rejected-fit bursts, runner silent.
Replay: the page's Replay tab lists the run folders under --runs-root (default ~/ci_mpc_runs/real) and plays one back in
the browser (timeline, speed, step per solve, click an event to jump). New runs log dash.jsonl / perception_dash.jsonl;
older runs replay from traj.npz + log.jsonl + perception_meas.jsonl (no plan geometry, see dash_runs.py).
  python3 scripts/real/dashboard.py --replay ~/ci_mpc_runs/real/mpc_free/c3push_1410   # opens with that run
Load: one Python process, ~20 small JSON messages/s per client; the browser can run on another machine.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import collections
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
import sys  # noqa: E402
sys.path.insert(0, HERE)
import dash_runs  # noqa: E402
PAGE = os.path.join(HERE, "dashboard", "index.html")


class Hub:
    """latest state + history + events; fans messages out to the SSE clients."""

    def __init__(self, history_s, force_warn):
        self.lock = threading.Lock()
        self.clients = set()
        self.history = collections.deque()      # decimated state + plan samples for the charts (10 Hz)
        self.history_s = history_s
        self.events = collections.deque(maxlen=1000)
        self.plan = None
        self.perc = {}
        self.state = None
        self.force_warn = force_warn
        self.last_state_ts = None
        self.silent = False
        self._prev = {}
        self._last_hist = 0.0
        self._last_perc_send = {}
        self._rej = collections.Counter()
        self._rej_t = None
        self._tracks = {}

    # -------------------------------------------------------------- fan-out
    def _send(self, kind, payload):
        msg = _js(dict(type=kind, data=payload))
        for q in list(self.clients):
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass                              # a slow client drops frames, never blocks ROS

    def event(self, text, level="info", ts=None):
        e = dict(ts=time.time() if ts is None else ts, level=level, text=text)
        with self.lock:
            self.events.append(e)
        self._send("event", e)

    # -------------------------------------------------------------- inputs
    def on_state(self, d, ts=None):
        ts = time.time() if ts is None else ts
        d["ts"] = ts
        p = self._prev
        if self.silent:
            self.silent = False
            self.event("runner publishing again", "info", ts)
        if p.get("gi") is not None and d["gi"] != p["gi"]:
            self.event(f"goal {d['gi'] + 1}/{d['n_goals']} started: target "
                       f"({d['goal'][0]:.3f}, {d['goal'][1]:.3f}, {d['goal'][2] * 57.2958:.0f} deg)", "info", ts)
        elif p.get("gi") is None:
            self.event(f"runner connected: goal {d['gi'] + 1}/{d['n_goals']}", "info", ts)
        if p.get("held") is not None and d["held"] != p["held"]:
            self.event("HOLD: box track stale" if d["held"] else "hold released: track fresh", "warn" if d["held"] else "info", ts)
        if d.get("fn", 0) > self.force_warn and p.get("fn", 0) <= self.force_warn:
            self.event(f"|F| {d['fn']:.1f} N > {self.force_warn:.0f} N", "warn", ts)
        p.update(gi=d["gi"], held=d["held"], fn=d.get("fn", 0))
        with self.lock:
            self.state, self.last_state_ts = d, ts
            if ts - self._last_hist >= 0.1:
                self._last_hist = ts
                pl = self.plan or {}
                self.history.append(dict(ts=ts, pos_err=d["pos_err"], ang_err=d["ang_err"], track_age=d["track_age"],
                                         lag=d["lag"], fn=d.get("fn", 0), held=d["held"], mode=pl.get("mode"),
                                         plan_ms=pl.get("plan_ms"), curr=pl.get("curr"), best=pl.get("best")))
                while self.history and ts - self.history[0]["ts"] > self.history_s:
                    self.history.popleft()
        self._send("state", d)

    def on_plan(self, d, ts=None):
        ts = time.time() if ts is None else ts
        d["ts"] = ts
        p = self._prev
        if p.get("mode") is not None and d["mode"] != p["mode"]:
            self.event(f"mode {p['mode']} -> {d['mode']}" + (f" ({d['reason']})" if d.get("reason") else ""), "info", ts)
        elif d.get("reason") and d["reason"] != p.get("reason"):
            self.event(f"planner: {d['reason']}", "info", ts)
        if d.get("qp_ok") is False and p.get("qp_ok") is not False:
            self.event("C3+ QP not converged (plan ok = false)", "warn", ts)
        p.update(mode=d["mode"], reason=d.get("reason"), qp_ok=d.get("qp_ok"))
        with self.lock:
            self.plan = d
        self._send("plan", d)

    def on_perc(self, d, ts=None):
        ts = time.time() if ts is None else ts
        d["ts"] = ts
        cam = d["cam"]
        for f in d.get("rejected", []):
            self._rej[(cam, f.get("gate") or "?")] += 1
        if self._rej_t is None:
            self._rej_t = ts
        if ts - self._rej_t > 5.0 and self._rej:
            self.event("rejected fits (5 s): " + ", ".join(f"{c} {g} x{n}" for (c, g), n in sorted(self._rej.items())),
                       "muted", ts)
            self._rej.clear()
        if ts - self._rej_t > 5.0:
            self._rej_t = ts
        now_ids = {}
        for tr in d.get("tracks", []):
            now_ids[tr["id"]] = tr
            old = self._tracks.get(tr["id"])
            if old is None:
                self.event(f"track_{tr['id']} appeared at ({tr['xy'][0]:.3f}, {tr['xy'][1]:.3f}) [{cam}]", "info", ts)
            elif tr["frozen"] != old["frozen"]:
                self.event(f"track_{tr['id']} {'FROZEN (contact / hand-over)' if tr['frozen'] else 'unfrozen'}",
                           "muted", ts)
        for tid in set(self._tracks) - set(now_ids):
            self.event(f"track_{tid} lost", "warn", ts)
        self._tracks = now_ids
        with self.lock:
            self.perc[cam] = d
        last = self._last_perc_send.get(cam, 0.0)
        if ts - last >= 0.1 or "pts" in d:          # <= 10 Hz per camera to the browser (always send point frames)
            self._last_perc_send[cam] = ts
            self._send("perc", d)

    def watchdog(self):
        while True:
            time.sleep(0.5)
            if self.last_state_ts is not None and not self.silent and time.time() - self.last_state_ts > 1.5:
                self.silent = True
                self.event("runner silent > 1.5 s (finished, aborted or not pushing)", "warn")

    def snapshot(self):
        with self.lock:
            return dict(history=list(self.history), events=list(self.events), plan=self.plan, perc=self.perc,
                        state=self.state, now=time.time())


def _js(o):
    """JSON the browser can parse: NaN / inf -> null"""
    return json.dumps(o, default=float).replace("NaN", "null").replace("-Infinity", "null").replace("Infinity", "null")


def replay_events(msgs, force_warn):
    """the live server's derived events (mode changes, holds, tracks, ...) for a recorded run, on its own clock"""
    h = Hub(1e9, force_warn)
    h.events = collections.deque(maxlen=100000)
    for m in msgs:
        d, ts = m["data"], m["ts"]
        try:
            if m["type"] == "state":
                h.on_state(dict(d), ts)
            elif m["type"] == "plan":
                h.on_plan(dict(d), ts)
            elif m["type"] == "perc":
                h.on_perc(dict(d), ts)
            elif m["type"] == "event":
                h.event(d.get("text", ""), d.get("level", "info"), ts)
        except (KeyError, TypeError, ValueError):
            pass
    return list(h.events)


def ros_thread(hub, stop):
    import rclpy
    from rclpy.qos import QoSProfile
    from rclpy.signals import SignalHandlerOptions
    from std_msgs.msg import String
    # rclpy's own SIGINT / SIGTERM handlers would swallow the signals (kill <pid> left the server running)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("c3plus_dashboard")
    qos = QoSProfile(depth=10)

    def sub(topic, fn):
        def cb(m):
            try:
                fn(json.loads(m.data))
            except Exception as e:  # noqa: BLE001
                node.get_logger().warn(f"{topic}: {e!r}", throttle_duration_sec=5.0)
        node.create_subscription(String, topic, cb, qos)
    sub("/c3plus/dash/state", hub.on_state)
    sub("/c3plus/dash/plan", hub.on_plan)
    sub("/perception/dash", hub.on_perc)
    sub("/c3plus/events", lambda d: hub.event(d.get("text", ""), d.get("level", "info")))
    while not stop.is_set():
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.try_shutdown()


def make_handler(hub, runs_root, force_warn):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _body(self, code, ctype, data):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                with open(PAGE, "rb") as fh:
                    self._body(200, "text/html; charset=utf-8", fh.read())
            elif path == "/snapshot":
                self._body(200, "application/json", _js(hub.snapshot()).encode())
            elif path == "/runs":
                self._body(200, "application/json", _js(dict(root=runs_root, runs=dash_runs.list_runs(runs_root))).encode())
            elif path == "/run":
                from urllib.parse import parse_qs, urlsplit
                rel = parse_qs(urlsplit(self.path).query).get("path", [""])[0]
                try:
                    meta, msgs = dash_runs.load_run(runs_root, rel)
                except (ValueError, OSError) as e:
                    self._body(400, "text/plain", str(e).encode())
                    return
                ev = replay_events(msgs, force_warn)
                self._body(200, "application/json", _js(dict(meta=meta, msgs=[m for m in msgs if m["type"] != "event"],
                                                               events=ev)).encode())
            elif path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                q = queue.Queue(maxsize=400)
                hub.clients.add(q)
                try:
                    while True:
                        try:
                            msg = q.get(timeout=5.0)
                            self.wfile.write(f"data: {msg}\n\n".encode())
                        except queue.Empty:
                            self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    hub.clients.discard(q)
            else:
                self._body(404, "text/plain", b"not found")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--history", type=float, default=300.0, help="chart history kept for page reloads [s]")
    ap.add_argument("--force-warn", type=float, default=12.0, help="event when |F_ext| exceeds this [N]")
    ap.add_argument("--runs-root", default=os.path.expanduser("~/ci_mpc_runs/real"), help="replay: run folders under here")
    ap.add_argument("--replay", default="", help="run folder to open in the Replay tab (must be under --runs-root)")
    a = ap.parse_args()
    hub = Hub(a.history, a.force_warn)
    stop = threading.Event()
    threading.Thread(target=ros_thread, args=(hub, stop), daemon=True).start()
    threading.Thread(target=hub.watchdog, daemon=True).start()
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(hub, os.path.realpath(a.runs_root), a.force_warn))
    srv.daemon_threads = True
    url = f"http://{a.host}:{a.port}/"
    if a.replay:
        from urllib.parse import quote
        url += "?run=" + quote(os.path.relpath(os.path.realpath(os.path.expanduser(a.replay)), os.path.realpath(a.runs_root)))
    print(f"c3plus dashboard: {url}  (ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}, runs: {a.runs_root})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    stop.set()
    srv.server_close()


if __name__ == "__main__":
    main()
