# Isaac side of the S1 stop-and-go lockstep (2026-12-10; loaded by headless_impedance_sim.py --lockstep).
# Before "lock" the sim free-runs as before (the runner loads the ros2_control controllers meanwhile). After "lock" the
# physics advances ONLY on request, so results cannot depend on the planner's wall time or on the hardware:
#   {"op": "lock"}           -> enter lockstep; reply state
#   {"op": "step", "n": N}   -> N app updates (1/60 sim s each = 4 physics steps at 240 Hz); reply state
#   {"op": "state"}          -> reply state without stepping
#   {"op": "home"}           -> joint-space re-home of the arm (set_home_pose), no step; reply state
#   {"op": "quit"}           -> reply {"ok": true}, leave the loop
# One JSON object per line on a localhost TCP socket; the port is written to <sync_dir>/lockstep_port.
# State: t (timeline sim time), bodies (object.json layout: slider + clutter, origin velocities), q / dq of fr3_joint1..7.
import json
import os
import socket

import numpy as np


class LockstepServer:
    def __init__(self, sync_dir, app, timeline, poller, home_lib, root):
        from isaacsim.core.experimental.prims import Articulation

        self.app, self.timeline, self.poller, self.home_lib = app, timeline, poller, home_lib
        self.art = Articulation(root)
        names = list(self.art.dof_names)
        self.arm = [names.index(f"fr3_joint{i}") for i in range(1, 8)]
        self.srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.srv.bind(("127.0.0.1", 0))
        self.srv.listen(1)
        self.srv.setblocking(False)
        port = self.srv.getsockname()[1]
        tmp = os.path.join(sync_dir, "lockstep_port.tmp")
        open(tmp, "w").write(str(port))
        os.replace(tmp, os.path.join(sync_dir, "lockstep_port"))
        self.conn, self.buf, self.locked, self.n_steps = None, b"", False, 0
        print(f"[sim] lockstep server on 127.0.0.1:{port}", flush=True)

    def state(self):
        o = self.poller.state()
        q = np.asarray(self.art.get_dof_positions()).reshape(-1)
        dq = np.asarray(self.art.get_dof_velocities()).reshape(-1)
        bodies = [dict(kind="slider", pos=o["cube"], quat_wxyz=o["quat_wxyz"], lin_vel=o.get("lin_vel"),
                       ang_vel=o.get("ang_vel"))] + list(o.get("clutter") or [])
        return dict(t=float(self.timeline.get_current_time()), bodies=bodies,
                    q=q[self.arm].astype(float).tolist(), dq=dq[self.arm].astype(float).tolist(), n_steps=self.n_steps)

    def _send(self, obj):
        self.conn.sendall((json.dumps(obj) + "\n").encode())

    def _recv(self, block):
        """next request (dict) or None (non-blocking, nothing complete yet)."""
        while b"\n" not in self.buf:
            self.conn.setblocking(block)
            try:
                chunk = self.conn.recv(1 << 16)
            except BlockingIOError:
                return None
            if not chunk:
                raise ConnectionError("lockstep client closed the connection")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return json.loads(line)

    def poll_free(self):
        """free-running phase (called once per app update by the normal loop): accept the client, answer state
        requests, switch to lockstep on "lock". Returns True once locked."""
        if self.conn is None:
            try:
                self.conn, _ = self.srv.accept()
                self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                print("[sim] lockstep client connected", flush=True)
            except BlockingIOError:
                return False
        while True:
            r = self._recv(block=False)
            if r is None:
                return False
            if r["op"] == "lock":
                self.locked = True
                print(f"[sim] LOCKSTEP from sim t {self.timeline.get_current_time():.4f}", flush=True)
                self._send(self.state())
                return True
            self._send(self.state())          # "state" (or anything else) while free-running

    def serve(self):
        """lockstep loop; returns on "quit" or when the client disconnects."""
        while True:
            try:
                r = self._recv(block=True)
            except ConnectionError as e:
                print(f"[sim] lockstep: {e}", flush=True)
                return
            op = r.get("op")
            if op == "step":
                for _ in range(int(r.get("n", 1))):
                    self.app.update()
                    self.n_steps += 1
                self._send(self.state())
            elif op == "home":
                self.home_lib["set_home_pose"]()
                self._send(self.state())
            elif op == "quit":
                self._send({"ok": True})
                return
            else:
                self._send(self.state())
