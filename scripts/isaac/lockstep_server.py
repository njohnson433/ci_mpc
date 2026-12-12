# Isaac side of the S1 stop-and-go lockstep (2026-12-10; loaded by headless_impedance_sim.py --lockstep).
# Before "lock" the sim free-runs as before (the runner loads the ros2_control controllers meanwhile). After "lock" the
# physics advances ONLY on request, so results cannot depend on the planner's wall time or on the hardware:
#   {"op": "lock"}           -> enter lockstep; reply state + physics_dt / update_dt (sim s per app update, measured
#                               over the settle frames)
#   {"op": "step", "n": N}   -> N app updates; reply state. --physics-hz H (opt-in, 12-12; H1 test stage 100): one
#                               physics step of 1/H s per app update (plain lockstep); default 1/60 s = 4 steps at 240 Hz
#   {"op": "state"}          -> reply state without stepping
#   {"op": "massprops"}      -> per body the mass and inertia PhysX uses (physics check); no step
#   {"op": "home"}           -> joint-space re-home of the arm (set_home_pose), no step; reply state
#   {"op": "quit"}           -> reply {"ok": true}, leave the loop
# One JSON object per line on a localhost TCP socket; the port is written to <sync_dir>/lockstep_port.
# State: t (timeline sim time), bodies (object.json layout: slider + clutter, origin velocities), q / dq of fr3_joint1..7.
import json
import os
import socket
import time

import numpy as np


class LockstepServer:
    def __init__(self, sync_dir, app, timeline, poller, home_lib, root, start_xy=None, start_yaw=0.0, physics_hz=0.0):
        from isaacsim.core.experimental.prims import Articulation

        self.app, self.timeline, self.poller, self.home_lib = app, timeline, poller, home_lib
        self.start_xy, self.start_yaw = start_xy, float(start_yaw)     # nominal slider start (reset at lock)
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
        self.physics_hz = float(physics_hz) or 240.0
        self.update_dt = None
        from isaacsim.core.experimental.prims import RigidPrim
        self.hand = RigidPrim(root + "/fr3_link1/fr3_link2/fr3_link3/fr3_link4/fr3_link5/fr3_link6/fr3_link7/fr3_link8/fr3_hand")
        self.q_prev, self.t_prev, self.n_probe = None, None, 0
        print(f"[sim] lockstep server on 127.0.0.1:{port}", flush=True)

    def state(self):
        o = self.poller.state()
        q = np.asarray(self.art.get_dof_positions()).reshape(-1)
        dq = np.asarray(self.art.get_dof_velocities()).reshape(-1)
        t = float(self.timeline.get_current_time())
        # 2026-12-10: the DOF velocities read 0 in lockstep (sg_diag1) while the arm moved. Also report the finite
        # difference of the positions over the last request and the hand link's velocity; the runner picks one.
        dq_fd = np.zeros_like(q)
        if self.q_prev is not None and t > self.t_prev + 1e-9:
            dq_fd = (q - self.q_prev) / (t - self.t_prev)
        self.q_prev, self.t_prev = q.copy(), t
        hv, hw = self.hand.get_velocities()
        hand_v = np.asarray(hv).reshape(-1)[:3].astype(float).tolist()
        if self.n_probe < 5 and self.locked and np.abs(dq_fd).max() > 1e-3:
            self.n_probe += 1
            print(f"[sim] velocity probe t {t:.4f}: |dq api| max {np.abs(dq[self.arm]).max():.4g}, |dq fd| max "
                  f"{np.abs(dq_fd[self.arm]).max():.4g} rad/s, |v hand| {np.linalg.norm(hand_v):.4g} m/s", flush=True)
        bodies = [dict(kind="slider", pos=o["cube"], quat_wxyz=o["quat_wxyz"], lin_vel=o.get("lin_vel"),
                       ang_vel=o.get("ang_vel"))] + list(o.get("clutter") or [])
        return dict(t=float(self.timeline.get_current_time()), bodies=bodies,
                    q=q[self.arm].astype(float).tolist(), dq=dq[self.arm].astype(float).tolist(),
                    dq_fd=dq_fd[self.arm].astype(float).tolist(), hand_v=hand_v, n_steps=self.n_steps)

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
                # determinism (user 2026-12-10): the free-running bring-up lasts a different time in every run, so the
                # start state differed; reset the arm (home, at rest) and every body (nominal layout, at rest), then a
                # fixed number of settle frames, before the first requested step
                if r.get("reset", True) and self.start_xy is not None:
                    self.home_lib["set_home_pose"]()
                    self.poller.reset_layout(self.start_xy, self.start_yaw)
                    # settle: 1 s of sim time (60 frames at the default 60 Hz app rate)
                    n_settle = int(r.get("settle_frames", round(self.physics_hz) if self.physics_hz != 240.0 else 60))
                    t_a = float(self.timeline.get_current_time())
                    for _ in range(n_settle):
                        self.app.update()
                        self.n_steps += 1
                    self.update_dt = (float(self.timeline.get_current_time()) - t_a) / max(n_settle, 1)
                print(f"[sim] LOCKSTEP from sim t {self.timeline.get_current_time():.4f} (reset at lock, "
                      f"{self.n_steps} settle frames)", flush=True)
                if self.update_dt is None:
                    t_a = float(self.timeline.get_current_time())
                    self.app.update()
                    self.n_steps += 1
                    self.update_dt = float(self.timeline.get_current_time()) - t_a
                print(f"[sim] lockstep: {self.update_dt * 1e3:.4f} ms sim per app update, physics "
                      f"{1e3 / self.physics_hz:.4f} ms", flush=True)
                self._send(dict(self.state(), physics_dt=1.0 / self.physics_hz, update_dt=self.update_dt))
                return True
            self._send(self.state())          # "state" (or anything else) while free-running

    def serve(self):
        """lockstep loop; returns on "quit" or when the client disconnects. Prints a wall-time breakdown at the end
        (12-12 speed check): waiting for requests, app updates, pose log ticks, state readout."""
        tw = dict(wait=0.0, update=0.0, tick=0.0, state=0.0)
        pc = time.perf_counter

        def report():
            n = max(self.n_steps, 1)
            print(f"[sim] lockstep wall: " + ", ".join(f"{k} {v:.1f} s ({1e3 * v / n:.2f} ms/step)" for k, v in tw.items())
                  + f" over {self.n_steps} steps", flush=True)
        while True:
            w0 = pc()
            try:
                r = self._recv(block=True)
            except ConnectionError as e:
                print(f"[sim] lockstep: {e}", flush=True)
                report()
                return
            tw["wait"] += pc() - w0
            op = r.get("op")
            if op == "step":
                tick = getattr(self.poller, "tick", None)   # push scene: poses.jsonl under PUSH_CONTACT_LOG
                for _ in range(int(r.get("n", 1))):
                    w1 = pc()
                    self.app.update()
                    w2 = pc()
                    tw["update"] += w2 - w1
                    self.n_steps += 1
                    if tick is not None:
                        tick()
                        tw["tick"] += pc() - w2
                w3 = pc()
                st = self.state()
                tw["state"] += pc() - w3
                self._send(st)
            elif op == "massprops":              # physics check (12-10): the mass / inertia PhysX uses per body
                out = []
                rps = [("slider", getattr(self.poller, "body", None))] + \
                    [(f"clutter{i}", c) for i, c in enumerate(getattr(self.poller, "clutter", []) or [])]
                for name, rp in rps:
                    try:
                        m = np.asarray(rp.get_masses()).reshape(-1).astype(float).tolist()
                        inertia = np.asarray(rp.get_inertias()).reshape(-1).astype(float).tolist()
                        out.append(dict(body=name, mass=m, inertia=inertia))
                    except Exception as e:  # noqa: BLE001
                        out.append(dict(body=name, error=repr(e)))
                self._send(dict(massprops=out))
            elif op == "home":
                self.home_lib["set_home_pose"]()
                self._send(self.state())
            elif op == "quit":
                self._send({"ok": True})
                report()
                return
            else:
                self._send(self.state())
