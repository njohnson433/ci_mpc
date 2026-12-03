#!/usr/bin/env python3
"""(src-pa 2026-12-03) Online physics-gated pin filter: the causal, per-measurement version of gated_tracker.run_filter,
used by push_c3plus_real.py (--gated-tracker on) and by gated_tracker.py offline (same code).

State: pin pose p = (x, y, yaw) with a diagonal covariance, and the tip-to-pin offset b (true tip = measured tip + b).
Per NEW tracker measurement z (process noise scaled with the time since the last update, nominal 50 ms):
  1. contact test: corrected gap g_c = outline distance(tip + b, p) - r_tip, tip at push height; contact if g_c <= gate
  2. predict: contact -> the pin centre follows the tip's displacement INTO the pin (quasi-static), noise Q_C;
     no contact -> the pin does not move (a pin nobody touches cannot move), noise Q_F
  3. update with z behind a Mahalanobis gate (track jumps / swaps rejected); K_REACQ consecutive rejections while the
     track is fresh -> re-acquire at z
  4. offset: at a push event (the RAW track moved >= 2 mm over the last ~0.2 s within 60 deg of the tip's motion, causal)
     the true gap is 0; the tip cannot be inside the pin -> b += k_b (-g_c) n, |b| <= b_max
  5. no penetration: g_c < 0 -> the pin estimate is moved away from the tip by -g_c
Between measurements, predict() moves the estimate with the tip in contact (step 2 only), so the planner reads a pose that
follows a real push without waiting for the next camera frame.
"""
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402

R_TIP = 0.00306


def gap_and_normal(tip, pose, r_tip=R_TIP):
    tip = np.asarray(tip, float)
    g = DC.point_outline_dist(tip, pose) - r_tip
    h = 1e-5
    gx = (DC.point_outline_dist(tip + [h, 0], pose) - DC.point_outline_dist(tip - [h, 0], pose)) / (2 * h)
    gy = (DC.point_outline_dist(tip + [0, h], pose) - DC.point_outline_dist(tip - [0, h], pose)) / (2 * h)
    n = np.array([gx, gy])
    nn = np.linalg.norm(n)
    return g, (n / nn if nn > 1e-9 else n)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class GatedPinFilter:
    def __init__(self, gate=0.004, b0=(0.0, 0.0), r_tip=R_TIP, z_low=0.015, q_c=(0.002, 0.002, 0.10),
                 q_f=(0.0001, 0.0001, 0.003), r_z=(0.0008, 0.0008, 0.05), maha=4.0, k_reacq=4, k_b=0.15, b_max=0.008,
                 age_fresh=0.15, follow_tip=False, far_gap=0.010, reacq_dist=0.003, reacq_time=1.0, project=False):
        self.gate, self.r_tip, self.z_low = gate, r_tip, z_low
        self.Q_C, self.Q_F, self.R_Z = np.square(q_c), np.square(q_f), np.square(r_z)
        self.maha, self.k_reacq, self.k_b, self.b_max, self.age_fresh = maha, k_reacq, k_b, b_max, age_fresh
        # pinpush_1414 (2026-12-03): (1) follow_tip (the estimate moved with the tip in contact) ran 4-6 mm ahead of the
        # real pin -> premature 'graspable' stop (push 3, 0.9 s); off by default: in contact the camera moves the pin.
        # (2) with the tip > far_gap away the track drifted ~5 mm and the small-gain update followed 3.7 mm -> false
        # neighbour stop (push 5): no update at all when the tip is that far; re-acquire only if the track stays
        # > reacq_dist off for reacq_time (the pin really moved, e.g. shoved by another pin)
        self.follow_tip, self.far_gap, self.reacq_dist, self.reacq_time = follow_tip, far_gap, reacq_dist, reacq_time
        self.t_off = None
        self.project = project
        self.b = np.array(b0, float)
        self.p = None
        self.P = None
        self.t = None
        self.tip_last = None
        self.nrej = 0
        self.reacq = 0
        self.contact = False
        self.g = float("nan")
        self.hist = deque(maxlen=8)      # (t, raw z xy, tip xy) of recent measurements, for the causal push-event test

    def _gap(self, tip_xy, p=None):
        p = self.p if p is None else p
        return gap_and_normal(np.asarray(tip_xy, float) + self.b, (float(p[0]), float(p[1]), float(p[2])), self.r_tip)

    def predict(self, tip_xyz):
        """Quasi-static motion of the estimate with the tip since the last call (no measurement)."""
        if self.p is None:
            return
        tip_xy = np.asarray(tip_xyz[:2], float)
        low = tip_xyz[2] < self.z_low
        if self.follow_tip and self.tip_last is not None and low:
            g, n = self._gap(tip_xy)
            if g <= self.gate:
                dn = -(tip_xy - self.tip_last) @ n
                if dn > 0:
                    self.p[:2] += dn * -n
        self.tip_last = tip_xy.copy()

    def step(self, t, z, tip_xyz, age=0.0, push_mode=True):
        """One NEW tracker measurement z = (x, y, yaw) at time t; returns the filtered pose."""
        z = np.asarray(z, float).copy()
        tip_xy = np.asarray(tip_xyz[:2], float)
        low = tip_xyz[2] < self.z_low
        if self.p is None:
            self.p, self.P, self.t, self.tip_last = z.copy(), self.R_Z.copy(), t, tip_xy.copy()
            self.hist.append((t, z[:2].copy(), tip_xy.copy()))
            return self.p.copy()
        z[2] = self.p[2] + wrap(z[2] - self.p[2])
        dt = max(1e-3, t - self.t)
        sc = dt / 0.05
        g, n = self._gap(tip_xy)
        self.contact = bool(low and g <= self.gate)
        self.predict(tip_xyz)
        self.P = self.P + (self.Q_C if self.contact else self.Q_F) * sc
        inn = z - self.p
        S = self.P + self.R_Z
        fresh = age < self.age_fresh
        far = (not low) or g > self.far_gap
        if far and fresh:                             # nobody can be touching the pin: hold it, no re-acquire either
            # (pinpush_1522 push 7: with the tip 23-30 mm away the track jumped 6 mm / 19 deg; the old 1 s re-acquire
            # took it, C3+ placed a landing spot 4.3 mm clear of the WRONG outline = on the real pin, 12.4 N abort.
            # A pin nobody touches cannot move: a persistent disagreement here is a tracker error -> counted only)
            if np.linalg.norm(inn[:2]) > self.reacq_dist:
                self.t_off = t if self.t_off is None else self.t_off
                if t - self.t_off >= self.reacq_time:
                    self.n_far_disagree = getattr(self, "n_far_disagree", 0) + 1
                    self.t_off = None
            else:
                self.t_off = None
            fresh = False                             # no measurement update this step
        else:
            self.t_off = None
        if fresh and np.all(np.abs(inn) <= self.maha * np.sqrt(S)):
            K = self.P / S
            self.p = self.p + K * inn
            self.P = (1 - K) * self.P
            self.nrej = 0
        elif fresh:
            self.nrej += 1
            if self.nrej >= self.k_reacq:
                self.p, self.P, self.nrej = z.copy(), self.R_Z.copy(), 0
                self.reacq += 1
        self.hist.append((t, z[:2].copy(), tip_xy.copy()))
        # offset: causal push event (raw pin moving with the tip over the last ~0.2 s) or penetration
        g, n = self._gap(tip_xy)
        ev = False
        if push_mode and low and fresh and len(self.hist) >= 5:
            t0, z0, e0 = self.hist[-5]
            dtw = t - t0
            if dtw > 0:
                vp, vt = (z[:2] - z0) / dtw, (tip_xy - e0) / dtw
                sp, st = np.linalg.norm(vp), np.linalg.norm(vt)
                ev = sp >= 0.010 and st >= 0.005 and vp @ vt >= math.cos(math.radians(60)) * sp * st and -0.010 <= g <= 0.012
        if ev or (low and g < 0):
            self.b = self.b + self.k_b * (-g) * n
            nb = np.linalg.norm(self.b)
            if nb > self.b_max:
                self.b *= self.b_max / nb
            g, n = self._gap(tip_xy)
        if self.project and low and g < 0:            # off by default (1414 push 3: with the tip measured inside the
            self.p[:2] += g * n                       # outline this projection dragged the estimate along with the tip)
        self.g = float(g)
        self.t = t
        return self.p.copy()
