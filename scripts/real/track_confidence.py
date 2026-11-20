#!/usr/bin/env python3
"""Tracker confidence (2026-11-20, user: "contact is OK if we know where the screws are; only rescan when perception is
bad"): a per-frame uncertainty of the pin_tracker estimate from its own data, and the offline calibration of the
"perception bad -> stop the push, rescan" rule on recorded pushes (push_N/pin_tracks.jsonl).

  sigma(frame) = sqrt(S0^2 + (d / 2)^2)   both wrist cameras fitted the pin, d = their xy disagreement
               = S1                        one camera only (no cross-check)
  smoothed over the last WIN seconds (mean); "bad" when the smoothed sigma stays above THR for HOLD seconds.

  track_confidence.py --calibrate RUN_GLOB...       grid over (S1, THR, HOLD): how many pushes it fires on, and when
                                                     it fires on the known bad pushes (1244/6 swap, 1335/7 spin)
"""
import argparse
import glob
import json
import os

import numpy as np

S0 = 0.0007          # [m] single-camera fit jitter (pin_tracker: 0.45-0.67 mm on real frames)
WIN = 1.0            # [s] smoothing window


def frame_sigma(rec, s1):
    per = rec.get("per") or []
    if rec.get("n_cams", len(per)) >= 2 and len(per) >= 2:
        d = float(np.linalg.norm(np.asarray(per[0][:2]) - np.asarray(per[1][:2])))
        return float(np.hypot(S0, d / 2.0))
    return s1


class TrackConfidence:
    """Online version (pin_tracker publishes it; the runner reads it)."""

    def __init__(self, s1=0.003, thr=0.003, hold=1.0, win=WIN):
        self.s1, self.thr, self.hold, self.win = s1, thr, hold, win
        self.buf = []
        self.t_bad = None

    def update(self, t, rec):
        self.buf.append((t, frame_sigma(rec, self.s1)))
        self.buf = [(tt, s) for tt, s in self.buf if tt >= t - self.win]
        sig = float(np.mean([s for _, s in self.buf]))
        if sig > self.thr:
            self.t_bad = t if self.t_bad is None else self.t_bad
        else:
            self.t_bad = None
        return sig, (self.t_bad is not None and t - self.t_bad >= self.hold)


def first_fire(R, s1, thr, hold):
    tc = TrackConfidence(s1, thr, hold)
    t0 = R[0]["t"]
    for r in R:
        sig, bad = tc.update(r["t"], r)
        if bad:
            return r["t"] - t0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", nargs="+", required=True)
    a = ap.parse_args()
    files = sorted(f for g in a.calibrate for f in glob.glob(os.path.join(g, "push_*", "pin_tracks.jsonl")))
    data = {}
    for f in files:
        R = [json.loads(l) for l in open(f)]
        if len(R) >= 10:
            data[os.path.basename(os.path.dirname(os.path.dirname(f))) + "/" + os.path.basename(os.path.dirname(f))] = R
    bad = {"pinpush_1244/push_6": "track swap (12.7 mm jump at ~3.4 s of the C3 phase)",
           "pinpush_1335/push_7": "pin spun ~80 deg, track lost"}
    print(f"{len(data)} pushes with tracks")
    for s1 in (0.0015, 0.0025, 0.0035):
        for thr in (0.002, 0.003, 0.004):
            for hold in (0.5, 1.0, 2.0):
                fires = {k: first_fire(R, s1, thr, hold) for k, R in data.items()}
                n = sum(v is not None for v in fires.values())
                kb = "; ".join(f"{k.split('/')[0][-4:]}/{k.split('_')[-1]} {'%.1f s' % fires[k] if fires.get(k) is not None else 'no'}"
                               for k in bad if k in fires)
                print(f"S1 {s1 * 1e3:.1f} mm  thr {thr * 1e3:.1f} mm  hold {hold:.1f} s: fires on {n:3d}/{len(data)} pushes"
                      f" | known bad: {kb}")


if __name__ == "__main__":
    main()
