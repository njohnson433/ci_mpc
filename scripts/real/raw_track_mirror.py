#!/usr/bin/env python3
"""(src-88 2026-12-03) Raw-track mirror of pinpush runs for offline model evaluation.

Runs with --gated-tracker on log the FILTERED pin pose in traj obj / yaw (the planner input) and the raw tracker pose in
obj_raw. The filter has a quasi-static motion prior, so evaluating motion models against it would be circular. This
writes OUT/runs/<run>/push_k/traj.npz with obj[:, :2] / yaw replaced by obj_raw where it is finite (runs without
obj_raw are copied unchanged), symlinks summary.json, and writes OUT/fit.json with model_fit's 0.3 s windows (no grid
predictions), the input of clean_pushes.py.

    raw_track_mirror.py OUT RUN_DIR [RUN_DIR ...]
"""
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_fit as MF  # noqa: E402


def main():
    out_root, runs = sys.argv[1], sys.argv[2:]
    W, nraw = [], 0
    for r in runs:
        for pd in sorted(p for p in glob.glob(os.path.join(r, "push_*")) if re.search(r"push_\d+$", p)):
            if not (os.path.exists(pd + "/traj.npz") and os.path.exists(pd + "/summary.json")):
                continue
            z = dict(np.load(pd + "/traj.npz", allow_pickle=True))
            if z["obj"].ndim < 2:
                continue
            out = os.path.join(out_root, "runs", os.path.basename(r.rstrip("/")), os.path.basename(pd))
            os.makedirs(out, exist_ok=True)
            if "obj_raw" in z and z["obj_raw"].ndim == 2:
                raw = z["obj_raw"]
                ok = np.isfinite(raw).all(1)
                nraw += int(ok.sum())
                z["obj"], z["yaw"] = z["obj"].copy(), z["yaw"].copy()
                z["obj"][ok, :2] = raw[ok, :2]
                z["yaw"][ok] = raw[ok, 2]
            np.savez(out + "/traj.npz", **z)
            if not os.path.exists(out + "/summary.json"):
                os.symlink(os.path.abspath(pd + "/summary.json"), out + "/summary.json")
            W += MF.windows(out, 0.3, 2)
    for w in W:
        w.pop("t")
        w.pop("tip")
    json.dump(dict(windows=W), open(os.path.join(out_root, "fit.json"), "w"))
    print(f"{len(W)} windows, {nraw} raw-track samples substituted -> {os.path.join(out_root, 'fit.json')}")


if __name__ == "__main__":
    main()
