#!/usr/bin/env python3
"""Isaac-vs-Isaac floor: a replay_cmds.py run (same recorded MpcCommand stream, open loop through the ros2_control
pipeline) vs the original reference run. Same metric definitions as metrics.py, on the whole run (no state reset):
  T1  planner EE point, every 4th step, after aligning the floor run by the constant step offset that minimises the tip
      error over the first 20 s of commands (searched +-1 s around the command shift of replay.json)
  T2* rod-pin contact onsets over the whole run, matched within +-50 ms in both directions
  T3* pin poses at the reference goal-segment ends (no reset: an upper bound for the per-segment floor)
    ~/IsaacLab/.venv/bin/python scripts/vec_env/floor_metrics.py --ref <ref run> --floor <floor run>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import PinModel  # noqa: E402
from segs import segments  # noqa: E402
from metrics import match, onsets, ref_contact_matrix, rot_angle, tips, wxyz_to_xyzw  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--floor", required=True)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ref, flo = os.path.expanduser(a.ref), os.path.expanduser(a.floor)
    S = np.load(os.path.join(ref, "steps.npz"))
    F = np.load(os.path.join(flo, "steps.npz"))
    shift = json.load(open(os.path.join(flo, "replay.json")))["shift"]
    if os.path.exists(os.path.join(ref, "replay.json")):    # the reference is itself a replay of the same stream
        shift -= json.load(open(os.path.join(ref, "replay.json")))["shift"]
    model = PinModel()
    D0 = np.load(os.path.join(ref, "c0.npz"))
    sched = D0["sched"]
    k0 = int(np.nonzero(sched >= 0)[0][0])              # first command reaching the reference controller
    Kr, Kf = len(S["q"]), len(F["q"])
    tr = tips(model, S["q"][:, :7].astype(np.float64)[::4])
    tf = tips(model, F["q"][:, :7].astype(np.float64)[::4])
    # offset (in 4-step samples): floor sample = ref sample + d
    d0 = int(round(shift * 240 / 4))
    w = np.arange(k0 // 4, min(k0 // 4 + 20 * 60, len(tr)))
    best = None
    for d in range(d0 - 60, d0 + 61):
        if w[0] + d < 0 or w[-1] + d >= len(tf):
            continue
        e = np.median(np.linalg.norm(tf[w + d] - tr[w], axis=1))
        if best is None or e < best[0]:
            best = (e, d)
    d = best[1]
    i = np.arange(k0 // 4, len(tr))
    i = i[i + d < len(tf)]
    err = np.linalg.norm(tf[i + d] - tr[i], axis=1) * 1e3
    res = dict(offset_steps=4 * d, shift_steps=shift * 240, T1=dict(
        median_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)), max_mm=float(err.max()), n=int(len(err)),
        passed=bool(np.median(err) <= 0.5 and np.percentile(err, 95) <= 1.0),
        p95_per_10s_mm=[round(float(np.percentile(err[(np.arange(len(err)) // 600) == b], 95)), 3)
                        for b in np.unique(np.arange(len(err)) // 600)]))
    P = S["pins"].shape[1]
    D = 4 * d
    Cr = ref_contact_matrix(S, P)[k0:]
    Cf = ref_contact_matrix(F, P)[k0 + D:]
    L = min(len(Cr), len(Cf))
    orf, of = onsets(Cr[:L]), onsets(Cf[:L])
    mr, nr = match(orf, of)
    mf, nf = match(of, orf)
    res["T2_fullrun"] = dict(onsets_ref=nr, onsets_floor=nf, ref_matched=mr, floor_matched=mf,
                             passed=bool(nr and nf and mr >= 0.9 and mf >= 0.9))
    pr, pf = wxyz_to_xyzw(S["pins"].astype(np.float64)), wxyz_to_xyzw(F["pins"].astype(np.float64))
    # object xy divergence over time (whole run; the per-object open-loop check has no goal segments)
    kk = np.arange(k0, min(Kr, Kf - D))
    ex = np.linalg.norm(pf[kk + D, :, :2] - pr[kk, :, :2], axis=2).max(1) * 1e3
    tk = S["t"][kk]
    res["objects_xy"] = dict(at_s={str(x): round(float(ex[np.argmin(abs(tk - x))]), 3) for x in (15, 30, 45, 60)},
                             max_mm=round(float(ex.max()), 3),
                             first_over_1mm_s=float(tk[np.argmax(ex > 1)]) if (ex > 1).any() else None)
    if not os.path.exists(os.path.join(ref, "traj.npz")):
        print(json.dumps(res, indent=1))
        if a.json:
            json.dump(res, open(a.json, "w"), indent=1)
        return
    # pin poses at the reference segment ends
    cmds = np.load(os.path.join(ref, "cmds.npz"))["cmds"]
    segs = segments(ref, S, cmds, sched, int(D0["k_act"]))
    E = []
    for _, k1, g in segs:
        kf = min(k1 - 1 + D, Kf - 1)
        dpos = np.linalg.norm(pf[kf, :, :3] - pr[k1 - 1, :, :3], axis=1) * 1e3
        drot = rot_angle(pf[kf, :, 3:], pr[k1 - 1, :, 3:])
        E.append(np.c_[dpos, drot])
    E = np.concatenate(E)
    ok = (E[:, 0] <= 2.0) & (E[:, 1] <= 0.05)
    res["T3_noreset"] = dict(pairs=int(len(E)), within=float(ok.mean()), pos_median_mm=float(np.median(E[:, 0])),
                             pos_p90_mm=float(np.percentile(E[:, 0], 90)), rot_median_rad=float(np.median(E[:, 1])),
                             passed=bool(ok.mean() >= 0.9))
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
