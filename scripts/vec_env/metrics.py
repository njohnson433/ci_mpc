#!/usr/bin/env python3
"""Pre-registered spike metrics (docs/VEC_ENV.md): vec replay (or an Isaac floor replay) vs the Isaac reference run.

    ~/IsaacLab/.venv/bin/python scripts/vec_env/metrics.py --ref <ref run> [--vec <ref>/vec] [--floor <floor run>]
T1  pusher tip (planner EE point: fr3_hand_tcp + 0.1704 m along the tool axis, Pinocchio on fr3_spacer3.urdf) position,
    full open-loop replay, every 4th step: median <= 0.5 mm and p95 <= 1.0 mm
T2  rod-pin contact onsets (contact after >= 0.25 s without one to that pin) in the goal segments: >= 90 % matched
    within +-50 ms (12 steps) in both directions (onsets in a segment's first 0.25 s are not counted)
T3  every pin's pose at each segment end: >= 90 % of (segment, pin) within 2 mm and 0.05 rad (rotation angle)
T4  full replay: all envs bit-identical (q, pins, contacts)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cic_torch import PinModel  # noqa: E402

OFFSET = 0.1704
ONSET_GAP, MATCH = 60, 12


def tips(model, Q):
    """(T, 7) -> (T, 3) planner EE point; NaN rows stay NaN."""
    import pinocchio as pin
    out = np.full((len(Q), 3), np.nan)
    m, d, f = model.model, model.data, model.fid
    for i, q in enumerate(Q):
        if not np.isfinite(q).all():
            continue
        pin.framesForwardKinematics(m, d, q)
        T = d.oMf[f]
        out[i] = T.translation + T.rotation[:, 2] * OFFSET
    return out


def wxyz_to_xyzw(p):
    return np.concatenate([p[..., :3], p[..., 4:7], p[..., 3:4]], -1)


def rot_angle(qa, qb):
    """rotation angle between unit quaternions (x y z w), any leading shape."""
    d = np.abs((qa * qb).sum(-1))
    return 2 * np.arccos(np.clip(d, 0, 1))


def yaw(qx):
    x, y, z, w = qx[..., 0], qx[..., 1], qx[..., 2], qx[..., 3]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ref_contact_matrix(S, P):
    """(K, P) bool: rod-pin contact with impulse > 0 in that step (step-logger counter)."""
    K = len(S["q"])
    M = np.zeros((K, P), bool)
    c = S["contacts"]
    if len(c):
        k = c[:, 0].astype(int)
        ok = (c[:, 2] > 0) & (k >= 0) & (k < K)
        M[k[ok], c[ok, 1].astype(int)] = True
    return M


def onsets(C, skip=ONSET_GAP):
    """C (L, P) bool -> list of (j, p) with C[j, p] and no contact in [j - 60, j - 1]; j < skip not counted."""
    out = []
    for p in range(C.shape[1]):
        idx = np.nonzero(C[:, p])[0]
        last = -10 ** 9
        for j in idx:
            if j - last > ONSET_GAP and j >= skip:
                out.append((int(j), p))
            last = j
    return out


def match(A, B):
    """fraction of onsets in A with an onset of the same pin in B within MATCH steps (nan if A empty)."""
    if not A:
        return np.nan, 0
    hit = sum(any(p == pb and abs(j - jb) <= MATCH for jb, pb in B) for j, p in A)
    return hit / len(A), len(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--vec", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ref = os.path.expanduser(a.ref)
    vdir = a.vec or os.path.join(ref, "vec")
    S = np.load(os.path.join(ref, "steps.npz"))
    D0 = np.load(os.path.join(ref, "c0.npz"))
    k_act = int(D0["k_act"])
    model = PinModel()
    res = {}
    P = S["pins"].shape[1]
    Cref = ref_contact_matrix(S, P)
    pins_ref = wxyz_to_xyzw(S["pins"].astype(np.float64))

    full = os.path.join(vdir, "vec_full.npz")
    if os.path.exists(full):
        V = np.load(full)
        rec, st = int(V["rec_every"]), V["starts"]
        Q = V["q"]
        n, T = Q.shape[:2]
        ks = st[0] + rec * np.arange(T)
        ok = ks < len(S["q"])
        tr = tips(model, S["q"][ks[ok], :7].astype(np.float64))
        tv = tips(model, Q[0, ok])
        err = np.linalg.norm(tv - tr, axis=1) * 1e3
        err = err[np.isfinite(err)]
        res["T1"] = dict(median_mm=float(np.median(err)), p95_mm=float(np.percentile(err, 95)),
                         max_mm=float(err.max()), n=int(len(err)),
                         passed=bool(np.median(err) <= 0.5 and np.percentile(err, 95) <= 1.0))
        # diagnostic: replay torque vs the C++ torque at the same control index (state post start+j-1 at iteration j)
        kc = ks[ok] - 1
        te = np.nanmax(np.abs(V["tau"][0, ok] - S["tau"][kc, :7]), axis=1)
        te = te[np.isfinite(te)]
        res["T1"]["tau_vs_cpp_Nm"] = dict(median=float(np.median(te)), p95=float(np.percentile(te, 95)),
                                          first_over_1e3_s=float(np.argmax(te > 1e-3) * rec / 240) if (te > 1e-3).any() else None)
        # error over time (for the "where from" analysis): 10 s bins
        b = (np.arange(len(err)) * rec / 240 // 10).astype(int)
        res["T1"]["p95_per_10s_mm"] = [round(float(np.percentile(err[b == i], 95)), 3) for i in np.unique(b)]
        # T4
        dq = np.nanmax(np.abs(Q - Q[:1])) if n > 1 else 0.0
        dp = np.nanmax(np.abs(V["pins"] - V["pins"][:1])) if n > 1 else 0.0
        dc = int((V["contact"] != V["contact"][:1]).sum()) if n > 1 else 0
        res["T4"] = dict(n_envs=int(n), max_abs_dq_rad=float(dq), max_abs_dpin=float(dp), contact_mismatch_steps=dc,
                         passed=bool(dq == 0 and dp == 0 and dc == 0))
        # final pin poses of the open-loop whole run (reported, not judged)
        pe = V["pins_end"][0]
        k_last = int(V["ends"][0]) - 1
        res["full_final_pins"] = dict(
            pos_mm=[round(float(x), 2) for x in np.linalg.norm(pe[:, :2] - pins_ref[k_last, :, :2], axis=1) * 1e3],
            rot_rad=[round(float(x), 3) for x in rot_angle(pe[:, 3:], pins_ref[k_last, :, 3:])])
    seg = os.path.join(vdir, "vec_segments.npz")
    if os.path.exists(seg):
        V = np.load(seg)
        st, en = V["starts"], V["ends"]
        on_r, on_v, ends = [], [], []
        per = []
        for i in range(len(st)):
            Lr = Cref[st[i]:en[i]]
            Lv = V["contact"][i, : en[i] - st[i]]
            orf, ov = onsets(Lr), onsets(Lv)
            on_r.append(orf)
            on_v.append(ov)
            pr = pins_ref[en[i] - 1]
            pv = V["pins_end"][i]
            dpos = np.linalg.norm(pv[:, :3] - pr[:, :3], axis=1) * 1e3
            drot = rot_angle(pv[:, 3:], pr[:, 3:])
            dyaw = np.abs(np.angle(np.exp(1j * (yaw(pv[:, 3:]) - yaw(pr[:, 3:])))))
            ends.append(np.c_[dpos, drot, dyaw])
            mr, nr = match(orf, ov)
            mv, nv = match(ov, orf)
            per.append(dict(goal=int(V["goals"][i]), sim_s=round((en[i] - st[i]) / 240, 1), onsets_ref=nr, onsets_vec=nv,
                            ref_matched=None if np.isnan(mr) else round(mr, 2),
                            vec_matched=None if np.isnan(mv) else round(mv, 2),
                            pin_pos_mm=np.round(dpos, 2).tolist(), pin_rot_rad=np.round(drot, 3).tolist()))
        A = [x for o in on_r for x in o]
        hit_r = sum(match(o, v)[0] * len(o) for o, v in zip(on_r, on_v) if o)
        hit_v = sum(match(v, o)[0] * len(v) for o, v in zip(on_r, on_v) if v)
        nr, nv = sum(len(o) for o in on_r), sum(len(v) for v in on_v)
        fr = hit_r / nr if nr else float("nan")
        fv = hit_v / nv if nv else float("nan")
        res["T2"] = dict(onsets_ref=nr, onsets_vec=nv, ref_matched=fr, vec_matched=fv,
                         passed=bool(nr and nv and fr >= 0.9 and fv >= 0.9))
        E = np.concatenate(ends)
        okp = (E[:, 0] <= 2.0) & (E[:, 1] <= 0.05)
        res["T3"] = dict(pairs=int(len(E)), within=float(okp.mean()), pos_median_mm=float(np.median(E[:, 0])),
                         pos_p90_mm=float(np.percentile(E[:, 0], 90)), rot_median_rad=float(np.median(E[:, 1])),
                         yaw_p90_rad=float(np.percentile(E[:, 2], 90)), passed=bool(okp.mean() >= 0.9))
        res["segments"] = per
        del A
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
