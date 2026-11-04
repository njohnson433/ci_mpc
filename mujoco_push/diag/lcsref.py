#!/usr/bin/env python3
"""Compare lcs.py (our analytic LCS) with DAIRLab/c3 LCSFactory on dairlib's push_t planning plant (c3lcs.cc),
on states recorded by diag/c3ref.py record. Needs C3LCS_BIN and DAIRLIB_ROOT.

    python diag/lcsref.py runs/c3ref/pusht_s0.pkl [-v]
"""
from __future__ import annotations

import argparse
import os
import pickle
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from lcs import NU, NX  # noqa: E402

Z_OFF = -0.029          # dairlib: table top at z = -0.029; ours at 0


def to_theirs(x):
    x = np.array(x, float)
    x[2] += Z_OFF
    x[9] += Z_OFF
    return x


def ref_lcs(xs, us, dt):
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        with open(fi, "wb") as fh:
            fh.write(struct.pack("<i", len(xs)))
            for x, u in zip(xs, us):
                fh.write(np.asarray(x, float).tobytes() + np.asarray(u, float).tobytes())
        subprocess.run([os.environ["C3LCS_BIN"], os.environ["DAIRLIB_ROOT"], fi, fo, str(dt)], check=True,
                       capture_output=True, timeout=300)
        data = open(fo, "rb").read()
    out, p = [], 0

    def m(r, c):
        nonlocal p
        a = np.frombuffer(data, float, r * c, p).reshape(c, r).T.copy()
        p += 8 * r * c
        return a
    for _ in xs:
        nl, pair = struct.unpack_from("<2i", data, p)
        p += 8
        L = dict(A=m(NX, NX), B=m(NX, NU), D=m(NX, nl), d=m(NX, 1)[:, 0], E=m(nl, NX), F=m(nl, nl), H=m(nl, NU),
                 c=m(nl, 1)[:, 0], pair=pair)
        out.append(L)
    return out


def contact_blocks(M, nc, ax):
    """Split along lambda axis into per-contact blocks of 4 edges."""
    return [np.take(M, range(4 * i, 4 * i + 4), axis=ax) for i in range(nc)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calls")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--show", type=int, default=-1, help="print the full matrices of one problem")
    ap.add_argument("--their-ground", action="store_true",
                    help="rebuild our LCS with dairlib's T ground spheres (x -0.12 / 0.08, r 1 mm) instead of ours")
    a = ap.parse_args()
    calls = pickle.load(open(a.calls, "rb"))
    xs = [to_theirs(c["x"]) for c in calls]
    dt = calls[0]["L"].dt
    refs = ref_lcs(xs, [np.zeros(NU)] * len(xs), dt)
    if a.their_ground:
        from lcs import LCSFactory, ObjectGeometry, PlannerParams
        from scene import make_object
        pp = PlannerParams(m_obj=1.0, inertia=None, mu_ee=0.42, mu_ground=0.46, ee_radius=0.0195, dt=dt)
        geom = ObjectGeometry(make_object("pusht", 1.0), 3)
        geom.ground_pts = np.array([[-0.12, 0.08, -0.021], [-0.12, -0.08, -0.021], [0.08, 0.0, -0.021]])
        fac = LCSFactory(geom, pp)
    rows = []
    for i, (cl, R) in enumerate(zip(calls, refs)):
        L, x = cl["L"], cl["x"]
        if a.their_ground:
            L = fac.build(x)
        else:   # ours: ground pts [bottom (0.08,0), (-0.1,-0.08), (-0.1,0.08)] -> dairlib order [(+y), (-y), bottom]
            perm = np.r_[0:4, 12:16, 8:12, 4:8]
            L = type(L)(**{**L.__dict__, "D": L.D[:, perm], "E": L.E[perm], "F": L.F[np.ix_(perm, perm)],
                           "H": L.H[perm], "c": L.c[perm]})
        xt = xs[i]
        nl = L.D.shape[1]
        nc = nl // 4
        # one-step prediction with no contact force and zero input (free dynamics), in our frame
        free_m = L.A @ x + L.d
        free_r = R["A"] @ xt + R["d"]
        free_r[[2, 9]] -= Z_OFF
        # input / contact-force effect on the state: basis-independent via D D^T per contact
        r = dict(
            A=np.abs(L.A - R["A"]).max(),
            B=np.abs(L.B - R["B"]).max(),
            free=np.abs(free_m - free_r).max(),
        )
        for k in range(nc):
            Dm, Dr = L.D[:, 4 * k:4 * k + 4], R["D"][:, 4 * k:4 * k + 4]
            r[f"DDt{k}"] = np.abs(Dm @ Dm.T - Dr @ Dr.T).max() / max(np.abs(Dr @ Dr.T).max(), 1e-12)
            # gap / dt term: eta at x with lam = 0, u = 0 (edge-sum is basis independent: sum_j (n + mu d_j) = 4n)
            em = (L.E @ x + L.c)[4 * k:4 * k + 4].sum()
            er = (R["E"] @ xt + R["c"])[4 * k:4 * k + 4].sum()
            r[f"eta{k}"] = (em, er)
        r["Fdiag"] = (np.trace(L.F), np.trace(R["F"]))
        r["pair"] = R["pair"]
        rows.append(r)
        if a.verbose:
            print(i, cl["mode"], {k: (np.round(v, 4) if not isinstance(v, tuple) else tuple(np.round(v, 3)))
                                  for k, v in r.items()})
        if i == a.show:
            np.set_printoptions(precision=4, suppress=True, linewidth=250)
            for k in "ABDdEFHc":
                print(f"--- {k} mine\n{getattr(L, k)}\n--- {k} ref\n{R[k]}")
    print(f"{len(rows)} states (dt {dt})")
    for k in ["A", "B", "free"] + [f"DDt{k}" for k in range(4)]:
        v = np.array([r[k] for r in rows])
        print(f"  {k:6s} max {v.max():10.4g}  median {np.median(v):10.4g}")
    for k in [f"eta{k}" for k in range(4)] + ["Fdiag"]:
        v = np.array([r[k] for r in rows])
        print(f"  {k:6s} mine median {np.median(v[:, 0]):10.4g}  ref median {np.median(v[:, 1]):10.4g}  "
              f"max |diff| {np.abs(v[:, 0] - v[:, 1]).max():10.4g}")


if __name__ == "__main__":
    main()
