#!/usr/bin/env python3
"""Compare the Python C3+ port (c3plus.py) against DAIRLab/c3 @5c08cb2 C3Plus (C++), on identical problems.

The C++ side is a small driver (c3ref.cc) built against the Drake v1.51.1 binary release; set C3REF_BIN to it and
C3REF_QP to dairlib's sampling_c3_qp_settings.yaml. RUNFILES_DIR must contain _main/core/configs/
solver_options_default.yaml (C3's constructor loads it before SetSolverOptions replaces it).

    # 1. record real solver calls from a run (patched SamplingC3._evaluate)
    python diag/c3ref.py record --out runs/c3ref/calls.pkl --every 7 --max 60 -- --preset pusht --goals 1 --seed 0 ...
    # 2. solve each with both solvers and compare
    python diag/c3ref.py compare runs/c3ref/calls.pkl
"""
from __future__ import annotations

import argparse
import copy
import os
import pickle
import runpy
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from c3plus import C3Plus  # noqa: E402
from lcs import NU, NX  # noqa: E402


def _m(a):
    return np.asarray(a, float).tobytes(order="F")


def write_problem(path, L, x0, Q, R, QN, xg, o, state_knots="ref"):
    N = o.N
    nl = L.D.shape[1]
    nz = NX + 2 * nl + NU
    Qs = Q if np.ndim(Q) == 3 else [Q] * N
    Rs = R if np.ndim(R) == 3 else [R] * N
    xg = np.asarray(xg)
    xgs = xg if xg.ndim == 2 else np.tile(xg, (N + 1, 1))
    # z = (x, lam, u, eta): G / U only on lam and eta (g_x = g_u = 0, u_x = u_u = 0)
    g = np.zeros(nz)
    g[NX:NX + nl] = o.g_lam
    g[NX + nl + NU:] = o.g_eta
    u = np.zeros(nz)
    u[NX:NX + nl] = o.u_lam
    u[NX + nl + NU:] = o.u_eta
    b = bytearray()
    b += struct.pack("<4i", NX, NU, nl, N) + struct.pack("<d", L.dt)
    for M in (L.A, L.B, L.D, L.d, L.E, L.F, L.H, L.c):
        b += _m(M)
    for k in range(N):
        b += _m(Qs[k])
    b += _m(QN)
    for k in range(N):
        b += _m(Rs[k])
    for _ in range(N):
        b += _m(np.diag(g))
    for _ in range(N):
        b += _m(np.diag(u))
    for k in range(N + 1):
        b += _m(xgs[k])
    b += _m(x0)
    b += struct.pack("<i", o.admm_iter) + struct.pack("<d", o.rho_scale)
    b += struct.pack("<5i", int(o.scale_lcs), 0, 0, 0, 1)   # scale_lcs, end_on_qp_step, warm_start, pen_du, delta_opt
    b += struct.pack("<d", o.final_scaling) + struct.pack("<i", len(o.final_idx))
    b += struct.pack(f"<{len(o.final_idx)}i", *o.final_idx)
    cons = []
    for i in range(3):            # workspace (EE and object), margins already in ws_lo / ws_hi
        for off in (0, 7):
            row = np.zeros(NX)
            row[off + i] = 1.0
            cons.append((1, row, o.ws_lo[i], o.ws_hi[i]))
    for i in range(3):            # EE velocity
        row = np.zeros(NX)
        row[10 + i] = 1.0
        cons.append((1, row, -o.ee_v_max, o.ee_v_max))
    for i, lim in ((0, o.u_xy_max), (1, o.u_xy_max), (2, o.u_z_max)):
        row = np.zeros(NU)
        row[i] = 1.0
        cons.append((2, row, -lim, lim))
    b += struct.pack("<i", len(cons))
    for typ, row, lo, hi in cons:
        b += struct.pack("<2i", typ, len(row)) + _m(row) + struct.pack("<2d", lo, hi)
    with open(path, "wb") as fh:
        fh.write(bytes(b))


def read_solution(path):
    out = []
    with open(path, "rb") as fh:
        data = fh.read()
    p = 0
    for _ in range(6):
        n, m = struct.unpack_from("<2i", data, p)
        p += 8
        a = np.frombuffer(data, float, n * m, p).reshape(n, m) if n * m else np.zeros((n, m))
        p += 8 * n * m
        out.append(a)
    return dict(zip(("x", "u", "lam", "z", "delta", "w"), out))


def solve_ref(L, x0, Q, R, QN, xg, o):
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        write_problem(fi, L, x0, Q, R, QN, xg, o)
        subprocess.run([os.environ["C3REF_BIN"], fi, fo, os.environ["C3REF_QP"]], check=True,
                       capture_output=True, timeout=120)
        return read_solution(fo)


def record(a, rest):
    import controller as C
    calls = []
    orig = C.SamplingC3._evaluate
    n = [0]

    def ev(self, x, Q, R, xg):
        c, plan = orig(self, x, Q, R, xg)
        n[0] += 1
        if n[0] % a.every == 0 and len(calls) < a.max:
            L = self.fac.build(x)
            calls.append(dict(L=L, x=x.copy(), Q=Q, R=R, xg=xg.copy(), o=copy.deepcopy(self.c3.o),
                              mode=self.mode, crossed=self.crossed))
        return c, plan
    C.SamplingC3._evaluate = ev
    sys.argv = ["run.py"] + rest
    try:
        runpy.run_path(os.path.join(HERE, "run.py"), run_name="__main__")
    finally:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "wb") as fh:
            pickle.dump(calls, fh)
        print(f"recorded {len(calls)} calls -> {a.out}")


def compare(a):
    with open(a.calls, "rb") as fh:
        calls = pickle.load(fh)
    rows = []
    for i, cl in enumerate(calls):
        o = cl["o"]
        mine = C3Plus(o).solve(cl["L"], cl["x"], cl["Q"], cl["R"], cl["Q"], cl["xg"])
        ref = solve_ref(cl["L"], cl["x"], cl["Q"], cl["R"], cl["Q"], cl["xg"], o)
        N = o.N
        Xm, Um, Lm = mine["X"][:N], mine["U"], mine["Lam"]          # final-QP solution (x, u, lam)
        Xr, Ur = ref["x"][:N], ref["u"]
        nl = Lm.shape[1]
        Lr = ref["lam"]
        dx = np.abs(Xm - Xr).max()
        dee = np.abs(Xm[:, 0:3] - Xr[:, 0:3]).max() * 1000
        dobj = np.abs(Xm[:, 7:10] - Xr[:, 7:10]).max() * 1000
        du = np.abs(Um - Ur).max()
        dl = np.abs(Lm - Lr).max()
        lscale = max(np.abs(Lr).max(), 1e-9)
        rows.append((i, cl["mode"], cl["crossed"], dee, dobj, du, dl, lscale,
                     np.abs(Xr[-1, 7:10] - Xr[0, 7:10]).max() * 1000, np.abs(Xm[-1, 7:10] - Xm[0, 7:10]).max() * 1000))
        if a.verbose:
            print(f"{i:3d} {cl['mode']:5s} ee {dee:7.3f} mm  obj {dobj:7.3f} mm  u {du:8.4f}  lam {dl:8.4f} "
                  f"(|lam| {lscale:7.4f})  obj travel ref {rows[-1][8]:6.2f} mine {rows[-1][9]:6.2f} mm")
    R = np.array([r[3:] for r in rows])
    print(f"{len(rows)} problems   max / median  (C++ C3Plus vs Python port, final-QP plan)")
    for j, name in enumerate(["EE plan [mm]", "object plan [mm]", "u [N]", "lambda", "|lambda| ref",
                              "obj travel ref [mm]", "obj travel mine [mm]"]):
        print(f"  {name:22s} {R[:, j].max():10.4f} {np.median(R[:, j]):10.4f}")
    if a.out:
        with open(a.out, "wb") as fh:
            pickle.dump(rows, fh)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--out", required=True)
    r.add_argument("--every", type=int, default=7)
    r.add_argument("--max", type=int, default=60)
    c = sub.add_parser("compare")
    c.add_argument("calls")
    c.add_argument("--out")
    c.add_argument("-v", "--verbose", action="store_true")
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    a = ap.parse_args(argv)
    if a.cmd == "record":
        record(a, rest)
    else:
        compare(a)


if __name__ == "__main__":
    main()
