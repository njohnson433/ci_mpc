"""Cross-machine bit-identity check of the pinned HPIPM path (gpu-c3, 2026-12-10). Run the SAME input file on two machines
and compare the printed hashes.

  dump : (workstation) captured C3+ inputs (pickle of (LCS, x, Q, R, xg, C3Options)) -> plain npz (no pickled classes) incl.
         the first QP's HPIPM stage data of every input
  run  : hashes of three levels on this machine:
           qp        the pinned binaries alone: set the stored stage data, solve (balance), hash X, V, status, iterations
           c3_hpipm  C3Plus.solve with qp_solver hpipm (adds numpy work: scaling, stage costs, projection)
           c3_osqp   C3Plus.solve with qp_solver osqp (today's path, for comparison)

  PYTHONPATH=<repo>/ci_mpc_planner python third_party/hpipm/bitcheck.py dump caps.pkl bitcheck_inputs.npz
  PYTHONPATH=<repo>/ci_mpc_planner python third_party/hpipm/bitcheck.py run bitcheck_inputs.npz
"""
import dataclasses
import hashlib
import json
import os
import platform
import sys
from types import SimpleNamespace

import numpy as np

LCS_KEYS = ("A", "B", "D", "d", "E", "F", "H", "c")


def h(*arrs):
    m = hashlib.sha256()
    for a in arrs:
        a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
        m.update(str(a.shape).encode())
        m.update(a.tobytes())
    return m.hexdigest()[:16]


def stage_data(lcs, x0, Q, R, xg, o):
    """first QP of C3Plus.solve (G = initial weights, cold targets / seed_oo) in HPIPM stage form, as c3plus_hpipm builds it."""
    from ci_mpc_planner.c3plus import c3plus_hpipm as CH
    rec = {}

    class Rec:
        def __init__(self, qp):
            self.qp = qp

        def set(self, name, k, a):
            rec.setdefault(name, {})[k] = np.array(a, dtype=np.float64)
            self.qp.set(name, k, a)

        def solve(self, mode):
            raise StopIteration      # stop after the first QP's data are set

        def __getattr__(self, n):
            return getattr(self.qp, n)
    real = CH._ocp
    CH._ocp = lambda *a: Rec(real(*a))
    CH._BOUNDS.clear()
    from ci_mpc_planner.c3plus.c3plus import C3Plus
    c = C3Plus(dataclasses.replace(o, qp_solver="hpipm"))
    try:
        c.solve(lcs, x0, Q, R, Q, xg)
    except StopIteration:
        pass
    finally:
        CH._ocp = real
    return rec


def dump(src, dst):
    import pickle
    caps = pickle.load(open(src, "rb"))
    out, meta = {}, []
    for i, (L, x, Q, R, xg, o) in enumerate(caps):
        for k in LCS_KEYS:
            out[f"{i}_{k}"] = getattr(L, k)
        out[f"{i}_x"], out[f"{i}_Q"], out[f"{i}_R"], out[f"{i}_xg"] = x, Q, R, xg
        sd = stage_data(L, x, Q, R, xg, o)
        for name, per in sd.items():
            for k, a in per.items():
                out[f"{i}_qp_{name}_{k}"] = a
        od = {f.name: (getattr(o, f.name).tolist() if isinstance(getattr(o, f.name), np.ndarray) else getattr(o, f.name))
              for f in dataclasses.fields(o)}
        meta.append(dict(kinds=list(getattr(L, "kinds", None) or []), opts=od))
    out["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(dst, **out)
    print(f"{len(caps)} inputs -> {dst}")


def run(src):
    from ci_mpc_planner.c3plus import c3plus_hpipm as CH
    from ci_mpc_planner.c3plus import hpipm_lib as HL
    from ci_mpc_planner.c3plus.c3plus import C3Options, C3Plus
    z = np.load(src)
    meta = json.loads(str(z["meta"]))
    res = {"host": platform.node(), "cpu": _cpu(), "python": sys.version.split()[0], "numpy": np.__version__,
           "env": {k: os.environ.get(k) for k in ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES", "OMP_NUM_THREADS")},
           "manifest_libhpipm": HL.manifest()["libhpipm.so"][:12]}
    lv = {"qp": [], "c3_hpipm": [], "c3_osqp": []}
    for i, m in enumerate(meta):
        o = C3Options(**{k: (np.array(v) if k in ("ws_lo", "ws_hi") else (tuple(v) if k == "final_idx" else v))
                         for k, v in m["opts"].items()})
        L = SimpleNamespace(**{k: z[f"{i}_{k}"] for k in LCS_KEYS}, kinds=m["kinds"] or None)
        x, Q, R, xg = z[f"{i}_x"], z[f"{i}_Q"], z[f"{i}_R"], z[f"{i}_xg"]
        # qp level: stored stage data into a fresh structure (same dims as c3plus_hpipm)
        N, nx, nv = o.N, L.A.shape[0], 3 + L.D.shape[1]
        qp = CH._ocp(N, nx, nv)
        names = sorted({k.split("_")[2] for k in z.files if k.startswith(f"{i}_qp_")})
        for name in names:
            for k in sorted(int(f.split("_")[3]) for f in z.files if f.startswith(f"{i}_qp_{name}_")):
                qp.set(name, k, z[f"{i}_qp_{name}_{k}"])
        qp.set_tol_stat(1e-8)                # fixed (c3plus_hpipm sets it per QP; the structure is shared)
        st, it = qp.solve("balance")
        X, V = qp.solution()
        lv["qp"].append(h(X, V, [st, it]))
        CH._BOUNDS.clear()
        for solver in ("hpipm", "osqp"):
            c = C3Plus(dataclasses.replace(o, qp_solver=solver))
            p = c.solve(L, x, Q, R, Q, xg)
            lv["c3_" + solver].append(h(p["X"], p["U"], p["Lam"], [p["cost"]], p["warm"][0], p["warm"][1]))
    for k, v in lv.items():
        res[k] = h(np.frombuffer("".join(v).encode(), dtype=np.uint8))
        res[k + "_items"] = v
    print(json.dumps(res))


def _cpu():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


if __name__ == "__main__":
    {"dump": lambda: dump(sys.argv[2], sys.argv[3]), "run": lambda: run(sys.argv[2])}[sys.argv[1]]()
