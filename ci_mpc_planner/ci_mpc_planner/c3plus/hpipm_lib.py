"""Minimal ctypes binding of HPIPM's OCP QP IPM (C API, double precision) + loader of the PINNED binaries.

Why not hpipm_python: it loads 'libhpipm.so' by name (needs LD_LIBRARY_PATH) and converts every array on each set. This binding
loads the two shared libraries by absolute path from the release tarball in third_party/hpipm/dist and refuses binaries whose
sha256 differs from c3plus/hpipm_dist/MANIFEST (built by third_party/hpipm/build.sh) (same bytes on every machine = same results on every CPU, see docs/HPIPM.md).

Library location (first match):
  1. $CI_MPC_HPIPM_LIBDIR (a directory with libblasfeo.so and libhpipm.so; checked against the MANIFEST hashes)
  2. the tarball c3plus/hpipm_dist/<name>.tar.gz (in this package), unpacked once into
     ${XDG_CACHE_HOME:-~/.cache}/ci_mpc_hpipm/<sha12>/ (atomic rename, safe with many processes)
Set CI_MPC_HPIPM_ALLOW_UNVERIFIED=1 only for experiments with other builds (never for reported results).
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import tarfile
import tempfile
from ctypes import POINTER, byref, c_char_p, c_double, c_int, c_void_p

import numpy as np

TP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hpipm_dist")    # tarball + MANIFEST, shipped in the package
LIBS = ("libblasfeo.so", "libhpipm.so")
MODES = {"speed_abs": 0, "speed": 1, "balance": 2, "robust": 3}

_LIB = None


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def manifest():
    """{'tarball': name, 'tarball_sha256': ..., 'libblasfeo.so': sha, 'libhpipm.so': sha, ...} from MANIFEST (key = value)."""
    out = {}
    with open(os.path.join(TP, "MANIFEST")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    return out


def _unpack(man):
    tb = os.path.join(TP, man["tarball"])
    if _sha(tb) != man["tarball_sha256"]:
        raise RuntimeError(f"hpipm: {tb} does not match MANIFEST tarball_sha256")
    root = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "ci_mpc_hpipm")
    try:
        os.makedirs(root, exist_ok=True)
    except OSError:
        root = os.path.join(tempfile.gettempdir(), "ci_mpc_hpipm")
        os.makedirs(root, exist_ok=True)
    dst = os.path.join(root, man["tarball_sha256"][:12])
    if not os.path.isdir(dst):
        tmp = tempfile.mkdtemp(dir=root)
        with tarfile.open(tb) as t:
            for m in t.getmembers():                       # only the two libraries, flat
                if os.path.basename(m.name) in LIBS and m.isfile():
                    m.name = os.path.basename(m.name)
                    t.extract(m, tmp)
        try:
            os.rename(tmp, dst)
        except OSError:                                   # another process won the race
            pass
    return dst


def lib():
    """the loaded libhpipm (ctypes.CDLL), verified."""
    global _LIB
    if _LIB is not None:
        return _LIB
    man = manifest()
    d = os.environ.get("CI_MPC_HPIPM_LIBDIR") or _unpack(man)
    if os.environ.get("CI_MPC_HPIPM_ALLOW_UNVERIFIED") != "1":
        for n in LIBS:
            if _sha(os.path.join(d, n)) != man[n]:
                raise RuntimeError(f"hpipm: {d}/{n} is not the pinned binary (MANIFEST); see docs/HPIPM.md")
    ctypes.CDLL(os.path.join(d, "libblasfeo.so"), mode=ctypes.RTLD_GLOBAL)
    L = ctypes.CDLL(os.path.join(d, "libhpipm.so"), mode=ctypes.RTLD_GLOBAL)
    for f in ("dim_strsize", "dim_memsize", "strsize", "memsize", "sol_strsize", "sol_memsize", "ipm_arg_strsize",
              "ipm_arg_memsize", "ipm_ws_strsize", "ipm_ws_memsize"):
        getattr(L, "d_ocp_qp_" + f).restype = ctypes.c_size_t        # hpipm_size_t
    L.d_ocp_qp_dim_memsize.argtypes = [c_int]
    L.d_ocp_qp_memsize.argtypes = [c_void_p]
    L.d_ocp_qp_sol_memsize.argtypes = [c_void_p]
    L.d_ocp_qp_ipm_arg_memsize.argtypes = [c_void_p]
    L.d_ocp_qp_ipm_ws_memsize.argtypes = [c_void_p, c_void_p]
    for n in ("A", "B", "b", "Q", "S", "R", "q", "r", "lbx", "ubx", "lbu", "ubu", "C", "D", "lg", "ug",
              "lbu_mask", "ubu_mask", "lg_mask", "ug_mask"):
        getattr(L, "d_ocp_qp_set_" + n).argtypes = [c_int, POINTER(c_double), c_void_p]
    for n in ("idxbx", "idxbu"):
        getattr(L, "d_ocp_qp_set_" + n).argtypes = [c_int, POINTER(c_int), c_void_p]
    for n in ("nx", "nu", "nbx", "nbu", "ng"):
        getattr(L, "d_ocp_qp_dim_set_" + n).argtypes = [c_int, c_int, c_void_p]
    L.d_ocp_qp_sol_get_x.argtypes = L.d_ocp_qp_sol_get_u.argtypes = [c_int, c_void_p, POINTER(c_double)]
    L.d_ocp_qp_sol_get_lam_lbu.argtypes = [c_int, c_void_p, POINTER(c_double)]
    _LIB = L
    return L


def _buf(n):
    b = ctypes.create_string_buffer(int(n))
    return b, ctypes.cast(b, c_void_p)


def _p(a):
    return a.ctypes.data_as(POINTER(c_double))


class OcpQP:
    """One fixed-structure OCP QP: stage 0 without state (x_0 eliminated by the caller), stages 1..N with nx states, nu inputs
    at stages 0..N-1, input bounds on idxbu at every stage < N, state bounds on idxbx at stages 1..N-1, ng general constraints
    lg <= D v_k (+ C x_k) <= ug at stages 0..N-1. Data are set with the per-stage setters (column-major); one-sided / inactive
    bounds by the masks (lbu_mask, ubu_mask, lg_mask, ug_mask: 1 = enforced, 0 = disregarded; HPIPM's d_mask). Two IPM
    argument sets (modes) share the QP and the solution."""

    def __init__(self, N, nx, nu, idxbu, idxbx, modes=("balance", "robust"), iter_max=100, mu0=10.0, tol=1e-8, ng=0):
        L = lib()
        self.L, self.N, self.nx, self.nu = L, N, nx, nu
        self.keep = []
        s, self.dim = _buf(L.d_ocp_qp_dim_strsize())
        m, mp = _buf(L.d_ocp_qp_dim_memsize(N))
        self.keep += [s, m]
        L.d_ocp_qp_dim_create(c_int(N), self.dim, mp)
        L.d_ocp_qp_dim_set_nx(0, 0, self.dim)
        for k in range(1, N + 1):
            L.d_ocp_qp_dim_set_nx(k, nx, self.dim)
        for k in range(N):
            L.d_ocp_qp_dim_set_nu(k, nu, self.dim)
            L.d_ocp_qp_dim_set_nbu(k, len(idxbu), self.dim)
            if ng:
                L.d_ocp_qp_dim_set_ng(k, ng, self.dim)
        for k in range(1, N):
            L.d_ocp_qp_dim_set_nbx(k, len(idxbx), self.dim)
        s, self.qp = _buf(L.d_ocp_qp_strsize())
        m, mp = _buf(L.d_ocp_qp_memsize(self.dim))
        self.keep += [s, m]
        L.d_ocp_qp_create(self.dim, self.qp, mp)
        s, self.sol = _buf(L.d_ocp_qp_sol_strsize())
        m, mp = _buf(L.d_ocp_qp_sol_memsize(self.dim))
        self.keep += [s, m]
        L.d_ocp_qp_sol_create(self.dim, self.sol, mp)
        ibu = np.ascontiguousarray(idxbu, dtype=np.int32)
        ibx = np.ascontiguousarray(idxbx, dtype=np.int32)
        self.keep += [ibu, ibx]
        for k in range(N):
            L.d_ocp_qp_set_idxbu(k, ibu.ctypes.data_as(POINTER(c_int)), self.qp)
        for k in range(1, N):
            L.d_ocp_qp_set_idxbx(k, ibx.ctypes.data_as(POINTER(c_int)), self.qp)
        self.ng = ng
        if ng:                                        # C = 0 (constraints on the inputs only), all disregarded until set
            for k in range(N):
                if k > 0:
                    self.set("C", k, np.zeros((ng, nx)))
                self.set("D", k, np.zeros((ng, nu)))
                self.set("lg", k, np.zeros(ng))
                self.set("ug", k, np.zeros(ng))
                self.set("lg_mask", k, np.zeros(ng))
                self.set("ug_mask", k, np.zeros(ng))
        self.args, self.ws = {}, {}
        for md in modes:
            s, arg = _buf(L.d_ocp_qp_ipm_arg_strsize())
            m, mp = _buf(L.d_ocp_qp_ipm_arg_memsize(self.dim))
            self.keep += [s, m]
            L.d_ocp_qp_ipm_arg_create(self.dim, arg, mp)
            L.d_ocp_qp_ipm_arg_set_default(c_int(MODES[md]), arg)
            it = c_int(iter_max)
            L.d_ocp_qp_ipm_arg_set_iter_max(byref(it), arg)
            for f, v in (("mu0", mu0), ("tol_stat", tol), ("tol_eq", tol), ("tol_ineq", tol), ("tol_comp", tol)):
                dv = c_double(v)
                getattr(L, "d_ocp_qp_ipm_arg_set_" + f)(byref(dv), arg)
            s, ws = _buf(L.d_ocp_qp_ipm_ws_strsize())
            m, mp = _buf(L.d_ocp_qp_ipm_ws_memsize(self.dim, arg))
            self.keep += [s, m]
            L.d_ocp_qp_ipm_ws_create(self.dim, arg, ws, mp)
            self.args[md], self.ws[md] = arg, ws
        self._xb = np.zeros(nx)
        self._ub = np.zeros(nu)
        self.nbu = len(idxbu)
        self._lb = np.zeros(max(self.nbu, 1))

    def set(self, name, k, a):
        """name in A B b Q S R q r lbx ubx lbu ubu C D lg ug lbu_mask ubu_mask lg_mask ug_mask; a: numpy array (matrices
        passed column-major)."""
        a = np.asfortranarray(a, dtype=np.float64)
        getattr(self.L, "d_ocp_qp_set_" + name)(k, _p(a), self.qp)

    def set_tol_stat(self, v):
        """stationarity tolerance of every mode's argument set (per QP; the other tolerances stay as constructed)"""
        dv = c_double(v)
        for arg in self.args.values():
            self.L.d_ocp_qp_ipm_arg_set_tol_stat(byref(dv), arg)

    def solve(self, mode):
        L = self.L
        L.d_ocp_qp_ipm_solve(self.qp, self.sol, self.args[mode], self.ws[mode])
        st, it = c_int(0), c_int(0)
        L.d_ocp_qp_ipm_get_status(self.ws[mode], byref(st))
        L.d_ocp_qp_ipm_get_iter(self.ws[mode], byref(it))
        return st.value, it.value

    def solution(self):
        """X (N, nx) for stages 1..N, V (N, nu) for stages 0..N-1"""
        X = np.empty((self.N, self.nx))
        V = np.empty((self.N, self.nu))
        for k in range(self.N):
            self.L.d_ocp_qp_sol_get_u(k, self.sol, _p(self._ub))
            V[k] = self._ub
            self.L.d_ocp_qp_sol_get_x(k + 1, self.sol, _p(self._xb))
            X[k] = self._xb
        return X, V

    def lam_lbu(self):
        """(N, nbu) multipliers of the input lower bounds (stages 0..N-1); 0 for disregarded (masked) bounds."""
        M = np.empty((self.N, self.nbu))
        for k in range(self.N):
            self.L.d_ocp_qp_sol_get_lam_lbu(k, self.sol, _p(self._lb))
            M[k] = self._lb[:self.nbu]
        return M
