"""Required process environment for S1 / H1 runs, replays and analysis (user 2026-12-10). No numpy import here.

OPENBLAS_CORETYPE=Haswell: the same OpenBLAS kernels on every CPU (Euler AMD nodes otherwise pick AVX-512 kernels and
the planner's numbers differ from the workstation). *_NUM_THREADS=1: one BLAS / OpenMP thread per process (determinism,
and the shared robot workstation: an uncapped replay ran at 566 % CPU on 12-10). All must be set BEFORE Python starts
(numpy reads them at import): launchers set them (euler/run_batch.sh, run_local.py, run_impedance_test.sh) or
`source scripts/s1_env.sh`.
"""
import os
import sys

REQUIRED = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def problems():
    return [f"{k}={os.environ.get(k)!r} (need {v!r})" for k, v in REQUIRED.items() if os.environ.get(k) != v]


def record():
    """the values for run_config.json."""
    return {k: os.environ.get(k) for k in REQUIRED}


def require(who="this run"):
    """exit with a message if the environment is not as REQUIRED (call at startup, before heavy work)."""
    bad = problems()
    if bad:
        print(f"{who}: FAIL environment: {'; '.join(bad)}. Set them before Python starts "
              "(source scripts/s1_env.sh, or use the launchers).", file=sys.stderr, flush=True)
        sys.exit(2)
