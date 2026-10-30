#!/usr/bin/env python3
"""Pass / fail checks of the LCS sandbox (docs/lcs_sandbox_plan.md section 6).

    ~/ci_mpc_viz_venv/bin/python scripts/test_lcs_toy.py
"""
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ci_mpc_planner"))
from ci_mpc_planner.lcs_toy import (Params, Plant, Push1D, Sandbox, build_lcs, lcp_residual,  # noqa: E402
                                    lemke)

RESULTS = []


def check(name, ok, detail):
    RESULTS.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check1_lcs_equals_plant(model, rng):
    """One step: the model LCS (model = plant params) gives the plant's x+ to 1e-6, with the plant's lam and with
    its own Lemke solution."""
    p = Params()
    plant = Plant(model, p)
    err_x, err_lemke = 0.0, 0.0
    for _ in range(200):
        gap = rng.uniform(-0.002, 0.01)
        x = np.array([rng.uniform(-0.05, 0.05), 0.0, rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)])
        x[1] = x[0] - p.w / 2 - gap
        u = rng.uniform(-5, 5, size=1)
        xp, lam, ok = plant.step(x, u)
        L = build_lcs(model, x, p)
        err_x = max(err_x, np.abs(L.A @ x + L.B @ u + L.D @ lam + L.d - xp).max())
        qv = L.E @ x + L.H @ u + L.c
        lam2, ok2 = lemke(L.F, qv)
        assert ok2 and lcp_residual(L.F, qv, lam2) < 1e-8
        err_lemke = max(err_lemke, np.abs(L.A @ x + L.B @ u + L.D @ lam2 + L.d - xp).max())
    check("1 LCS = plant, one step", max(err_x, err_lemke) < 1e-6,
          f"max |x+ err| with plant lam {err_x:.1e}, with LCS Lemke {err_lemke:.1e} (200 random states)")


def check1b_fallback(model, rng):
    """The Anitescu fallback gives the Lemke x+ (exact here: frictionless finger, box friction on the table)."""
    p = Params()
    plant = Plant(model, p)
    err = 0.0
    for _ in range(100):
        x = np.array([0.0, -p.w / 2 - rng.uniform(-0.001, 0.005), rng.uniform(-0.3, 0.3), rng.uniform(-0.5, 0.5)])
        u = rng.uniform(-5, 5, size=1)
        xa, _, _ = plant.step(x, u)
        q, v = x[:2], x[2:]
        M = model.mass(p)
        Minv = np.linalg.inv(M)
        f0, Bd, Bq = model.forces(p)
        vstar = v + p.dt * Minv @ (f0 - Bd @ v + Bq @ u)
        cts = model.contacts(q, p)
        from ci_mpc_planner.lcs_toy import lam_layout
        lay = lam_layout(cts)
        pimp = plant._anitescu(cts, lay, Minv, vstar, p.dt)
        G = np.zeros((2, len(lay)))
        for j, (i, kind) in enumerate(lay):
            G[:, j] = {"n": cts[i].Jn, "t+": cts[i].Jt, "t-": -cts[i].Jt if cts[i].Jt is not None else None,
                       "gam": np.zeros(2)}[kind]
        vp = vstar + Minv @ G @ pimp
        err = max(err, np.abs(np.concatenate([q + p.dt * vp, vp]) - xa).max())
    check("1b Anitescu fallback = Lemke (1D)", err < 1e-6, f"max |x+ err| {err:.1e}")


def check2_coulomb(model):
    """Finger in contact, input force ramped slowly: the cube starts to slide when the push force passes mu m g."""
    res = []
    for mu, m in ((0.4, 0.2), (0.2, 0.5), (0.8, 0.1)):
        p = replace(Params(), mu_table=mu, m_cube=m, dt=0.01)
        plant = Plant(model, p)
        x = np.array([0.0, -p.w / 2, 0.0, 0.0])
        f_onset = None
        for k in range(4000):
            u = np.array([0.1 * k * p.dt])  # 0.1 N/s
            x, lam, _ = plant.step(x, u)
            if x[2] > 1e-6:
                f_onset = lam[0]
                break
        ref = mu * m * p.g
        res.append((mu, m, f_onset, ref, abs(f_onset - ref) / ref if f_onset is not None else np.inf))
    worst = max(r[4] for r in res)
    check("2 Coulomb slide onset", worst < 0.02,
          "; ".join(f"mu {r[0]} m {r[1]}: onset {r[2]:.4f} N vs mu m g {r[3]:.4f} ({100 * r[4]:.2f} %)" for r in res))


def check5_controller():
    sb = Sandbox("1D")
    s = sb.run(3.0)
    check("5 C3 pushes 100 mm to the goal", abs(s["x_err_mm"]) < 2.0,
          f"final error {s['x_err_mm']:+.2f} mm, max x_c {s['x_c_max_mm']:.1f} mm, solve {s['solve_ms_med']:.1f} ms "
          f"median, modes {s['modes']} (|theta| < 2 deg: n/a in 1D)")


def main():
    rng = np.random.default_rng(0)
    model = Push1D()
    check1_lcs_equals_plant(model, rng)
    check1b_fallback(model, rng)
    check2_coulomb(model)
    print("[PENDING] 3 tipping threshold: needs the 2D model (z, theta, table corners)")
    print("[PENDING] 4 finger slip: needs the 2D model (tangential direction at the face)")
    check5_controller()
    print(f"{sum(RESULTS)}/{len(RESULTS)} passed")
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
