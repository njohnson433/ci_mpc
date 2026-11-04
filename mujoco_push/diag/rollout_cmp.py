#!/usr/bin/env python3
"""Sample-cost rollout: our SamplingC3._rollout_cost vs dairlib CalcCost (cost_type 5, kSimImpedanceObjectCostOnly).

dairlib (systems/controllers/sampling_based_c3_controller.cc CalcCost + c3 core/traj_eval.cc
SimulatePDControlWithLCS): plan = GetFullSolution (x of the final QP, u / lam of the last projection) + x_N, held
for lcs_dt_resolution = 4 fine steps, u = Kp (p_plan - p) + Kd (v_plan - v) + u_plan, one LCP per fine step with
MobyLcpSolver::SolveLcpLemkeRegularized(min_exp -8), downsampled back to the N+1 coarse knots; cost = sum_k
(x_k - x_des)^T Q_k (x_k - x_des) with the EE position / velocity blocks of Q and all of R zeroed. The fine
("for cost") LCS uses resolve_contacts_to_lists[num_contacts_index_for_cost = 1] = [0, 2, 3, 0]: TWO
pusher-object contacts (the nearest pair per T bar) instead of the plan's one.

Variants, each on the same recorded problems (diag/c3ref.py record) and the same C3+ plan:
    ours      1 pusher contact,  our Lemke (c3plus.solve_lcp)
    drake     1 pusher contact,  Drake SolveLcpLemkeRegularized (diag/c3ref_cpp/lcpref.cc; set LCPREF_BIN)
    2ct       2 pusher contacts, our Lemke
    2ct+drake 2 pusher contacts, Drake Lemke   (= dairlib's formula)

    python diag/rollout_cmp.py runs/c3ref/pusht_s0.pkl [--object pusht --mass 1.0]
"""
from __future__ import annotations

import argparse
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from c3plus import C3Plus, solve_lcp  # noqa: E402
from lcs import IPE, IPO, IVE, LCSFactory, ObjectGeometry, PlannerParams  # noqa: E402
from scene import make_object  # noqa: E402

KP = np.array([100.0, 100.0, 50.0])
KD = np.array([0.5, 0.5, 0.5])
RES = 4


class PerPartLCSFactory(LCSFactory):
    """LCS with one pusher-object contact per object part (dairlib GetNClosestContactPairs over the T's two
    collision boxes, resolve_contacts_to = 2), plus the same ground contacts."""

    def contacts(self, x):
        out = super().contacts(x)
        ground = [c for c in out if c[4] == "ground"]
        from lcs import quat_to_mat
        q = x[3:7] / np.linalg.norm(x[3:7])
        R = quat_to_mat(q)
        ee = []
        for p in self.geom.obj.parts:
            fake = types.SimpleNamespace(obj=types.SimpleNamespace(parts=[p]))
            dist, pt, n = ObjectGeometry.nearest_to_sphere(fake, x[IPE], R, x[IPO])
            ee.append((dist - self.pp.ee_radius, pt, n, self.pp.mu_ee, "ee"))
        ee.sort(key=lambda c: c[0])
        return ee + ground


def drake_lcp_batch(problems):
    """problems: list of (M, q) -> list of z, via lcpref (Drake SolveLcpLemkeRegularized)."""
    with tempfile.TemporaryDirectory() as td:
        fi, fo = os.path.join(td, "in.bin"), os.path.join(td, "out.bin")
        b = bytearray(struct.pack("<i", len(problems)))
        for M, q in problems:
            b += struct.pack("<i", len(q)) + np.asarray(M, float).tobytes(order="F") + np.asarray(q, float).tobytes()
        with open(fi, "wb") as fh:
            fh.write(bytes(b))
        subprocess.run([os.environ["LCPREF_BIN"], fi, fo], check=True, capture_output=True, timeout=120)
        data = open(fo, "rb").read()
    out, p = [], 0
    for _, q in problems:
        ok = struct.unpack_from("<i", data, p)[0]
        p += 4
        z = np.frombuffer(data, float, len(q), p).copy()
        p += 8 * len(q)
        out.append(z if ok else np.full(len(q), np.nan))
    return out


def rollouts(items, fac, lcp):
    """Batched (step-synchronous) PD + feed-forward rollouts; items: list of (x0, plan, Q, xg)."""
    Ls = [fac.build(x0) for x0, *_ in items]
    xs = [plan["X_full"][0].copy() for _, plan, _, _ in items]
    N = len(items[0][1]["U_full"])
    knots = [[x.copy()] for x in xs]
    gaps = [[min(Ls[j].phi[:sum(1 for c in fac.contacts(items[j][0]) if c[4] == 'ee')])] for j in range(len(items))]
    for i in range(N):
        for _ in range(RES):
            us, probs = [], []
            for j, (_, plan, _, _) in enumerate(items):
                Xp, Up = plan["X_full"], plan["U_full"]
                u = KP * (Xp[i][IPE] - xs[j][IPE]) + KD * (Xp[i][IVE] - xs[j][IVE]) + Up[i]
                us.append(u)
                L = Ls[j]
                probs.append((L.F, L.E @ xs[j] + L.H @ us[j] + L.c))
            lams = drake_lcp_batch(probs) if lcp == "drake" else [solve_lcp(M, q) for M, q in probs]
            for j in range(len(items)):
                L = Ls[j]
                xs[j] = L.A @ xs[j] + L.B @ us[j] + L.D @ lams[j] + L.d
        for j in range(len(items)):
            knots[j].append(xs[j].copy())
    costs = []
    for j, (_, _, Q, xg) in enumerate(items):
        Qo = Q.copy()
        Qo[0:3, 0:3] = 0
        Qo[10:13, 10:13] = 0
        costs.append(sum(float((x - xg) @ Qo @ (x - xg)) for x in knots[j]))
    return np.array(costs), [np.array(k) for k in knots]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("calls")
    ap.add_argument("--object", default="pusht")
    ap.add_argument("--mass", type=float, default=1.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    calls = pickle.load(open(a.calls, "rb"))
    pp = PlannerParams(m_obj=a.mass, inertia=None, mu_ee=0.42, mu_ground=0.46, ee_radius=0.0195)
    geom = ObjectGeometry(make_object(a.object, a.mass), pp.n_ground)
    fac = LCSFactory(geom, pp)
    # sanity: our factory reproduces the recorded plan LCS
    dA = max(np.abs(fac.build(c["x"]).D - c["L"].D).max() for c in calls)
    print(f"recorded-LCS reproduction: max |D - D_rec| = {dA:.2e}")
    fpp = PlannerParams(**{**pp.__dict__, "dt": pp.dt / RES})
    fac1, fac2 = LCSFactory(geom, fpp), PerPartLCSFactory(geom, fpp)

    items, plan_travel = [], []
    for c in calls:
        plan = C3Plus(c["o"]).solve(c["L"], c["x"], c["Q"], c["R"], c["Q"], c["xg"])
        items.append((c["x"], plan, c["Q"], c["xg"]))
        plan_travel.append(np.linalg.norm(plan["X"][-1][IPO][:2] - plan["X"][0][IPO][:2]) * 1000)
    plan_travel = np.array(plan_travel)

    res = {}
    for name, f, lcp in (("ours", fac1, "py"), ("drake", fac1, "drake"), ("2ct", fac2, "py"),
                         ("2ct+drake", fac2, "drake")):
        if lcp == "drake" and "LCPREF_BIN" not in os.environ:
            continue
        costs, knots = rollouts(items, f, lcp)
        travel = np.array([np.linalg.norm(k[-1][IPO][:2] - k[0][IPO][:2]) * 1000 for k in knots])
        res[name] = dict(costs=costs, travel=travel, knots=knots)

    # cost if the object does not move at all (rollout = x0 held): the floor a "dead" plan gets
    static = []
    for x0, _, Q, xg in items:
        Qo = Q.copy()
        Qo[0:3, 0:3] = 0
        Qo[10:13, 10:13] = 0
        static.append((len(items[0][1]["U_full"]) + 1) * float((x0 - xg) @ Qo @ (x0 - xg)))
    static = np.array(static)

    c0 = res["ours"]["costs"]
    print(f"{len(items)} problems (mode c3/repos, crossed): plan object travel median {np.median(plan_travel):.1f} mm "
          f"max {plan_travel.max():.1f} mm")
    print(f"{'variant':10s} {'rel cost diff vs ours (median / max)':>36s} {'rollout obj travel mm (median / max)':>38s}"
          f" {'frac. with cost == static (<0.1%)':>34s}")
    for name, r in res.items():
        rel = np.abs(r["costs"] - c0) / np.maximum(np.abs(c0), 1e-9)
        dead = np.mean(np.abs(r["costs"] - static) / static < 1e-3)
        print(f"{name:10s} {np.median(rel):17.2e} / {rel.max():9.2e}   {np.median(r['travel']):17.2f} / "
              f"{r['travel'].max():8.2f}   {dead:20.2f}")
    if a.out:
        pickle.dump(dict(res=res, plan_travel=plan_travel, static=static,
                         meta=[(c["mode"], c["crossed"]) for c in calls]), open(a.out, "wb"))


if __name__ == "__main__":
    main()
