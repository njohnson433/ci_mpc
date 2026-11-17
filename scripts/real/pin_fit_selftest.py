#!/usr/bin/env python3
"""Synthetic check of ci_mpc_perception.pin_fit (wrist-Gemini fine pin poses): the 5 pins of zed_snap_1055 (detected
poses as truth), hand above the cluster with the tool tip --tip-h above the table, both wrist cameras ray-cast through
the calibrated hand-eye (stereo noise, mm quantisation); priors = truth + ZED-like error. Reports fine-pose errors."""
import argparse, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_perception"))
sys.path.insert(0, HERE)
from ci_mpc_perception import pin_fit as PF  # noqa: E402
import tool_tip_calib as ttc  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--pins", default=os.path.expanduser("~/ci_mpc_runs/real/pins/zed_snap_1055/pins.json"))
ap.add_argument("--tip-h", type=float, default=0.04, help="tool tip above the table [m]")
ap.add_argument("--tip-len", type=float, default=0.225, help="tool tip below the flange [m]")
ap.add_argument("--prior-mm", type=float, default=2.0)
ap.add_argument("--prior-deg", type=float, default=5.0)
ap.add_argument("--trials", type=int, default=5)
ap.add_argument("--table-z", type=float, default=0.0032)
a = ap.parse_args()
truth = [np.array(p) for p in json.load(open(a.pins))["poses"]]
cams = ttc.load_cams(ttc.HANDEYE)
K = (430.0, 430.0, 424.0, 265.0)
c0 = np.mean([p[:2] for p in truth], 0)
rng = np.random.default_rng(0)
errs = []
for tr in range(a.trials):
    yaw_h = rng.uniform(-math.pi, math.pi)                       # hand yaw varies the viewpoint
    c, s = math.cos(yaw_h), math.sin(yaw_h)
    T_bf = np.eye(4)
    T_bf[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1, -1, -1])
    T_bf[:3, 3] = [c0[0] + rng.normal(0, 0.01), c0[1] + rng.normal(0, 0.01), a.table_z + a.tip_h + a.tip_len]
    P = []
    for k, T in cams.items():
        T_bc = T_bf @ T
        z = PF.raycast_pins(T_bc, K, (848, 530), truth, a.table_z, rng=rng)
        P.append(ttc.backproject(z, K, T_bc, 2))
    P = np.concatenate(P)
    priors = [p + np.r_[rng.normal(0, a.prior_mm * 1e-3, 2), math.radians(a.prior_deg) * rng.standard_normal()] for p in truth]
    est, info = PF.fit(P, a.table_z, priors)
    for k, (e, t, pr, inf) in enumerate(zip(est, truth, priors, info)):
        dp = np.linalg.norm(e[:2] - t[:2]) * 1e3
        dy = math.degrees((e[2] - t[2] + math.pi) % (2 * math.pi) - math.pi)
        dp0 = np.linalg.norm(pr[:2] - t[:2]) * 1e3
        dy0 = math.degrees((pr[2] - t[2] + math.pi) % (2 * math.pi) - math.pi)
        errs.append((dp, abs(dy), dp0, abs(dy0), inf["refined"], inf["n"]))
    print(f"trial {tr} (hand yaw {math.degrees(yaw_h):4.0f}): " + ", ".join(
        f"pin{k} {errs[-5 + k][2]:.1f}->{errs[-5 + k][0]:.2f} mm {errs[-5 + k][3]:.1f}->{errs[-5 + k][1]:.2f} deg "
        f"(n {errs[-5 + k][5]}{'' if errs[-5 + k][4] else ', NOT refined'})" for k in range(len(truth))))
E = np.array(errs, float)
ref = E[:, 4] > 0
print(f"refined {ref.sum()}/{len(E)}; position err median {np.median(E[ref, 0]):.2f} mm, p95 {np.percentile(E[ref, 0], 95):.2f} "
      f"(prior median {np.median(E[:, 2]):.2f}); yaw err median {np.median(E[ref, 1]):.2f} deg, p95 "
      f"{np.percentile(E[ref, 1], 95):.2f} (prior {np.median(E[:, 3]):.2f})")
