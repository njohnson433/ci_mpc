#!/usr/bin/env python3
"""Reproducible pin-pile scenes for the S1 / H1 evaluation (2026-12-09).

Generator matching the hardware starts: a random pile of 4-8 pins (user's range; the 74 fused wrist scans of real
starts have 5-10). Parameters are the statistics of those scans (c3plus_batch.declutter_scene seeds 0-21 and 100-151):
  pile centroid   N((0.444, -0.005), (0.023, 0.051)) m, clipped to the scans' range
  pin placement   one pin at a time next to a random earlier pin, random direction and yaw, pushed in until its footprint
                  gap to the nearest pin equals a draw from N(13.5, 5.3) mm clipped to [4, 25]: later pins close earlier gaps, so the draw mean sits above the scans' median (scans: p10 5.1, p50 11.1,
                  p90 18.8 mm; never touching)
  accepted if     every pin lies in the declutter region (0.30-0.70, +-0.30 m), the pile radius is <= 90 mm (scans:
                  max 85) and NOT every pin is graspable by the planner's 2-D rule (nothing to do otherwise)
Scene i is generated from numpy seed SEED0 + i only, so any scene can be rebuilt alone.

    scenes.py build [--n 400]     -> scripts/h1/scenes/generated.json (+ stats), tuning.json, test_pool.json
    scenes.py stats               generated vs real scans
Batch seed of a generated scene: 1000 + i (c3plus_batch.declutter_scene).
"""
import os as _os  # noqa: E402  (environment check before numpy is imported)
import sys as _sys  # noqa: E402
if __name__ == "__main__":
    _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", "ci_mpc_planner"))
    from ci_mpc_planner import run_env as _run_env
    _run_env.require(_os.path.basename(__file__))
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
from ci_mpc_planner import declutter as DC  # noqa: E402
from ci_mpc_planner import episode_rules as ER  # noqa: E402

OUT = os.path.join(HERE, "scenes")
SEED0 = 2026120900
PARAMS = dict(n_pins=(4, 8), centroid_mean=(0.444, -0.005), centroid_std=(0.023, 0.051),
              centroid_lo=(0.403, -0.141), centroid_hi=(0.551, 0.270), gap_mean_mm=13.5, gap_std_mm=5.3,
              gap_clip_mm=(4.0, 25.0), region=(0.30, 0.70, -0.30, 0.30), max_radius=0.090, grasp_margin=0.012,
              seed0=SEED0, batch_seed_offset=1000)
N_TUNE_NEW = 40                    # + the 22 existing scenes (batch seeds 0-21) = 62 tuning scenes


def _gap(P, cand):
    return min(ER.body_distance("pin", cand, "pin", q) for q in P)


def generate(i: int):
    """scene i: (n, 3) poses x, y, yaw, or raises after 200 rejected piles (does not happen with PARAMS)."""
    rng = np.random.default_rng(SEED0 + i)
    p = PARAMS
    for _ in range(200):
        n = int(rng.integers(p["n_pins"][0], p["n_pins"][1] + 1))
        P = [np.array([0.0, 0.0, rng.uniform(-math.pi, math.pi)])]
        while len(P) < n:
            base = P[int(rng.integers(len(P)))]
            g = 1e-3 * float(np.clip(rng.normal(p["gap_mean_mm"], p["gap_std_mm"]), *p["gap_clip_mm"]))
            th, yaw = rng.uniform(-math.pi, math.pi), rng.uniform(-math.pi, math.pi)
            u = np.array([math.cos(th), math.sin(th)])
            lo, hi = 0.0, 0.15                       # distance from the base pin along u: gap is monotone far out
            for _b in range(40):
                mid = 0.5 * (lo + hi)
                if _gap(P, np.r_[base[:2] + mid * u, yaw]) >= g:
                    hi = mid
                else:
                    lo = mid
            c = np.r_[base[:2] + hi * u, yaw]
            if abs(_gap(P, c) - g) < 5e-4:           # not monotone here (slid past another pin): draw again
                P.append(c)
        P = np.array(P)
        cen = np.clip(rng.normal(p["centroid_mean"], p["centroid_std"]), p["centroid_lo"], p["centroid_hi"])
        P[:, :2] += cen - P[:, :2].mean(0)
        r = np.linalg.norm(P[:, :2] - P[:, :2].mean(0), axis=1).max()
        x0, x1, y0, y1 = p["region"]
        if r > p["max_radius"] or P[:, 0].min() < x0 + 0.02 or P[:, 0].max() > x1 - 0.02 or P[:, 1].min() < y0 + 0.02 \
                or P[:, 1].max() > y1 - 0.02:
            continue
        if all(DC.graspable(list(P), DC.Gripper(margin=p["grasp_margin"]))):
            continue
        return P
    raise RuntimeError(f"scene {i}: no valid pile")


def describe(scenes):
    n = np.array([len(P) for P in scenes])
    cen = np.array([np.asarray(P)[:, :2].mean(0) for P in scenes])
    rad = np.concatenate([np.linalg.norm(np.asarray(P)[:, :2] - np.asarray(P)[:, :2].mean(0), axis=1) for P in scenes])
    nn = 1e3 * np.array([ER.nearest_neighbour(k, ["pin"] * len(P), np.asarray(P)) for P in scenes for k in range(len(P))])
    gr = [float(np.mean(DC.graspable(list(np.asarray(P)), DC.Gripper(margin=PARAMS["grasp_margin"])))) for P in scenes]
    return dict(n_scenes=len(scenes), n_pins_hist={int(k): int(v) for k, v in zip(*np.unique(n, return_counts=True))},
                centroid_mean=cen.mean(0).round(4).tolist(), centroid_std=cen.std(0).round(4).tolist(),
                radius_p50_mm=round(1e3 * float(np.median(rad)), 1), radius_max_mm=round(1e3 * float(rad.max()), 1),
                nn_gap_mm_p10_p50_p90=[round(float(v), 1) for v in np.percentile(nn, [10, 50, 90])],
                planner_graspable_share_start=round(float(np.mean(gr)), 3))


def real_scenes():
    sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
    import c3plus_batch as B
    out = []
    for s in list(range(22)) + list(range(100, 152)):
        env = B.declutter_scene(s)[1]
        P = [[float(v) for v in env["PUSH_XY"].split(",")] + [math.radians(float(env["PUSH_YAW"]))]]
        for c in env["PUSH_CLUTTER"].split(";"):
            x, y, yw = c.split(":")[1].split(",")
            P.append([float(x), float(y), math.radians(float(yw))])
        out.append(P)
    return out


def load(i: int):
    """poses of generated scene i from the saved file (the batch reads this, never regenerates)."""
    return json.load(open(os.path.join(OUT, "generated.json")))["scenes"][str(i)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "stats"])
    ap.add_argument("--n", type=int, default=400)
    a = ap.parse_args()
    if a.cmd == "build":
        f = os.path.join(OUT, "generated.json")
        assert not os.path.exists(f), f"{f} exists: scene files are fixed once written (delete by hand to rebuild)"
        os.makedirs(OUT, exist_ok=True)
        sc = {str(i): np.round(generate(i), 5).tolist() for i in range(a.n)}
        json.dump(dict(params=PARAMS, stats=describe(list(sc.values())), scenes=sc), open(f, "w"), indent=0)
        off = PARAMS["batch_seed_offset"]
        json.dump(dict(note="tuning set: the 22 existing S1 scenes (batch seeds 0-21) + generated scenes 0-39; used ONLY to "
                            "select the best fixed s and the best c_eta",
                       batch_seeds=list(range(22)) + [off + i for i in range(N_TUNE_NEW)]),
                  open(os.path.join(OUT, "tuning.json"), "w"), indent=1)
        json.dump(dict(note="test pool: generated scenes 40.., disjoint from tuning; the test stage takes the first N "
                            "(N from the power calculation)",
                       batch_seeds=[off + i for i in range(N_TUNE_NEW, a.n)]),
                  open(os.path.join(OUT, "test_pool.json"), "w"), indent=1)
        print("wrote", f, json.dumps(describe(list(sc.values()))))
    else:
        g = json.load(open(os.path.join(OUT, "generated.json")))
        print("generated:", json.dumps(g["stats"]))
        print("real     :", json.dumps(describe(real_scenes())))


if __name__ == "__main__":
    main()
