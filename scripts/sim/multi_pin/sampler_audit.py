#!/usr/bin/env python3
"""(src-pa 2026-12-02) Offline audit of C3+'s sample generation on logged robot states: where on the pin the sampler
PROPOSES pusher spots, and which rule rejects them.

For each logged planning state (pin pose, tip, scanned neighbours, goal) the R1844 sampler is rebuilt
(SamplingC3._sample_point, sampling "mesh_normal" = PA strategy 7: face by length, uniform point on it, out by
buffer_distance; R1844: sample_parts () = every face, sample_objects primary, sample_clearance 7.5 mm, obstacle discs of
every scanned pin with PA's clearance convention, workspace / radius limits, reach_min 0.15) and N proposals are drawn.
Each proposal is classified by
  region   "good" = the line from the spot toward the goal passes within 5 mm of the pin centre and spot -> centre vs goal
           cos > 0.7 (a push there moves the pin rather than turning it; cand_audit.py's definition); otherwise by the
           contact's position along the pin axis: middle third / outer third / end face
  verdict  accepted, or the FIRST failing rule in _acceptable's order: clearance to the pushed pin, clearance to the
           modelled neighbour, clearance disc of a scanned pin, workspace / radius, reach margin
    sampler_audit.py RUN_DIR [--push 1 2 4] [--stride 4] [--n 2000]
"""
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "real"))
import phantom_annotate as PA  # noqa: E402
from ci_mpc_planner.c3plus.lcs import IPE, IPO, IQ, NX, obstacle_discs, quat_to_mat, quat_yaw  # noqa: E402
from ci_mpc_planner.c3plus.objects import make_object  # noqa: E402

REASONS = ["accepted", "pushed pin clearance", "neighbour clearance", "scanned pin disc", "workspace", "reach"]


def classify(pw, o, g, pb_contact):
    d = o[:2] - pw[:2]
    ug = (g - o[:2]) / np.linalg.norm(g - o[:2])
    cosg = d @ ug / max(np.linalg.norm(d), 1e-9)
    off = abs(ug[0] * d[1] - ug[1] * d[0])
    if cosg > 0.7 and off < 0.005:
        return "good"
    along = abs(pb_contact[0])                       # body-frame x of the contact point (pin axis = body x)
    if along > 0.0190:
        return "end face"
    return "middle third" if along <= 0.0065 else ("middle-outer" if along <= 0.013 else "outer third")


def verdict(c, pw, x):
    cp = c.cp
    from ci_mpc_planner.c3plus.lcs import body_slices
    for b, g_ in enumerate([c.geom] + c.extras):
        sq, sp_, _, _ = body_slices(b)
        dist, _, _ = g_.nearest_to_sphere(pw, quat_to_mat(x[sq] / np.linalg.norm(x[sq])), x[sp_])
        if dist <= cp.sample_clearance:
            return REASONS[1] if b == 0 else REASONS[2]
    r_e = (c.pp.ee_radius + cp.obstacle_clearance) if cp.obstacle_clearance >= 0 else cp.sample_clearance
    if any(np.linalg.norm(pw[:2] - cc) <= r + r_e for cc, r in c.obstacles):
        return REASONS[3]
    rr = np.linalg.norm(pw[:2])
    if not (cp.ws_lo[0] <= pw[0] <= cp.ws_hi[0] and cp.ws_lo[1] <= pw[1] <= cp.ws_hi[1]
            and cp.radius_lim[0] <= rr <= cp.radius_lim[1]):
        return REASONS[4]
    if cp.reach_min > 0:
        from ci_mpc_planner.declutter import reach_margin
        if reach_margin(float(pw[0]), float(pw[1])) < cp.reach_min:
            return REASONS[5]
    return REASONS[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--push", type=int, nargs="*", default=[1, 2, 4])
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    T = {}                                  # region -> reason -> count
    states = 0
    good_acc_share = []
    for p in a.push:
        pd = os.path.join(a.run, f"push_{p}")
        D = [json.loads(l) for l in open(os.path.join(pd, "dash.jsonl"))]
        s = json.load(open(os.path.join(pd, "summary.json")))
        g = np.array([float(v) for v in s["args"]["goal"][0].split(",")][:2])
        oth = np.array(s.get("others") or [[9, 9, 0]], float)
        for d in [m["data"] for m in D if m["type"] == "plan" and m["data"].get("obj")][::a.stride]:
            o = np.array(d["obj"][0], float)
            e = np.array(d["ee"][0], float) if d.get("ee") else o[:2]
            nb = oth[np.argmin(np.linalg.norm(oth[:, :2] - o[:2], axis=1))]
            c, geo = PA.make(3)
            c.cp.sample_objects, c.cp.reach_min = "primary", 0.15
            c.cp.policy_s = (1.26, 0.0, 0.0)
            x = np.zeros(NX + 13)
            x[IQ] = quat_yaw(o[2])
            x[IPO] = [o[0], o[1], geo.h]
            x[IPE] = [e[0], e[1], 0.008]
            x[NX:NX + 4] = quat_yaw(nb[2])
            x[NX + 4:NX + 7] = [nb[0], nb[1], geo.h]
            c.set_extras([geo])
            c.set_obstacles([dd for q in oth for dd in obstacle_discs(make_object("pin"), q[0], q[1], q[2], r_min=0.004)])
            c.reset_goal(g, 0.0)
            R = quat_to_mat(x[IQ])
            p_o = x[IPO]
            n_good_acc = n_acc = 0
            for _ in range(a.n):
                f = c.faces[rng.choice(len(c.faces), p=c.face_w)]
                if f[0] == "plane":
                    _, cc, nn, half, _ = f
                    t = np.cross([0, 0, 1.0], nn)
                    pb = cc + t * rng.uniform(-half, half)
                else:
                    _, cc, rad, _, _ = f
                    th = rng.uniform(0, 2 * np.pi)
                    nn = np.array([np.cos(th), np.sin(th), 0.0])
                    pb = cc + rad * nn
                pw = p_o + R @ pb + c.cp.buffer_distance * (R @ nn)
                pw[2] = c.cp.z_push
                reg = classify(pw, o, g, pb)
                v = verdict(c, pw, x)
                T.setdefault(reg, {}).setdefault(v, 0)
                T[reg][v] += 1
                if v == "accepted":
                    n_acc += 1
                    n_good_acc += reg == "good"
            states += 1
            if n_acc:
                good_acc_share.append(n_good_acc / n_acc)
    tot = sum(sum(r.values()) for r in T.values())
    print(f"{a.run}: {states} logged states x {a.n} proposals = {tot}")
    print(f"{'region':14s} {'proposed':>9s} {'accepted':>9s}   rejected by (share of the region's proposals)")
    for reg in ("good", "middle third", "middle-outer", "outer third", "end face"):
        r = T.get(reg, {})
        n = sum(r.values())
        if not n:
            continue
        rej = ", ".join(f"{k} {100 * v / n:.0f} %" for k, v in sorted(r.items(), key=lambda kv: -kv[1]) if k != "accepted")
        print(f"{reg:14s} {100 * n / tot:8.0f}% {100 * r.get('accepted', 0) / n:8.0f}%   {rej}")
    acc = sum(r.get("accepted", 0) for r in T.values())
    ga = T.get("good", {}).get("accepted", 0)
    print(f"accepted samples that are 'good': {100 * ga / max(acc, 1):.1f} % overall; per state p50 {100 * np.median(good_acc_share):.1f} %, "
          f"p10 / p90 {100 * np.percentile(good_acc_share, 10):.1f} / {100 * np.percentile(good_acc_share, 90):.1f} %")
    q = np.array(good_acc_share)
    print(f"-> chance that >= 1 of the 4 new samples per cycle is good (per state, median): {100 * np.median(1 - (1 - q) ** 4):.0f} %")


if __name__ == "__main__":
    main()
