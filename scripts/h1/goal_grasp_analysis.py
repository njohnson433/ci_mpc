#!/usr/bin/env python3
"""Why are ~1/3 of the planner's goals not hand-graspable even when reached exactly? (user 2026-12-10, item 4; analysis
only, plan_push unchanged.)

Offline, no sim: per object, on its H1 start scenes (pin: the 62 tuning scenes; others: declutter layouts 0-19), the
planner's goal setter (s1_planner.PlanPushGoalSetter = declutter.plan_push with the H1 configs' settings: margin 12 mm,
region 0.30-0.70 x +-0.30, select score, max 8 goals, the object's reach map) is run under PERFECT execution: the target
is placed exactly at each goal, then the next goal is asked for. At every goal the 3-D hand check (grasp_check, fixed
grasp area of config/grasp_areas.yaml, open hand at each allowed yaw) runs against the other objects where they are,
per HAND PART (palm, finger bodies, rubber tips) and per other object, so a failure is attributed to what blocks it.
The 2-D rule's own verdict at the goal (declutter.graspable, the rule plan_push optimises) is logged next to it.

    ~/IsaacLab/.venv/bin/python scripts/h1/goal_grasp_analysis.py [--objects pin nut_m8 ...] [--out DIR]
"""
import argparse
import collections
import json
import math
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "ci_mpc_planner"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "isaac"))
from ci_mpc_planner import declutter as DC  # noqa: E402
from ci_mpc_planner import franka_hand as FH  # noqa: E402
from ci_mpc_planner import grasp_check as GC  # noqa: E402
from ci_mpc_planner import h1_coarse as H1C  # noqa: E402
from ci_mpc_planner.episode_rules import grasp_areas, object_name  # noqa: E402

REGION = (0.30, 0.70, -0.30, 0.30)
MAX_GOALS = 8


def scenes(obj):
    if obj == "pin":
        import c3plus_batch as B
        out = []
        for s in H1C.pin_scenes():
            env = B.declutter_scene(s)[1]
            P = [[float(v) for v in env["PUSH_XY"].split(",")] + [math.radians(float(env["PUSH_YAW"]))]]
            for c in env["PUSH_CLUTTER"].split(";"):
                xyz = c.split(":")[1].split(",")
                P.append([float(xyz[0]), float(xyz[1]), math.radians(float(xyz[2]))])
            out.append((s, P))
        return out
    L = json.load(open(os.path.join(ROOT, "scripts", "isaac", "object_set_layouts.json")))[obj]["declutter"]
    return [(s, [list(p) for p in L[s]["poses"]]) for s in range(H1C.N_LAYOUTS)]


def part_check(kind, pose, others, cfg):
    """per allowed yaw: min distance per (hand part, other object id) and the table clearance [mm]."""
    L = GC._lib()
    name = object_name(kind)
    area = cfg["objects"][name]
    hand = GC.hand_shapes(1e-3 * cfg["hand"]["opening_mm"])
    c, s = math.cos(pose[2]), math.sin(pose[2])
    gx, gy = (1e-3 * v for v in area["grasp_xy_mm"])
    wx, wy = pose[0] + c * gx - s * gy, pose[1] + s * gx + c * gy
    obst = []
    for j, (k2, p2) in enumerate(others):
        n2 = object_name(k2)
        To = GC._pose_T(p2, -min(float(v[:, 2].min()) for _, v in GC.object_pieces(n2)))
        for shp, _ in GC.object_pieces(n2):
            obst.append((j, shp, GC._tf(To)))
    out = []
    for yd in area["closing_yaws_deg"]:
        Th = FH.pose(wx, wy, 1e-3 * area["z_tip_mm"], pose[2] + math.radians(yd))
        d, zmin = {}, math.inf
        for nm, shp, Tp, V in hand:
            Tw = Th @ Tp
            W = V @ Tw[:3, :3].T + Tw[:3, 3]
            zmin = min(zmin, float(W[:, 2].min()))
            tw = GC._tf(Tw)
            for j, oshp, to in obst:
                q = float(L.distance(shp, tw, oshp, to, L.DistanceRequest(), L.DistanceResult()))
                key = (nm, j)
                d[key] = min(d.get(key, math.inf), q)
        out.append(dict(yaw_deg=yd, dist_mm={f"{k[0]}|{k[1]}": 1e3 * v for k, v in d.items()}, table_mm=1e3 * zmin))
    return out


def part_class(nm):
    return "palm" if nm == "palm" else ("tip" if nm.endswith("tip") else "finger")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", nargs="*", default=["pin", "nut_m8", "cube_wood", "pa_T", "ycb_wrench"])
    ap.add_argument("--out", default=os.path.expanduser("~/ci_mpc_runs/h1_s1/goal_grasp_analysis"))
    ap.add_argument("--open-hand-2d", action="store_true", help="WHAT-IF (analysis only, plan_push code unchanged): the "
                    "2-D rule's fingers where the open 3-D hand puts its pads (Gripper.gap = max_open / 2 - the grasp's "
                    "half width, per object; slide kept) and margin --margin")
    ap.add_argument("--margin", type=float, default=0.012)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from ci_mpc_planner.s1_planner import PlanPushGoalSetter
    cfg = grasp_areas()
    rows = []
    for obj in a.objects:
        kind = "pin" if obj == "pin" else "os_" + obj
        DC.set_shape_object(kind)
        for sc, P in scenes(obj):
            gs = PlanPushGoalSetter(margin=a.margin, region=REGION, select="score", tool_r=0.003184, max_pushes=MAX_GOALS,
                                    reach_map=H1C.reach_map(obj))
            if a.open_hand_2d:
                hw = (DC.SHAPE["grasps"][0][3] if DC.SHAPE is not None and DC.SHAPE["grasps"] else DC.HEAD_H[1])
                gs.g.gap = gs.g.max_open / 2 - hw          # finger inner face at the open hand's pad (40 mm)
            P = [np.asarray(p, float) for p in P]
            for gi in range(MAX_GOALS):
                st = types.SimpleNamespace(poses=[p.copy() for p in P], pos=np.array([np.r_[p[:2], 0.21] for p in P]))
                g = gs.next_goal(st)
                if g is None:
                    break
                k, goal = g
                Q = [p.copy() for p in P]
                Q[k] = np.asarray(goal, float)
                ids = [j for j in range(len(Q)) if j != k]
                pc = part_check(kind, Q[k], [(kind, Q[j]) for j in ids], cfg)
                ok2d = bool(DC.graspable(Q, gs.g)[k])
                cand = []
                for cy in pc:
                    hits = {kk: v for kk, v in cy["dist_mm"].items() if v <= 0}
                    worst = min(cy["dist_mm"].items(), key=lambda kv: kv[1]) if cy["dist_mm"] else (None, math.inf)
                    cand.append(dict(yaw=cy["yaw_deg"], free=not hits and cy["table_mm"] >= 0, table_mm=cy["table_mm"],
                                     hits=sorted({(part_class(h.split("|")[0]), ids[int(h.split("|")[1])]) for h in hits}),
                                     worst_part=None if worst[0] is None else worst[0].split("|")[0],
                                     worst_obj=None if worst[0] is None else ids[int(worst[0].split("|")[1])],
                                     worst_mm=worst[1]))
                free = any(c["free"] for c in cand)
                # 2-D footprint gap from the target at its goal to each blocker
                blockers = sorted({o for c in cand for _, o in c["hits"]})
                gaps = {o: 1e3 * float(DC.poly_dist_matrix(DC._pin_quads([Q[k]]), DC._pin_quads([Q[o]])).min())
                        for o in blockers}
                rows.append(dict(object=obj, scene=int(sc), goal_i=gi, target=int(k), n_obj=len(Q), graspable3d=free,
                                 graspable2d=ok2d, cands=cand, blockers=blockers,
                                 blocker_gap2d_mm={str(o): float(v) for o, v in gaps.items()},
                                 table_block=any(c["table_mm"] < 0 for c in cand)))
                P = Q
        DC.set_shape(None)
        R = [r for r in rows if r["object"] == obj]
        print(f"{obj}: {len(R)} goals, 3-D graspable {sum(r['graspable3d'] for r in R)}/{len(R)}", flush=True)
    json.dump(rows, open(os.path.join(a.out, "goals.json"), "w"), indent=0, default=float)
    # summary per object
    summ = {}
    for obj in a.objects:
        R = [r for r in rows if r["object"] == obj]
        bad = [r for r in R if not r["graspable3d"]]
        parts = collections.Counter()
        for r in bad:
            ps = {p for c in r["cands"] for p, _ in c["hits"]}
            parts["+".join(sorted(ps)) if ps else ("table" if r["table_block"] else "none")] += 1
        nblk = collections.Counter(len(r["blockers"]) for r in bad)
        g2 = [min(r["blocker_gap2d_mm"].values()) for r in bad if r["blocker_gap2d_mm"]]
        summ[obj] = dict(goals=len(R), ungraspable=len(bad), share=len(bad) / max(1, len(R)),
                         agree_2d_says_graspable=sum(r["graspable2d"] for r in bad),
                         blocking_parts=dict(parts), n_blockers=dict(nblk), table=sum(r["table_block"] for r in bad),
                         blocker_gap2d_mm_p10_p50_p90=[float(np.percentile(g2, q)) for q in (10, 50, 90)] if g2 else None,
                         first_goal_ungraspable=sum(1 for r in bad if r["goal_i"] == 0))
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
