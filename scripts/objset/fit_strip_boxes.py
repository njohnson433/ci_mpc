#!/usr/bin/env python3
"""Axis-aligned boxes fitted to an object-set mesh's filled top-down footprint (user 2026-12-11, wrench: one model for
planner and physics, footprint IoU >= 0.95). Strip decomposition: the footprint raster (0.5 mm) is cut into x-columns,
each column into its y-runs; neighbouring columns whose runs agree within `tol` are merged into one slab, each run of a
slab becomes a box with the median run bounds. The smallest box count over tol reaching the target IoU wins; then a
coordinate refinement of each box edge (+-0.5 mm steps) maximises IoU at that count.

    ~/IsaacLab/.venv/bin/python scripts/objset/fit_strip_boxes.py ycb_wrench [--target 0.95] [--out boxes.json]
Prints the boxes as object_set _box(cx, cy, hx, hy, hz) entries and the IoU against the mesh footprint. Writes nothing
into the object definitions.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "ci_mpc_planner"))
sys.path.insert(0, HERE)
from ci_mpc_planner.c3plus import object_set as OS  # noqa: E402
from build_object_set import raster  # noqa: E402

RES = 0.0005


def runs(col):
    """[(i0, i1)] inclusive index runs of True in a boolean column."""
    out, i, n = [], 0, len(col)
    while i < n:
        if col[i]:
            j = i
            while j + 1 < n and col[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def slabs(g, tol, min_run=2):
    """[(x0, x1, [(ylo, yhi), ...])] index boxes: columns merged while the run count matches and bounds agree +-tol."""
    cols = [[r for r in runs(g[:, x]) if r[1] - r[0] + 1 >= min_run] for x in range(g.shape[1])]
    out, cur = [], None
    for x, R in enumerate(cols):
        if not R:
            if cur:
                out.append(cur)
                cur = None
            continue
        if cur and len(R) == len(cur[2]) and all(abs(a[0] - np.median(b[0])) <= tol and abs(a[1] - np.median(b[1])) <= tol
                                                  for a, b in zip(R, cur[2])):
            cur[1] = x
            for a, b in zip(R, cur[2]):
                b[0].append(a[0])
                b[1].append(a[1])
        else:
            if cur:
                out.append(cur)
            cur = [x, x, [([a[0]], [a[1]]) for a in R]]
    if cur:
        out.append(cur)
    boxes = []
    for x0, x1, R in out:
        for lo, hi in R:
            boxes.append([x0, x1, int(np.median(lo)), int(np.median(hi))])
    return boxes


def mask(shape, boxes):
    m = np.zeros(shape, bool)
    for x0, x1, y0, y1 in boxes:
        m[y0:y1 + 1, x0:x1 + 1] = True
    return m


def iou(g, boxes):
    m = mask(g.shape, boxes)
    return float((m & g).sum() / (m | g).sum())


def refine(g, boxes, rounds=6, steps=(-4, -1, 1, 4)):
    """coordinate ascent on every box edge (boxes may overlap)."""
    b = [list(x) for x in boxes]
    best = iou(g, b)
    for _ in range(rounds):
        improved = False
        for k in range(len(b)):
            for e in range(4):
                for d in steps:
                    b[k][e] += d
                    if b[k][0] <= b[k][1] and b[k][2] <= b[k][3]:
                        v = iou(g, b)
                        if v > best + 1e-9:
                            best, improved = v, True
                            continue
                    b[k][e] -= d
        if not improved:
            break
    return b, best


def prune(g, boxes, target):
    """drop boxes (smallest first) while the refined IoU stays >= target; the rest re-grow over the gap."""
    b, v = refine(g, boxes)
    while True:
        done = True
        for k in sorted(range(len(b)), key=lambda i: (b[i][1] - b[i][0] + 1) * (b[i][3] - b[i][2] + 1)):
            c, w = refine(g, b[:k] + b[k + 1:], rounds=3)
            if w >= target:
                b, v, done = c, w, False
                break
        if done:
            return b, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--target", type=float, default=0.95)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import trimesh
    m = trimesh.load(OS.stl_path(a.name))
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    g, lo = raster(V, F, RES, pad=4)
    hz = float((V[:, 2].max() - V[:, 2].min()) / 2)
    res = []
    for tol in range(1, 40):
        bx = slabs(g, tol)
        res.append((len(bx), iou(g, bx), tol, bx))
    ok = [r for r in res if r[1] >= a.target]
    n, v, tol, bx = min(ok, key=lambda r: (r[0], -r[1])) if ok else max(res, key=lambda r: r[1])
    bx, v2 = prune(g, bx, a.target)
    print(f"{a.name}: strip {n} boxes (tol {tol} px, IoU {v:.4f}) -> pruned {len(bx)} boxes IoU {v2:.4f} "
          f"(raster {RES * 1e3} mm), hz {hz * 1e3:.2f} mm")
    print("count / IoU per tol:", [(r[0], round(r[1], 3)) for r in res[:20]])
    out = []
    for x0, x1, y0, y1 in bx:
        xa, xb = lo[0] + (x0 - 0.5) * RES, lo[0] + (x1 + 0.5) * RES
        ya, yb = lo[1] + (y0 - 0.5) * RES, lo[1] + (y1 + 0.5) * RES
        out.append([round((xa + xb) / 2, 5), round((ya + yb) / 2, 5), round((xb - xa) / 2, 5), round((yb - ya) / 2, 5)])
    print("parts=[" + ", ".join(f"_box({c[0]:.5f}, {c[1]:.5f}, {c[2]:.5f}, {c[3]:.5f}, {hz:.5f})" for c in out) + "]")
    if a.out:
        json.dump(dict(name=a.name, boxes_cx_cy_hx_hy=out, hz=hz, iou=v2, raster_m=RES), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
